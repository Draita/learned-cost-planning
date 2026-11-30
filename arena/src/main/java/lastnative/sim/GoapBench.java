package lastnative.sim;

import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.core.Organism;
import lastnative.creature.Perception;
import lastnative.goap.HuntBrain;
import lastnative.goap.DirectorHunt;
import lastnative.goap.Orders;
import lastnative.goap.Tune;
import lastnative.goap.Spatial;
import playerpredictor.FloodSpace;
import lastnative.nav.Nav;
import lastnative.sim.SimWorld.Mat;
import playerpredictor.PlayerPredictor;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/** Same seeds, three configurations: BLIND (creature only), DIRECTOR (+ hold-back director), BOTH (+ creature model after sighting). */
public final class GoapBench {
    enum Variant { BLIND, DIRECTOR, BOTH }
    static final int TRAIN = 24_000, TEST = 7_200;

    static final class Totals {
        int runs, encounters, intercepts, seen, ticks, opportunities, hits, failed, deaths, modelRuns, killTicks;
        long calls, idle, bounded, nanos, nanosMax, cpu, heap;
        int noPlan, changes, attacks, attacksSeen, netN, unlocked, peeks; double netSum, distSum;
        final Map<String, Integer> plans = new TreeMap<>();
    }

    /** Program arg "replay" (e.g. `gradlew replayTrace`): write build/replay/*.json traces for four scenarios, BOTH, seed 1. */
    static boolean replay;

    public static void main(String[] args) {
        // TUNE_<name>=value overrides a Tune knob for this run (the bench compares TUNE_orders=0 and 1)
        for (String k : Tune.V.keySet()) { String v = System.getenv("TUNE_" + k); if (v != null) Tune.set(k, Double.parseDouble(v)); }
        replay = args.length > 1 && args[1].equals("replay");
        if (replay) { for (String s : new String[] {"habit", "armed", "shift", "glance"}) run(s, Variant.BOTH, 1, new Totals()); return; }
        int seeds = args.length > 0 ? Integer.parseInt(args[0]) : 10;
        Map<String, Totals> table = new LinkedHashMap<>();
        for (String scenario : new String[] {"habit", "armed", "shift", "glance"})
            for (Variant v : Variant.values()) {
                Totals t = table.computeIfAbsent(scenario + " | " + v, k -> new Totals());
                for (int seed = 1; seed <= seeds; seed++) run(scenario, v, seed, t);
                System.err.println("done " + scenario + " " + v);
            }
        System.out.println("| scenario | mode | encounters | intercepts | seen by player % | strike openings | hits | failed steps | plan ms mean/max | idle/bounded % | CPU ms | heap MB | kills/runs | s to kill |");
        System.out.println("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
        table.forEach((k, t) -> System.out.printf(Locale.ROOT, "| %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.2f/%.1f | %.0f/%.0f | %d | %d | %d/%d | %.0f |%n",
            k, avg(t.encounters, t), avg(t.intercepts, t), 100.0 * t.seen / Math.max(1, t.ticks), avg(t.opportunities, t), avg(t.hits, t),
            avg(t.failed, t), t.nanos / 1e6 / Math.max(1, t.calls), t.nanosMax / 1e6,
            100.0 * t.idle / Math.max(1, t.calls), 100.0 * t.bounded / Math.max(1, t.calls), t.cpu / 1_000_000 / t.runs, t.heap / t.runs, t.deaths, t.runs, t.killTicks / 20.0 / Math.max(1, t.deaths)));
        System.out.println("\n| scenario | mode | net/walked (600-tick windows) | % ticks no plan | target changes/min | attacks on screen/started (per run) | mean dist to player | % ticks seen | % ticks predictions unlocked | peeks per run |");
        System.out.println("|---|---|---|---|---|---|---|---|---|---|");
        table.forEach((k, t) -> System.out.printf(Locale.ROOT, "| %s | %.2f | %.1f | %.2f | %.1f/%.1f | %.1f | %.1f | %.1f | %.1f |%n",
            k, t.netSum / Math.max(1, t.netN), 100.0 * t.noPlan / Math.max(1, t.ticks), 1200.0 * t.changes / Math.max(1, t.ticks),
            avg(t.attacksSeen, t), avg(t.attacks, t), t.distSum / Math.max(1, t.ticks), 100.0 * t.seen / Math.max(1, t.ticks),
            100.0 * t.unlocked / Math.max(1, t.ticks), avg(t.peeks, t)));
        table.forEach((k, t) -> System.out.println("\nplans "+ k + " (deaths=" + t.deaths + ", runs that granted the model=" + t.modelRuns + ")\n  "
            + String.join("\n  ", t.plans.entrySet().stream().sorted(Map.Entry.<String, Integer>comparingByValue().reversed()).limit(8)
            .map(e -> e.getValue() + "x " + e.getKey()).toList())));
    }

    static double avg(int n, Totals t) { return (double) n / t.runs; }

    /** The mod's wiring: every sample the player's flood memory sees the player, and the ranked exits go to the predictor. */
    static void feed(PlayerPredictor predictor, FloodSpace.Memory space, List<FloodSpace.Vec> trail, SimWorld w, Vec p, long t) {
        var here = new FloodSpace.Vec(p.x(), p.y(), p.z());
        trail.add(here); if (trail.size() > 40) trail.removeFirst();
        FloodSpace.observe(space, Spatial.flood(w), here, t, trail, 0);
        if (space.left != null) { predictor.leftThrough(space.left, t); space.left = null; }
        predictor.openings(FloodSpace.exits(space));
    }

    static String q(String s) { return s == null ? "null" : "\"" + s + "\""; }

    static String believed(HuntBrain b) {
        var top = b.beliefs().stream().max(Comparator.comparingDouble(f -> f.p())).orElse(null);
        return top == null ? "null" : String.format(Locale.ROOT, "[%.3f,%.3f,%.3f,%.3f]", top.pos().x(), top.pos().y(), top.pos().z(), top.p());
    }

    /** Grid index is z * sx + x. stand: body fits (no solid at feet/head); wall: opaque at eye height; height: surface y. */
    static String terrain(SimWorld w) {
        StringJoiner stand = new StringJoiner(","), wall = new StringJoiner(","), height = new StringJoiner(",");
        for (int z = 0; z < w.sz; z++) for (int x = 0; x < w.sx; x++) {
            stand.add(w.solid(x, 1, z) || w.solid(x, 2, z) ? "0" : "1");
            wall.add(w.opaque(x, 1, z) || w.opaque(x, 2, z) ? "1" : "0");
            height.add(String.valueOf((int) w.surface(x, z)));
        }
        return "{\"sx\":" + w.sx + ",\"sz\":" + w.sz + ",\"stand\":[" + stand + "],\"wall\":[" + wall + "],\"height\":[" + height + "]}";
    }

    static void write(String name, String json) {
        try { Files.createDirectories(Path.of("build", "replay")); Files.writeString(Path.of("build", "replay", name + ".json"), json); }
        catch (IOException e) { throw new UncheckedIOException(e); }
    }

    static void run(String scenario, Variant variant, int seed, Totals out) {
        Config c = new Config();
        SimCfg cfg = SimCfg.load();
        Random layout = new Random(seed);
        int gx = 18 + layout.nextInt(24);
        SimWorld w = world(cfg, c, gx, layout);
        Vec hearth = Vec.cell(7, 1, 7), mine = Vec.cell(42, 1, 42), other = Vec.cell(14, 1, 46);
        List<Vec> gap = List.of(Vec.cell(gx, 1, 27), Vec.cell(gx, 1, 34));

        PlayerPredictor predictor = new PlayerPredictor(List.of(15, 30, 60), PlayerPredictor.TECHNIQUES);
        PlayerPredictor.View view = null;
        PlayerPredictor.View[] lastView = {null}; // what the creature's predictor supplier returns: the latest observe()
        FloodSpace.Memory space = new FloodSpace.Memory(); List<FloodSpace.Vec> trail = new ArrayList<>();
        Env env = new Env(w, c);
        if (variant != Variant.BLIND) {
            Habit trainee = new Habit(cfg, c, hearth, mine, gap, seed * 3L, false);
            for (int t = 0; t < TRAIN; t++) { env.tick = t; trainee.update(env); if (t % 20 == 0) { feed(predictor, space, trail, w, trainee.pos, t); view = lastView[0] = predictor.observe(trainee.snapshot(t)); } }
        }

        Vec start;
        do start = Vec.cell(8 + layout.nextInt(48), 1, 12 + layout.nextInt(40));
        while (w.solid(start.bx(), 1, start.bz()) || w.solid(start.bx(), 2, start.bz()));
        Organism o = new Organism();
        o.id = "goap-" + seed; o.rng = seed * 31L; o.pos = start; o.home = start; o.placed = true;
        o.maxHealth = c.health; o.health = c.health;
        SimBody body = new SimBody(o, c, w, start);
        env.body = body; env.creature = o;
        Habit player = new Habit(cfg, c, hearth, mine, gap, seed * 13L, scenario.equals("armed"));
        player.glance = scenario.equals("glance");
        HuntBrain creature = new HuntBrain(o, c, w, variant == Variant.BOTH ? predictor::learned : null);
        if (variant == Variant.BOTH) creature.live(() -> lastView[0]);
        DirectorHunt director = variant == Variant.BLIND ? null : new DirectorHunt(c);

        var cpu = ManagementFactory.getThreadMXBean();
        long cpu0 = cpu.getCurrentThreadCpuTime();
        ArrayDeque<Vec> recent = new ArrayDeque<>();
        double travelled = 0;
        boolean inside = false, open = false;
        Object lastPlan = null;
        List<String> ticks = replay ? new ArrayList<String>() : null;
        Act prevAct = null; Vec prevTarget = null, winStart = start; double winWalked = 0;
        for (int i = 0; i < TEST; i++) {
            if (i % 600 == 0) { winStart = body.pos; winWalked = 0; }
            long t = TRAIN + i;
            env.tick = t; o.tick = t;
            if (i == TEST / 3 && scenario.equals("shift")) player.mine = other;
            player.update(env);
            if (director != null) {
                if (t % 20 == 0) { feed(predictor, space, trail, w, player.pos, t); view = lastView[0] = predictor.observe(player.snapshot(t)); }
                var hint = DirectorHunt.hint(creature.lostFor(), List.of(player.truth().pos()), body.pos);
                if (hint != null) creature.hint(hint, t);
            }
            Percept p = Perception.sense(t, body.asBody(), List.of(player.truth()), env.drain(), List.of(), w.things,
                body.pendingDamage, body.pendingAttacker, w, o, c);
            if (director != null) {
                // orders: the director is omniscient (player truth and the predictor view); the creature gets spots and a strike flag only
                boolean away = player.truth().look().dot(body.pos.sub(player.truth().pos()).norm()) < 0;
                creature.order(director.order(t, creature.lostFor(), List.of(player.truth().pos()), body.pos, DirectorHunt.exits(view), DirectorHunt.guess(view), Orders.strikeCue(false, 1, away)));
                creature.quietSide(director.orders().side());
            }
            body.pendingDamage = 0; body.pendingAttacker = null;
            Intent in = creature.tick(p, body.status == SimBody.Status.DONE, body.status == SimBody.Status.FAILED);
            if (body.status != SimBody.Status.RUNNING) body.status = SimBody.Status.IDLE;
            if (creature.plan() == null) out.noPlan++;
            if (creature.unlocked()) out.unlocked++;
            if (in != null) {
                if (in.act() == Act.ATTACK && prevAct != Act.ATTACK) { out.attacks++; if (env.sees(player)) out.attacksSeen++; }
                prevAct = in.act();
                if (!in.path().isEmpty() && in.target() != null) { if (prevTarget != null && in.target().dist(prevTarget) > 2) out.changes++; prevTarget = in.target(); }
            }
            if (in != null) { body.intent = null; body.setIntent(in); }
            if (creature.plan() != null && creature.plan() != lastPlan) {
                lastPlan = creature.plan();
                if (creature.plan().goal().name().equals("peek")) out.peeks++;
                out.plans.merge(creature.plan().goal().name() + " = " + String.join(" > ",
                    creature.plan().steps().stream().map(a -> a.name().split("/")[0]).toList()), 1, Integer::sum);
            }
            Vec before = body.pos;
            double hp = player.health;
            body.step(t, List.of(player));
            if (player.health < hp) out.hits++;
            o.pos = body.pos;
            travelled += before.dist(body.pos); winWalked += before.dist(body.pos);
            recent.add(body.pos);
            if (recent.size() > 40) recent.poll();
            double d = body.pos.dist(player.pos);
            out.distSum += d;
            if (!inside && d <= 6) {
                inside = true; out.encounters++;
                if (travelled >= 3 && recent.peek().dist(body.pos) < .5) out.intercepts++; // travelled there, then stood waiting when the player arrived
                travelled = 0;
            }
            if (d > 10) inside = false;
            boolean chance = d <= c.reach && !p.staredAt() && w.clear(body.eye(), player.eye());
            if (chance && !open) out.opportunities++;
            open = chance;
            if (env.sees(player)) out.seen++;
            out.ticks++;
            if ((i + 1) % 600 == 0 && winWalked >= 3) { out.netSum += winStart.dist(body.pos) / winWalked; out.netN++; }
            if (replay) ticks.add(String.format(Locale.ROOT, "{\"t\":%.2f,\"player\":[%.3f,%.3f,%.3f],\"look\":[%.3f,%.3f],\"entity\":[%.3f,%.3f,%.3f],\"onScreen\":%b,\"los\":%b,\"goal\":%s,\"action\":%s,\"believed\":%s,\"hits\":%d,\"dead\":%b}",
                i / 20.0, player.pos.x(), player.pos.y(), player.pos.z(), player.look.x(), player.look.z(), body.pos.x(), body.pos.y(), body.pos.z(),
                env.sees(player), w.clear(body.eye(), player.eye()), q(creature.plan() == null ? null : creature.plan().goal().name()),
                q(in == null ? null : in.act().name()), believed(creature), out.hits, player.health <= 0));
            if (player.health <= 0) { out.deaths++; out.killTicks += i; break; }
        }
        if (replay) write(scenario + "-" + variant.name().toLowerCase(Locale.ROOT) + "-" + seed, "{\"scenario\":\"" + scenario + "\",\"mode\":\"" + variant.name()
            + "\",\"seed\":" + seed + ",\"died\":" + (player.health <= 0) + ",\"grid\":" + terrain(w) + ",\"ticks\":[\n" + String.join(",\n", ticks) + "\n]}");
        out.runs++;
        out.cpu += cpu.getCurrentThreadCpuTime() - cpu0;
        out.heap += (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) >> 20;
        out.failed += creature.failedSteps;
        var b = creature.brain();
        out.calls += b.calls; out.idle += b.idle; out.bounded += b.bounded; out.nanos += b.nanosTotal; out.nanosMax = Math.max(out.nanosMax, b.nanosMax);
        if (creature.modelGranted()) out.modelRuns++;
    }

    /** Open ground, a dividing wall with one 2-wide gap, two U-shaped mines and random cover walls. */
    static SimWorld world(SimCfg cfg, Config c, int gx, Random r) {
        SimWorld w = new SimWorld(cfg, c, 64, 24, 64);
        w.gapWall(0, 63, 30, 4, gx, 3, Mat.STONE);
        w.fill(gx - 1, 1, 30, gx, 3, 30, Mat.AIR);
        for (int[] m : new int[][] {{42, 42}, {14, 46}}) {
            w.fill(m[0] - 3, 1, m[1] + 3, m[0] + 3, 3, m[1] + 3, Mat.STONE);
            w.fill(m[0] - 3, 1, m[1] - 2, m[0] - 3, 3, m[1] + 3, Mat.STONE);
            w.fill(m[0] + 3, 1, m[1] - 2, m[0] + 3, 3, m[1] + 3, Mat.STONE);
        }
        w.ruins(r, 8, 14, 8, 52, 22);
        w.ruins(r, 10, 18, 48, 52, 56);
        return w;
    }

    /** Registration delay in ticks (Tune notice*): the angle part plus the distance part, 0 for a near centre look. */
    static double noticeNeed(double deg, double d) {
        double a = Math.min(1, Math.max(0, (deg - Tune.of("noticeCentreDeg")) / (Tune.of("noticeEdgeDeg") - Tune.of("noticeCentreDeg"))));
        double t = Math.min(1, Math.max(0, (d - Tune.of("noticeNear")) / (Tune.of("noticeFar") - Tune.of("noticeNear"))));
        return Tune.of("noticeAngleTicks") * a + Tune.of("noticeDistTicks") * t;
    }

    /** Test player with a habit: rest, walk to the mine, dig, walk back. Walks with the existing pathfinder, with timing noise and glances. */
    static final class Habit extends SimPlayer {
        final Config c; final Vec hearth; final List<Vec> gap;
        Vec mine;
        private final Deque<Vec> legs = new ArrayDeque<>(), route = new ArrayDeque<>();
        private long age, until = 400, stare, cooldown;
        private boolean atMine;
        boolean glance; private Vec saved;
        private double progress, lastHealth = Double.NaN; // registration: sight accumulates in the field, decays unseen, contact registers at once

        Habit(SimCfg cfg, Config c, Vec hearth, Vec mine, List<Vec> gap, long seed, boolean armed) {
            super(cfg, "player", Strategy.AGGRESSIVE, hearth, seed);
            this.c = c; this.hearth = hearth; this.mine = mine; this.gap = gap; this.armed = armed;
        }

        playerpredictor.Sensors.Snapshot snapshot(long t) { return HuntBrain.snapshot(t, pos, look, activity, armed); }

        @Override public void update(Env e) {
            habit(e);
            if (!glance || health <= 0) return;
            long ph = age % 40; // glance: face the creature for 5 ticks every 40, then restore the look
            if (ph == 0) saved = look;
            if (ph < 5) face(e.creaturePos());
            else if (ph == 5 && saved != null) look = saved;
        }

        private void habit(Env e) {
            if (health <= 0) return;
            age++;
            Watching w = (Watching) e;
            boolean hurt = !Double.isNaN(lastHealth) && health < lastHealth;
            lastHealth = health;
            Vec to = e.creaturePos().sub(pos);
            double dist = Math.hypot(to.x(), to.z());
            double deg = Math.toDegrees(Math.abs(Math.atan2(Math.sin(Math.atan2(to.x(), to.z()) - Math.atan2(look.x(), look.z())),
                Math.cos(Math.atan2(to.x(), to.z()) - Math.atan2(look.x(), look.z())))));
            double need = noticeNeed(deg, dist);
            boolean raw = deg <= Tune.of("noticeEdgeDeg") && dist <= Tune.of("noticeFar") && w.clear(this);
            progress = raw ? progress + 1 : Math.max(0, progress - Tune.of("noticeDecay"));
            if (hurt) progress = Math.max(progress, need);
            boolean noticed = hurt || progress > 0 && progress >= need;
            boolean sees = noticed && w.sees(this);
            if (sees && armed) { activity = Activity.FIGHT; walk(e.creaturePos(), 4, e); face(e.creaturePos()); fight(e, e.tick()); route.clear(); return; }
            // a stare grows with distance: 60 ticks up to 16 blocks, 220 from 80 (kept so the bot behaves as in older runs)
            if (sees && age > cooldown) { double d = Math.hypot(pos.x() - e.creaturePos().x(), pos.z() - e.creaturePos().z()); stare = age + (long) Math.ceil(60 + Math.max(0, Math.min(1, (d - 16) / 64)) * 160); cooldown = age + 400; }
            if (age < stare) { activity = Activity.STILL; vel = Vec.ZERO; face(e.creaturePos()); return; }
            if (legs.isEmpty() && age >= until) { // set off to the other end
                legs.addAll(atMine ? List.of(gap.get(1), gap.get(0), hearth) : List.of(gap.get(0), gap.get(1), mine));
                atMine = !atMine;
            }
            if (!legs.isEmpty()) {
                activity = atMine ? Activity.LEAVE_HOME : Activity.RETURN_HOME;
                if (pos.dist(legs.peek()) < 1.2) { legs.poll(); route.clear(); if (legs.isEmpty()) until = age + 500 + r.nextInt(300); return; }
                if (route.isEmpty()) Nav.path(e.world(), pos, legs.peek(), List.of(), 1, c).steps().forEach(s -> route.add(s.pos()));
                if (route.isEmpty()) { walk(legs.peek(), 4, e); return; }
                if (Math.hypot(pos.x() - route.peek().x(), pos.z() - route.peek().z()) < .4) route.poll();
                else if (!walk(route.peek(), 4, e)) route.clear();
                return;
            }
            activity = atMine ? Activity.MINE : Activity.STILL;
            vel = Vec.ZERO;
            if (r.nextInt(80) == 0) face(pos.add(r.nextGaussian(), 0, r.nextGaussian()));
        }
    }

    interface Watching extends SimPlayer.Env { boolean sees(SimPlayer p); boolean clear(SimPlayer p); }

    static final class Env implements Watching {
        final SimWorld w; final Config c;
        SimBody body; Organism creature; long tick, id;
        private final List<Sound> sounds = new ArrayList<>();
        Env(SimWorld w, Config c) { this.w = w; this.c = c; }
        public SimWorld world() { return w; }
        public Config cfg() { return c; }
        public long tick() { return tick; }
        public Vec creatureEye() { return body == null ? Vec.ZERO : body.eye(); }
        public Vec creaturePos() { return body == null ? Vec.ZERO : body.pos; }
        public boolean creatureAlive() { return body != null && creature.alive; }
        public void sound(Sound s) { if (body != null) sounds.add(s); }
        public void change(BlockChange b) {}
        public void hurtCreature(double d, String by) { if (body != null) body.hurt(d, by, tick); }
        public boolean creatureInside(SimWorld.Box b) { return body != null && b.has(body.pos); }
        public boolean heard(SimPlayer p) { return false; }
        public long nextSoundId() { return ++id; }
        /** Within 60 degrees of the look direction, 24 blocks and a clear line. */
        public boolean clear(SimPlayer p) { return body != null && w.clear(p.eye(), body.eye()); }
        public boolean sees(SimPlayer p) {
            if (body == null) return false;
            Vec to = body.eye().sub(p.eye());
            return to.len() <= 24 && p.look.norm().dot(to.norm()) >= .5 && w.clear(p.eye(), body.eye());
        }
        List<Sound> drain() { var copy = List.copyOf(sounds); sounds.clear(); return copy; }
    }
}
