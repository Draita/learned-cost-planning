package goapmod;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.file.Path;
import java.util.*;
import lastnative.core.Api.Act;
import lastnative.core.Api.Drive;
import lastnative.core.Api.Intent;
import lastnative.core.Api.Mode;
import lastnative.core.Api.Percept;
import lastnative.core.Api.PlayerTruth;
import lastnative.core.Api.Seen;
import lastnative.core.Api.Vec;
import lastnative.goap.Actions.Forecast;
import lastnative.goap.DirectorHunt;
import lastnative.goap.HuntBrain;
import lastnative.goap.Memory;
import lastnative.mod.OrganismEntity;
import lastnative.mod.Overseer;
import net.minecraft.core.particles.ParticleOptions;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import playerpredictor.FabricPredictor;
import playerpredictor.PlayerPredictor;
import playerpredictor.Sensors;

/** One Echo's own brain, director, memory and scorecard: control loop and snapshot. Server thread only. */
final class Mind {
    static final double ENC_IN = 6, ENC_OUT = 10, SEEN_RANGE = 24;

    final Session s;
    final Overseer ov;
    /** The lead Echo shares the session's world memory; every other one has its own. */
    final Memory memory;
    final Behaviour behaviour;
    HuntBrain creature;
    DirectorHunt director;
    Intent issued;
    String tipOff;
    boolean active;
    private List<Object> built;
    private Percept lastPercept;
    private PlayerPredictor.View orderView;
    private boolean inEncounter, openPrev, wasStuck, hitNow, killedNow, spottedNow;
    private int stuckT; // = Arena Echo: a body that stays stuck keeps failing its step every STUCK_REPORT ticks
    private double travel, travelAtEncounter;
    private String lastPlan = "";
    private Vec lastTarget, prev;
    private int encounters, intercepts, nearTicks, seenTicks, openings;
    int hits;
    private final Deque<String> changes = new ArrayDeque<>();
    private final Deque<Vec> recent = new ArrayDeque<>();
    /** Damage dealt to and taken from players, as the server reported it. */
    double dealt, taken;
    private String orderPlayer;

    Mind(Session s, Overseer ov) {
        this.s = s;
        this.ov = ov;
        behaviour = new Behaviour(this);
        if (ov.o.lead) memory = s.world;
        else {
            memory = new Memory();
            try { memory.load(file()); } catch (IOException e) { GoapMod.LOG.warn("goap memory not loaded: {}", e.getMessage()); }
        }
    }

    String id() { return ov.o.id.substring(0, 8); }

    /** This actor's own memory file (the lead uses the world file). */
    Path file() { return s.worldFile("echo-memory-" + id() + ".json"); }

    void save() {
        try { memory.save(memory == s.world ? s.worldFile(Memory.FILE) : file()); }
        catch (IOException e) { GoapMod.LOG.warn("goap memory not saved: {}", e.getMessage()); }
    }

    OrganismEntity body() { return ov.body == null || ov.body.isRemoved() ? null : ov.body; }

    void hold(String why) {
        issued = null;
        var body = body();
        if (body != null) body.debugIntent(new Intent(Act.WAIT, Overseer.vec(body.position()), List.of(), Mode.FREEZE, null, List.of(), null, null, why));
    }

    // ---- control loop ----

    void control() {
        OrganismEntity body = body();
        if (body == null || ov.wv == null) return;
        if (!key().equals(built)) build();
        Percept p = body.percept();
        if (p == null) return;
        Vec pos = p.body().pos();
        boolean done = issued != null && !issued.path().isEmpty() && flat(pos, issued.target()) < 1.2;
        double dmg = p == lastPercept ? 0 : p.damage(); // a percept lasts several ticks
        lastPercept = p;
        var seen = p.seen();
        if (tipOff != null) for (PlayerTruth t : ov.players) if (t.id().equals(tipOff)) {
            seen = new ArrayList<>(seen);
            seen.add(new Seen(t.id(), t.pos(), t.vel(), t.look(), 1, 0, t.armed(), false, t.activity()));
            tipOff = null;
            break;
        }
        Percept q = new Percept(ov.o.tick, p.body(), seen, p.heard(), p.changes(), p.things(), dmg, p.attacker(), p.ambient(),
            p.exposed(), p.staredAt(), p.visibility(), p.huntSight());
        behaviour.decide(q, seen, ov.o.tick);
        boolean stuck = p.body().stuck();
        if (director != null) {
            // orders: only what the creature saw. Exits and the predicted spot (both mode only) are read while that player is in sight
            var last = creature.lastSeen();
            if (last != null && !last.player().equals(orderPlayer)) { orderPlayer = last.player(); orderView = null; }
            if (s.mode == Session.Ctl.BOTH && (ov.o.tick % 20 == 0 || orderView == null) && p.seen().stream().anyMatch(v -> v.player().equals(orderPlayer))) orderView = liveView();
            creature.order(director.order(ov.o.tick, creature.lostFor(), last, creature.seenAge(), pos, DirectorHunt.exits(orderView), DirectorHunt.guess(orderView)));
            creature.quietSide(behaviour.side != null ? behaviour.side : director.orders().side()); // a territory flank job wins
        }
        stuckT = stuck ? stuckT + 1 : 0;
        Intent out = creature.tick(q, done, stuck && (!wasStuck || stuckT % lastnative.goap.HuntBrain.STUCK_REPORT == 0));
        wasStuck = stuck;
        // the player was lost for LOST_TIMEOUT ticks (out of reach for good, left, logged off): open attempts end unresolved = TIMEOUT, once per loss
        if (creature.lostFor() > LOST_TIMEOUT) { if (!timedOut) { creature.timeout(); timedOut = true; } } else timedOut = false;
        // not hunting and the brain is not hiding: the exploring, withdrawing or recovering control drives the body
        if (out == null && creature.passive && creature.current() == null) out = behaviour.idle(q, ov.o.tick);
        else if (out == null && issued == null) out = new Intent(Act.WAIT, pos, List.of(), Mode.FREEZE, null, List.of(), null, null, "goap: hold");
        if (out != null) { issued = out; body.debugIntent(out); }
        observe(p);
        if (s.huntLog != null && this == s.logged()) s.huntLog.tick(ov.o.tick, hitNow, killedNow, spottedNow);
        if (s.research != null) trace(q);
        hitNow = killedNow = false;
    }

    // ---- research trace (observation only) ----

    private boolean prevStrike;

    /** One CSV row for this think tick: every 5 ticks, and at once on a strike, hit, roll, replan, check or signal. */
    private void trace(Percept q) {
        long now = ov.o.tick;
        var b = behaviour;
        boolean strike = issued != null && issued.act() == Act.ATTACK;
        boolean replanned = creature.planTick() == now;
        String out = s.drainOut(b.uid), in = s.drainIn(b.uid);
        boolean event = strike || hitNow || b.rolledNow || replanned || !b.mayNow.isEmpty() || !out.isEmpty() || !in.isEmpty() || prevStrike;
        prevStrike = strike;
        if (now % 5 != 0 && !event) return;
        Vec bp = q.body().pos();
        PlayerTruth near = null;
        for (PlayerTruth t : ov.players) {
            if (b.prey != null && t.id().equals(b.prey.toString())) { near = t; break; }
            if (near == null || t.pos().dist(bp) < near.pos().dist(bp)) near = t;
        }
        if (near == null || flat(near.pos(), bp) > 128 && b.activity != lastnative.echo.Activity.HUNT) return;
        var plan = creature.plan();
        var cur = creature.current();
        var body = body();
        ServerPlayer sp = player(near.id());
        Vec to = bp.sub(near.eye());
        double facing = near.look().norm().dot(to.norm());
        facing = Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, facing))));
        double bearing = Math.toDegrees(Math.atan2(to.z(), to.x()) - Math.atan2(near.look().z(), near.look().x())); // echo's azimuth off the player's look, -180..180
        bearing = (bearing + 540) % 360 - 180;
        var home = ov.o.home;
        var terr = s.territory(this);
        var obj = b.objective != null && b.objective.expiry() > now ? b.objective.kind() : "";
        var row = new lastnative.echo.ResearchTrace.Row()
            .set("tick", now).set("echo", id()).set("territory", terr == null ? "" : terr.toString()).set("player", near.id().substring(0, 8))
            .set("dist", flat(near.pos(), bp)).set("home_dist", home == null ? Double.NaN : flat(near.pos(), home))
            .set("zone", b.zoneNow).set("licensed", b.licensedNow).set("activity", b.activity.name())
            .set("goal", plan == null ? "" : plan.goal().name()).set("plan", plan == null ? "" : String.join(">", plan.steps().stream().map(x -> x.name()).toList()))
            .set("replanned", replanned).set("seen", b.seenNow).set("known", b.knownNow).set("approved", b.approved())
            .set("roll", b.rolledNow ? b.rollValue() : Double.NaN).set("chance", b.rolledNow ? b.rollChance() : Double.NaN)
            .set("pressure", b.pressureNow).set("veto", b.vetoNow).set("hold_fire", creature.holdFire)
            .set("may", b.mayNow).set("may_reason", b.mayReason)
            .set("order", obj).set("strategy", b.strategy).set("role", b.role).set("intent", issued == null ? "" : issued.act().name())
            .set("attack_cost", creature.attackCosts()).set("choice", s.ecology == null ? "" : s.ecology.strategyOf(terr, ov.actors.clock()))
            .set("sig_out", out).set("sig_in", in)
            .set("has_path", cur != null && !cur.path().isEmpty()).set("in_reach", near.pos().dist(bp) <= ov.c.reach)
            .set("strike", strike).set("landed", hitNow)
            .set("echo_hp", body == null ? Double.NaN : body.getHealth()).set("player_hp", sp == null ? Double.NaN : sp.getHealth()).set("facing", facing).set("bearing", bearing);
        s.research.write(row);
    }

    /** Ticks without a sight or hint after which the hunt counts as unresolved (a minute). */
    static final long LOST_TIMEOUT = 1200;
    private boolean timedOut;

    /** The hunt ends unresolved (session over): journal what is still open as TIMEOUT. */
    void endHunt() { if (creature != null) creature.timeout(); }

    void build() {
        if (creature != null) creature.finish(); // a rebuild (config change) is no verdict on the hunt: hits are scored, the rest censored
        timedOut = false;
        built = key();
        creature = new HuntBrain(ov.o, ov.c, ov.wv, s.mode == Session.Ctl.BOTH ? (snap, sec) -> learned(snap, sec) : null, memory);
        if (s.mode == Session.Ctl.BOTH) creature.live(this::liveView);
        creature.moa(s.hunterMoa);
        creature.budget = s.planBudget;
        attach();
        director = s.mode == Session.Ctl.BLIND ? null : new DirectorHunt(ov.c);
        if (director != null) director.moa(s.directorMoa);
        orderView = null;
        orderPlayer = null;
        lastPercept = body() == null ? null : body().percept();
        issued = null;
        lastPlan = "";
    }

    /** The hunt log records one creature only, so its decisions never interleave. */
    void attach() { if (creature != null && this == s.logged()) creature.hunt(s.huntModel, s.huntLog); }

    private List<Object> key() { return Arrays.asList(s.mode, ov.body, ov.body.level()); }

    private PlayerPredictor.Learned learned(Sensors.Snapshot snap, int sec) {
        var seen = creature.lastSeen();
        ServerPlayer sp = player(seen == null ? null : seen.player());
        return sp == null ? Session.NONE : FabricPredictor.learned(sp, snap, HuntBrain.horizon(sec)).orElse(Session.NONE);
    }

    /** Live predictor view of the player the creature saw; null when unseen or unknown. */
    private PlayerPredictor.View liveView() {
        var seen = creature.lastSeen();
        if (seen == null) return null;
        ServerPlayer sp = player(seen.player());
        return sp == null ? null : s.view(sp);
    }

    private ServerPlayer player(String id) {
        if (id == null) return null;
        try { return s.server.getPlayerList().getPlayer(UUID.fromString(id)); } catch (IllegalArgumentException e) { return null; }
    }

    // ---- scorecard and plan history ----

    private void observe(Percept p) {
        Vec b = p.body().pos(), eye = p.body().eye();
        List<PlayerTruth> ps = ov.players;
        PlayerTruth near = ps.stream().min(Comparator.comparingDouble(t -> t.pos().dist(b))).orElse(null);
        double dist = near == null ? 99 : near.pos().dist(b);
        boolean still = recent.size() == 40 && flat(recent.peekFirst(), b) < .5;
        if (!inEncounter && dist <= ENC_IN) {
            inEncounter = true; encounters++;
            if (travel - travelAtEncounter >= 3 && still) intercepts++;
            travelAtEncounter = travel;
        } else if (dist > ENC_OUT) inEncounter = false;

        boolean nearAny = false, seenNow = false;
        for (PlayerTruth t : ps) {
            if (t.pos().dist(b) > SEEN_RANGE) continue;
            nearAny = true;
            Vec te = t.eye();
            if (t.look().norm().dot(eye.sub(te).norm()) >= .5 && ov.wv.visualClear(te, eye)) seenNow = true;
        }
        if (nearAny) { nearTicks++; if (seenNow) seenTicks++; }
        spottedNow = seenNow;

        boolean open = near != null && dist <= ov.c.reach && ov.wv.visualClear(near.eye(), eye);
        if (open && !openPrev) openings++;
        openPrev = open;
        if (prev != null) travel += flat(prev, b);
        prev = b;
        recent.addLast(b);
        if (recent.size() > 40) recent.pollFirst();

        // log only when the goal or first action kind changes, or the first move's target moves more than 2 blocks
        var cp = creature.plan();
        String key = cp == null ? "no plan" : cp.goal().name() + "|" + (cp.steps().isEmpty() ? "" : firstKind(cp.steps().get(0).name()));
        Vec target = cp == null || cp.steps().isEmpty() || !cp.steps().get(0).name().startsWith("move/") ? null
            : creature.spots().get(Integer.parseInt(cp.steps().get(0).name().split("/")[1])).pos();
        boolean changed = !key.equals(lastPlan) || target != null && lastTarget != null && target.dist(lastTarget) > 2;
        if (changed) {
            lastPlan = key; lastTarget = target;
            changes.addFirst(String.format("%tT", java.time.LocalTime.now()) + " t" + ov.o.tick + "  " + planText());
            if (changes.size() > 15) changes.pollLast();
        }
    }

    void zero() {
        encounters = intercepts = nearTicks = seenTicks = openings = hits = 0;
        inEncounter = openPrev = false;
        travel = travelAtEncounter = 0;
        prev = null;
        changes.clear();
        recent.clear();
        dealt = taken = 0;
    }

    // ---- server damage events (the only source of hits) ----

    /** This Echo's blow hurt a player. */
    void hit(String victim, float amount, boolean killed) {
        hits++;
        dealt += amount;
        hitNow = true;
        killedNow |= killed;
        if (creature != null) creature.landed(victim);
    }

    /** A player hurt this Echo. */
    void hurtByPlayer(float amount) { taken += amount; }

    /** "move/3/w" is kind "move/w"; other steps are their name before the index. */
    private static String firstKind(String name) { String[] p = name.split("/"); return p[0].equals("move") && p.length > 2 ? "move/" + p[2] : p[0]; }

    private String planText() {
        var plan = creature.plan();
        if (plan == null) return "no plan";
        return plan.goal().name() + " | " + String.join(" > ", plan.steps().stream().map(a -> a.name()).toList());
    }

    private double planMsMean() { var br = creature.brain(); return br.calls == 0 ? 0 : br.nanosTotal / (double) br.calls / 1e6; }

    String status() {
        var plan = creature.plan();
        var br = creature.brain();
        return String.join("\n",
            "mode " + s.mode.name().toLowerCase(Locale.ROOT) + ", active " + active + ", model granted " + creature.modelGranted(),
            "goal " + (plan == null ? "none" : plan.goal().name()) + " | " + planText(),
            "menace " + String.format(Locale.ROOT, "%.2f", director == null ? 0 : director.menace().score()) + ", lieLow " + (director != null && director.menace().lieLow()),
            "director " + (director == null ? "off" : director.goal()) + ", order " + (director == null ? "off" : director.orders().current().kind()) + ", target " + (creature.target() == null ? "none" : at(creature.target())) + ", heard " + (creature.heardAt() == null ? "none" : at(creature.heardAt())) + ", noise " + String.format(Locale.ROOT, "%.2f", creature.noise()),
            "moa outcomes hunter " + s.hunterMoa.outcomes() + " director " + s.directorMoa.outcomes() + " bot " + s.botMoa.outcomes(),
            "step " + creature.step() + ", failed steps " + creature.failedSteps + ", attacks seen " + creature.attacksSeen + ", missed " + creature.attacksMissed,
            "plan ms mean " + f1(planMsMean()) + " max " + f1(br.nanosMax / 1e6) + ", idle " + f1(pct(br.idle, br.calls)) + "%, bounded " + f1(pct(br.bounded, br.calls)) + "%",
            "encounters " + encounters + ", intercepts " + intercepts + ", seen by player " + f1(pct(seenTicks, nearTicks)) + "%, strike openings " + openings + ", hits " + hits);
    }

    // ---- debug drawing ----

    void draw() {
        ServerLevel lv = ov.level();
        if (lv == null || creature == null) return;
        var plan = creature.plan();
        if (plan != null) for (var a : plan.steps()) {
            String[] part = a.name().split("/");
            if (part[0].equals("move")) puff(lv, ParticleTypes.HAPPY_VILLAGER, creature.spots().get(Integer.parseInt(part[1])).pos());
        }
        if (creature.target() != null) puff(lv, ParticleTypes.FLAME, creature.target());
        for (Forecast f : creature.beliefs()) puff(lv, ParticleTypes.SOUL, f.pos());
        Component bar = Component.literal(planText() + " | " + s.mode.name().toLowerCase(Locale.ROOT));
        for (ServerPlayer sp : lv.players()) sp.displayClientMessage(bar, true);
    }

    private static void puff(ServerLevel lv, ParticleOptions type, Vec v) { lv.sendParticles(type, v.x(), v.y() + .3, v.z(), 1, 0, 0, 0, 0); }

    // ---- dashboard snapshot ----

    void snapshot(JsonObject j) {
        j.addProperty("id", id());
        j.addProperty("active", active);
        var players = new JsonArray();
        for (PlayerTruth t : ov.players) players.add(xyz(t.pos()));
        j.add("players", players);
        var sc = new JsonObject();
        sc.addProperty("encounters", encounters);
        sc.addProperty("intercepts", intercepts);
        sc.addProperty("nearTicks", nearTicks);
        sc.addProperty("seenTicks", seenTicks);
        sc.addProperty("openings", openings);
        sc.addProperty("hits", hits);
        sc.addProperty("damageDealt", dealt);
        sc.addProperty("damageTaken", taken);
        var ch = new JsonArray();
        changes.forEach(c -> ch.add(c));
        j.add("changes", ch);
        var body = body();
        j.addProperty("activity", behaviour.activity.name());
        if (creature != null && body != null) {
            var br = creature.brain();
            var plan = creature.plan();
            var seen = creature.lastSeen();
            j.add("body", xyz(Overseer.vec(body.position())));
            j.addProperty("health", body.getHealth());
            j.addProperty("tick", ov.o.tick);
            j.addProperty("stress", ov.o.d(Drive.STRESS));
            j.addProperty("menace", director == null ? 0 : director.menace().score());
            j.addProperty("lieLow", director != null && director.menace().lieLow());
            j.addProperty("aggression", ov.o.d(Drive.AGGRESSION));
            j.addProperty("curiosity", ov.o.d(Drive.CURIOSITY));
            j.addProperty("goal", plan == null ? null : plan.goal().name());
            var steps = new JsonArray();
            if (plan != null) plan.steps().forEach(a -> steps.add(a.name()));
            j.add("steps", steps);
            j.addProperty("step", creature.step());
            j.addProperty("modelGranted", creature.modelGranted());
            j.add("lastSeen", seen == null ? null : xyz(seen.pos()));
            var beliefs = new JsonArray();
            for (Forecast f : creature.beliefs()) {
                var e = xyz(f.pos());
                e.addProperty("p", f.p());
                e.addProperty("seconds", (f.tick() - ov.o.tick) / 20.0);
                e.addProperty("source", f.source());
                beliefs.add(e);
            }
            j.add("beliefs", beliefs);
            j.addProperty("directorGoal", director == null ? null : director.goal());
            j.addProperty("directorOrder", director == null ? "off" : director.orders().current().kind() + (director.orders().side() == null ? "" : ", quiet side " + director.orders().side()));
            j.add("target", creature.target() == null ? null : xyz(creature.target()));
            j.add("heard", creature.heardAt() == null ? null : xyz(creature.heardAt()));
            j.addProperty("noise", creature.noise());
            sc.addProperty("attacksSeen", creature.attacksSeen);
            sc.addProperty("attacksMissed", creature.attacksMissed);
            sc.addProperty("failedSteps", creature.failedSteps);
            sc.addProperty("calls", br.calls);
            sc.addProperty("planMsMean", planMsMean());
            sc.addProperty("planMsMax", br.nanosMax / 1e6);
            sc.addProperty("idlePct", pct(br.idle, br.calls));
            sc.addProperty("boundedPct", pct(br.bounded, br.calls));
        }
        j.add("scorecard", sc);
        j.add("memory", memory.report());
    }

    // ---- helpers ----

    static double flat(Vec a, Vec b) { return Math.hypot(a.x() - b.x(), a.z() - b.z()); }
    private static double pct(long a, long b) { return b == 0 ? 0 : 100.0 * a / b; }
    private static String f1(double v) { return String.format(Locale.ROOT, "%.1f", v); }
    private static String at(Vec v) { return f1(v.x()) + ", " + f1(v.y()) + ", " + f1(v.z()); }
    static JsonObject xyz(Vec v) { var j = new JsonObject(); j.addProperty("x", v.x()); j.addProperty("y", v.y()); j.addProperty("z", v.z()); return j; }
}
