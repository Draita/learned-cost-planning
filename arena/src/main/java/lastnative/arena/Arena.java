package lastnative.arena;

import java.util.*;
import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.creature.Perception;
import lastnative.echo.*;
import lastnative.goap.HuntBrain;
import lastnative.goap.HuntPlanner;
import lastnative.goap.PlanBudget;
import lastnative.goap.Tune;
import lastnative.goap.MoaCost;
import lastnative.learn.Advisor;
import lastnative.learn.BayesLogit;
import java.nio.file.Path;
import java.util.function.Consumer;

/** One episode: a Session/Ecology stand-in holding the real shared components, the room, the actors and the metrics. */
public final class Arena {
    /** The mod's live limits (Session): each search capped at 8 ms, all Echoes share 10 ms of planning per tick. Host-dependent;
     *  -Darena.planNanos=1000000000000 -Darena.planBudget=0 lifts both for deterministic runs. */
    static { HuntPlanner.NANOS = Long.getLong("arena.planNanos", 8_000_000L); }
    static final long PLAN_BUDGET = Long.getLong("arena.planBudget", 10_000_000L);
    /** = Session.planBudget, one per episode; null = no shared budget. */
    final PlanBudget planBudget = PLAN_BUDGET > 0 ? new PlanBudget(PLAN_BUDGET) : null;
    private int deferredSeen;
    enum Cpu { PERCEPTION, COMMS, DECIDE, KIN, TALK, EXPLORE, TERRITORY, BODY }

    /** Learners shared by all Echoes of an episode (or of a whole persist run): Session.talkMoa, territoryMoa, territoryBayes, hunterMoa. */
    public static final class Learners {
        final MoaCost talk, territoryMoa, hunter, breakOff;
        final BayesLogit bayes;
        final Learn player;
        public Learners(ArenaConfig c) {
            var mode = MoaCost.Learning.valueOf(c.learning.toUpperCase(Locale.ROOT));
            // -Darena.moaDir=<dir>: journal the learners like the mod does (Session), one folder per variant and seed, for the mod to seed a world from
            String dir = System.getProperty("arena.moaDir");
            Path j = dir == null || !c.brain.equals("real") ? null : Path.of(dir, c.variant + "-" + c.seed);
            preload(j, c.seed);
            talk = Talk.model(j == null ? null : j.resolve("echo-moa-talk.csv"), mode);
            territoryMoa = new MoaCost(j == null ? null : j.resolve("echo-moa-territory.csv"), Territory.STRATEGIES, Territory.FEATURES, mode);
            hunter = c.brain.equals("real") ? HuntBrain.moaFor(j == null ? null : j.resolve("echo-moa-hunter.csv"), mode) : new MoaCost(null, List.of("attack", "move/q"), 4, mode);
            // -Decho.advisor=catboost -Decho.model=<file>: the hunter advises through the CatBoost model + live correction (no model file = MoaCost)
            // a model that was asked for but cannot be used (missing file, schema version or width mismatch) stops the run: a silent MoaCost fallback would score the wrong brain
            if (c.brain.equals("real") && System.getProperty("echo.model") != null && lastnative.learn.HuntAdvice.enabled()
                && lastnative.learn.HuntAdvice.attach(hunter, Path.of(System.getProperty("echo.model")), j == null ? null : j.resolve(lastnative.learn.HuntAdvice.JOURNAL)) == null)
                throw new IllegalStateException("echo.model " + System.getProperty("echo.model") + " is missing or unusable for hunt schema v" + lastnative.goap.HuntSchema.VERSION + " (see the warning above); refusing to fall back to MoaCost");
            bayes = new BayesLogit(j == null ? null : j.resolve("echo-bayes-territory.csv"), Territory.STRATEGIES, Territory.FEATURES); // = Session.territoryBayes
            breakOff = c.brain.equals("real") ? new MoaCost(j == null ? null : j.resolve("echo-moa-breakoff.csv"), BreakOff.ARMS, BreakOff.FEATURES, mode) : null;
            player = c.player.equals("smart") && !c.learner.equals("none") ? new Learn(c.learner, Path.of(System.getProperty("arena.out", "build/arena"), "learn", c.variant + "-" + c.seed)) : null;
        }
    }

    /** -Darena.moaPreload=<dir>: a trained hunter = model + journals. The dir holds echo-* journals itself or one sub-folder per world (this world takes number seed mod count); they are copied into the world's journal folder before the learners load. */
    static void preload(Path j, long seed) {
        String src = System.getProperty("arena.moaPreload");
        if (src == null || j == null) return;
        try {
            Path from = Path.of(src);
            try (var s = java.nio.file.Files.list(from)) {
                var worlds = s.filter(java.nio.file.Files::isDirectory).sorted().toList();
                if (!worlds.isEmpty()) from = worlds.get((int) Math.floorMod(seed, (long) worlds.size()));
            }
            java.nio.file.Files.createDirectories(j);
            try (var s = java.nio.file.Files.list(from)) {
                for (Path p : s.filter(p -> p.getFileName().toString().startsWith("echo-") && !p.getFileName().toString().startsWith("echo-player")).toList())
                    java.nio.file.Files.copy(p, j.resolve(p.getFileName()), java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            }
        } catch (java.io.IOException e) { throw new java.io.UncheckedIOException(e); }
    }

    final ArenaConfig c;
    final Config cfg = new Config();
    final boolean real;
    final Tune tune = new Tune();
    final Room room;
    final Random rng;
    /** Rock aim noise and alliance rolls: their own stream, so a throw never shifts who spawns where or which players are drawn. */
    private final Random combatRng;
    final Pressure pressure;
    final Comms comms;
    private long commsSent0;
    final Talk talk;
    final Territory territory;
    final Population pop;
    final Population.Key key;
    final MoaCost hunter;
    final Learners learners;
    /** MAPPO side of this world (-Darena.mappo), null = off: the planner's first-step choice stays with the hunter. */
    final lastnative.arena.mappo.Mappo mappo;
    /** Echo creation and every new round: the policy goes onto the fresh brain's planner. */
    void bindPolicy(Echo e) { if (mappo != null && e.creature != null) e.creature.brain().policy = mappo.policy(() -> echoes.indexOf(e), () -> MappoGlue.obs(e), () -> MappoGlue.critic(this)); }
    final List<Echo> echoes = new ArrayList<>();
    /** Signal call counts summed over this run's brains (HuntBrain.calls). */
    java.util.Map<String, Long> calls() { var t = new java.util.TreeMap<String, Long>(); for (Echo e : echoes) if (e.creature != null) e.creature.calls.forEach((k, v) -> t.merge(k, v, Long::sum)); return t; }
    /** Vanilla-like tools (arrows, pearls, fire, lava, doors); null unless ArenaConfig.tools. */
    final Tools tools;
    final List<Player> players = new ArrayList<>();
    ArenaMetrics m = new ArenaMetrics();
    /** Round recorder, null = off (zero overhead); set by the tooling. */
    Replay rec;
    // ---- v2 state ----
    final Population.Key[] keys;
    final double[] radius, lossEma;
    final int[] lossRound;
    final long[] kinDown, reqAt;
    final int[][] got;
    final int T;
    final List<Object[]> later = new ArrayList<>();
    long clock, roundStart, roundT0;
    int round;
    private double credit; private int pending;
    private final Outbox outbox;
    private final Map<Population.Key, Territory.HuntOrder> hunts = new HashMap<>();
    private final Map<String, Integer> idleSeen = new HashMap<>();
    private int soloSeen;
    private final long phase;
    private Pressure.Veto lastVeto;
    private final Set<Echo> wind = new HashSet<>(); // Echoes inside a wind-up (replay: one `attack` event per swing)
    private final List<long[]> hits = new ArrayList<>(); // {tick, echo index}
    /** A hit counts as "after a signal" when any Echo signalled within this many ticks before it. */
    static final long SIGNAL_WINDOW = 100;
    private long lastSignal = Long.MIN_VALUE / 4;
    void signalled(int which, long now) { m.signals[which]++; lastSignal = now; }
    /** Calls the Echoes made, {tick, x, z}, newest last: what the player can hear (PlayerGoap reads them within earshot). */
    final java.util.ArrayDeque<double[]> calls = new java.util.ArrayDeque<>();
    void signalled(int which, long now, lastnative.core.Api.Vec at) {
        signalled(which, now);
        calls.add(new double[] {now, at.x(), at.z()});
        while (calls.size() > 64 || !calls.isEmpty() && now - calls.peekFirst()[0] > 600) calls.pollFirst();
    }

    public Arena(ArenaConfig c, Learners shared) {
        this.c = c;
        real = c.brain.equals("real");
        // beam 0 by default: the live 8 ms planner clock leaves the beam-3 deepening ~nothing (JFR: beam-3 deepening is ~2/3 of plan cost); {"tune":{"beam":3}} restores it
        if (!c.tune.containsKey("beam")) tune.put("beam", 0);
        c.tune.forEach((k, v) -> { if (!tune.put(k, v)) throw new IllegalArgumentException("unknown tune key " + k); });
        rng = new Random(c.seed * 0x9E3779B97F4A7C15L + 7);
        combatRng = new Random(c.seed * 0x9E3779B97F4A7C15L + 11);
        room = c.tools ? new Room(c.width, c.depth, c.pillars, new Random(c.seed), c.walls, c.dark, c.territories, c.nestSpacing, c.terrain, (c.lavaOn() ? Room.F_LAVA : 0) | (c.structOn() ? Room.F_STRUCT : 0), c.lavaPools, c.huts, c.fenceLines)
            : new Room(c.width, c.depth, c.pillars, new Random(c.seed), c.walls, c.dark, c.territories, c.nestSpacing, c.terrain);
        tools = c.tools ? new Tools(this) : null;
        T = c.territories;
        radius = new double[T]; Arrays.fill(radius, c.territory);
        lossEma = new double[T]; lossRound = new int[T]; kinDown = new long[T]; Arrays.fill(kinDown, Long.MIN_VALUE / 4); reqAt = new long[T]; Arrays.fill(reqAt, Long.MIN_VALUE / 4); got = new int[T][T];
        learners = shared != null ? shared : new Learners(c);
        mappo = lastnative.arena.mappo.Mappo.of(c.variant, c.seed);
        hunter = learners.hunter;
        var ec = new EchoConfig();
        ec.aggression = c.aggression; ec.enabled = c.enabled;
        pressure = new Pressure(c.pressure ? ec.limits() : new Pressure.Limits(1000, c.enabled ? 1000 : 0, 0, 0, 0));
        comms = new Comms(c.seed);
        comms.mode(switch (c.comms) { case "silent", "off" -> Comms.Mode.SILENT; case "shuffled" -> Comms.Mode.SHUFFLED; default -> Comms.Mode.NORMAL; });
        talk = new Talk(learners.talk);
        outbox = new Outbox(comms, talk);
        territory = new Territory(false);
        territory.strikeWhenFound = c.holdRelease;
        boolean learn = !c.learning.equals("off");
        Advisor adv = switch (c.strategy) {
            case "moa" -> Advisor.of(learners.territoryMoa);
            case "random" -> new Advisor() { public double factor(String s, double[] x) { return .5 + rng.nextDouble(); } public void learn(String s, double[] x, boolean w) { } };
            case "fixed" -> null; // hand prior only
            default -> new Advisor() { // Ecology: Bayes gated by the mode switch
                public double factor(String s, double[] x) { return learn ? learners.bayes.factor(s, x) : 1; }
                public void learn(String s, double[] x, boolean w) { if (c.learning.equals("learn") || c.learning.equals("cold")) learners.bayes.learn(s, x, w); }
            };
        };
        territory.advisor(adv);
        pop = new Population(c.seed, Population.Rules.DEFAULT, 0);
        key = pop.keyAt(room.centre.x(), room.centre.z());
        keys = new Population.Key[T];
        for (int t = 0; t < T; t++) keys[t] = t == 0 ? key : pop.keyAt(room.centre.x() + 512 * t, room.centre.z());
        phase = Math.floorMod(rng.nextLong(), Math.max(1, c.territoryEvery));
        // actors: Echoes at the nest(s), players at the far side facing it
        List<Population.Event> ev = new ArrayList<>();
        for (int t = 0; t < T; t++) for (int i = 0; i < c.echoes; i++) spawn(t, i, c.echoes, 0, ev);
        if (!c.layout.equals("ring")) place(0);
        newPlayers(0);
    }

    private void spawn(int t, int i, int n, long now, List<Population.Event> ev) {
        Vec nest = t == 0 && c.home.equals("corner") ? new Vec(room.x0 + 4.5, Room.FLOOR, room.z0 + room.d - 4.5) : room.nests[t];
        UUID id = new UUID(rng.nextLong(), rng.nextLong());
        double ang = 2 * Math.PI * i / n;
        boolean front = t == 0 && c.spawn.equals("front");
        Vec sp = front ? frontSpot(i) : room.clampIn(nest.add(Math.cos(ang) * 3, 0, Math.sin(ang) * 3));
        Vec home = front ? sp : t == 0 && c.home.equals("spawn") ? sp.add(Math.cos(ang) * c.homeOffset, 0, Math.sin(ang) * c.homeOffset) : nest;
        echoes.add(new Echo(this, id, sp, home, now, t));
        if (t == 0) pop.adopt(key, id, now, ev);
    }

    /** Places territory 0's living Echoes by c.layout (own Random per world and round, so the main stream and the ring default stay as they were). */
    private void place(int r) {
        Random lr = new Random(c.seed * 0x9E3779B97F4A7C15L + r);
        List<Echo> pack = echoes.stream().filter(e -> e.terr == 0 && e.hp > 0).toList();
        String kind = c.layout.equals("mixed") ? new String[] {"ring", "groups", "scatter"}[lr.nextInt(3)] : c.layout;
        if (kind.equals("ring")) { for (int i = 0; i < pack.size(); i++) { double a = 2 * Math.PI * i / pack.size(); Vec v = cell(room.nests[0].add(Math.cos(a) * 3, 0, Math.sin(a) * 3)); pack.get(i).pos = ok(v) ? v : cell(room.nests[0]); } return; }
        int k = kind.equals("groups") ? 2 + lr.nextInt(2) : pack.size();
        List<Vec> centres = new ArrayList<>();
        for (int tries = 0; centres.size() < k && tries < 400; tries++) { // spread centres, relaxing the separation when the map is crowded
            Vec v = cell(new Vec(room.x0 + lr.nextDouble() * room.w, Room.FLOOR, room.z0 + lr.nextDouble() * room.d));
            double sep = c.layoutSep * (1 - tries / 400.0);
            if (centres.stream().allMatch(o -> o.dist(v) >= sep) && ok(v)) centres.add(v);
        }
        if (centres.isEmpty()) centres.add(cell(room.nests[0]));
        for (int i = 0; i < pack.size(); i++) {
            Vec at = centres.get(i % centres.size());
            Vec j = kind.equals("groups") ? cell(at.add(lr.nextDouble() * 6 - 3, 0, lr.nextDouble() * 6 - 3)) : at;
            pack.get(i).pos = ok(j) ? j : at;
        }
    }

    /** A standable cell, centred: clampIn keeps the raw x/z, and an off-centre spawn can put the body box into the next block (frozen all round). */
    Vec cell(Vec v) { Vec c0 = room.clampIn(v); return new Vec(Math.floor(c0.x()) + .5, c0.y(), Math.floor(c0.z()) + .5); }

    /** Standable is not enough: the full standing height must be clear and there must be a way off (a hilltop or pit cell can have none). */
    private boolean ok(Vec v) { return free(v, room.nests[0]); }
    boolean free(Vec v, Vec to) {
        for (int k = 0; k < Math.ceil(cfg.entityHeight); k++) if (room.solid(v.bx(), v.by() + k, v.bz())) return false;
        return v.dist(to) < 2 || !room.path(v, to).isEmpty();
    }

    /** calib spawn "front": the fighter stands 4 blocks inside the -z wall facing +z; Echo i is 8 ahead, sideways 0,-3,+3,-6 (Session.spawn / spot). */
    private Vec frontStart() { return room.clampIn(new Vec(room.centre.x(), Room.FLOOR, room.z0 + 4.5)); }
    private Vec frontSpot(int i) { Vec f = frontStart(); return room.clampIn(new Vec(f.x() - (i % 2 == 0 ? 1 : -1) * 3 * ((i + 1) / 2), Room.FLOOR, f.z() + 8)); }

    /** Round r raider: v1 policies start in the corner; smart spawns spawnDist from the target nest (round % territories) and raids it. */
    void newPlayers(int r) {
        players.clear();
        for (int i = 0; i < c.players; i++) {
            UUID id = new UUID(rng.nextLong(), rng.nextLong());
            if (!c.player.equals("smart")) { players.add(c.spawn.equals("front") ? new Player(this, id, frontStart().add(i * 2, 0, 0), 0) : new Player(this, id, room.clampIn(new Vec(room.x0 + 3.5 + i * 2, Room.FLOOR, room.z0 + 3.5)), -45)); continue; }
            Vec target = room.nests[r % T];
            double ang = rng.nextDouble() * 2 * Math.PI;
            Vec sp = room.clampIn(target.add(Math.cos(ang) * c.spawnDist, 0, Math.sin(ang) * c.spawnDist));
            var p = new Player(this, id, sp, Math.toDegrees(Math.atan2(-(target.x() - sp.x()), target.z() - sp.z())));
            p.goal = target; p.learn = learners.player; p.round = r;
            players.add(p);
        }
    }

    // the real Config (combat.json / navigation.json) unless the variant overrides it
    double eHealth() { return c.echoHealth != null ? c.echoHealth : cfg.health; }
    double eDamage() { return c.echoDamage != null ? c.echoDamage : cfg.damage; }
    double eReach() { return c.echoReach != null ? c.echoReach : cfg.reach; }
    double eWindup() { return c.echoWindup != null ? c.echoWindup : cfg.attackWindup; }
    double eRecovery() { return c.echoRecovery != null ? c.echoRecovery : cfg.attackRecovery; }
    double eRun() { return c.echoRun != null ? c.echoRun : cfg.runSpeed; }
    double eWalk() { return c.echoWalk != null ? c.echoWalk : cfg.walkSpeed; }
    /** Replay/read-only: the act the Echo's body is executing, "-" before the first intent. */
    static String actOf(Echo e) { return e.issued == null ? "-" : e.issued.act().name(); }
    Player player(String id) { for (Player p : players) if (p.id.equals(id) && !p.dead) return p; return null; }

    int live(int t) { int n = 0; for (Echo e : echoes) if (e.hp > 0 && e.terr == t) n++; return n; }
    int popCap() { return c.popMax > 0 ? c.popMax : c.echoes; }
    /** (b) Echoes a territory wants alive before it starts a hunt: 2 + 1.5 per Echo it lost per round lately. */
    int need(int t) { return (int) Math.min(popCap(), 2 + Math.ceil(1.5 * lossEma[t])); }

    /** (c) licence to hunt outside the territory: kin hurt lately nearby, or the player near the nest. */
    boolean licence(Echo e, Vec at, long now) {
        if (c.outside.equals("none") || at == null) return false;
        boolean kin = (c.outside.equals("kin") || c.outside.equals("all")) && now - kinDown[e.terr] < 600 && Echo.flat(at, e.pos) < 48;
        boolean nest = (c.outside.equals("nest") || c.outside.equals("all")) && Echo.flat(at, room.nests[e.terr]) < radius[e.terr] * 1.6;
        return kin || nest;
    }

    boolean commsOn() { return !c.comms.equals("off"); }
    boolean territoryOn() { return !c.strategy.equals("off"); }
    Echo echo(UUID id) { for (Echo e : echoes) if (e.uid.equals(id) && e.hp > 0) return e; return null; }
    long cpu(Cpu k, long t0) { long t = System.nanoTime(); m.cpu[k.ordinal()] += t - t0; return t; }

    List<Comms.Listener> listeners(Echo from) {
        List<Comms.Listener> out = new ArrayList<>();
        for (Echo e : echoes) if (e.hp > 0) out.add(new Comms.Listener(e.uid, Echo.DIM, c.comms.equals("global") ? from.pos : e.pos, keys[e.terr]));
        return out;
    }

    Comms.Sent send(Comms.Msg msg, Echo from, long now) {
        var sent = comms.send(msg, new Comms.Listener(from.uid, Echo.DIM, from.pos, keys[from.terr]), listeners(from), now);
        m.status.merge(sent.status().name(), 1, Integer::sum);
        return sent;
    }

    /** Session.say: the shared Outbox addresses and books the message; the status count is Arena-only. */
    Comms.Sent say(Echo e, Talk.Out o, long now) {
        var sent = outbox.say(e.uid, o, keys[e.terr], new Comms.Listener(e.uid, Echo.DIM, e.pos, keys[e.terr]), listeners(e), now);
        m.status.merge(sent.status().name(), 1, Integer::sum);
        return sent;
    }

    /** Session.useful */
    void useful(UUID msgId) { outbox.useful(msgId); }

    private boolean over() {
        return players.stream().allMatch(p -> p.dead || p.escaped || p.lootT >= c.lootTicks) || echoes.stream().allMatch(e -> e.hp <= 0);
    }

    /** Runs the episode to the end; returns the metrics row. */
    public Map<String, Object> run() {
        long start = System.nanoTime(), now = 0;
        for (now = 1; now <= c.ticks && !over(); now++) tick(now);
        m.ticks = now - 1;
        m.wallNs = System.nanoTime() - start;
        return m.row(this);
    }

    /** What the mod's Mind feeds the brain in BOTH mode: a predictor per player fed by the room's flood memory, read back as HuntBrain's live view (exits, odds). */
    private static final class Live {
        final playerpredictor.PlayerPredictor pred = new playerpredictor.PlayerPredictor(List.of(15, 30, 60), playerpredictor.PlayerPredictor.TECHNIQUES);
        final playerpredictor.FloodSpace.Memory space = new playerpredictor.FloodSpace.Memory();
        final List<playerpredictor.FloodSpace.Vec> trail = new ArrayList<>();
        playerpredictor.PlayerPredictor.View view;
    }
    private final Map<String, Live> live = new HashMap<>();
    private double contactTaken; private long contactStall;
    private playerpredictor.FloodSpace.World flood;

    private void feedLive(long now) {
        if (flood == null) flood = lastnative.goap.Spatial.flood(room);
        for (Player p : players) {
            if (p.dead) continue;
            Live l = live.computeIfAbsent(p.id, k -> new Live());
            var here = new playerpredictor.FloodSpace.Vec(p.pos.x(), p.pos.y(), p.pos.z());
            l.trail.add(here); if (l.trail.size() > 40) l.trail.removeFirst();
            playerpredictor.ArenaScan.set(l.pred, playerpredictor.FloodSpace.observe(l.space, flood, here, now, l.trail, 0)); // = PlayerPredictor2.observe: the View gets its Space
            if (l.space.left != null) { l.pred.leftThrough(l.space.left, now); l.space.left = null; }
            l.pred.openings(playerpredictor.FloodSpace.exits(l.space));
            l.view = l.pred.observe(HuntBrain.snapshot(now, p.pos, p.look(), p.truth().activity(), false));
        }
    }

    /** Like the mod's Mind.liveView: the live view of the player this Echo last saw (null when none seen, dead, or not sampled yet). */
    playerpredictor.PlayerPredictor.View liveView(Seen seen) {
        if (seen == null) return null;
        for (Player p : players) if (!p.dead && p.id.equals(seen.player())) { Live l = live.get(p.id); return l == null ? null : l.view; }
        return null;
    }

    void tick(long now) {
        hunter.advance(now);
        if (real && now % 20 == 0) feedLive(now);
        if (c.birthEvery > 0 && now % c.birthEvery == 0) for (int t = 0; t < T; t++) if (live(t) < popCap()) spawn(t, (int) (now / c.birthEvery), 4, now, new ArrayList<>());
        for (var it = later.iterator(); it.hasNext();) { var l = it.next(); if ((Long) l[0] <= now) { ((Runnable) l[1]).run(); it.remove(); } }
        if (!c.ally.equals("off") && T > 1 && now % 40 == 0) alliance(now);
        if (tools != null) tools.pre(now);
        // players act first (their swing lands on the Echo's next percept)
        for (Player p : players) {
            if (p.dead || p.escaped) continue;
            Echo hit = p.tick(now);
            if (hit != null) {
                double dmg = p.hitDamage > 0 ? p.hitDamage : c.playerDamage;
                hit.hp -= dmg; hit.damageIn = dmg; hit.attackerIn = p.id;
                hit.stress = Math.min(1, hit.stress + cfg.aggressionParams.getOrDefault("kStress", .35));
                m.taken += dmg; p.dealtW += dmg; kinDown[hit.terr] = now; m.engaged.add(hit.terr);
                hit.hurtT = 10;
                if (rec != null) rec.event("hit", hit.uid.toString(), now);
                if (p.kb > 0) { knockEcho(hit, p.pos, p.kb); p.kb = 0; }
                if (hit.hp <= 0) { p.killsW++; p.kills++; if (real) hit.creature.died(p.id); died(hit, now); }
                for (Echo s : p.sweep) { // sword sweep: 1 damage to the Echoes next to the target
                    if (s.hp <= 0) continue;
                    s.hp -= 1; s.damageIn += 1; s.attackerIn = p.id; s.hurtT = 10;
                    if (rec != null) rec.event("hit", s.uid.toString(), now);
                    m.taken += 1; p.dealtW += 1; kinDown[s.terr] = now;
                    if (s.hp <= 0) { p.killsW++; p.kills++; if (real) s.creature.died(p.id); died(s, now); }
                }
            }
        }
        if (tools != null) tools.tick(now);
        // percepts: the real Perception.sense on the room, refreshed every perceiveEvery ticks
        long t0 = System.nanoTime();
        List<PlayerTruth> truths = players.stream().filter(p -> !p.dead && !p.escaped).map(Player::truth).toList();
        List<Sound> sounds = new ArrayList<>();
        for (Player p : players) if (p.moving && !p.sneak) sounds.add(new Sound(now, SoundType.STEP, p.pos, now, p.sprint ? .55 : .25, null, 4, p.id));
        for (Player p : players) if (p.swung) sounds.add(new Sound(now, SoundType.COMBAT, p.pos, now, .6, null, 8, p.id));
        for (Echo e : echoes) {
            if (e.hp <= 0) continue;
            if (e.percept == null || (now + echoes.indexOf(e)) % c.perceiveEvery == 0 || e.damageIn > 0) {
                e.o.tick = now; e.o.pos = e.pos;
                e.percept = Perception.sense(now, e.body(), truths, sounds, List.of(), List.of(), 0, tools != null && e.damageIn > 0 ? e.attackerIn : null, room, e.o, cfg); // tools: a hurt Echo sees its attacker (alert, still needs range and a clear line)
            } else if (!e.percept.seen().isEmpty() && now % c.perceiveEvery != 0) { } // a percept lasts several ticks, as in the mod
        }
        cpu(Cpu.PERCEPTION, t0);
        // Session/Ecology periodic work
        t0 = System.nanoTime();
        if (commsOn()) comms.tick(now, echoes.isEmpty() ? List.of() : listeners(echoes.get(0)));
        if (territoryOn()) {
            if (now % 100 == 50) presence(now);
            if ((now + phase) % c.territoryEvery == 0) territoryStep(now);
        }
        cpu(Cpu.TERRITORY, t0);
        { Siege sg = Siege.of(this); if (sg != null) sg.tick(now); }
        // brains
        for (Echo e : echoes) if (e.hp > 0) {
            long tc = System.nanoTime(); var pl = e.creature == null ? null : e.creature.brain(); long c0 = pl == null ? 0 : pl.calls, n0 = pl == null ? 0 : pl.nanosTotal, o0 = pl == null ? 0 : pl.timedOut, v0 = pl == null ? 0 : pl.overBudget;
            long[] dc0 = pl == null ? null : pl.counters();
            e.control(now);
            long dt = System.nanoTime() - tc; m.brainCtlNs += dt;
            if (pl != null) { long[] dc1 = pl.counters(); for (int i = 0; i < dc1.length; i++) m.deep[i] += dc1[i] - dc0[i]; }
            if (pl != null) { m.brainPlans += pl.calls - c0; m.brainPlanNs += pl.nanosTotal - n0; m.brainTimedOut += pl.timedOut - o0; m.brainOver += pl.overBudget - v0; }
        }
        countVetoes();
        // bodies, strikes
        for (Echo e : echoes) {
            if (e.hp <= 0) continue;
            boolean strike = e.move(now);
            if (e.thrown != null) { throwRock(e, e.thrown); e.thrown = null; }
            if (rec != null && e.windup > 0 && !wind.contains(e)) { wind.add(e); rec.event("attack", e.uid.toString(), now); } else if (e.windup == 0) wind.remove(e);
            if (e.hp <= 0) { m.fallDeaths++; if (real) e.creature.died(null); died(e, now); continue; } // fall damage
            Player p = real && strike ? e.struck : nearestPlayer(e);
            if (p == null) continue;
            double d = Echo.flat(e.pos, p.pos);
            if (e.arrivedAt < 0 && d <= eReach() + 1 && m.firstDetect >= 0) e.arrivedAt = now;
            if (m.firstLoss >= 0 && now % 100 == 0 && e.activity == lastnative.echo.Activity.HUNT) m.huntAfter++;
            // real body: Echo.moveReal already validated reach (3D) and line of sight at the impact
            if (strike && (real || d <= eReach() + cfg.hitReachSlack && room.visualClear(e.body().eye(), p.truth().eye()))) strike(e, p, now);
        }
        stepRocks(now);
        crowding(now);
        // attack trials time out after 200 ticks (HuntBrain TRIAL)
        for (Echo e : echoes) if (e.attackAt >= 0 && now - e.attackAt > 200) e.resolveAttack(false);
        if (m.firstDetect < 0 && m.detections > 0) m.firstDetect = now - roundStart;
        if (now % 200 == 0) { int h = (int) echoes.stream().filter(e -> e.hp > 0 && e.activity == lastnative.echo.Activity.HUNT).count(); m.huntingSeries.add(h); }
        if (now % 20 == 0) for (Player p : players) // stall: the player inside the territory with no Echo pressing it (in seconds)
            if (!p.dead && Echo.flat(p.pos, room.nests[0]) < radius[0] && echoes.stream().noneMatch(e -> e.hp > 0 && Echo.flat(e.pos, p.pos) < 8)) m.stallSec++;
        // contact stall (stall_sec cannot see it): an Echo within 8 blocks of the living player and the player took no damage this second
        if (now % 20 == 0) {
            boolean near = false;
            for (Player p : players) if (!p.dead && echoes.stream().anyMatch(e -> e.hp > 0 && Echo.flat(e.pos, p.pos) < 8)) near = true;
            if (near && m.dealt == contactTaken) contactStall++; // m.dealt: damage to the player (m.taken is what the Echoes took)
            contactTaken = m.dealt;
        }
        for (Player p : players) if (p.dead && m.ttk < 0) {
            m.ttk = now - roundStart; m.playerDeaths++; if (mappo != null) mappo.event(now, 1, 1); pressure.playerDown(p.uid, now); result(null, true, now); credit = 0; pending = 0;
            { var co = Coop.of(this); if (co != null) co.killed(now); }
            if (c.outside.equals("all") && Echo.flat(p.pos, room.nests[0]) > radius[0]) radius[0] = Math.min(100, radius[0] + 4); // expansion reward
        }
        for (Player p : players) if (p.escaped && m.escaped < 0) m.escaped = now - roundStart;
        if (rec != null) rec.frame(this, now);
    }

    /** Knockback: slide the Echo away from the player in 0.25-block steps while the floor is free; optionally cancels its wind-up. */
    /** Damage from a tool or the world: the same bookkeeping as a player hit (hurt event with the attacker when `visible`, knockback, death). by = player credited (null = the world). Returns true when it killed. */
    boolean hurtEcho(Echo e, double dmg, Player by, boolean visible, Vec from, double kb, long now) {
        if (e.hp <= 0) return false;
        e.hp -= dmg; e.damageIn += dmg;
        if (visible && by != null) e.attackerIn = by.id;
        e.hurtT = 10;
        if (by != null) { m.taken += dmg; by.dealtW += dmg; kinDown[e.terr] = now; m.engaged.add(e.terr); }
        if (visible && by != null) { e.stress = Math.min(1, e.stress + cfg.aggressionParams.getOrDefault("kStress", .35)); if (rec != null) rec.event("hit", e.uid.toString(), now); }
        if (kb > 0 && from != null) knockEcho(e, from, kb);
        if (e.hp <= 0) {
            if (by != null) { by.killsW++; by.kills++; }
            if (real) e.creature.died(by == null ? null : by.id); // world deaths (lava, fire, fall) fail the open attempt too
            died(e, now);
            return true;
        }
        return false;
    }

    private void knockEcho(Echo e, Vec from, double blocks) {
        if (real) { e.ph.knock(e.pos.x() - from.x(), e.pos.z() - from.z(), blocks * 2 / 3 * (1 - cfg.knockbackResistance)); if (c.kbCancel && e.windup > 0) e.windup = 0; return; }
        Vec dir = new Vec(e.pos.x() - from.x(), 0, e.pos.z() - from.z()).norm();
        for (double k = blocks; k > 0; k -= .25) { Vec n = e.pos.add(dir.x() * Math.min(.25, k), 0, dir.z() * Math.min(.25, k)); if (room.free(n)) e.pos = n; else break; }
        if (c.kbCancel && e.windup > 0) e.windup = 0;
    }

    /** (a) Echo-Echo contact: counts bumps (< .9 blocks, once per pair per 20 ticks); collide = penalty (both slowed 10 ticks); separate = soft push apart under 1.6 blocks. */
    private void crowding(long now) {
        for (int i = 0; i < echoes.size(); i++) {
            Echo x = echoes.get(i);
            if (x.hp <= 0) continue;
            for (int j = i + 1; j < echoes.size(); j++) {
                Echo y = echoes.get(j);
                if (y.hp <= 0) continue;
                double d = Echo.flat(x.pos, y.pos);
                if (d < .9 && Math.abs(x.pos.y() - y.pos.y()) < cfg.entityHeight) m.collTicks++; // pair-ticks in contact
                if (d < .9 && now - x.bumpAt > 20 && now - y.bumpAt > 20) { m.collisions++; x.bumpAt = y.bumpAt = now; if (c.collide) x.slowUntil = y.slowUntil = now + 10; }
                if (c.separate && !real && d < 1.6) { // real bodies steer apart themselves (Echo.moveReal = OrganismEntity separation)
                    Vec u = d < 1e-3 ? new Vec(1, 0, 0) : new Vec(x.pos.x() - y.pos.x(), 0, x.pos.z() - y.pos.z()).norm();
                    Vec nx = x.pos.add(u.x() * .08, 0, u.z() * .08), ny = y.pos.sub(u.mul(.08));
                    if (room.free(nx)) x.pos = nx;
                    if (room.free(ny)) y.pos = ny;
                }
            }
        }
    }

    /** (d) HELP between territories: a territory in a hunt that is short of hunters or just lost one asks neighbours in range; a neighbour with a surplus sends up to 2 free Echoes with probability .15 + .2 x (Echoes the asker already sent it, cap 4). */
    private void alliance(long now) {
        for (int i = 0; i < T; i++) {
            if (now - reqAt[i] < 400) continue;
            List<Echo> hunters = new ArrayList<>();
            for (Echo e : echoes) if (e.hp > 0 && e.terr == i && e.activity == lastnative.echo.Activity.HUNT && e.threat() != null && e.prey != null) hunters.add(e);
            if (hunters.isEmpty() || hunters.size() >= 3 && now - kinDown[i] > 600) continue;
            Echo lead = hunters.get(0);
            reqAt[i] = now;
            for (int j = 0; j < T; j++) {
                if (j == i || room.nests[i].dist(room.nests[j]) > c.helpRange) continue;
                List<Echo> free = new ArrayList<>();
                for (Echo e : echoes) if (e.hp > 0 && e.terr == j && e.activity != lastnative.echo.Activity.HUNT && !e.helper && e.hp01() > .5) free.add(e);
                int k = Math.min(2, free.size() - 2);
                if (k <= 0 || combatRng.nextDouble() > .15 + .2 * Math.min(4, got[j][i])) continue;
                UUID prey = lead.prey; Vec at = lead.threat(); long due = now + (long) (room.nests[i].dist(room.nests[j]) * 1.5);
                for (int n = 0; n < k; n++) {
                    Echo h = free.get(n);
                    m.helpSent++; got[i][j]++; m.engaged.add(j);
                    later.add(new Object[] {due, (Runnable) () -> { if (h.hp > 0) { h.helper = true; h.objective = new Explore.Objective("hunt", at, .9, due + 1200); h.joinHunt(prey, at, due); } }});
                }
            }
        }
    }

    Player nearestPlayer(Echo e) {
        Player best = null;
        for (Player p : players) if (!p.dead && !p.escaped && (best == null || p.pos.dist(e.pos) < best.pos.dist(e.pos))) best = p;
        return best;
    }

    /** Blocks Echoes broke or placed: logged with the first player's own changes (restored at its round end), else here and restored at the next round. */
    private final List<int[]> echoChanges = new ArrayList<>();
    void echoSet(int x, int y, int z, byte type) {
        PlayerGoap g = players.isEmpty() ? null : players.get(0).gp;
        if (g != null) g.record(x, y, z); else echoChanges.add(new int[] {x, y, z, room.at(x, y, z)});
        room.set(x, y, z, type);
    }
    private void restoreEcho() { for (int i = echoChanges.size() - 1; i >= 0; i--) { int[] ch = echoChanges.get(i); room.set(ch[0], ch[1], ch[2], (byte) ch[3]); } echoChanges.clear(); }

    /** A rock in flight (HUNT_ROCK): mod RockEntity physics, combat.rock* params. Always on: the Echoes' answer to a player out of reach. */
    static final class Rock { double x, y, z, vx, vy, vz; Echo owner; int age; }
    final List<Rock> rocks = new ArrayList<>();

    /** Aimed at the target's chest with lead for the flight time, then aim noise of cfg.rockNoise degrees. */
    private void throwRock(Echo e, Player t) {
        Vec from = e.body().eye(), to = t.pos.add(0, 1.0, 0);
        double sp = cfg.rockSpeed, g = cfg.rockGravity, ft = from.dist(to) / sp;
        Vec v = t.truth().vel();
        double dx = to.x() + v.x() * ft - from.x(), dz = to.z() + v.z() * ft - from.z(), dy = to.y() - from.y() + .5 * g * ft * ft;
        double l = Math.sqrt(dx * dx + dy * dy + dz * dz);
        double n = Math.toRadians(cfg.rockNoise);
        Rock r = new Rock(); r.owner = e; r.x = from.x(); r.y = from.y(); r.z = from.z();
        r.vx = dx / l * sp + combatRng.nextGaussian() * n * sp; r.vy = dy / l * sp + combatRng.nextGaussian() * n * sp; r.vz = dz / l * sp + combatRng.nextGaussian() * n * sp;
        rocks.add(r); m.rocksThrown++;
    }

    private void stepRocks(long now) {
        for (var it = rocks.iterator(); it.hasNext();) {
            Rock r = it.next();
            double sp = Math.sqrt(r.vx * r.vx + r.vy * r.vy + r.vz * r.vz);
            int n = Math.max(1, (int) Math.ceil(sp / .4));
            boolean gone = false;
            for (int i = 0; i < n && !gone; i++) {
                r.x += r.vx / n; r.y += r.vy / n; r.z += r.vz / n;
                if (room.solid((int) Math.floor(r.x), (int) Math.floor(r.y), (int) Math.floor(r.z)) || r.y < Room.Y0) { gone = true; break; }
                for (Player p : players) {
                    if (p.dead || p.escaped) continue;
                    if (Math.abs(r.x - p.pos.x()) <= .4 && Math.abs(r.z - p.pos.z()) <= .4 && r.y >= p.pos.y() - .05 && r.y <= p.pos.y() + 1.8) { rockHit(r.owner, p, now); gone = true; break; }
                }
            }
            r.vy -= cfg.rockGravity; r.vx *= .99; r.vy *= .99; r.vz *= .99;
            if (gone || ++r.age > 100) it.remove();
        }
    }

    /** Rock damage: Session credit as for a melee hit (the thrower landed, the pack shares it, the hunter learner books it). */
    private void rockHit(Echo e, Player p, long now) {
        double applied = p.hurt(cfg.rockDamage, now, e.pos);
        if (applied <= 0) return;
        if (mappo != null) mappo.event(now, 0, applied);
        if (rec != null) rec.event("hit", p.id, now);
        if (real) {
            if (e.hp > 0) e.creature.landed(p.id);
            for (Echo o : echoes) if (o != e && o.hp > 0) o.creature.allyLanded(p.id);
            hunter.hurt(p.uid, applied, p.dead);
        }
        m.rockHits++; m.hits++; m.dealt += applied; m.dealtRaw += cfg.rockDamage;
        if (m.firstHit < 0) m.firstHit = now - roundStart;
        hits.add(new long[] {now, echoes.indexOf(e)});
        if (c.credit.equals("team")) { for (Echo o : echoes) o.resolveAttack(true); } else e.resolveAttack(true);
    }

    private void strike(Echo e, Player p, long now) {
        int idx = echoes.indexOf(e);
        m.strikes++;
        Vec to = new Vec(e.pos.x() - p.pos.x(), 0, e.pos.z() - p.pos.z()).norm();
        boolean back = to.dot(p.look()) < Math.cos(Math.toRadians(120));
        if (back) m.backStrikes++;
        { // tactics metrics: a strike from the far side of an earlier one (> 120 deg, within 60 ticks), and a strike from behind while another Echo stands in the player's view
            double ang = Math.atan2(to.z(), to.x());
            for (double[] o : m.strikeLog) if ((long) o[1] != idx && now - (long) o[0] <= 60 && Math.abs(Math.atan2(Math.sin(ang - o[2]), Math.cos(ang - o[2]))) > Math.toRadians(120)) { m.oppSide++; break; }
            m.strikeLog.add(new double[] {now, idx, ang});
            if (back) for (Echo o : echoes) if (o != e && o.hp > 0 && Echo.flat(o.pos, p.pos) < 24) {
                Vec u = new Vec(o.pos.x() - p.pos.x(), 0, o.pos.z() - p.pos.z()).norm();
                if (u.dot(p.look()) > Math.cos(Math.toRadians(70)) && room.visualClear(p.truth().eye(), o.body().eye())) { m.backMateView++; break; }
            }
        }
        // angular spread of the pack within 6 blocks at this strike: 1 - mean resultant length
        double sx = 0, sz = 0; int n = 0;
        for (Echo o : echoes) if (o.hp > 0 && Echo.flat(o.pos, p.pos) < 6) { Vec u = new Vec(o.pos.x() - p.pos.x(), 0, o.pos.z() - p.pos.z()).norm(); sx += u.x(); sz += u.z(); n++; }
        if (n >= 2) { m.spreadSum += 1 - Math.hypot(sx, sz) / n; m.spreadN++; }
        for (long[] h : hits) if (h[1] != idx && now - h[0] < 20) { m.simultaneous++; break; }
        if (m.lastStrike >= 0) m.longestGap = Math.max(m.longestGap, now - m.lastStrike);
        m.lastStrike = now;
        double applied = p.hurt(eDamage(), now, e.pos);
        if (rec != null && applied > 0) rec.event("hit", p.id, now);
        if (real && applied > 0) { // Session.damaged: the hitter learns it landed, the pack shares the credit, the hunter learner books the damage
            e.creature.landed(p.id);
            for (Echo o : echoes) if (o != e && o.hp > 0) o.creature.allyLanded(p.id);
            hunter.hurt(p.uid, applied, p.dead);
        }
        hits.add(new long[] {now, idx});
        if (m.firstStrike < 0) m.firstStrike = now - roundStart;
        if (m.deaths > 0) m.strikesAfterLoss++;
        m.engaged.add(e.terr);
        if (e.helper) m.helperStrikes++;
        if (p.lastBlock) m.blocks++;
        if (applied > 0) {
            if (mappo != null) mappo.event(now, 0, applied);
            p.knock(e.pos, .4);            credit = Math.min(16, credit + applied); settle();
            m.hits++; m.dealt += applied; m.dealtRaw += eDamage();
            if (now - lastSignal <= SIGNAL_WINDOW) m.hitsAfterSignal++;
            if (m.firstHit < 0) m.firstHit = now - roundStart;
            if (territoryOn()) territory.injured(key, now);
            if (c.credit.equals("team")) { for (Echo o : echoes) o.resolveAttack(true); } else e.resolveAttack(true);
        }
    }

    private void settle() { while (pending > 0 && credit >= 8) { pending--; credit -= 8; } }

    private void died(Echo e, long now) {
        e.died(); // a running run-or-fight choice failed (BreakOff)
        if (mappo != null) { mappo.event(now, 2, 1); mappo.died(now, echoes.indexOf(e)); }
        e.hp = 0; m.deaths++; if (m.firstDeath < 0) m.firstDeath = now - roundStart; m.lastDeath = now - roundStart; lossRound[e.terr]++;
        if (m.firstLoss < 0) m.firstLoss = now;
        e.end(now);
        boolean counts = true;
        if (c.deathOffset) { pending = Math.min(2, pending + 1); settle(); counts = pending > 0; } // team damage offsets deaths: 8 hp each, cap 2, a kill clears
        if (counts) e.resolveAttack(false); else e.attackAt = -1;
        if (e.terr == 0) pop.die(e.uid, now);
        kinDown[e.terr] = now;
        if (territoryOn() && e.terr == 0 && counts) territory.died(e.uid, e.pos, now); // = Ecology.died: one death no longer ends the hunt
    }

    /** = Ecology.won: the player went down. */
    private void result(Vec at, boolean success, long now) {
        if (success && territoryOn()) territory.won(key, null, at != null ? at : room.centre, now);
    }

    /** Ecology.presence */
    private void presence(long now) {
        var seen = echoes.stream().filter(e -> e.hp > 0 && e.terr == 0).flatMap(e -> e.facts.all().stream())
            .filter(f -> f.kind().equals("player") && f.expiry() > now && now - f.seenTick() < 1200).max(Comparator.comparingLong(Fact::seenTick));
        territory.observe(key, seen.map(f -> pop.keyAt(f.at().x(), f.at().z())).orElse(null), echoes.stream().anyMatch(e -> e.hp > 0 && e.terr == 0), now);
    }

    /** Ecology.tick TERRITORY_EVERY branch. */
    private void territoryStep(long now) {
        var src = new Territory.Source() {
            @Override public Territory.Sighting target(Population.Key k) {
                return echoes.stream().filter(e -> e.hp > 0 && e.terr == 0).flatMap(e -> e.facts.all().stream()).filter(f -> f.kind().equals("player") && f.expiry() > now && now - f.seenTick() < 1200)
                    .max(Comparator.comparingLong(Fact::seenTick)).map(f -> new Territory.Sighting(f.subject(), f.at(), 20)).orElse(null);
            }
            @Override public List<Territory.Known> members(Population.Key k) {
                return echoes.stream().filter(e -> e.hp > 0 && e.terr == 0).map(e -> new Territory.Known(e.uid, e.pos, e.hp01())).toList();
            }
        };
        List<Population.Event> ev = new ArrayList<>();
        var step = territory.step(pop, now, k -> pop.cell(k) == null ? 0 : Math.min(1, pop.resistance(pop.cell(k), now) / 4), ev, src);
        m.territorySteps++;
        for (var issued : step.issued()) for (Echo e : echoes) if (e.hp > 0 && e.terr == 0) e.objective = issued.objective();
        for (var h : step.hunts()) { // = Ecology: each Echo its job; the order comes again with strike = true when the pack goes in
            var before = hunts.put(h.region(), h);
            if (before == null || before.expiry() != h.expiry()) m.orders.merge(h.strategy(), 1, Integer::sum); // new plans and re-plans, not the strike
            for (var r : h.roles().entrySet()) { Echo e = echo(r.getKey()); if (e != null) e.role(r.getValue(), h.target(), h.at(), h.strike(), h.expiry(), now); }
        }
        if (commsOn()) for (var o : step.out()) { // Session.say(Territory.Out): the nearest member speaks for the territory
            Echo near = echoes.stream().filter(e -> e.hp > 0 && e.terr == 0).min(Comparator.comparingDouble(e -> e.pos.dist(room.centre))).orElse(null);
            if (near != null) send(Comms.Msg.of(near.uid, o.signal(), o.payload(), o.signal().scope == Signal.Scope.INTER ? o.toTerritory() : o.fromTerritory(), now), near, now);
        }
    }

    private void countVetoes() {
        var all = pressure.vetoes();
        int from = 0;
        if (lastVeto != null) for (int i = all.size() - 1; i >= 0; i--) if (all.get(i) == lastVeto) { from = i + 1; break; }
        for (int i = from; i < all.size(); i++) m.vetoes.merge(all.get(i).owner() + ":" + all.get(i).reason().replace(' ', '_'), 1, Integer::sum);
        if (!all.isEmpty()) lastVeto = all.get(all.size() - 1);
    }

    // ================= rounds (Campaign) =================

    private void startRound(int r) {
        round = r; roundStart = clock; commsSent0 = comms.sent; roundT0 = System.nanoTime(); m = new ArenaMetrics(); if (tools != null) tools.newRound(); rocks.clear(); restoreEcho(); contactStall = 0; contactTaken = 0; live.clear(); flood = null; hits.clear(); Arrays.fill(lossRound, 0);
        echoes.removeIf(e -> e.hp <= 0);
        if (r > 0 && c.layoutEachRound && !c.layout.equals("ring")) place(r);
        for (Echo e : echoes) { if (r > 0) e.hp = Math.min(eHealth(), e.hp + c.rest * (eHealth() - e.hp)); e.newRound(); }
        newPlayers(r);
        m.popStart = echoes.size();
    }

    private String status() {
        for (Player p : players) {
            if (p.dead) return "dead";
            if (p.escaped) return "escaped";
            if (p.lootT >= c.lootTicks) return "looted";
            if (p.goal != null && m.firstDetect >= 0 && p.goalDist > c.spawnDist + 15 && (p.act == Player.SPRINT || p.act == Player.RETREAT)) return "fled";
        }
        return null;
    }

    /** N player lives in one world: Echoes (with their Memory), the learners and the clock carry over; one metrics row per round to `sink`. */
    public void runRounds(int rounds, Consumer<Map<String, Object>> sink) {
        for (int r = 0; r < rounds; r++) {
            startRound(r);
            if (mappo != null) mappo.roundStart(r);
            long end = clock + c.roundTicks;
            String out = "timeout";
            while (clock < end) { tick(++clock); String s = status(); if (s != null) { out = s; break; } }
            if (mappo != null) mappo.roundEnd(clock, out.equals("dead"));
            // no verdict on the player (round timed out, or they looted / fled): every attempt still open is journaled TIMEOUT before newRound drops the brain
            // player died: the surviving Echoes' hits are scored (finish); any other ending journals the open attempts TIMEOUT
            if (real) for (Echo e : echoes) if (e.hp > 0 && e.creature != null) { if (out.equals("dead")) e.creature.finish(); else e.creature.timeout(); }
            for (Player p : players) p.closeWindow(p.dead);
            for (int t = 0; t < T; t++) lossEma[t] = r == 0 ? lossRound[t] : .7 * lossEma[t] + .3 * lossRound[t];
            var row = roundRow(r, out);
            if (learners.player != null && (r + 1) % c.retrainEvery == 0) learners.player.retrain();
            sink.accept(row);
        }
        if (mappo != null) mappo.close();
    }

    private Map<String, Object> roundRow(int r, String out) {
        Player p = players.get(0);
        Map<String, Object> o = new LinkedHashMap<>();
        o.put("variant", c.variant); o.put("seed", c.seed); o.put("round", r); o.put("outcome", out);
        o.put("ticks", clock - roundStart);
        o.put("kill", out.equals("dead") ? 1 : 0); o.put("looted", out.equals("looted") || out.equals("escaped") || p.gp != null && p.gp.hasLoot ? 1 : 0); o.put("fled", out.equals("fled") ? 1 : 0);
        o.put("escaped", out.equals("escaped") ? 1 : 0); o.put("comms_sent", comms.sent - commsSent0); // looted = got the loot (an escape too); escaped = got out with it
        o.put("dealt", ArenaMetrics.round(m.dealt)); o.put("taken", ArenaMetrics.round(m.taken)); o.put("deaths", m.deaths);
        o.put("strikes", m.strikes); o.put("hits", m.hits); o.put("flank_hits", m.backStrikes); o.put("simultaneous", m.simultaneous);
        o.put("blocks", m.blocks); o.put("avoids", m.avoids); o.put("collisions", m.collisions); o.put("attempts", m.attempts); o.put("hesitations", m.hesitations);
        o.put("first_strike", m.firstStrike); o.put("first_detect", m.firstDetect);
        double min = Math.max(1, clock - roundStart) / 1200.0; // 1200 ticks = 1 minute
        o.put("first_attempt", m.firstAttempt); o.put("first_hit", m.firstHit); o.put("dealt_raw", ArenaMetrics.round(m.dealtRaw)); o.put("first_death", m.firstDeath); o.put("last_death", m.lastDeath);
        o.put("hits_pm", ArenaMetrics.round(m.hits / min)); o.put("dmg_pm", ArenaMetrics.round(m.dealt / min));
        o.put("oos_pursue", m.oosPursue); o.put("oos_gaveup", m.oosGaveUp); o.put("oos_reacq", m.oosReacq);
        o.put("oos_give_ticks", m.oosGaveUp == 0 ? -1 : m.oosGiveTicks / m.oosGaveUp); o.put("coll_ticks", m.collTicks); o.put("rocks_thrown", m.rocksThrown); o.put("rock_hits", m.rockHits); o.put("blocks_broken", m.blocksBroken); o.put("blocks_climbed", m.blocksClimbed);
        long[] off = new long[3], cho = new long[3];
        if (real) for (Echo e : echoes) if (e.creature != null) for (int k = 0; k < 3; k++) { off[k] += e.creature.brain().offered[k]; cho[k] += e.creature.chosen[k]; }
        o.put("throw_offered", off[0]); o.put("throw_chosen", cho[0]); o.put("break_offered", off[1]); o.put("break_chosen", cho[1]); o.put("climb_offered", off[2]); o.put("climb_chosen", cho[2]);
        long[] ts = new long[7], cs = new long[6];
        if (real) for (Echo e : echoes) if (e.creature != null) { for (int k = 0; k < ts.length; k++) ts[k] += e.creature.throwStat[k]; for (int k = 0; k < cs.length; k++) cs[k] += e.creature.climbStat[k]; }
        String[] tn = {"throw_issued", "throw_fail_nosight", "throw_fail_nostrike", "throw_fail_range", "throw_done", "throw_cut", "throw_rechosen"}, cn = {"climb_issued", "climb_fail_nogoal", "climb_fail_timeout", "climb_fail_nopath", "climb_done", "climb_cut"};
        for (int k = 0; k < ts.length; k++) o.put(tn[k], ts[k]);
        for (int k = 0; k < cs.length; k++) o.put(cn[k], cs[k]);
        o.put("rock_windups", m.rockWindups); o.put("rock_blocked", m.rockBlocked); o.put("rock_cut", m.rockCut); o.put("climb_ticks", m.climbTicks); o.put("climb_pillar_ticks", m.climbPillarTicks); o.put("climb_capped", m.climbCapped);
        o.put("strikes_after_loss", m.strikesAfterLoss);
        o.put("hunt_after_loss", m.firstLoss < 0 ? 0 : ArenaMetrics.round(m.huntAfter / Math.max(1, (clock - m.firstLoss) / 100.0)));
        o.put("pop_start", m.popStart); o.put("pop_end", echoes.stream().filter(e -> e.hp > 0).count());
        o.put("help_sent", m.helpSent); o.put("helper_strikes", m.helperStrikes); o.put("war_size", m.engaged.size());
        o.put("regroup_asks", m.regroupAsks); o.put("stall_sec", m.stallSec); o.put("plans_used", String.join(";", new TreeMap<>(m.orders).entrySet().stream().map(e -> e.getKey() + "=" + e.getValue()).toList())); // no commas: a csv cell
        o.put("solo_fights", territory.solo - soloSeen); soloSeen = territory.solo; // territory solo-fight labels this round
        if (learners.breakOff != null) { var st = learners.breakOff.stats().arms(); var f = st.get("fight"); var w = st.get("withdraw");
            o.put("breakoff", "fight " + (f == null ? "0/0" : f.worked() + "/" + f.support()) + " withdraw " + (w == null ? "0/0" : w.worked() + "/" + w.support())); }
        Map<String, Integer> idle = new TreeMap<>(); // territory reasons this round (counters are cumulative: report the difference)
        territory.idle.forEach((k, v) -> { int d = v - idleSeen.getOrDefault(k, 0); if (d > 0) idle.put(k, d); });
        idleSeen.clear(); idleSeen.putAll(territory.idle);
        o.put("terr_idle", idle);
        if (planBudget != null) { o.put("plan_deferred", planBudget.deferred - deferredSeen); deferredSeen = planBudget.deferred; } // replans pushed a tick by the shared budget
        o.put("p_hp", ArenaMetrics.round(Math.max(0, p.hp))); o.put("p_kills", p.kills);
        for (int k = 0; k < 5; k++) o.put("act_" + Learn.ACT[k], p.mix[k]);
        o.put("radius", ArenaMetrics.round(radius[0]));
        o.put("need", need(0));
        o.put("model", learners.player == null ? 0 : learners.player.version);
        o.put("rows", learners.player == null ? 0 : learners.player.n);
        int edges = 0; for (int i = 0; i < T; i++) for (int j = i + 1; j < T; j++) if (got[i][j] >= 2 && got[j][i] >= 2) edges++;
        o.put("alliances", edges);
        o.put("echo_fall_deaths", m.fallDeaths); o.put("echo_kill_deaths", m.deaths - m.fallDeaths);
        o.put("wall_ms", ArenaMetrics.round((System.nanoTime() - roundT0) / 1e6)); o.put("brain_ctl_ms", ArenaMetrics.round(m.brainCtlNs / 1e6)); o.put("brain_plans", m.brainPlans); o.put("brain_plan_ms", ArenaMetrics.round(m.brainPlanNs / 1e6));
        o.put("timed_out", m.brainTimedOut); o.put("over_8ms", m.brainOver); o.put("signals", java.util.Arrays.stream(m.signals).sum()); o.put("signals_a", m.signals[0]); o.put("signals_by_kind", java.util.Arrays.toString(m.signals)); o.put("signal_calls", calls()); o.put("hits_after_signal", m.hitsAfterSignal);
        o.put("contact_stall_sec", contactStall);
        o.put("opp_side", m.oppSide); o.put("back_mate_view", m.backMateView); o.put("strike_spread_s", m.strikeSpread());
        if (c.tools) m.tools(o);
        return o;
    }
}
