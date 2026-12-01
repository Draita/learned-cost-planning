package lastnative.goap;

import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.goap.Actions.*;
import lastnative.goap.Goap.Action;
import lastnative.goap.Goap.Goal;
import lastnative.goap.Goap.Plan;
import playerpredictor.FloodSpace;
import java.util.*;

import java.util.function.BiPredicate;
import java.util.function.ToDoubleBiFunction;
import java.util.function.UnaryOperator;

/** Shared decision step for both agents: candidates, goals, primitives, one bounded search. One instance per agent. */
public final class HuntPlanner {
    /** eye is null when the agent has no idea where the player looks from. */
    public record Query(Vec from, long tick, List<Forecast> forecasts, Vec eye, Vec look, Goals.Motives motives,
                        boolean mayStrike, Set<Vec> banned, List<Vec> visited, Sit sit) {}
    /** What the creature currently faces. prey is the last seen player position. pursue: underground, the player is not seen; go to prey. */
    public record Sit(boolean ambush, boolean above, boolean fleeing, Vec prey, boolean follow, boolean pursue) {
        public Sit(boolean ambush, boolean above, boolean fleeing, Vec prey) { this(ambush, above, fleeing, prey, false, false); }
    }
    /**
     * features: the hunt feature vector for the chosen first action, null for the director or when no plan.
     * propensity: chance the policy had of picking this first action (1 without exploration).
     */
    /** forecasts = the list the plan's wait/i steps index (a resumed search keeps the one it was built from). */
    public record Result(List<Spot> spots, Plan<State> plan, double[] features, boolean explored, double propensity, List<Forecast> forecasts) {}
    /** The creature's own situation, passed only by the hunt brain. model null = no learned weighting. */
    public record Hunt(double dist, double height, double secondsSinceSeen, boolean stared, double ownHealth, HuntModel model, boolean explore) {}

    public static final int NODES = 3000;
    /** A packmate as the planner knows it: where it stands, where it is heading (null = unknown) and the tick it plans to strike (-1 = unknown). */
    public record Mate(Vec pos, Vec target, long strike, double hp, UUID id) {
        public Mate(Vec pos, Vec target, long strike, double hp) { this(pos, target, strike, hp, null); }
        public Mate(Vec pos, Vec target, long strike) { this(pos, target, strike, Double.NaN, null); }
    }
    /** Steps a plan may have: maxMoves moves, the wait, the strike, and a signal when one is on offer. */
    int depth() { return (DEEPEN ? MAX_MOVES : (int) tune.get("maxMoves")) + 2 + ((signalReady || replyReady) && tune.get("signalOn") > 0 && !(DEEPEN && SIGNAL.equals("post")) ? 1 : 0); }
    /** Longest unseen time a chase is still offered; HuntBrain.LOST_CHASE in seconds. */
    static final double CHASE_SECONDS = HuntBrain.LOST_CHASE / 20.0;
    /** Live guard only: NODES is the real, deterministic bound. A search the clock cuts short is counted in timedOut and logged. */
    public static long NANOS = 50_000_000L; // the mod lowers it (Session): a live tick has 50 ms for everything
    /** Explore leans towards fresh spots near the last sighting: this much cost per block of distance. */
    static final double LEAN = .02, PURSUE_DIST = 6, SWITCH = .25, PEEK_MIN = 8, PEEK_MARGIN = 10;

    private final WorldView world;
    private final Config config;
    private final Memory memory;
    private final FloodSpace.Memory flood = new FloodSpace.Memory();
    /** Target the creature is walking to now, null if none: a candidate spot, kept unless a new plan beats it by SWITCH. */
    public Vec keep;
    /** Director biases: attack chance factor (1 = none) and the player's least watched side (null = none). */
    public double strikeBoost = 1;
    public String quietSide;
    /** Territorial intrusion 0..1 and Echoes at hand, both set by the caller; deaths(side) = deaths against the hunted player from that side. */
    public double intrusion;
    public int allies;
    /** Share of the pack hunting near the player, 0..1, set by the caller (NaN = unknown). MOA feature PACK: lets the learner tell a lone charge from a pack one. */
    public double pack = Double.NaN;
    static final int PACK = 6; // the retired "spooked" slot
    public java.util.function.ToIntFunction<String> deaths = side -> 0;
    /** Lock on keep: "explore" holds until a goal above explore's priority wins; null = no lock. */
    public String lock;
    public long calls, idle, bounded, timedOut, nanosTotal, nanosMax;
    /** Plans whose wall time went past MOD_BUDGET (the mod's 8 ms guard): counted whatever NANOS is, so a run without the clock still shows how many the mod would cut. */
    public long overBudget;
    public static final long MOD_BUDGET = 8_000_000L;
    /** Spots other pack members hold; null = not known (a feature value distinct from "not reserved"). */
    public Set<Vec> reserved;
    /** Packmates (null = not known), whether another Echo holds the chase (NaN = unknown), signals heard {A distance, A ticks ago, B distance, B ticks ago} (NaN = none), and whether a signal may be given now. All set by the caller. */
    public List<Mate> mates;
    /** Player room exits from the predictor with their odds of use (null = no live view) and where a strike last found no route (null = none). Set by the caller. */
    public List<Orders.Exit> exits;
    public Vec noRoute;
    /** The hunted player's id (null = none known), set by the caller: keys the habit memory. */
    public String preyId;
    /** From terrain(): the block to break so the player can be reached (null = none) and the feet height a climb must reach (NaN = none). */
    public Vec breach;
    public double climbTo = Double.NaN;
    public double chaseHeld = Double.NaN;
    /** Signals heard, per call A..D three values: distance of the caller, seconds since the call, the caller's distance to the player when it called (NaN = none heard within the signal memory). Set by the brain. */
    public final double[] heard = nans(12);
    /** Replies to my last call, {E age s, E distance, F age s, F distance} (NaN = none), whether a reply may be given now and the distance of the Echo it would go to. Set by the brain. */
    public final double[] reply = nans(4);
    public boolean signalReady, replyReady;
    public double callerDist = Double.NaN;
    /** The player's last known velocity (blocks per tick, null = unknown) and the seconds since the newest clue to where it is (seen, heard, hinted; NaN = use the sighting). Set by the brain. */
    public Vec preyVel;
    public double evidenceAge = Double.NaN;
    /** The decision's alternatives, for the offline journal: names of actions whose preconditions held (not the first step), at most ALT_CAP, set by decide(). */
    public List<String> alternatives = List.of();
    static final int ALT_CAP = 16;
    private static double[] nans(int n) { double[] a = new double[n]; Arrays.fill(a, Double.NaN); return a; }
    /** Research counters: how many decisions offered a throw / break / climb (preconditions held in think). */
    public final long[] offered = new long[3];
    /** Set by the brain each replan: seconds since the pack last hurt this player (NaN = unknown) and seconds until its next rock throw is allowed (0 = ready). */
    public double stall = Double.NaN, rockIn;
    /** Share of the packmates the player can see right now, from the last think (NaN = unknown). */
    private double mateSeen = Double.NaN;
    private final Tune tune;
    private SplittableRandom random = new SplittableRandom(0);

    public HuntPlanner(WorldView world, Config config) { this(world, config, new Memory()); }
    public HuntPlanner(WorldView world, Config config, Memory memory) { this(world, config, memory, Tune.DEFAULT); }
    public HuntPlanner(WorldView world, Config config, Memory memory, Tune tune) { this.world = world; this.config = config; this.memory = memory; this.tune = tune; }

    /** Seeds this actor's exploration. */
    public void seed(long seed) { random = new SplittableRandom(seed); }

    public Result think(Query q) { return think(q, null); }

    public Result think(Query q, Hunt hunt) {
        long t0 = System.nanoTime();
        if (DEEPEN && pending != null) {
            Pending p = pending;
            if (resumable(p, q, hunt)) {
                Frame f = p.frame;
                lastQuery = f.q(); lastHunt = f.hunt(); lastSpots = f.spots(); // x() reads the frame the search was built from
                xStall = p.stall; xRockIn = p.rockIn; xPack = p.pack; xMates = p.mates; // and the caller's values from then, not today's
                resumes++;
                return decide(f, t0, p, q.tick());
            }
            pending = null; dropped++;
        }
        List<Spot> found = Spatial.spots(world, config, q, memory, flood, keep, tune);
        List<Spot> quiet = quietSide != null && q.eye() != null && q.look() != null ? found.stream().map(s -> s.concealed()
            && quietSide.equals(Memory.side(q.eye(), q.look(), s.pos())) ? new Spot(s.pos(), true, Math.max(0, s.exposure() - Memory.FAVOUR), s.sight(), s.fresh()) : s).toList() : found;
        List<Spot> spots = merge(quiet);
        Set<Integer> watch = watchSpots(q, spots);
        List<Goal<State>> goals = Goals.all(q.motives(), spots, q.forecasts().isEmpty(), watch, tune);
        Sit sit = q.sit();
        terrain(q);
        var actions = Actions.build(spots, q.forecasts(), config.speed(Mode.SNEAK), config.speed(Mode.WALK),
            q.mayStrike() && (intrusion > 0 || sit.pursue() || sit.fleeing()) ? config.speed(Mode.RUN) : 0, q.mayStrike(),
            sit.follow() && q.eye() != null ? route(spots, q.eye()) : (a, b) -> 0, tune, DEEPEN ? MAX_MOVES : (int) tune.get("maxMoves"));
        if (goals.stream().anyMatch(g -> g.name().equals("peek"))) for (int i : watch) actions.add(Actions.watch(i));
        // clueless: explore prefers fresh spots near the last sighting
        if (q.eye() != null && q.forecasts().isEmpty()) actions.replaceAll(a -> a.name().startsWith("move/") && spots.get(spotOf(a.name())).fresh()
            ? lean(a, spots.get(spotOf(a.name())).pos().dist(q.eye())) : a);
        goals = new ArrayList<>(goals);
        if (sit.ambush() || sit.above()) {
            String name = sit.ambush() ? "ambush" : "shadow";
            goals.add(new Goal<>(name, tune.get(name + "Priority"), State::holding));
            for (int i = 0; i < spots.size(); i++) actions.add(Actions.hold(name, spots, i, sit.prey(), tune.get(name + "Dist")));
        } else if (sit.pursue()) {
            // underground and unseen: go to where the player was last seen, above the ambush priority
            goals.add(new Goal<>("pursue", tune.get("ambushPriority") + 1, s -> spots.get(s.at()).pos().dist(sit.prey()) <= PURSUE_DIST));
        } else if (sit.follow()) {
            // out of reach but seen lately: keep out of sight at followDist from where the player was last seen
            goals.add(new Goal<>("follow", tune.get("followPriority"), State::holding));
            for (int i = 0; i < spots.size(); i++) if (spots.get(i).concealed()) actions.add(Actions.hold("follow", spots, i, sit.prey(), tune.get("followDist")));
        }
        // the executor drops a chase of a player unseen for CHASE_SECONDS: offer an intruder chase only while it can run
        boolean chaseable = hunt == null || hunt.secondsSinceSeen() <= CHASE_SECONDS;
        if (sit.fleeing() && !sit.follow() && q.mayStrike() || intrusion > 0 && q.mayStrike() && chaseable) actions.add(Actions.chase(tune));
        // rock: offered whenever the player's place is known; range, sight and the learned costs decide (no rule for pillars or water)
        // the brain owns the throw cooldown (rockIn seconds left, 0 = ready); the body keeps its own timer as a backstop
        if (q.mayStrike() && q.eye() != null && config.rockMaxRange > 0 && rockIn <= 0) { actions.add(Actions.rock(spots, q.eye().add(0, -1.62, 0), config.rockMaxRange, tune)); offered[0]++; }
        // break / climb: offered when terrain() found a block or a pillar that keeps the player out of reach; feint: the farthest cover 8-24 blocks off
        if (q.mayStrike() && breach != null) { actions.add(Actions.opener("break", 3, tune)); offered[1]++; }
        if (q.mayStrike() && !Double.isNaN(climbTo)) { actions.add(Actions.opener("climb", 3, tune)); offered[2]++; }
        if (q.mayStrike() && prey != null) {
            int far = -1;
            for (int i = 1; i < spots.size(); i++) {
                double d = spots.get(i).pos().dist(prey);
                if (spots.get(i).concealed() && d >= 8 && d <= 24 && (far < 0 || d > spots.get(far).pos().dist(prey))) far = i;
            }
            if (far > 0) actions.add(Actions.feint(spots, far, config.speed(Mode.RUN), tune));
        }
        // no goal switch on a death count: caution after losses comes from the learned costs (side_deaths, allies features)
        // deaths from a side, allies at hand and intrusion carry no hand-set factor on attack or chase: they are features
        // (side_deaths, allies, intrusion in x()), so the learners find what a charge from a deadly side is worth
        // packmates carry no hand-set bonus or penalty: what a joint strike, a player facing a mate or a crowded spot is worth is
        // learned through the features mate_seen, mate_eta and mate_spot_dist (x()), like every other cost
        mateSeen = Double.NaN;
        if (mates != null && !mates.isEmpty() && q.eye() != null && q.look() != null) {
            int n = 0;
            for (Mate m : mates) if (sees(q.eye(), q.look(), m.pos())) n++;
            mateSeen = n / (double) mates.size();
        }
        boolean sig = signalReady && hunt != null && tune.get("signalOn") > 0;
        if (sig) {
            actions.add(Actions.signal("signalA", tune)); actions.add(Actions.signal("signalB", tune)); // broadcast
            // C and D are addressed: to one of the 3 nearest known mates, or to every mate within NEAR_MATES
            List<Mate> known = recipients("signalC", spots.get(0).pos());
            for (String k : new String[] {"signalC", "signalD"}) {
                for (int i = 0; i < Math.min(3, known.size()); i++) actions.add(Actions.signal(k + "/m" + i, tune));
                if (known.stream().anyMatch(m -> m.pos().dist(spots.get(0).pos()) <= NEAR_MATES)) actions.add(Actions.signal(k + "/near", tune));
            }
        }
        // E and F answer a call heard a moment ago, to its caller only, for almost nothing
        if (replyReady && hunt != null && tune.get("signalOn") > 0) { actions.add(Actions.signal("signalE", tune, tune.get("replyCost"))); actions.add(Actions.signal("signalF", tune, tune.get("replyCost"))); }
        int depth = depth();
        Map<String, Double> moaBaked = new HashMap<>(); // the MoA factor already inside each action's chance (beam ranking divides it out or swaps it)
        State start = startState(q, hunt, spots);
        lastQuery = q; lastHunt = hunt; lastSpots = spots; lastX.clear();
        xStall = stall; xRockIn = rockIn; xPack = pack; xMates = mates;
        if (moa != null && hunt != null && tune.get("moaWeight") != 0) {
            // MOA: an action that works better here than actions usually do gets a higher chance, a worse one lower; 1 leaves it untouched
            // each action is scored at its own vector; "usual" is the mean over all candidates, each at its own
            List<Map.Entry<String, double[]>> pool = new ArrayList<>();
            for (Action<State> a : actions) pool.add(Map.entry(Actions.kind(a.name()), x(a.name())));
            actions.replaceAll(a -> {
                double f = moa.factor(Actions.kind(a.name()), x(a.name()), pool);
                moaBaked.put(a.name(), f);
                return f == 1 ? a : Actions.weigh(a, f);
            });
        }
        if (strikeBoost != 1) actions.replaceAll(a -> a.name().equals("attack") ? Actions.weigh(a, strikeBoost) : a);
        // shared move tally: a kind that failed before is tried less often, one that worked more; applied once, to the first action of a plan
        actions.replaceAll(a -> Actions.weighFirst(a, memory.factor(Actions.kind(a.name())), start));
        // strategy tally: goal priority scaled by how its strategies did (exactly 1 when empty)
        goals = goals.stream().map(g -> new Goal<>(g.name(), g.priority() * memory.goalFactor(g.name()) * (g.name().equals("hunt") ? 1 + 2 * intrusion : 1), g.done())).toList();
        if (hunt != null && hunt.model() != null && tune.get("modelWeight") != 0) {
            double w = tune.get("modelWeight");
            Spot here = spots.get(0);
            // the learned probability of damage scales each action's chance by 1 + w(2p - 1): w = 0 changes nothing
            actions.replaceAll(a -> Actions.weigh(a, 1 + w * (2 * hunt.model().p(features(hunt, sit, here, Actions.kind(a.name()))) - 1)));
        }
        if (ACTION_HOOK != null) { var wrapped = ACTION_HOOK.apply(actions); actions.clear(); actions.addAll(wrapped); }
        return decide(new Frame(q, hunt, sit, spots, goals, actions, start, depth, mates == null ? -1 : mates.size(), goalNames(goals), moaBaked), t0, null, q.tick());
    }

    // ---- iterative deepening with a narrowing beam, resumable over planning turns (flag DEEPEN, default off) ----
    /** Off = the plain single search, exactly as before. On: passes with 1, 2 .. MAX_MOVES moves; the answer is the deepest pass that finished. */
    public static boolean DEEPEN = Boolean.getBoolean("goap.deepen");
    /** Most consecutive moves a plan may have while DEEPEN is on (Tune maxMoves is then ignored). */
    /** Beam ranking uses the MoA learner's depth-aware factor times the planner's chance (off: the planner's own chance and cost only). Default = DEEPEN's startup value. */
    public static boolean MOA_RANK = Boolean.parseBoolean(System.getProperty("goap.moaRank", String.valueOf(Boolean.getBoolean("goap.deepen"))));
    public static int MAX_MOVES = Integer.getInteger("goap.maxMoves", 4);
    /** Successors kept for the 2nd, 3rd, 4th (and later) move of a run: the best ones by move cost and chance. Large = no narrowing. */
    public static int[] BEAM = parseBeam(System.getProperty("goap.beam", "8,3,2"));
    /** A saved search is dropped when older than RESUME_TICKS, or when the Echo or the player moved more than the given blocks since it was planned. */
    public static long RESUME_TICKS = Long.getLong("goap.resumeTicks", 100);
    public static double RESUME_ECHO_DIST = Double.parseDouble(System.getProperty("goap.resumeEchoDist", "3")), RESUME_PLAYER_DIST = Double.parseDouble(System.getProperty("goap.resumePlayerDist", "4"));
    /** Gait handling under DEEPEN. "all": every gait of every spot at every move (the plain planner's move set). "first": every gait for the plan's first move, the best-ranked gait per spot after it.
     *  "late": the best-ranked gait per spot everywhere (a move is a spot choice), then each leg of the finished plan gets the gait of best utility (regait). Gait is always chosen by the planner's own cost and chance. */
    public static String GAIT = System.getProperty("goap.gait", "late");
    /** Most spots (moves when GAIT is "all") kept for the first move of a plan, and waits kept per spot at any node; large = none dropped. Ranked by the planner's own cost and chance. */
    public static int ROOT_BEAM = Integer.getInteger("goap.rootBeam", 100000), WAIT_BEAM = Integer.getInteger("goap.waitBeam", 100000);
    /** Signals under DEEPEN. A signal only scales the chance by its learned factor and costs a little, wherever it sits, yet each one doubles the states of the search below it.
     *  "all": offered at every step (the plain planner). "root": at the start of a plan only. "post": not searched; the best plan found is tried with each signal in front and keeps the one of higher utility. */
    public static String SIGNAL = System.getProperty("goap.signal", "post");
    /** Share of the plan's clock kept back for the goal extension and the kept-plan check, when either will run; the passes get the rest, and whatever they leave over flows on. */
    public static double RESERVE = Double.parseDouble(System.getProperty("goap.reserve", "0.25"));
    static int[] parseBeam(String s) { return Arrays.stream(s.split(",")).mapToInt(x -> Integer.parseInt(x.trim())).toArray(); }

    /** Counters: deepPlans by deepest finished pass (deepDepth index = moves), deepFull = every pass to MAX_MOVES finished, deepCut = the clock stopped one;
     *  resumes = saved searches continued, resumeFinished/resumeTicks = those that finished and the ticks they took; dropped = saved searches invalidated;
     *  children = child states generated (plain or deepening); rankEvals = move rankings computed for the beam. */
    public long rankNanos, moaRankEvals;
    public long deepPlans, deepFull, deepCut, resumes, resumeFinished, resumeTicks, dropped, children, rankEvals;
    public final long[] deepDepth = new long[16];
    /** Diagnostics (-Dgoap.trace=true, printed at exit): per fresh deepening {deepest finished pass, total ns, ns before the search started, children, children when pass 1..4 finished}. */
    static final java.util.concurrent.ConcurrentLinkedQueue<long[]> TRACE = Boolean.getBoolean("goap.trace") ? new java.util.concurrent.ConcurrentLinkedQueue<>() : null;
    static {
        if (TRACE != null) Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            List<long[]> t = new ArrayList<>(TRACE);
            int n = t.size();
            if (n == 0) return;
            long[] hist = new long[8];
            for (long[] r : t) hist[(int) Math.min(7, r[0])]++;
            StringBuilder sb = new StringBuilder(String.format("goap.trace: %d fresh plans, deepest finished pass 0..4+: %s; ", n, Arrays.toString(Arrays.copyOf(hist, 6))));
            for (int d = 1; d <= 4; d++) {
                final int col = 3 + d;
                long[] v = t.stream().mapToLong(r -> r[col]).filter(x -> x > 0).sorted().toArray();
                if (v.length > 0) sb.append(String.format("pass %d done by %d plans, children p50 %d p80 %d; ", d, v.length, v[v.length / 2], v[v.length * 8 / 10]));
            }
            List<long[]> slow = t.stream().filter(r -> r[0] < 3).toList();
            if (!slow.isEmpty()) {
                long[] sp = slow.stream().mapToLong(r -> r[8]).sorted().toArray(), ac = slow.stream().mapToLong(r -> r[9]).sorted().toArray(), ch = slow.stream().mapToLong(r -> r[3]).sorted().toArray(), ms = slow.stream().mapToLong(r -> r[1]).sorted().toArray();
                long[] sp2 = t.stream().filter(r -> r[0] >= 3).mapToLong(r -> r[8]).sorted().toArray();
                sb.append(String.format("[plans under depth 3: %d, spots p50 %d (depth>=3 plans: %d), actions p50 %d, children p50 %d p95 %d, ms p50 %.2f] ", slow.size(), sp[sp.length / 2], sp2.length == 0 ? 0 : sp2[sp2.length / 2], ac[ac.length / 2], ch[ch.length / 2], ch[ch.length * 95 / 100], ms[ms.length / 2] / 1e6));
            }
            long[] tot = t.stream().mapToLong(r -> r[1]).sorted().toArray(), setup = t.stream().mapToLong(r -> r[2]).sorted().toArray();
            sb.append(String.format("ms/plan total p50 %.2f p95 %.2f, before search p50 %.2f p95 %.2f; children p50 %d",
                tot[n / 2] / 1e6, tot[n * 95 / 100] / 1e6, setup[n / 2] / 1e6, setup[n * 95 / 100] / 1e6, t.stream().mapToLong(r -> r[3]).sorted().toArray()[n / 2]));
            System.err.println(sb);
        }));
    }
    private int deepest() { int d = 0; for (int i = 1; i <= 4; i++) if (passChildren[i] > 0) d = i; return d; }
    /** Profiling only (tests, probes): wraps the finished action list before the search. Null = off. */
    static java.util.function.UnaryOperator<List<Action<State>>> ACTION_HOOK;
    /** Diagnostics of the last deepening: children generated up to the end of each finished pass (index = moves), 0 = not finished. */
    public final long[] passChildren = new long[16];
    /** {deepPlans, deepFull, deepCut, resumes, resumeFinished, resumeTicks, dropped, children, summed deepest finished depth}: for per-round deltas (Arena). */
    public long[] counters() {
        long sum = 0;
        for (int i = 0; i < deepDepth.length; i++) sum += i * deepDepth[i];
        return new long[] {deepPlans, deepFull, deepCut, resumes, resumeFinished, resumeTicks, dropped, children, sum};
    }

    private record Frame(Query q, Hunt hunt, Sit sit, List<Spot> spots, List<Goal<State>> goals, List<Action<State>> actions, State start, int depth, int mateCount, Set<String> goalNames,
                         Map<String, Double> moaBaked, Map<Integer, List<Action<State>>> ranks) {
        Frame(Query q, Hunt hunt, Sit sit, List<Spot> spots, List<Goal<State>> goals, List<Action<State>> actions, State start, int depth, int mateCount, Set<String> goalNames, Map<String, Double> moaBaked) {
            this(q, hunt, sit, spots, goals, actions, start, depth, mateCount, goalNames, moaBaked, new HashMap<>());
        }
    }
    /** An unfinished deepening: the frame it was built on, the deepest finished plan so far, the pass under way (null between passes). */
    private static final class Pending {
        final Frame frame; final long tick;
        int cap = 1;
        long children; // generated by the finished passes
        Goap.Search<State> search;
        Plan<State> done; int doneDepth; List<Plan<State>> doneCandidates = List.of();
        final double stall, rockIn, pack; final List<Mate> mates; // caller values the frame was built with (x() of a resumed search reads these)
        Pending(Frame f, long tick, double stall, double rockIn, double pack, List<Mate> mates) { frame = f; this.tick = tick; this.stall = stall; this.rockIn = rockIn; this.pack = pack; this.mates = mates; }
    }
    private Pending pending;

    private static Set<String> goalNames(List<Goal<State>> goals) { Set<String> n = new TreeSet<>(); for (Goal<State> g : goals) n.add(g.name()); return n; }

    /** Drops a saved search. */
    public void dropSearch() { pending = null; }
    /** True while a deepening is waiting to be continued. */
    public boolean searching() { return pending != null; }
    /** Deepest finished pass of the saved search, 0 = none yet. */
    public int searchDepth() { return pending == null ? 0 : pending.doneDepth; }

    /** The saved search still describes this situation: same goals, nobody died or got hurt, nobody went far, not too old. */
    private boolean resumable(Pending p, Query q, Hunt hunt) {
        Frame f = p.frame;
        if (q.tick() - p.tick > RESUME_TICKS || q.tick() < p.tick) return false;
        if ((hunt == null) != (f.hunt() == null)) return false;
        if (hunt != null && hunt.ownHealth() < f.hunt().ownHealth()) return false;
        if ((mates == null ? -1 : mates.size()) < f.mateCount()) return false;
        if (q.from().dist(f.q().from()) > RESUME_ECHO_DIST) return false;
        if ((q.eye() == null) != (f.q().eye() == null)) return false;
        if (q.eye() != null && q.eye().dist(f.q().eye()) > RESUME_PLAYER_DIST) return false;
        return q.sit().equals(f.sit()) && q.forecasts().isEmpty() == f.q().forecasts().isEmpty();
    }

    /** Index carried by an action that only applies at one spot (watch, hold: ambush, shadow, follow), -1 for the others. */
    private static int heldAt(String name) {
        return name.startsWith("watch/") || name.startsWith("ambush/") || name.startsWith("shadow/") || name.startsWith("follow/") ? spotOf(name) : -1;
    }

    /**
     * What may follow a state in a pass of at most cap moves. The plan's first move: every spot (and gait, see GAIT). Any later move, also one that follows a wait or a strike:
     * only the best BEAM[k] by the planner's own score, and only from cover after a move. Waits: the best WAIT_BEAM per spot. Actions bound to another spot (they cannot apply)
     * and the signals (see SIGNAL) are left out. The relative order of the actions is kept, so equal-cost ties break as in the plain planner.
     */
    private Goap.Expander<State> expander(Frame f, int cap) {
        List<Action<State>> all = f.actions();
        Map<Integer, List<Action<State>>> cache = new HashMap<>();
        return s -> {
            boolean root = s == f.start();
            int at = s.at(), m = s.moved();
            boolean stop = m >= cap || !root && m > 0 && !f.spots().get(at).concealed(); // a later move of a run starts only from cover (the move precondition)
            int key = root ? -1 : at * 32 + (stop ? 31 : Math.min(m, 30));
            return cache.computeIfAbsent(key, k -> {
                Set<Action<State>> take = Collections.newSetFromMap(new IdentityHashMap<>());
                boolean wideRoot = root && ROOT_BEAM >= 100000 && !GAIT.equals("late");
                if (!stop && !wideRoot) {
                    int width = root ? ROOT_BEAM : BEAM[Math.min(Math.max(m, 1) - 1, BEAM.length - 1)], n = 0;
                    for (Action<State> a : ranked(f, at, m + 1, !GAIT.equals("all") && !(root && GAIT.equals("first")))) { if (n++ >= width) break; take.add(a); }
                }
                Set<Action<State>> waits = WAIT_BEAM < 100000 ? waitTake(f, at) : null;
                List<Action<State>> out = new ArrayList<>();
                for (Action<State> a : all) {
                    String name = a.name();
                    if (name.startsWith("move/")) { if (!stop && (wideRoot || take.contains(a))) out.add(a); continue; }
                    int held = heldAt(name);
                    if (held >= 0 && held != at) continue;
                    if (name.startsWith("signal") && (SIGNAL.equals("post") || SIGNAL.equals("root") && !root)) continue;
                    if (waits != null && name.startsWith("wait/") && !waits.contains(a)) continue;
                    out.add(a);
                }
                return out;
            });
        };
    }

    /** The WAIT_BEAM waits worth most at spot at: best by cost minus the top goal priority times the chance they leave. A wait that cannot apply at this spot even at the start tick is never kept. */
    private Set<Action<State>> waitTake(Frame f, int at) {
        double top = f.goals().stream().mapToDouble(Goal::priority).max().orElse(0);
        State s = new State(at, f.start().tick(), 1, -1, f.spots().get(at).concealed(), false, 0, false, false, false);
        List<Action<State>> ws = new ArrayList<>();
        List<Double> keys = new ArrayList<>();
        for (Action<State> a : f.actions()) {
            if (!a.name().startsWith("wait/") || !a.pre().test(s)) continue;
            ws.add(a);
            keys.add(Math.max(0, a.cost().applyAsDouble(s)) - top * Math.min(1, a.effect().apply(s).chance()));
        }
        Integer[] ord = new Integer[ws.size()];
        for (int i = 0; i < ord.length; i++) ord[i] = i;
        Arrays.sort(ord, Comparator.comparingDouble(keys::get));
        Set<Action<State>> take = Collections.newSetFromMap(new IdentityHashMap<>());
        for (int i = 0; i < ord.length && i < WAIT_BEAM; i++) take.add(ws.get(ord[i]));
        return take;
    }

    /**
     * Move actions leaving spot at as the depthNo-th move of a run, best first by the planner's own score: move cost minus the top goal priority times the chance the move leaves.
     * oneGait: only the best gait of each target spot stays. Computed once per spot per frame.
     */
    private List<Action<State>> ranked(Frame f, int at, int depthNo, boolean oneGait) {
        boolean moaOn = moa != null && f.hunt() != null && tune.get("moaWeight") != 0;
        if (!(moaOn && MOA_RANK && DEPTH_FEATURE)) depthNo = 1; // only the learner's depth feature tells a later move from a first one: otherwise one ranking per spot serves every depth
        int cacheKey = (at * 16 + depthNo) * 2 + (oneGait ? 1 : 0);
        List<Action<State>> have = f.ranks().get(cacheKey);
        if (have != null) return have;
        long r0 = System.nanoTime();
        double top = f.goals().stream().mapToDouble(Goal::priority).max().orElse(0);
        State s = new State(at, f.start().tick(), 1, -1, f.spots().get(at).concealed(), false, depthNo - 1, false, false, false);
        List<Action<State>> moves = new ArrayList<>();
        List<Double> keys = new ArrayList<>();
        for (Action<State> a : f.actions()) {
            if (!a.name().startsWith("move/") || !a.pre().test(s)) continue;
            rankEvals++;
            moves.add(a);
            double c = a.effect().apply(s).chance();
            if (moaOn) {
                // the action's chance carries the MoA factor of the plain (depth-less) features: take it out, then put the depth-aware one back when MOA_RANK is on.
                // moa.factor is exactly 1 while MoA is untrusted (little data, failed validation, off), so the ranking is then the planner's cost alone
                double baked = f.moaBaked().getOrDefault(a.name(), 1.0);
                c /= baked;
                if (MOA_RANK) {
                    double[] x = x(a.name());
                    if (DEPTH_FEATURE) { x = x.clone(); x[DEPTH] = depthNo; }
                    moaRankEvals++;
                    c *= moa.factor(Actions.kind(a.name()), x);
                }
            }
            keys.add(Math.max(0, a.cost().applyAsDouble(s)) - top * Math.min(1, c));
        }
        Integer[] ord = new Integer[moves.size()];
        for (int i = 0; i < ord.length; i++) ord[i] = i;
        Arrays.sort(ord, Comparator.comparingDouble(keys::get)); // stable: ties keep the action order
        List<Action<State>> out = new ArrayList<>();
        Set<Integer> seen = new HashSet<>();
        for (int i : ord) if (!oneGait || seen.add(spotOf(moves.get(i).name()))) out.add(moves.get(i));
        f.ranks().put(cacheKey, out);
        rankNanos += System.nanoTime() - r0;
        return out;
    }

    /** SIGNAL "post": the plan with a signal in front when that leaves a higher utility for the same goal (the search itself never offers signals). */
    private Plan<State> withSignal(Frame f, Plan<State> plan) {
        if (plan == null || !SIGNAL.equals("post")) return plan;
        Plan<State> best = plan;
        for (Action<State> sg : f.actions()) {
            if (!sg.name().startsWith("signal") || !sg.pre().test(f.start())) continue;
            State s = f.start();
            double g = Math.max(0, sg.cost().applyAsDouble(s));
            s = sg.effect().apply(s);
            List<Action<State>> steps = new ArrayList<>(List.of(sg));
            boolean ok = true;
            for (Action<State> a : plan.steps()) {
                if (!a.pre().test(s)) { ok = false; break; }
                double c = Math.max(0, a.cost().applyAsDouble(s));
                State n = a.effect().apply(s);
                if (n.equals(s)) { ok = false; break; }
                g += c; s = n; steps.add(a);
            }
            if (!ok || !plan.goal().done().test(s)) continue;
            double u = plan.goal().priority() * Math.min(1, s.chance()) - g;
            if (u > best.utility() + 1e-12) best = new Plan<>(plan.goal(), List.copyOf(steps), s, g, u);
        }
        return best;
    }

    /** After a search that offered one gait per spot: each leg of the plan gets the gait that leaves the best utility for the same goal (every combination, all legs together). The plan is returned unchanged when none beats it. */
    private Plan<State> regait(Frame f, Plan<State> plan) {
        if (plan == null || GAIT.equals("all")) return plan;
        List<Action<State>> steps = plan.steps();
        List<List<Action<State>>> options = new ArrayList<>();
        long combos = 1;
        for (Action<State> a : steps) {
            List<Action<State>> opt = new ArrayList<>(List.of(a));
            if (a.name().startsWith("move/")) for (Action<State> b : f.actions()) if (b != a && b.name().startsWith("move/") && spotOf(b.name()) == spotOf(a.name())) opt.add(b);
            options.add(opt);
            combos *= opt.size();
        }
        if (combos <= 1 || combos > 4096) return plan;
        Plan<State> best = plan;
        int[] pick = new int[steps.size()];
        for (long c = 1; c < combos; c++) {
            for (int i = 0; i < pick.length; i++) { if (++pick[i] < options.get(i).size()) break; pick[i] = 0; }
            State s = f.start();
            double g = 0;
            List<Action<State>> chosen = new ArrayList<>(pick.length);
            boolean ok = true;
            for (int i = 0; i < pick.length; i++) {
                Action<State> a = options.get(i).get(pick[i]);
                if (!a.pre().test(s)) { ok = false; break; }
                double cost = Math.max(0, a.cost().applyAsDouble(s));
                State next = a.effect().apply(s);
                if (next.equals(s)) { ok = false; break; }
                g += cost; s = next; chosen.add(a);
            }
            if (!ok || !plan.goal().done().test(s)) continue;
            double u = plan.goal().priority() * Math.min(1, s.chance()) - g;
            if (u > best.utility() + 1e-12) best = new Plan<>(plan.goal(), List.copyOf(chosen), s, g, u);
        }
        return best;
    }

    /** Runs passes of 1, 2 .. MAX_MOVES moves until the clock stops one. Returns the plan of the deepest pass that finished (the partial one-move pass if none did). */
    private Plan<State> deepPlan(Frame f, Pending resume, long nowTick, Goap.Stats<State> stats, long deadline) {
        Pending p = resume != null ? resume : new Pending(f, nowTick, xStall, xRockIn, xPack, xMates);
        if (resume == null) Arrays.fill(passChildren, 0);
        while (p.cap <= MAX_MOVES) {
            if (p.search == null) p.search = new Goap.Search<>(f.start(), f.goals(), f.actions(), State::chance, f.depth() - (MAX_MOVES - p.cap), NODES, expander(f, p.cap), stats.collect);
            int before = p.search.children;
            boolean fin = p.search.run(Math.max(0, deadline - System.nanoTime()));
            stats.children += p.search.children - before;
            if (!fin) break;
            p.children += p.search.children;
            passChildren[Math.min(passChildren.length - 1, p.cap)] = p.children;
            p.done = p.search.best; p.doneDepth = p.cap; p.doneCandidates = p.search.candidates;
            stats.bounded |= p.search.bounded;
            p.search = null; p.cap++;
        }
        boolean complete = p.cap > MAX_MOVES;
        deepPlans++;
        deepDepth[Math.min(deepDepth.length - 1, p.doneDepth)]++;
        if (complete) deepFull++; else deepCut++;
        if (resume != null && complete) { resumeFinished++; resumeTicks += nowTick - p.tick; }
        Plan<State> out = p.done;
        if (complete) pending = null;
        else {
            stats.bounded = stats.timedOut = true;
            pending = p;
            if (out == null && p.search != null) out = p.search.best; // not even the one-move pass finished: its best so far
        }
        stats.candidates.addAll(p.done != null ? p.doneCandidates : p.search != null ? p.search.candidates : List.of());
        return regait(f, out);
    }

    /**
     * Lower bound on the cost a plan still pays from a state before a goal of positive priority is done, for Goap.plan's A* order (null = none).
     * Searched by cost alone, every cheap detour near the Echo was expanded before a move to a far lead, so the node cap ran out with no plan and
     * the Echo stood still (planless) while the lead was 30+ blocks off. Only goals with a distance bound are covered (close-in, hunt, pursue);
     * any other goal of positive priority, a hooked action list or a negative risk gives no bound. A move costs at least its distance at the
     * fastest gait on offer (Actions.move, feint) to the nearest spot where the goal step can happen, a wait at least WAIT_FLOOR, a chase or an opener its fixed cost,
     * a throw its cost; a goal no spot can reach is never searched for.
     */
    private java.util.function.ToDoubleFunction<State> bound(Frame f) { return bound(f.spots(), f.goals(), f.actions(), f.q()); }
    private java.util.function.ToDoubleFunction<State> bound(List<Spot> spots, List<Goal<State>> goals, List<Action<State>> actions, Query q) {
        if (q == null || ACTION_HOOK != null || tune.get("quietRisk") < 0 || tune.get("walkRisk") < 0) return null;
        for (Goal<State> g : goals) if (g.priority() > 0 && !Set.of("hunt", "close-in", "pursue").contains(g.name())) return null;
        boolean pursue = goals.stream().anyMatch(g -> g.priority() > 0 && g.name().equals("pursue")) && q.sit().prey() != null;
        double chase = Double.POSITIVE_INFINITY, opener = Double.POSITIVE_INFINITY; boolean rock = false, run = false;
        for (Action<State> a : actions) {
            String k = Actions.kind(a.name());
            if (k.equals("move/r") || k.equals("feint")) run = true;
            if (k.equals("chase")) chase = .5; else if (k.equals("break") || k.equals("climb")) opener = 1; else if (k.equals("throw")) rock = true;
            else if (!k.startsWith("move/") && !k.equals("feint") && !k.equals("wait") && !k.equals("attack") && !k.startsWith("signal")) return null; // an action this bound does not know
        }
        double vmax = Math.max(run ? config.speed(Mode.RUN) : 0, Math.max(config.speed(Mode.WALK), config.speed(Mode.SNEAK))), perBlock = 1.25 / vmax * .05, range = tune.get("strikeRange");
        double fixed = Math.min(chase, opener), anyState = chase;
        if (rock && q.eye() == null) return null;
        Vec rockAt = rock ? q.eye().add(0, -1.62, 0) : null, prey = pursue ? q.sit().prey() : null;
        List<Forecast> fcs = q.forecasts();
        // blocks from each spot to the nearest spot where the goal step can happen (spots are fixed for the search): a wait on forecast j, a throw, the pursue goal
        double[][] toWait = new double[fcs.size()][];
        for (int j = 0; j < fcs.size(); j++) { Vec fp = fcs.get(j).pos(); toWait[j] = nearest(spots, sp -> sp.pos().dist(fp) <= range); }
        double[] toRock = rockAt == null ? null : nearest(spots, sp -> sp.sight() && sp.pos().dist(rockAt) <= config.rockMaxRange);
        double[] toPrey = prey == null ? null : nearest(spots, sp -> sp.pos().dist(prey) <= PURSUE_DIST);
        return s -> {
            if (s.struck() || s.near() >= 0) return 0;
            int i = s.at();
            double h = s.moved() == 0 ? fixed : anyState;
            for (int j = 0; j < toWait.length; j++) if (s.tick() <= fcs.get(j).tick() + Actions.window(fcs.get(j))) h = Math.min(h, perBlock * toWait[j][i] + WAIT_FLOOR);
            if (toRock != null) h = Math.min(h, perBlock * toRock[i] + 1);
            if (toPrey != null) h = Math.min(h, perBlock * toPrey[i]);
            return h;
        };
    }
    /** For each spot, the distance to the nearest spot that passes ok (0 when it passes itself, infinity when none does). */
    private static double[] nearest(List<Spot> spots, java.util.function.Predicate<Spot> ok) {
        double[] d = new double[spots.size()];
        Arrays.fill(d, Double.POSITIVE_INFINITY);
        for (Spot t : spots) if (ok.test(t)) for (int i = 0; i < d.length; i++) d[i] = Math.min(d[i], spots.get(i).pos().dist(t.pos()));
        return d;
    }
    /** Least cost of a wait (Actions.await). */
    static final double WAIT_FLOOR = .1;

    /** Everything after the goals and actions are known: search, extend, keep or switch, explore, signal, count. A resumed frame skips the setup. */
    private Result decide(Frame f, long t0, Pending resume, long nowTick) {
        Query q = f.q(); Hunt hunt = f.hunt(); Sit sit = f.sit(); List<Spot> spots = f.spots(); List<Goal<State>> goals = f.goals();
        List<Action<State>> actions = f.actions(); State start = f.start(); int depth = f.depth();
        boolean sig = hunt != null && tune.get("signalOn") > 0 && actions.stream().anyMatch(a -> a.name().equals("signalA")); // = signalReady at build time (a resumed frame keeps its own actions)
        Goap.Stats<State> stats = new Goap.Stats<>();
        int beam = (int) tune.get("beam");
        stats.collect = beam > 0;
        Plan<State> plan;
        long now0 = System.nanoTime(), setup = now0 - t0;
        // one clock for the whole think (it started at entry: the setup counts), with a floor so a slow setup still leaves a search that finds a plan
        long planEnd = t0 + Math.max(NANOS, 0) < t0 ? Long.MAX_VALUE / 2 : Math.max(t0 + NANOS - NANOS / 16, now0 + NANOS / 4); // minus 1/16: the regait/signal/feature work after the last clock check
        if (DEEPEN) plan = deepPlan(f, resume, nowTick, stats, beam > 0 || keep != null ? planEnd - (long) (NANOS * RESERVE) : planEnd);
        else plan = Goap.plan(start, goals, actions, State::chance, depth, NODES, Math.max(0, planEnd - (beam > 0 || keep != null ? (long) (NANOS * RESERVE) : 0) - System.nanoTime()), stats, bound(f));
        if (DEEPEN) plan = withSignal(f, plan);
        // extend the best plan and the best few alternatives with a higher-priority goal, each search from the state with its move tally reset
        if (plan != null && beam > 0) {
            UnaryOperator<State> rest = s -> new State(s.at(), s.tick(), s.chance(), s.near(), s.hidden(), s.struck(), 0, s.frozen(), s.holding(), s.said());
            BiPredicate<State, State> same = (a, b) -> spots.get(a.at()).pos().dist(spots.get(b.at()).pos()) < 6;
            plan = DEEPEN
                ? Goap.deepen(plan, stats.candidates, beam, goals, actions, State::chance, depth, NODES, Math.max(0, planEnd - System.nanoTime()), rest, same, stats, expander(f, MAX_MOVES))
                : Goap.deepen(plan, stats.candidates, beam, goals, actions, State::chance, depth, NODES, Math.max(0, planEnd - System.nanoTime()), rest, same, stats);
        }
        if (keep != null) plan = commit(plan, spots, goals, actions, start, depth, DEEPEN ? f : null, planEnd, stats);
        children += stats.children;
        boolean explored = false;
        double propensity = 1, rate = tune.get("explore");
        // exploration: an alternative first action of another kind, never an attack without the restriction lifted
        if (hunt != null && hunt.explore() && plan != null && !plan.steps().isEmpty() && rate > 0) {
            String current = Actions.kind(plan.steps().get(0).name());
            List<Action<State>> alt = actions.stream().filter(a -> !Actions.kind(a.name()).equals(current) && a.pre().test(start)
                && !(a.name().equals("attack") && !q.mayStrike()) && !a.name().startsWith("signalE") && !a.name().startsWith("signalF")).toList();
            if (!alt.isEmpty()) {
                propensity = Math.max(0, 1 - rate);
                if (random.nextDouble() < rate) {
                    Action<State> pick = alt.get(random.nextInt(alt.size()));
                    plan = new Plan<>(plan.goal(), List.of(pick), pick.effect().apply(start), pick.cost().applyAsDouble(start), plan.utility());
                    explored = true;
                    propensity = Math.min(1, rate) / alt.size();
                }
            }
        }
        // a small share of plans start with a signal: a call has to be tried before the hunt outcome can say what it is worth
        if (sig && plan != null && !plan.steps().isEmpty() && plan.steps().stream().noneMatch(a -> a.name().startsWith("signal")) && random.nextDouble() < tune.get("signalExplore")) {
            // one of A..D, a random addressing variant for C and D
            List<Action<State>> calls = actions.stream().filter(a -> a.name().matches("signal[ABCD](/.*)?")).toList();
            plan = withFirst(plan, calls.get(random.nextInt(calls.size())), tune.get("signalCost"));
        }
        // a call heard a moment ago may be answered at random (E or F, to its caller): a reply has to be tried before the hunt outcome can say what it is worth
        if (hunt != null && plan != null && !plan.steps().isEmpty() && plan.steps().stream().noneMatch(a -> a.name().startsWith("signal")) && actions.stream().anyMatch(a -> a.name().equals("signalE"))
            && random.nextDouble() < tune.get("replyExplore")) {
            String which = random.nextBoolean() ? "signalE" : "signalF";
            plan = withFirst(plan, actions.stream().filter(a -> a.name().equals(which)).findFirst().orElseThrow(), tune.get("replyCost"));
        }
        // a small share of plans start with a newer verb whose preconditions hold (throw, break, climb): it has to be tried before the learners can price it
        if (hunt != null && hunt.explore() && plan != null && !explored && random.nextDouble() < tune.get("verbExplore")) {
            List<Action<State>> verbs = actions.stream().filter(a -> VERBS.contains(Actions.kind(a.name())) && a.pre().test(start)).toList();
            if (!verbs.isEmpty()) {
                Action<State> pick = verbs.get(random.nextInt(verbs.size()));
                plan = new Plan<>(plan.goal(), List.of(pick), pick.effect().apply(start), pick.cost().applyAsDouble(start), plan.utility());
                explored = true; propensity = tune.get("verbExplore") / verbs.size();
            }
        }
        if (policy != null && hunt != null && plan != null && !plan.steps().isEmpty()) { plan = policed(plan, actions, start, q); if (!policy.shadow()) { explored = false; propensity = 1; } }
        alternatives = List.of();
        if (hunt != null && plan != null && !plan.steps().isEmpty() && moa != null) {
            String first = plan.steps().get(0).name();
            Set<String> dedupe = new HashSet<>();
            Map<String, List<String>> byKind = new LinkedHashMap<>();
            for (Action<State> a : actions) {
                if (a.name().equals(first) || !a.pre().test(start) || a.name().equals("attack") && !q.mayStrike()) continue;
                if (dedupe.add(Actions.kind(a.name()) + Arrays.hashCode(x(a.name())))) byKind.computeIfAbsent(Actions.kind(a.name()), k -> new ArrayList<>()).add(a.name());
            }
            List<String> alts = new ArrayList<>(); // round robin over the kinds, so the many moves do not crowd out the rest
            for (int i = 0; alts.size() < ALT_CAP && alts.size() < dedupe.size(); i++) {
                boolean any = false;
                for (List<String> l : byKind.values()) if (i < l.size() && alts.size() < ALT_CAP) { alts.add(l.get(i)); any = true; }
                if (!any) break;
            }
            alternatives = alts;
        }
        long nanos = System.nanoTime() - t0;
        if (TRACE != null && DEEPEN && resume == null) TRACE.add(new long[] {deepest(), nanos, setup, stats.children, passChildren[1], passChildren[2], passChildren[3], passChildren[4], spots.size(), actions.size(), f.goals().size()});
        calls++; nanosTotal += nanos; nanosMax = Math.max(nanosMax, nanos);
        if (nanos > MOD_BUDGET) overBudget++;
        if (plan == null) idle++;
        if (stats.bounded) bounded++;
        if (stats.timedOut && timedOut++ == 0)
            System.getLogger(HuntPlanner.class.getName()).log(System.Logger.Level.WARNING, "goap: the time guard cut a search short; decisions may differ between hosts");
        double[] features = hunt == null || plan == null || plan.steps().isEmpty() ? null
            : features(hunt, sit, spots.get(0), Actions.kind(plan.steps().get(0).name()));
        return new Result(spots, plan, features, explored, propensity, f.q().forecasts());
    }

    /** Set by the caller (null = off): picks the first action instead of the planner (see Policy). Per planner, so parallel worlds do not share one. */
    public Policy policy;

    /** Candidates for the policy: the moves to the K best-ranked spots (planner chance minus cost) with all their gaits, and the first action of every other kind whose preconditions hold. */
    private Plan<State> policed(Plan<State> plan, List<Action<State>> actions, State start, Query q) {
        Map<Integer, Double> score = new HashMap<>();
        List<Action<State>> ok = new ArrayList<>();
        Set<String> seen = new HashSet<>();
        for (Action<State> a : actions) {
            if (!a.pre().test(start) || a.name().equals("attack") && !q.mayStrike()) continue;
            String kind = Actions.kind(a.name());
            if (a.name().startsWith("move/")) {
                score.merge(spotOf(a.name()), a.effect().apply(start).chance() - a.cost().applyAsDouble(start), Math::max);
                ok.add(a);
            } else if (HuntBrain.KINDS.contains(kind) && seen.add(kind)) ok.add(a);
        }
        List<Integer> top = score.entrySet().stream().sorted(Map.Entry.<Integer, Double>comparingByValue().reversed().thenComparing(Map.Entry.comparingByKey())).limit(Math.max(1, policy.topSpots())).map(Map.Entry::getKey).toList();
        ok.removeIf(a -> a.name().startsWith("move/") && !top.contains(spotOf(a.name())));
        if (ok.size() < 2) return plan;
        String[] names = new String[ok.size()]; int[] kinds = new int[ok.size()]; double[][] xs = new double[ok.size()][];
        for (int i = 0; i < names.length; i++) { names[i] = ok.get(i).name(); kinds[i] = HuntBrain.KINDS.indexOf(Actions.kind(names[i])); xs[i] = x(names[i]); }
        if (policy.shadow()) {
            String first = plan.steps().get(0).name(); int planned = -1;
            for (int i = 0; i < names.length && planned < 0; i++) if (names[i].equals(first)) planned = i;
            if (planned < 0 && !first.startsWith("move/")) { String fk = Actions.kind(first); for (int i = 0; i < names.length && planned < 0; i++) if (Actions.kind(names[i]).equals(fk)) planned = i; }
            policy.observe(q.tick(), List.of(names), kinds, xs, planned);
            return plan;
        }
        int pick = policy.choose(q.tick(), List.of(names), kinds, xs);
        if (pick < 0 || pick >= ok.size()) return plan;
        Action<State> a = ok.get(pick);
        return new Plan<>(plan.goal(), List.of(a), a.effect().apply(start), a.cost().applyAsDouble(start), plan.utility());
    }

    /** The plan with a signal step in front. */
    private static Plan<State> withFirst(Plan<State> plan, Action<State> pick, double cost) {
        List<Action<State>> steps = new ArrayList<>(List.of(pick)); steps.addAll(plan.steps());
        State e = plan.end();
        return new Plan<>(plan.goal(), List.copyOf(steps), new State(e.at(), e.tick(), e.chance(), e.near(), e.hidden(), e.struck(), e.moved(), e.frozen(), e.holding(), true),
            plan.cost() + cost, plan.utility() - cost);
    }

    /** Mates a call "signalX[/mI|/near]" reaches from where it is given: A and B everyone within signalRange, C and D the I-th nearest (of the 3 nearest) or all within NEAR_MATES. Only mates with an id. */
    List<Mate> recipients(String name, Vec from) {
        if (mates == null) return List.of();
        List<Mate> byDist = mates.stream().filter(m -> m.id() != null).sorted(Comparator.comparingDouble(m -> m.pos().dist(from))).toList();
        String[] part = name.split("/");
        if (part.length < 2) return byDist.stream().filter(m -> m.pos().dist(from) <= tune.get("signalRange")).toList();
        if (part[1].equals("near")) return byDist.stream().filter(m -> m.pos().dist(from) <= NEAR_MATES).toList();
        int i = Integer.parseInt(part[1].substring(1));
        return i < byDist.size() ? List.of(byDist.get(i)) : List.of();
    }
    static final double NEAR_MATES = 16;

    /** The player can see p: inside the screen cone and a clear line from the eye. */
    private boolean sees(Vec eye, Vec look, Vec p) {
        Vec to = p.add(0, 1.6, 0).sub(eye);
        double angle = Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, look.norm().dot(to.norm())))));
        return angle <= config.screenHalfAngle && world.clear(eye, p.add(0, 1.6, 0));
    }

    /** The player is seen in strike range right now: the executor skips a wait for the forecast as already met, so the planner starts from there (no instant-finish close-in plans). */
    private State startState(Query q, Hunt hunt, List<Spot> spots) {
        State s = Actions.start(q.tick(), spots);
        if (hunt == null || hunt.dist() > tune.get("strikeRange") + 2) return s;
        int j = 0;
        for (int i = 1; i < q.forecasts().size(); i++) if (q.forecasts().get(i).pos().dist(spots.get(0).pos()) < q.forecasts().get(j).pos().dist(spots.get(0).pos())) j = i;
        return new State(s.at(), s.tick(), s.chance(), j, s.hidden(), s.struck(), s.moved(), s.frozen(), s.holding(), s.said());
    }

    private Query lastQuery;
    private double xStall = Double.NaN, xRockIn, xPack = Double.NaN;
    private List<Mate> xMates;
    private Hunt lastHunt;
    private List<Spot> lastSpots;
    private final Map<String, double[]> lastX = new HashMap<>();

    /** Observation only (research trace): the cached features of an action, never computed here. */
    double[] peekX(String name) { return lastX.get(name); }

    /** MOA's features for an action of the last hunt decision: the situation here, then what sets this candidate apart (every slot of the candidate's own target). NaN = unknown / not applicable. */
    double[] x(String name) {
        return lastX.computeIfAbsent(name, n -> {
            String[] part = n.split("/");
            String kind = part[0];
            boolean onSpot = switch (kind) { case "move", "watch", "ambush", "shadow", "follow", "feint" -> true; default -> false; };
            int at = onSpot ? Integer.parseInt(part[1]) : 0;
            Spot here = lastSpots.get(0), to = lastSpots.get(at);
            Vec eye = lastQuery.eye(), pv = prey;
            // where the action takes place: the spot, the player (throw, attack, chase), the block (break), the ledge (climb), the forecast's place (wait), else here
            Vec tp = onSpot ? to.pos() : switch (kind) {
                case "throw", "attack", "chase" -> pv;
                case "break" -> breach;
                case "climb" -> pv == null || Double.isNaN(climbTo) ? null : new Vec(pv.x(), climbTo, pv.z());
                case "wait" -> { int j = Integer.parseInt(part[1]); yield j < lastQuery.forecasts().size() ? lastQuery.forecasts().get(j).pos() : null; }
                default -> here.pos();
            };
            if (tp == null) tp = here.pos();
            boolean atHere = tp == here.pos();
            double[] x = Arrays.copyOf(situation(lastHunt, lastQuery.sit(), here), FEATURES);
            Arrays.fill(x, SIDE, FEATURES, Double.NaN); // unknown unless filled below (feat 0 keeps them so)
            x[PACK] = xPack;
            // travel time at walking pace for every gait: the gait is the action kind itself (move/q, move/w, move/r), so the three moves to one
            // spot share one vector and the advice prices them with one model call (HuntAdvice caches by vector) instead of three
            x[SITUATION] = here.pos().dist(tp) / config.speed(Mode.WALK); // travel time at walking pace, seconds
            x[SITUATION + 1] = eye == null ? Double.NaN : onSpot ? route(lastSpots, eye).of(0, at) : atHere ? 0 : exposureAlong(eye, here.pos(), tp); // exposure on the way
            x[SITUATION + 2] = eye == null ? Double.NaN : onSpot ? (to.concealed() ? 1 : 0) : atHere ? (here.concealed() ? 1 : 0) : Double.NaN; // cover on arrival
            x[SITUATION + 3] = eye == null ? Double.NaN : Double.isNaN(evidenceAge) ? lastHunt.secondsSinceSeen() : evidenceAge; // age of the newest clue (seen, heard, hinted)
            x[SITUATION + 4] = lastQuery.forecasts().isEmpty() ? Double.NaN : 1 - lastQuery.forecasts().stream().mapToDouble(Forecast::p).max().orElse(0);
            x[SITUATION + 5] = reserved == null ? Double.NaN : reserved.contains(onSpot ? to.pos() : Vec.cell(tp.bx(), tp.by(), tp.bz())) ? 1 : 0;
            if (tune.get("feat") > 0) {
                String side = eye == null || lastQuery.look() == null ? null : Memory.side(eye, lastQuery.look(), name.startsWith("move") ? tp : here.pos());
                x[SIDE] = side == null ? Double.NaN : switch (side) { case "front" -> 0; case "side" -> 1; default -> 2; };
                x[SDEATHS] = side == null ? Double.NaN : deaths.applyAsInt(side); // deaths against this player from the side this target faces
                x[ALLIES] = allies; x[INTRUDE] = intrusion;
                x[HELD] = chaseHeld;
                x[MSEEN] = mateSeen;
                if (xMates != null && !xMates.isEmpty()) {
                    double eta = Double.NaN, dist = Double.NaN;
                    for (Mate m : xMates) {
                        if (m.strike() >= 0) { double e = (m.strike() - lastQuery.tick()) / 20.0; if (Double.isNaN(eta) || Math.abs(e) < Math.abs(eta)) eta = e; }
                        if (m.target() != null) { double d = m.target().dist(tp); if (Double.isNaN(dist) || d < dist) dist = d; }
                    }
                    x[METEA] = eta; x[MSPOT] = dist;
                }
                for (int k = 0; k < 2; k++) { x[SIGA + 2 * k] = heard[3 * k]; x[SIGA + 2 * k + 1] = heard[3 * k + 1]; }
                for (int k = 0; k < 2; k++) { x[SIG_C + 2 * k] = heard[6 + 3 * k]; x[SIG_C + 2 * k + 1] = heard[7 + 3 * k]; }
                for (int k = 0; k < 4; k++) x[SIG_CALLER + k] = heard[3 * k + 2];
                x[REPLY] = reply[0]; x[REPLY + 1] = reply[1]; x[REPLY + 2] = reply[2]; x[REPLY + 3] = reply[3];
                x[PERCH] = perch; x[WET] = wet; x[UNREACH] = unreach; x[ESC_OPEN] = escOpen; x[ESC_COVERED] = escCovered;
                x[COVERS_EXIT] = coversExit(tp); x[GUARDS_EXIT] = guardsExit(tp);
                double[] hb = preyId == null ? null : memory.habit(preyId);
                if (hb != null) { x[HAB_PERCH] = hb[0]; x[HAB_WET] = hb[1]; x[HAB_SHELTER] = hb[2]; x[HAB_HURT] = hb[3]; }
                if (xMates != null) {
                    double hp = 0; int hn = 0, close = 0;
                    for (Mate m : xMates) { if (!Double.isNaN(m.hp())) { hp += m.hp(); hn++; } if (prey != null && m.pos().dist(prey) <= 6) close++; }
                    x[MATE_HP] = hn == 0 ? Double.NaN : hp / hn; x[MATES_CLOSE] = prey == null ? Double.NaN : close;
                }
                x[SPOT_LIGHT] = world.light(tp.bx(), tp.by(), tp.bz()) / 15.0;
                x[ROUTE_LOUD] = loud(here.pos(), tp);
                x[STALL] = xStall; x[ROCK_READY] = xRockIn;
                // what sets the action apart by what it does (each only where it applies)
                boolean unseen = lastHunt.dist() >= 99;
                x[PREY_EYE] = eye == null || !unseen ? Double.NaN : tp.dist(eye);
                x[ROCK_MARGIN] = kind.equals("throw") && pv != null ? config.rockMaxRange - here.pos().dist(pv) : Double.NaN;
                x[BREAK_SECONDS] = kind.equals("break") ? breachSeconds : Double.NaN;
                x[CLIMB_HEIGHT] = kind.equals("climb") && !Double.isNaN(climbTo) ? climbTo - here.pos().y() : Double.NaN;
                x[TIME_TO_CONTACT] = switch (kind) {
                    case "wait" -> Integer.parseInt(part[1]) < lastQuery.forecasts().size() ? Math.max(0, (lastQuery.forecasts().get(Integer.parseInt(part[1])).tick() - lastQuery.tick()) / 20.0) : Double.NaN;
                    case "attack", "chase", "ambush", "shadow" -> pv == null ? Double.NaN : (pv.dist(onSpot ? to.pos() : here.pos()) - tune.get("strikeRange")) / config.speed(Mode.RUN);
                    default -> Double.NaN;
                };
                if (kind.equals("move") || kind.equals("ambush") || kind.equals("watch") || kind.equals("wait")) {
                    Vec c = kind.equals("wait") ? here.pos() : to.pos();
                    double sum = 0;
                    for (Forecast f : lastQuery.forecasts()) if (f.pos().dist(c) <= tune.get("strikeRange")) sum += f.p();
                    x[FORECAST_COVER] = lastQuery.forecasts().isEmpty() ? Double.NaN : sum;
                }
                if (kind.equals("move") || kind.equals("feint") || kind.equals("watch")) {
                    x[GAIN_EXPOSURE] = to.exposure() - here.exposure();
                    x[GAIN_DIST] = pv == null ? Double.NaN : to.pos().dist(pv) - here.pos().dist(pv);
                }
                if (kind.equals("throw") || kind.equals("attack") || kind.equals("chase"))
                    x[LEAD_BLOCKS] = preyVel == null ? Double.NaN : Math.hypot(preyVel.x(), preyVel.z()) * (config.rockWindup + HuntBrain.ROCK_FLIGHT);
                if (kind.startsWith("signal")) {
                    if (kind.equals("signalE") || kind.equals("signalF")) { x[ADDR_COUNT] = 1; x[ADDR_DIST] = callerDist; }
                    else {
                        List<Mate> rec = recipients(n, here.pos());
                        x[ADDR_COUNT] = rec.size();
                        double near = Double.NaN, eta = Double.NaN;
                        for (Mate m : rec) {
                            double d = m.pos().dist(here.pos());
                            if (Double.isNaN(near) || d < near) near = d;
                            if (m.strike() >= 0) { double e = (m.strike() - lastQuery.tick()) / 20.0; if (Double.isNaN(eta) || Math.abs(e) < Math.abs(eta)) eta = e; }
                        }
                        x[ADDR_DIST] = near; x[ADDR_ETA] = eta;
                    }
                }
            }
            return x;
        });
    }

    /** Share of the straight walk from a to b that eye can see (samples at 1/4, 1/2, 3/4, body height). */
    private double exposureAlong(Vec eye, Vec a, Vec b) {
        int seen = 0;
        for (double t : new double[] {.25, .5, .75}) if (world.clear(eye, Spatial.along(a, b, t).add(0, 1.6, 0))) seen++;
        return seen / 3.0;
    }

    /** Near-duplicate candidates (within MERGE_DIST, same cover, exposure within MERGE_EXPOSURE) add moves for nothing: the first of them in order stands.
     *  Spot 0 (where the agent stands) is never merged or merged into, and the kept target comes first in order, so it survives. */
    static List<Spot> merge(List<Spot> spots) {
        List<Spot> out = new ArrayList<>(spots.size());
        out.add(spots.get(0));
        outer:
        for (int i = 1; i < spots.size(); i++) {
            Spot s = spots.get(i);
            for (int j = 1; j < out.size(); j++) {
                Spot k = out.get(j);
                if (k.concealed() == s.concealed() && Math.abs(k.exposure() - s.exposure()) <= MERGE_EXPOSURE && k.pos().dist(s.pos()) <= MERGE_DIST) continue outer;
            }
            out.add(s);
        }
        return out;
    }
    static final double MERGE_DIST = 1.5, MERGE_EXPOSURE = .05;

    /** Peek spots: a clear line to the player's last eye, outside their screen cone (plus PEEK_MARGIN), 8 to 0.6 sight ranges away. Empty when unknown. */
    Set<Integer> watchSpots(Query q, List<Spot> spots) {
        Set<Integer> out = new HashSet<>();
        if (q.eye() == null || q.look() == null) return out;
        Vec look = q.look().norm();
        for (int i = 0; i < spots.size(); i++) {
            Spot s = spots.get(i);
            Vec to = s.pos().add(0, 1.6, 0).sub(q.eye());
            double angle = Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, look.dot(to.norm())))));
            double d = q.eye().dist(s.pos());
            if (s.sight() && d >= PEEK_MIN && d <= .6 * config.sightRange && angle > config.screenHalfAngle + PEEK_MARGIN) out.add(i);
        }
        return out;
    }

    /**
     * The target being walked to is kept: a plan through it stands. Otherwise a new target wins only when its utility beats
     * the kept plan's by SWITCH. A lock holds the kept plan unless a goal above the locked goal's priority wins; no kept plan = switch freely.
     */
    private Plan<State> commit(Plan<State> plan, List<Spot> spots, List<Goal<State>> goals, List<Action<State>> actions, State start, int depth, Frame f, long end, Goap.Stats<State> stats) {
        Plan<State> kept = through(keep, spots, goals, actions, start, depth, f, end, stats);
        if (kept == null || plan == null) return plan != null ? plan : kept;
        if (goesTo(plan, keep, spots)) return plan;
        if (lock != null) {
            double above = goals.stream().filter(g -> g.name().equals(lock)).mapToDouble(Goal::priority).findFirst().orElse(-1);
            return plan.goal().priority() > above ? plan : kept;
        }
        return plan.utility() > kept.utility() + SWITCH * Math.abs(kept.utility()) ? plan : kept;
    }

    /** Best plan whose first step is a move to target, null when none has positive utility. With a frame (DEEPEN) each continuation is a narrowed Search on the plan's clock (end), and one gait per spot is tried, the best leg gaits chosen after. */
    private Plan<State> through(Vec target, List<Spot> spots, List<Goal<State>> goals, List<Action<State>> actions, State start, int depth, Frame f, long end, Goap.Stats<State> stats) {
        Plan<State> best = null;
        List<Action<State>> firsts = new ArrayList<>();
        for (Action<State> a : actions) if (a.name().startsWith("move/") && spots.get(spotOf(a.name())).pos().dist(target) <= 1.5 && a.pre().test(start)) firsts.add(a);
        if (f != null && !GAIT.equals("all")) { // one gait per spot: the best ranked
            Set<Action<State>> keepOne = Collections.newSetFromMap(new IdentityHashMap<>());
            Set<Integer> seen = new HashSet<>();
            for (Action<State> a : ranked(f, 0, 1, true)) if (firsts.contains(a) && seen.add(spotOf(a.name()))) keepOne.add(a);
            firsts.removeIf(a -> !keepOne.contains(a));
        }
        Goap.Expander<State> ex = f == null ? null : expander(f, MAX_MOVES);
        for (int i = 0; i < firsts.size(); i++) {
            Action<State> a = firsts.get(i);
            State child = a.effect().apply(start);
            double c = Math.max(0, a.cost().applyAsDouble(start));
            Plan<State> sub;
            if (f == null) sub = Goap.plan(child, goals, actions, State::chance, depth - 1, NODES, Math.max(0, end - System.nanoTime()) / (firsts.size() - i), new Goap.Stats<>(), bound(spots, goals, actions, lastQuery));
            else {
                Goap.Search<State> sr = new Goap.Search<>(child, goals, actions, State::chance, depth - 1, NODES, ex, false);
                sr.run(Math.max(0, end - System.nanoTime()) / (firsts.size() - i));
                stats.children += sr.children;
                sub = sr.best;
            }
            Plan<State> cand;
            if (sub != null) { List<Action<State>> steps = new ArrayList<>(List.of(a)); steps.addAll(sub.steps()); cand = new Plan<>(sub.goal(), List.copyOf(steps), sub.end(), c + sub.cost(), sub.utility() - c); }
            else { // the move alone completes a goal
                Goal<State> done = goals.stream().filter(g -> g.done().test(child)).max(Comparator.comparingDouble(Goal::priority)).orElse(null);
                if (done == null) continue;
                cand = new Plan<>(done, List.of(a), child, c, done.priority() * Math.min(1, child.chance()) - c);
            }
            if (cand.utility() > 0 && (best == null || cand.utility() > best.utility())) best = cand;
        }
        return f == null ? best : regait(f, best);
    }

    private static boolean goesTo(Plan<State> p, Vec target, List<Spot> spots) {
        return !p.steps().isEmpty() && p.steps().get(0).name().startsWith("move/") && spots.get(spotOf(p.steps().get(0).name())).pos().dist(target) <= 1.5;
    }

    /** Spot index carried in a move or hold name: "move/3/w" is spot 3. */
    static int spotOf(String name) {
        int a = name.indexOf('/') + 1, b = name.indexOf('/', a);
        return Integer.parseInt(name, a, b < 0 ? name.length() : b, 10);
    }

    /** Adds the lean cost: a move to a fresh spot costs LEAN per block from the last sighting. */
    static Action<State> lean(Action<State> a, double d) {
        return new Action<>(a.name(), a.pre(), a.effect(), s -> a.cost().applyAsDouble(s) + LEAN * d);
    }

    /** Share of the walk from spot a to spot b that eye can see: samples at 1/4, 1/2 and 3/4 of the way, body height. Cached per call. */
    private Actions.Leg route(List<Spot> spots, Vec eye) {
        int n = spots.size();
        double[] cache = new double[n * n];
        Arrays.fill(cache, -1);
        return (a, b) -> {
            int k = a * n + b;
            if (cache[k] >= 0) return cache[k];
            int seen = 0;
            for (double t : new double[] {.25, .5, .75}) if (world.clear(eye, Spatial.along(spots.get(a).pos(), spots.get(b).pos(), t).add(0, 1.6, 0))) seen++;
            return cache[k] = seen / 3.0;
        };
    }

    /** MOA's view of a hunt decision: the model features without action and gait. */
    static double[] situation(Hunt h, Sit sit, Spot here) {
        double[] x = Arrays.copyOf(features(h, sit, here, "wait"), SITUATION);
        if (h.dist() >= 99) x[0] = Double.NaN; // unseen: unknown to the learners (the CatBoost model keeps its trained 99)
        return x;
    }
    static final int SITUATION = 11, CANDIDATE = 15;
    /** DEPTH = the step's place in the plan (1 = first), set when its attempt is journaled and by beam ranking queries (2, 3, 4); NaN in a plain vector. */
    static final boolean DEPTH_FEATURE = Boolean.getBoolean("goap.deepen") || Boolean.getBoolean("goap.moaRank");
    static final int DEPTH = SITUATION + CANDIDATE, SDEATHS = DEPTH + 1, ALLIES = DEPTH + 2, INTRUDE = DEPTH + 3,
        PERCH = DEPTH + 4, WET = DEPTH + 5, UNREACH = DEPTH + 6, ESC_OPEN = DEPTH + 7, ESC_COVERED = DEPTH + 8, COVERS_EXIT = DEPTH + 9, GUARDS_EXIT = DEPTH + 10,
        HAB_PERCH = DEPTH + 11, HAB_WET = DEPTH + 12, HAB_SHELTER = DEPTH + 13, HAB_HURT = DEPTH + 14, MATE_HP = DEPTH + 15, MATES_CLOSE = DEPTH + 16,
        SPOT_LIGHT = DEPTH + 17, ROUTE_LOUD = DEPTH + 18, STALL = DEPTH + 19, ROCK_READY = DEPTH + 20,
        PREY_EYE = DEPTH + 21, ROCK_MARGIN = DEPTH + 22, BREAK_SECONDS = DEPTH + 23, CLIMB_HEIGHT = DEPTH + 24, TIME_TO_CONTACT = DEPTH + 25, FORECAST_COVER = DEPTH + 26,
        GAIN_EXPOSURE = DEPTH + 27, GAIN_DIST = DEPTH + 28, LEAD_BLOCKS = DEPTH + 29,
        SIG_C = DEPTH + 30, SIG_CALLER = DEPTH + 34, ADDR_COUNT = DEPTH + 38, ADDR_DIST = DEPTH + 39, ADDR_ETA = DEPTH + 40, REPLY = DEPTH + 41, FEATURES = DEPTH + 45;
    static final int SIDE = SITUATION + 6, HELD = SITUATION + 7, MSEEN = SITUATION + 8, METEA = SITUATION + 9, MSPOT = SITUATION + 10, SIGA = SITUATION + 11;
    /** Terrain around the player (schema v3), worked out once per think from the last known place (NaN = unknown):
     *  perch = feet height above the highest floor of the 8 neighbour columns (pillar > 0, dug in < 0); wet = in liquid;
     *  unreach = a strike found no route near there; escOpen = share of 8 compass directions a player can walk ESC_R blocks along;
     *  escCovered = share of those a packmate (where it stands or heads) already lies along. No rule reads these: they are features. */
    private double perch = Double.NaN, wet = Double.NaN, unreach = Double.NaN, escOpen = Double.NaN, escCovered = Double.NaN, breachSeconds = Double.NaN;
    private final boolean[] escape = new boolean[8], held = new boolean[8];
    private Vec prey;
    static final int ESC_R = 8;
    static final double COVER_COS = Math.cos(Math.toRadians(30)), COVER_DIST = 14, GUARD_DIST = 4;
    private static final int[] DX = {1, 1, 0, -1, -1, -1, 0, 1}, DZ = {0, 1, 1, 1, 0, -1, -1, -1};

    private void terrain(Query q) {
        prey = q.eye() == null ? null : q.eye().add(0, -1.62, 0);
        perch = wet = unreach = escOpen = escCovered = Double.NaN;
        breach = null; climbTo = Double.NaN; breachSeconds = Double.NaN;
        Arrays.fill(escape, false); Arrays.fill(held, false);
        if (prey == null) return;
        int x = prey.bx(), y = prey.by(), z = prey.bz(), top = Integer.MIN_VALUE;
        for (int d = 0; d < 8; d++) top = Math.max(top, floorAt(x + DX[d], y, z + DZ[d]));
        perch = y - top;
        wet = world.liquid(x, y, z) || world.liquid(x, y + 1, z) ? 1 : 0;
        unreach = noRoute != null && noRoute.dist(prey) <= 3 ? 1 : 0;
        int n = 0, c = 0;
        for (int d = 0; d < 8; d++) {
            final int dir = d;
            escape[d] = runs(x, y, z, DX[d], DZ[d]);
            held[d] = escape[d] && mates != null && mates.stream().anyMatch(m -> along(m.pos(), dir) || m.target() != null && along(m.target(), dir));
            if (escape[d]) { n++; if (held[d]) c++; }
        }
        escOpen = n / 8.0; escCovered = n == 0 ? 0 : c / (double) n;
        if (preyId != null) { // habits: one sample a second per player, averaged over many sightings
            double[] h = memory.habit(preyId);
            if (q.tick() - (long) h[4] >= 20) { h[4] = q.tick(); habit(h, 0, perch >= 2 ? 1 : 0); habit(h, 1, wet); habit(h, 2, escOpen <= .125 ? 1 : 0); h[3] *= .99; }
        }
        if (perch >= 2 && breakable(x, y - 1, z)) breach = Vec.cell(x, y - 1, z);
        else if (escOpen <= .125 || unreach == 1) breach = wall(prey, q.from());
        if (breach != null && config.echoBreakRate > 0) breachSeconds = world.breakSeconds(breach.bx(), breach.by(), breach.bz()) / config.echoBreakRate;
        if (perch >= 2 && perch <= config.climbMax) climbTo = y;
    }

    static final double HABIT_RATE = .05;
    static final Set<String> VERBS = Set.of("throw", "break", "climb");
    private static void habit(double[] h, int i, double v) { h[i] = Double.isNaN(h[i]) ? v : h[i] + HABIT_RATE * (v - h[i]); }

    /** The hunted player hurt this Echo: the habit "hurts Echoes" moves towards 1 (it decays a little each sample). */
    public void hurtBy(String player) { if (player != null) { double[] h = memory.habit(player); h[3] += .2 * (1 - h[3]); } }

    private boolean breakable(int x, int y, int z) {
        double s = world.breakSeconds(x, y, z);
        return world.solid(x, y, z) && s > 0 && config.echoBreakRate > 0 && s / config.echoBreakRate <= config.breakMax;
    }

    /** First solid block at the player's feet or head height on the way from the player towards from (at most 4 blocks), if breakable. */
    private Vec wall(Vec p, Vec from) {
        double dx = from.x() - p.x(), dz = from.z() - p.z(), l = Math.hypot(dx, dz);
        if (l < 1) return null;
        for (double t = .5; t <= Math.min(4, l); t += .5) {
            int cx = (int) Math.floor(p.x() + dx / l * t), cz = (int) Math.floor(p.z() + dz / l * t);
            for (int dy = 0; dy <= 1; dy++) if (world.solid(cx, p.by() + dy, cz)) return breakable(cx, p.by() + dy, cz) ? Vec.cell(cx, p.by() + dy, cz) : null;
        }
        return null;
    }

    /** Where to stand to work on cell c: the neighbour column on from's side, on its floor. */
    public Vec standFor(Vec c, Vec from) {
        double dx = from.x() - c.x(), dz = from.z() - c.z();
        int nx = c.bx() + (Math.abs(dx) >= Math.abs(dz) ? (int) Math.signum(dx) : 0), nz = c.bz() + (Math.abs(dx) < Math.abs(dz) ? (int) Math.signum(dz) : 0);
        return Vec.cell(nx, floorAt(nx, c.by(), nz), nz);
    }

    /** Mean footstep loudness along the straight walk from a to b (one sample a block); 1 = ordinary ground. */
    private double loud(Vec a, Vec b) {
        int n = Math.max(1, (int) Math.ceil(a.dist(b)));
        double sum = 0;
        for (int i = 1; i <= n; i++) { Vec v = Spatial.along(a, b, i / (double) n); sum += world.loudness(v.bx(), v.by() - 1, v.bz()); }
        return sum / n;
    }

    /** Feet height of the floor in a column near height y: y + 3 for a wall, y - ESC_R for a drop deeper than that. */
    private int floorAt(int x, int y, int z) {
        if (world.solid(x, y + 2, z)) return y + 3;
        for (int yy = y + 2; yy > y - ESC_R; yy--) if (!world.solid(x, yy, z) && world.solid(x, yy - 1, z)) return yy;
        return y - ESC_R;
    }

    /** A walk of ESC_R blocks from (x, y, z) along (dx, dz): steps up at most 1, drops at most 3, head room, no hazard. */
    private boolean runs(int x, int y, int z, int dx, int dz) {
        int h = y;
        for (int i = 1; i <= ESC_R; i++) {
            int cx = x + dx * i, cz = z + dz * i, f = floorAt(cx, h, cz);
            if (f - h > 1 || h - f > 3 || world.solid(cx, f + 1, cz) || world.hazard(cx, f, cz) || world.hazard(cx, f - 1, cz)) return false;
            h = f;
        }
        return true;
    }

    /** p lies along escape direction d: within COVER_DIST of the player and within 30 degrees of the direction. */
    private boolean along(Vec p, int d) {
        double ox = p.x() - prey.x(), oz = p.z() - prey.z(), l = Math.hypot(ox, oz);
        if (l > COVER_DIST) return false;
        if (l < 1) return true;
        return (ox * DX[d] + oz * DZ[d]) / (l * Math.hypot(DX[d], DZ[d])) >= COVER_COS;
    }

    /** 1 when the spot lies along an open escape direction no packmate covers, 0 when not, NaN when the player's place is unknown. */
    double coversExit(Vec spot) {
        if (prey == null) return Double.NaN;
        for (int d = 0; d < 8; d++) if (escape[d] && !held[d] && along(spot, d)) return 1;
        return 0;
    }

    /** Odds of use of the likeliest predictor exit within GUARD_DIST of the spot that no packmate is near; NaN without the predictor's exits. */
    double guardsExit(Vec spot) {
        if (exits == null || prey == null) return Double.NaN;
        double best = 0;
        for (Orders.Exit e : exits) {
            if (spot.dist(e.pos()) > GUARD_DIST) continue;
            boolean taken = mates != null && mates.stream().anyMatch(m -> m.pos().dist(e.pos()) <= GUARD_DIST || m.target() != null && m.target().dist(e.pos()) <= GUARD_DIST);
            if (!taken) best = Math.max(best, e.odds());
        }
        return best;
    }

    /** Optional MOA learner (null = off), set by the brain. */
    MoaCost moa;

    static double[] features(Hunt h, Sit sit, Spot here, String kind) {
        return new double[] {Math.min(99, h.dist()), h.height(), h.secondsSinceSeen(), h.stared() ? 1 : 0, here.concealed() ? 1 : 0, here.exposure(),
            0 /* retired: spooked */, sit.ambush() ? 1 : 0, sit.above() ? 1 : 0, sit.fleeing() ? 1 : 0, h.ownHealth(),
            HuntModel.action(kind), HuntModel.gait(kind)};
    }
}
