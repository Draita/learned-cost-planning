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
    public record Mate(Vec pos, Vec target, long strike) {}
    /** Steps a plan may have: maxMoves moves, the wait, the strike, and a signal when one is on offer. */
    int depth() { return (DEEPEN ? MAX_MOVES : (int) tune.get("maxMoves")) + 2 + (signalReady && tune.get("signalOn") > 0 && !(DEEPEN && SIGNAL.equals("post")) ? 1 : 0); }
    static final double CROWD_DIST = 2.5;
    /** Longest unseen time a chase is still offered; HuntBrain.LOST_CHASE in seconds. */
    static final double CHASE_SECONDS = HuntBrain.LOST_CHASE / 20.0;
    /** Live guard only: NODES is the real, deterministic bound. A search the clock cuts short is counted in timedOut and logged. */
    public static long NANOS = 50_000_000L; // the mod lowers it (Session): a live tick has 50 ms for everything
    /** Explore leans towards fresh spots near the last sighting: this much cost per block of distance. */
    static final double LEAN = .02, CAUTION = 25, AVOID_DIST = 16, PURSUE_DIST = 6, SWITCH = .25, PEEK_MIN = 8, PEEK_MARGIN = 10;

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
    public double chaseHeld = Double.NaN;
    public double[] heard = {Double.NaN, Double.NaN, Double.NaN, Double.NaN};
    public boolean signalReady;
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
        // repeated deaths against this player (allies cancel them): wait in ambush instead of charging, then keep away
        int fallen = Math.max(0, deaths.applyAsInt("front") + deaths.applyAsInt("side") + deaths.applyAsInt("behind") - allies);
        if (fallen >= 2 && sit.prey() != null && !sit.ambush() && !sit.above() && !sit.pursue()) {
            goals.add(new Goal<>("ambush", CAUTION * Math.min(4, fallen), State::holding));
            for (int i = 0; i < spots.size(); i++) actions.add(Actions.hold("ambush", spots, i, sit.prey(), tune.get("ambushDist")));
            if (fallen >= 4) goals.add(new Goal<>("avoid", CAUTION * Math.min(6, fallen), s -> s.hidden() && spots.get(s.at()).pos().dist(sit.prey()) > AVOID_DIST));
        }
        // a charge from a side that got this Echo killed loses chance, so another side (a flank) wins; an intruder raises it
        actions.replaceAll(a -> {
            if (!a.name().equals("attack") && !a.name().equals("chase")) return a;
            return Actions.weigh(a, s -> {
                String side = q.eye() == null || q.look() == null ? "front" : Memory.side(q.eye(), q.look(), spots.get(s.at()).pos());
                return (1 + .5 * intrusion) / (1 + Math.max(0, deaths.applyAsInt(side) - allies));
            });
        });
        mateSeen = Double.NaN;
        boolean mateOn = tune.get("mateOn") > 0 && mates != null && !mates.isEmpty();
        if (mates != null && !mates.isEmpty() && q.eye() != null && q.look() != null) {
            int n = 0;
            for (Mate m : mates) if (sees(q.eye(), q.look(), m.pos())) n++;
            mateSeen = n / (double) mates.size();
        }
        if (mateOn) {
            // packmates: a strike close in time to a mate's, or while the player looks at a mate, is worth more; crowding a mate's spot costs
            double tog = tune.get("mateTogether"), face = tune.get("mateFace"), crowd = tune.get("mateCrowd"), win = tune.get("mateWindow");
            double faced = mateSeen > 0 ? 1 + face : 1;
            List<Mate> ms = mates;
            actions.replaceAll(a -> {
                if (a.name().equals("attack")) return Actions.weigh(a, s -> {
                    for (Mate m : ms) if (m.strike() >= 0 && Math.abs(s.tick() - m.strike()) <= win) return faced * (1 + tog);
                    return faced;
                });
                if (!a.name().startsWith("move/")) return a;
                Vec at = spots.get(spotOf(a.name())).pos();
                for (Mate m : ms) if (m.target() != null && m.target().dist(at) <= CROWD_DIST) return new Action<>(a.name(), a.pre(), a.effect(), s -> a.cost().applyAsDouble(s) + crowd);
                return a;
            });
        }
        boolean sig = signalReady && hunt != null && tune.get("signalOn") > 0;
        if (sig) { actions.add(Actions.signal("signalA", tune)); actions.add(Actions.signal("signalB", tune)); }
        int depth = depth();
        Map<String, Double> moaBaked = new HashMap<>(); // the MoA factor already inside each action's chance (beam ranking divides it out or swaps it)
        State start = startState(q, hunt, spots);
        lastQuery = q; lastHunt = hunt; lastSpots = spots; lastX.clear();
        if (moa != null && hunt != null && tune.get("moaWeight") != 0) {
            // MOA: an action that works better here than actions usually do gets a higher chance, a worse one lower; 1 leaves it untouched
            actions.replaceAll(a -> {
                double f = moa.factor(Actions.kind(a.name()), x(a.name()));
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
        Pending(Frame f, long tick) { frame = f; this.tick = tick; }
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
        Pending p = resume != null ? resume : new Pending(f, nowTick);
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
        else plan = Goap.plan(start, goals, actions, State::chance, depth, NODES, Math.max(0, planEnd - (beam > 0 || keep != null ? (long) (NANOS * RESERVE) : 0) - System.nanoTime()), stats);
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
                && !(a.name().equals("attack") && !q.mayStrike())).toList();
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
            String which = random.nextBoolean() ? "signalA" : "signalB";
            Action<State> pick = actions.stream().filter(a -> a.name().equals(which)).findFirst().orElseThrow();
            List<Action<State>> steps = new ArrayList<>(List.of(pick)); steps.addAll(plan.steps());
            State e = plan.end();
            plan = new Plan<>(plan.goal(), List.copyOf(steps), new State(e.at(), e.tick(), e.chance(), e.near(), e.hidden(), e.struck(), e.moved(), e.frozen(), e.holding(), true),
                plan.cost() + tune.get("signalCost"), plan.utility() - tune.get("signalCost"));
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
    private Hunt lastHunt;
    private List<Spot> lastSpots;
    private final Map<String, double[]> lastX = new HashMap<>();

    /** Observation only (research trace): the cached features of an action, never computed here. */
    double[] peekX(String name) { return lastX.get(name); }

    /** MOA's features for an action of the last hunt decision: the situation here, then what sets this candidate apart. NaN = unknown. */
    double[] x(String name) {
        return lastX.computeIfAbsent(name, n -> {
            String[] part = n.split("/");
            int at = switch (part[0]) { case "move", "watch", "ambush", "shadow", "follow" -> Integer.parseInt(part[1]); default -> 0; };
            Spot here = lastSpots.get(0), to = lastSpots.get(at);
            Vec eye = lastQuery.eye();
            double[] x = Arrays.copyOf(situation(lastHunt, lastQuery.sit(), here), FEATURES);
            Arrays.fill(x, SIDE, FEATURES, Double.NaN); // new slots: unknown unless filled below (feat 0 keeps them so)
            x[PACK] = pack;
            Mode gait = !part[0].equals("move") ? Mode.WALK : part[2].equals("q") ? Mode.SNEAK : part[2].equals("r") ? Mode.RUN : Mode.WALK;
            x[SITUATION] = here.pos().dist(to.pos()) / config.speed(gait); // travel time, seconds
            x[SITUATION + 1] = eye == null ? Double.NaN : route(lastSpots, eye).of(0, at); // exposure on the way
            x[SITUATION + 2] = eye == null ? Double.NaN : to.concealed() ? 1 : 0; // cover on arrival
            x[SITUATION + 3] = eye == null ? Double.NaN : lastHunt.secondsSinceSeen(); // evidence age
            x[SITUATION + 4] = lastQuery.forecasts().isEmpty() ? Double.NaN : 1 - lastQuery.forecasts().stream().mapToDouble(Forecast::p).max().orElse(0);
            x[SITUATION + 5] = reserved == null ? Double.NaN : reserved.contains(to.pos()) ? 1 : 0;
            if (tune.get("feat") > 0) {
                x[SIDE] = eye == null || lastQuery.look() == null ? Double.NaN : switch (Memory.side(eye, lastQuery.look(), to.pos())) { case "front" -> 0; case "side" -> 1; default -> 2; };
                x[HELD] = chaseHeld;
                x[MSEEN] = mateSeen;
                if (mates != null && !mates.isEmpty()) {
                    double eta = Double.NaN, dist = Double.NaN;
                    for (Mate m : mates) {
                        if (m.strike() >= 0) { double e = (m.strike() - lastQuery.tick()) / 20.0; if (Double.isNaN(eta) || Math.abs(e) < Math.abs(eta)) eta = e; }
                        if (m.target() != null) { double d = m.target().dist(to.pos()); if (Double.isNaN(dist) || d < dist) dist = d; }
                    }
                    x[METEA] = eta; x[MSPOT] = dist;
                }
                x[SIGA] = heard[0]; x[SIGA + 1] = heard[1]; x[SIGB] = heard[2]; x[SIGB + 1] = heard[3];
            }
            return x;
        });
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
            if (f == null) sub = Goap.plan(child, goals, actions, State::chance, depth - 1, NODES, Math.max(0, end - System.nanoTime()) / (firsts.size() - i));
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
    /** Candidate slots 0-5 are the original six; the rest were appended, so older journals (shorter rows, padded with NaN) still load. */
    static final int SITUATION = 11, CANDIDATE = 15;
    /** One more trailing MoA slot, "moves already made + 1" of the candidate (DEPTH), exists only when the run starts with -Dgoap.deepen or -Dgoap.moaRank (otherwise the learners keep their old width).
     *  Training rows (the executed first action) leave it NaN; beam ranking queries fill it with the candidate's place in the plan (2, 3, 4). Old journals are shorter and pad NaN. */
    static final boolean DEPTH_FEATURE = Boolean.getBoolean("goap.deepen") || Boolean.getBoolean("goap.moaRank");
    static final int DEPTH = SITUATION + CANDIDATE, FEATURES = SITUATION + CANDIDATE + (DEPTH_FEATURE ? 1 : 0);
    static final int SIDE = SITUATION + 6, HELD = SITUATION + 7, MSEEN = SITUATION + 8, METEA = SITUATION + 9, MSPOT = SITUATION + 10, SIGA = SITUATION + 11, SIGB = SITUATION + 13;
    /** Optional MOA learner (null = off), set by the brain. */
    MoaCost moa;

    static double[] features(Hunt h, Sit sit, Spot here, String kind) {
        return new double[] {Math.min(99, h.dist()), h.height(), h.secondsSinceSeen(), h.stared() ? 1 : 0, here.concealed() ? 1 : 0, here.exposure(),
            0 /* retired: spooked */, sit.ambush() ? 1 : 0, sit.above() ? 1 : 0, sit.fleeing() ? 1 : 0, h.ownHealth(),
            HuntModel.action(kind), HuntModel.gait(kind)};
    }
}
