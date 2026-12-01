package lastnative.goap;

import static lastnative.core.Api.clamp;
import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.core.Organism;
import lastnative.creature.Drives;
import lastnative.goap.Actions.Forecast;
import lastnative.goap.Actions.Spot;
import lastnative.nav.Nav;
import playerpredictor.FloodSpace;
import playerpredictor.PlayerPredictor;
import playerpredictor.Sensors;
import java.util.*;

/** Autonomous territorial predator: stalks, then charges even when watched. Input is Percepts and director orders only: never PlayerTruth or the live predictor view. */
public final class HuntBrain extends lastnative.agent.AgentBrain {
    /** Ticks between repeated failure reports while a body stays stuck (Arena Echo and the mod's Mind), so a blocked route is dropped and learned from. */
    public static final int STUCK_REPORT = 40;
    /** Read-only learned query, usable only after the creature has seen the player. */
    public interface Model { PlayerPredictor.Learned learned(Sensors.Snapshot s, int seconds); }

    static final int DECAY = 400, STRIKE = 60, TOP = 6, RESEEN_GAP = 5;

    private final Organism organism;
    private final Config config;
    private final WorldView world;
    private final Model model;
    private final HuntPlanner brain;
    private final Memory memory;
    // move tally: the running attempt's kind and what happened in it
    private String attempt, attemptGoal;
    private boolean attemptNear, attemptHit, attemptFlank, attemptTogether;
    /** Research counters: decisions whose first step was a throw / break / climb (offered counts are in the planner). */
    public static final List<String> VERB_KINDS = List.of("throw", "break", "climb");
    public final long[] chosen = new long[3];
    /** Research counters, throw step: {issued, fail no sight, fail no strike, fail range, done, cut off before done, chosen again while the last plan opened with a throw}. */
    public final long[] throwStat = new long[7];
    /** Research counters, climb step: {issued, fail no goal, fail timeout, fail no path, done, cut off before done}. */
    public final long[] climbStat = new long[6];
    private Intent rockIntent, climbIntent; // the throw / climb intent under way
    private List<Orders.Exit> scannedExits; private String scannedFor; // the exits of the last room scan of the prey (liveView at a sighting) and whose
    /** A throw winding up or in flight, or a climb at its column: like a strike under way, the verb runs to its end or its own fail checks
     *  before a routine replan, a director order or hint, or a situation turn drops the plan (dropped mid-way it never executed, and the learner saw no reason). */
    private boolean committed() {
        return plan != null && intent != null && (intent == rockIntent || intent == climbIntent && flat(body, intent.target()) < 1.2);
    }
    private long attemptTick, attemptHitAt, lastOwnHit = Long.MIN_VALUE / 2, lastAllyHit = Long.MIN_VALUE / 2;
    /** Tick of the last rock throw this brain started, and of its first replan (the stall clock runs from there until a hit). */
    private long lastThrow = Long.MIN_VALUE / 2, huntStart = Long.MIN_VALUE / 2;
    private double attemptLoss;

    private Seen last;
    private Vec heard, body;
    private long seenTick, heardTick, now, planTick = Long.MIN_VALUE / 2, stepTick;
    private long lostSince;
    private HuntPlanner.Sit sit = new HuntPlanner.Sit(false, false, false, null);
    private boolean modelOn, couldStrike = true, watchedNow;
    /** Hearing of the player only: running average position (weighted by 1/uncertainty), noise meter 0..1, a 1 s velocity from the average. */
    static final double HEAR_RANGE = 32, NOISE_DRAIN = 1 / 600.0;
    static final int HEAR_QUIET = 200;
    private double hearW, noise;
    private Vec hearSum, hearVel, markAt;
    private long markTick;
    private String hearPlayer;
    private boolean hearBreaks;
    /** Attack episodes: seen when it showed on a screen (a metric only), else missed without a hit. */
    private boolean attackOn, attackNoticed, attackLanded;
    public int attacksSeen, attacksMissed;
    private double hpNow;
    private HuntModel huntModel;
    private HuntLog huntLog;

    /**
     * MOA attempts, one per decision. attack/chase work only when a hit lands (or its declared assist); any other action works
     * when TRIAL ticks pass with an opportunity (target within RELEVANT blocks and measurable progress), else censored.
     */
    private static final class Open {
        final MoaCost.Attempt a;
        final Vec from;
        final boolean sawAtStart;
        boolean inRange, progress, flank, together;
        long hitAt = -1;  // tick the player was hurt during this attempt (own hit or ally credit); scored STRIKE ticks later, with what it cost
        double loss;      // own health lost since opening, as a share of max health (a death = 1)
        Open assist;
        Open(MoaCost.Attempt a, Vec from, boolean sawAtStart) { this.a = a; this.from = from; this.sawAtStart = sawAtStart; }
    }
    /**
     * THE hunt outcome, one number shared by every learner (MOA success/failure and the Memory move/strategy tallies):
     *   value = hurt ? hitValue + flankBonus*(hit from behind or the side) + togetherBonus*(ally hit within TOGETHER_WINDOW ticks) : NOMISS
     *           - lossWeight * (own health lost during the attempt, a death = 1), clamped to 0..1.
     * MOA labels it SUCCESS when value >= GOOD (the same .5 that clears a Memory cooldown). So a hit that costs the Echo its life scores
     * 0 for everyone, a clean hit .6, a clean flank or team hit .8, both 1. lossWeight is the only punishment weight: no tactic is named.
     * The loss itself is the death already journalled in MoaCost.deaths (side caution); this scales the action learners, never recounts it.
     */
    static final double NOMISS = .1, GOOD = .5;
    static final int TOGETHER_WINDOW = 20;
    /** Tune: hitValue .6, flankBonus .2, togetherBonus .2, lossWeight 1 (hitValue 1 and the rest 0 = the old 1 / .1 outcome). */
    double outcome(boolean hit, boolean flank, boolean together, double loss) {
        return clamp((hit ? tune.get("hitValue") + (flank ? tune.get("flankBonus") : 0) + (together ? tune.get("togetherBonus") : 0) : NOMISS) - tune.get("lossWeight") * loss);
    }
    private static MoaCost.Result result(double value) { return value >= GOOD ? MoaCost.Result.SUCCESS : MoaCost.Result.FAILURE; }
    private void hit(Open o, boolean flank, boolean together) {
        if (o.hitAt < 0) o.hitAt = now;
        o.flank |= flank; o.together |= together;
    }
    static final int TRIAL = 200, TRIAL_GAP = 100, RELEVANT = 32, PROGRESS = 2;
    static final Set<String> PASSIVE = Set.of("wait", "freeze", "ambush", "shadow", "follow", "watch");
    public static final List<String> KINDS = List.of("move/q", "move/w", "move/r", "wait", "freeze", "attack", "chase", "ambush", "shadow", "follow", "watch", "signalA", "signalB", "throw", "break", "climb", "feint", "signalC", "signalD", "signalE", "signalF");
    private final List<Open> open = new ArrayList<>();
    private final Map<String, Long> triedAt = new HashMap<>();
    private Open current; // the attempt of the step being run
    private double propensity = 1;

    public static MoaCost moaFor(java.nio.file.Path log) { return moaFor(log, MoaCost.Learning.LEARN); }
    public static MoaCost moaFor(java.nio.file.Path log, MoaCost.Learning mode) {
        MoaCost m = new MoaCost(log, KINDS, HuntPlanner.FEATURES, mode);
        m.stallSlot = HuntPlanner.STALL;
        return m;
    }

    /**
     * The hunt ended with no verdict (round timed out, player left or lost for long, session over): every attempt still open and unhit is journaled
     * TIMEOUT (the trainer weighs it as a weak failure, more the longer the pack went without hurting the player). One that already hurt the
     * player is scored as usual; a death never reaches here (died() censors).
     */
    public void timeout() {
        scoreHits(o -> true);
        closeAll(o -> true, MoaCost.Result.TIMEOUT, last == null ? null : uuid(last.player()));
    }

    /** The round ended with the player dead (or the brain is being replaced): attempts that hurt the player are scored now (the STRIKE wait would never
     *  come), the rest are censored (the kill credit for them is the trainer's long-horizon soft credit). */
    public void finish() {
        scoreHits(o -> true);
        closeAll(o -> true, MoaCost.Result.CENSORED, last == null ? null : uuid(last.player()));
    }

    /** Scores the open attempts that already hurt the player (picked by which) as usual: a hit is never cancelled or failed by a later close. */
    private void scoreHits(java.util.function.Predicate<Open> which) {
        for (Open o : List.copyOf(open)) if (o.hitAt >= 0 && which.test(o)) close(o, result(outcome(true, o.flank, o.together, o.loss)), o.a.target());
    }
    /** One model may serve any number of brains; each keeps its own memory, attempts and random stream. */
    public void moa(MoaCost m) { moa = m; brain.moa = m; open.clear(); triedAt.clear(); current = null; }

    /** The predictor horizon (seconds: 60, 180 or 300) that answers a question about sec seconds ahead. */
    public static int horizon(int sec) { return sec <= 60 ? 60 : sec <= 180 ? 180 : 300; }

    private static boolean strikes(String kind) { return kind.equals("attack") || kind.equals("chase") || kind.equals("throw") || kind.equals("break") || kind.equals("climb"); }

    private static UUID uuid(String s) {
        if (s == null) return null;
        try { return UUID.fromString(s); }
        catch (IllegalArgumentException e) { return UUID.nameUUIDFromBytes(s.getBytes(java.nio.charset.StandardCharsets.UTF_8)); }
    }

    private void close(Open o, MoaCost.Result result, UUID evidence) {
        if (open.remove(o) && moa != null) moa.resolve(o.a, new MoaCost.Outcome(o.a.id(), result, now, evidence), tune.hash());
    }

    private void closeAll(java.util.function.Predicate<Open> which, MoaCost.Result result, UUID evidence) {
        for (Open o : List.copyOf(open)) if (which.test(o)) close(o, result, evidence);
    }

    private Open latest(String kind) {
        for (int i = open.size() - 1; i >= 0; i--) if (open.get(i).a.kind().equals(kind)) return open.get(i);
        return null;
    }

    private Open begin(String name, String kind, Seen s) {
        triedAt.put(kind, now);
        double[] x = brain.x(name).clone();
        x[HuntPlanner.DEPTH] = plan != null && step < plan.steps().size() ? step + 1 : 1; // the step's place in the plan
        String target = s != null ? s.player() : last != null ? last.player() : null;
        var a = new MoaCost.Attempt(uuid(organism.id), uuid(target), moa.nextId(), now, kind, x, moa.p(kind, x), propensity,
            moa.stats().modelRev(), now + TRIAL);
        Open o = new Open(a, body, s != null);
        if (strikes(kind) && current != null && open.contains(current) && !current.a.kind().equals(kind)) o.assist = current;
        open.add(o);
        if (altRows != null) { // the alternatives passed over at the decision, same id and tick: the offline journal only (never trained on here)
            for (var e : altRows) {
                double[] ax = e.getValue().clone(); ax[HuntPlanner.DEPTH] = 1;
                moa.alt(new MoaCost.Attempt(a.actor(), a.target(), a.id(), now, e.getKey(), ax, moa.p(e.getKey(), ax), 1, a.modelRev(), a.deadline()), tune.hash());
            }
            altRows = null;
        }
        return o;
    }

    /** Opens an attempt for the step now running, tracks what each open one had to work with and closes those past their deadline. */
    private void attempts(Seen s) {
        if (plan != null && step < plan.steps().size()) {
            String name = plan.steps().get(step).name(), kind = Actions.kind(name);
            Open same = latest(kind);
            if (now - triedAt.getOrDefault(kind, -1L - TRIAL_GAP) >= TRIAL_GAP || strikes(kind) && same == null) {
                same = begin(name, kind, s);
            }
            current = same;
        } else if (plan == null && !forecasts.isEmpty() && !spots.isEmpty()) {
            // no plan worth its cost while there is a lead: the Echo stands, and that standing is scored as a wait like a planned one (else idling is free)
            Open same = latest("wait");
            if (now - triedAt.getOrDefault("wait", -1L - TRIAL_GAP) >= TRIAL_GAP) same = begin("wait/0", "wait", s);
            current = same;
        }
        UUID evidence = s == null ? null : uuid(s.player());
        for (Open o : List.copyOf(open)) {
            if (s != null) {
                if (flat(body, s.pos()) <= RELEVANT) o.inRange = true;
                if (!o.sawAtStart || flat(o.from, s.pos()) - flat(body, s.pos()) >= PROGRESS) o.progress = true;
            }
            if (o.hitAt >= 0) { // hurt the player: score it once the cost of the hit is known
                if (now - o.hitAt >= STRIKE || now >= o.a.deadline()) close(o, result(outcome(true, o.flank, o.together, o.loss)), o.a.target());
                continue;
            }
            if (now < o.a.deadline()) continue;
            // no hit in the window = failure for every kind; a passive step (wait, hold, watch) also fails when the window brought neither the player within
            // RELEVANT nor a first sighting: standing that leads nowhere is punished, not ignored (censored, it never taught the learners that idling costs)
            boolean worked = false, failed = o.inRange || PASSIVE.contains(o.a.kind()) && !o.progress;
            close(o, worked ? MoaCost.Result.SUCCESS : failed ? MoaCost.Result.FAILURE : MoaCost.Result.CENSORED, evidence);
        }
    }
    private double engrossment, danger;
    private long hurtTick = Long.MIN_VALUE / 2, fightTick = Long.MIN_VALUE / 2;
    private String attackSide; // approach side of the charge under way, for the death tally
    /** A hit fights back for PROVOKED ticks, even under hold fire. */
    static final int PROVOKED = 300;
    /** Sight by its length (continuous ticks): QUICK_GLANCE gives position and facing; STARE unlocks predictions (velocity,
     *  activity, model) for KEEP ticks; DEEP_STARE keeps them DEEP_KEEP ticks and fades them twice as slowly. PEEK_LEFT: peek when under this. */
    static final int QUICK_GLANCE = 4, STARE = 40, DEEP_STARE = 100, KEEP = 1200, DEEP_KEEP = 3600, PEEK_LEFT = 300;
    private int sightRun;
    private Seen belief, pred; // belief: last position and facing from a glance of QUICK_GLANCE; pred: the unlocked snapshot, null when locked
    private long beliefTick, keepUntil = Long.MIN_VALUE / 2;
    private boolean deep;
    private long glanceTick = -1, hintTick = Long.MIN_VALUE / 4; // glanceTick -1 until the first tick: the organism's clock outlives a creature
    private Vec hintPos;
    /** Director orders (Orders): a guard or cut-off spot as a belief until orderUntil; the strike window relaxes the still-player rule until strikeUntil. */
    private Vec orderPos;
    private String quietSide;
    private long orderUntil = -1, strikeUntil = -1;
    /** Predictor view of the player, read only on a real sighting (STARE or a quick glance while predictions live) and kept while pred lives. Null in modes without the model. */
    private java.util.function.Supplier<PlayerPredictor.View> live;
    private PlayerPredictor.View liveView;
    static final int PEEK_HOLD = STARE + 10; // a peek holds this long, facing the player's last place
    private Goap.Plan<Actions.State> plan;
    /** Shared live planning budget; null = unlimited (sims, tests). pending keeps a deferred one-shot trigger alive. */
    public PlanBudget budget;
    private boolean pending;
    private List<Spot> spots = List.of();
    private List<Forecast> forecasts = List.of();
    private final Set<Vec> banned = new HashSet<>();
    private record Stop(Vec pos, long tick) {}
    private final ArrayDeque<Stop> visited = new ArrayDeque<>();
    /** Explore target held until arrived, failed or banned. */
    private Vec exploreLock;
    private boolean fleeOn, doneWas;
    private int fleeRun;
    static final int EXPLORE_TICKS = 600, FLEE_TICKS = 10, UNDERGROUND_TICKS = 1200;
    static final double UNDERGROUND_DEPTH = 4, RETARGET = 2;
    /** Sight lost this recently while free to strike: chase the player's heading instead of waiting in ambush. */
    static final int LOST_CHASE = 200;
    /** A strike whose path search found no step closer while the player is further than NEAR blocks has no route (see advance). */
    static final double NEAR = 4;
    private Vec noRoute; // where the player stood when a strike found no route; the forced strike skips that spot
    private int step;
    // ---- signals A/B and packmates: set by the host side (EchoBehaviour), read when planning ----
    private int signalOut;                                  // 0 none, 1..6 = A..F: given by the plan, taken once by the host
    private List<UUID> signalTo;                            // who the call given goes to (null = every Echo in earshot)
    private long lastSignal = Long.MIN_VALUE / 4;
    private final long[] heardAt = new long[4];             // per call A..D: tick heard, caller distance, the caller's distance to the player then
    private final double[] heardDist = new double[4], heardCallerPrey = new double[4];
    private UUID callerId;                                  // the Echo whose A..D call may still be answered (E, F), once
    private long callerTick = Long.MIN_VALUE / 4;
    private double callerDist = Double.NaN;
    private boolean replied = true;
    private final long[] replyAt = new long[2];             // per reply E, F to my last call: tick heard and the replier's distance
    private final double[] replyDist = new double[2];
    {
        Arrays.fill(heardAt, Long.MIN_VALUE / 4); Arrays.fill(heardDist, Double.NaN); Arrays.fill(heardCallerPrey, Double.NaN);
        Arrays.fill(replyAt, Long.MIN_VALUE / 4); Arrays.fill(replyDist, Double.NaN);
    }
    /** A call is remembered this long (ticks); a reply is possible this long after hearing it. */
    static final int SIGNAL_MEMORY = 6000, REPLY_WINDOW = 40;
    /** Call counts by executed name (signalC/m0, signalE ...), "heard_E/F" replies and "reply_recipients" summed; for smoke reports only. */
    public final java.util.Map<String, Long> calls = new java.util.concurrent.ConcurrentHashMap<>();
    private List<Map.Entry<String, double[]>> altRows; // the last decision's passed-over alternatives (kind, vector), journaled with the next attempt opened
    /** Where this Echo's current plan strikes and when (tick); null = no plan with a strike. */
    public record Aim(Vec spot, long strike) {}
    private Intent intent, issued;
    public int failedSteps;
    /** Not hunting: the brain keeps perceiving but issues nothing. */
    public boolean passive;
    /** No strike unless this Echo is being hit (pressure budget, warning lead, Peaceful). */
    public boolean holdFire;

    public HuntBrain(Organism organism, Config config, WorldView world, Model model) { this(organism, config, world, model, new Memory()); }

    public HuntBrain(Organism organism, Config config, WorldView world, Model model, Memory memory) {
        this(organism, config, world, model, memory, Tune.DEFAULT);
    }

    public HuntBrain(Organism organism, Config config, WorldView world, Model model, Memory memory, Tune tune) {
        this.organism = organism; this.config = config; this.world = world; this.model = model; this.memory = memory; this.tune = tune;
        this.brain = new HuntPlanner(world, config, memory, tune); this.body = organism.pos;
        brain.deaths = side -> moa == null || last == null ? 0 : moa.deaths(uuid(last.player()), side);
        brain.seed(organism.id.hashCode() * 31L + organism.rng);
    }

    public final Tune tune;

    public HuntPlanner brain() { return brain; }
    /** Observation only (research trace): tick of the latest replan. */
    public long planTick() { return planTick; }
    /** Observation only (research trace): MoaCost factor of the attack-type actions from the last decision's cached features ("attack=1.02;chase=0.9"), empty when none. */
    public String attackCosts() {
        if (moa == null) return "";
        StringBuilder b = new StringBuilder();
        for (String k : List.of("attack", "chase")) {
            double[] x = brain.peekX(k);
            if (x != null) b.append(b.length() > 0 ? ";" : "").append(k).append('=').append(String.format(Locale.ROOT, "%.2f", moa.factor(k, x)));
        }
        return b.toString();
    }

    /** Optional, both null by default. model weights action chances (Tune modelWeight); log records each decision. */
    public void hunt(HuntModel model, HuntLog log) { huntModel = model; huntLog = log; }
    public Seen lastSeen() { return last; }
    Seen predicted() { return pred; }
    /** Ticks since the last sighting; huge when there never was one. */
    public long seenAge() { return last == null ? Long.MAX_VALUE : now - seenTick; }
    public boolean modelGranted() { return modelOn; }
    public Goap.Plan<Actions.State> plan() { return plan; }
    public int step() { return step; }
    public List<Spot> spots() { return spots; }
    public List<Forecast> beliefs() { return forecasts; }
    /** Supplies the predictor's view of the player; read only at sightings. Not set = no exit or live forecasts. */
    public void live(java.util.function.Supplier<PlayerPredictor.View> view) { live = view; }
    public boolean unlocked() { return pred != null; }
    /** The intent the body is executing now (kept when a tick issues nothing new). */
    public Intent current() { return issued; }
    public double danger() { return danger; }
    public Memory memory() { return memory; }
    /** Dashboard: the explore target, null if none. */
    public Vec target() { return exploreLock; }
    /** Dashboard: the running average of heard player sounds, null when forgotten. */
    public Vec heardAt() { return heard; }
    /** Dashboard: noise meter 0..1; a full meter unlocks predictions and resets to 0. */
    public double noise() { return noise; }
    /** Territorial intrusion 0..1, set by the caller: raises attack priority, ends stalking from 0.5, shortens recovery. */
    public void intrusion(double level) { brain.intrusion = clamp(level); }
    /** Other Echoes at hand, set by the caller: each cancels one remembered death in the caution against that player. */
    public void allies(int count) { brain.allies = Math.max(0, count); }
    /** Share 0..1 of the pack hunting near the player (NaN = unknown), set by the caller each tick: the learner's PACK feature. */
    public void pack(double share) { brain.pack = share; }
    /** A Tune knob of this brain's arm. */
    public double knob(String name) { return tune.get(name); }
    /** Packmates for the planner (null = unknown) and whether another Echo holds the chase (NaN = unknown). */
    public void mates(List<HuntPlanner.Mate> mates, double chaseHeld) { brain.mates = mates; brain.chaseHeld = chaseHeld; }

    /** Where the packmates stand and their next few blocks toward their targets: route cost, not a rule (navigation.crowdCost). */
    private java.util.Set<Long> crowd() {
        var m = brain.mates;
        if (m == null || m.isEmpty() || !CROWD) return null;
        return Nav.crowd(m.stream().map(x -> new Vec[] {x.pos(), x.target()}).toList(), CROWD_AHEAD);
    }
    static final int CROWD_AHEAD = 6, ROCK_FLIGHT = 20, OPEN_TIMEOUT = 400;
    static final boolean CROWD = !"false".equals(System.getProperty("echo.crowd")); // -Decho.crowd=false: routes ignore packmates (A/B)
    /** A call heard (which 0 = A .. 3 = D) from dist blocks away, given by caller at callerPos, now. It may be answered with E or F for REPLY_WINDOW ticks. */
    public void heardSignal(int which, double dist, Vec callerPos, UUID caller) {
        heardAt[which] = now; heardDist[which] = dist;
        heardCallerPrey[which] = callerPos == null || last == null ? Double.NaN : flat(callerPos, last.pos());
        callerId = caller; callerTick = now; callerDist = dist; replied = false;
    }
    /** A reply heard (which 0 = E, 1 = F) from dist blocks away: it answers my last call. */
    public void heardReply(int which, double dist) { replyAt[which] = now; replyDist[which] = dist; calls.merge("heard_" + "EF".charAt(which), 1L, Long::sum); }
    /** The signal the plan just gave (1 = A .. 6 = F, 0 = none); the host plays it. Cleared by the call. */
    public int takeSignal() { int s = signalOut; signalOut = 0; return s; }
    /** Who the signal just given goes to: null = every Echo in earshot (A, B), else only those (C, D: the addressed mates; E, F: the caller). */
    public List<UUID> signalRecipients() { return signalTo; }
    /** Spot and strike tick of the plan under way, for the intent a pack mate reads; null when the plan has no strike step. */
    public Aim aim() {
        if (plan == null || plan.end() == null || plan.steps().stream().noneMatch(a -> strikes(Actions.kind(a.name())))) return null; // any striking step (attack, chase, throw, break, climb)
        int at = plan.end().at();
        return at < 0 || at >= spots.size() ? null : new Aim(spots.get(at).pos(), plan.end().tick());
    }

    /**
     * The caller reports this Echo's death. killer: the killing player's id (null or "namespace:type" otherwise). The running attempt
     * fails (MOA and Memory learn it); a death by a player is tallied against that player and the side it was approached from.
     */
    public void died(String killer) {
        UUID by = killer == null || killer.indexOf(':') >= 0 ? null : uuid(killer);
        for (Open o : List.copyOf(open)) if (o.hitAt >= 0) close(o, result(outcome(true, o.flank, o.together, 1)), by); // a hit that cost the Echo its life
        Open blamed = null;
        for (Open o : open) if (strikes(o.a.kind())) blamed = o;
        if (blamed == null && open.contains(current)) blamed = current;
        if (blamed != null) close(blamed, MoaCost.Result.FAILURE, by);
        closeAll(o -> true, MoaCost.Result.CENSORED, by);
        if (attempt != null) { settle(outcome(attemptHit, attemptFlank, attemptTogether, 1)); attempt = null; }
        memory.notice(body);
        if (moa != null) {
            if (by != null) moa.death(by, attackSide != null ? attackSide : side());
            moa.commit();
        }
        plan = null; intent = null; issued = null; current = null; attackSide = null; attemptHit = false; attemptLoss = 0;
    }

    private String side() { return last == null ? "front" : Memory.side(last.pos().add(0, 1.62, 0), last.look(), body); }

    /** One observation format for both training and the creature's own hypothetical queries. */
    public static Sensors.Snapshot snapshot(long tick, Vec pos, Vec look, Activity activity, boolean armed) {
        Vec g = pos.add(look.norm().mul(4));
        return new Sensors.Snapshot(tick, pos.bx(), pos.by(), pos.bz(), Map.of("activity", activity.name().toLowerCase(Locale.ROOT), "armed", "" + armed),
            Map.of(), activity == Activity.MINE ? List.of("mine") : List.of(), cell(g), cell(g));
    }

    /** Returns a new intent for the body, or null to keep the current one. */
    public Intent tick(Percept p, boolean done, boolean failed) {
        now = p.tick();
        if (glanceTick < 0) glanceTick = now;
        if (moa != null) moa.advance(now);
        memory.frozen = moa != null && moa.mode() == MoaCost.Learning.FREEZE;
        memory.advance(now);
        // hit by a player (entity attackers are "namespace:type", falls have none): fight back for a while, each hit renews it
        if (p.damage() > 0 && p.attacker() != null && p.attacker().indexOf(':') < 0) {
            hurtTick = fightTick = now;
            brain.hurtBy(p.attacker());
            // punishment: hit by the player before its own strike landed (a lone or badly timed charge) fails that strike
            closeAll(o -> strikes(o.a.kind()) && o.hitAt < 0, MoaCost.Result.FAILURE, uuid(p.attacker()));
            double lost = p.damage() / Math.max(1, p.body().maxHealth()); // own loss: counts against every attempt open now
            attemptLoss += lost;
            for (Open o : open) o.loss += lost;
        }
        boolean provoked = now - hurtTick < PROVOKED;
        body = p.body().pos();
        boolean exposedTruth = onScreen(p); // outcome labels only (D1): a player's line of sight is server truth
        boolean watched = watched(p);
        boolean attacking = issued != null && issued.act() == Act.ATTACK;
        if (attacking && !attackOn) { attackOn = true; attackNoticed = attackLanded = false; attackSide = side(); }
        if (attacking) attackNoticed |= exposedTruth;
        else if (attackOn) { attackOn = false; if (attackNoticed) attacksSeen++; else if (!attackLanded) attacksMissed++; }
        watchedNow = watched; hpNow = p.body().hp();
        Seen s = p.seen().stream().max(Comparator.comparingDouble(Seen::confidence)).orElse(null);
        boolean newSight = s != null && (last == null || now - seenTick > 100);
        if (s != null) { last = s; seenTick = now; lostSince = now; }
        // knowledge for forecasts is gated by how long the sight lasts
        boolean hadPred = pred != null;
        if (now >= keepUntil) { pred = null; deep = false; liveView = null; }
        boolean expired = hadPred && pred == null;
        sightRun = s == null ? 0 : sightRun + 1;
        boolean learnedNow = learn(s);
        hear(p.heard());
        boolean heardUnlock = s == null && noise >= 1 && heard != null;
        if (heardUnlock) { noise = 0; unlock(heard, hearVel == null ? Vec.ZERO : hearVel, hearBreaks ? Activity.MINE : Activity.TRAVEL, hearPlayer); }
        if (now % 100 == 0) { visited.add(new Stop(body, now)); if (visited.size() > 20) visited.poll(); }
        double dist = s == null ? 99 : flat(body, s.pos()), damage = p.damage() / Math.max(1, p.body().maxHealth());
        Drives.update(organism, config, new Drives.In(.05, p.body().hp(), s != null, clamp(1 - dist / 16), s == null ? 0 : s.watchingMe(), 0,
            s != null && s.armed(), damage, 0, .5, s == null ? 0 : s.confidence(), false, 0, 0, 0, false));
        danger = clamp(danger * .995 + damage * 10);
        // natural recovery after a fight; a hit always allows fighting back, being watched never forbids it
        // no fixed recovery pause after a fight: backing off is the learners' call (break-off, strike costs)
        boolean strike = provoked || !holdFire;
        // situation: player gone indoors, player up high, player getting away
        boolean above = last != null && now - seenTick < tune.get("ambushTicks") && last.pos().y() - body.y() > tune.get("shadowHeight");
        // underground: the last sighting is well below and the player is not seen: pursue to that place, never ambush from above it
        boolean under = !above && s == null && last != null && body.y() - last.pos().y() > UNDERGROUND_DEPTH && now - seenTick < UNDERGROUND_TICKS;
        // aggressive and just lost sight (a tree, a corner): run to where the player was heading, no ambush
        boolean lostChase = s == null && last != null && strike && (provoked || brain.intrusion > 0) && now - seenTick < LOST_CHASE;
        boolean ambush = !lostChase && !above && !under && s == null && last != null && now - lostSince > 20 && now - lostSince < tune.get("ambushTicks") && roofed(last.pos());
        Vec toPrey = s == null ? Vec.ZERO : new Vec(s.pos().x() - body.x(), 0, s.pos().z() - body.z()).norm();
        // fleeing holds FLEE_TICKS in a row before it turns on and FLEE_TICKS in a row before it turns off
        boolean fleeRaw = s != null && s.vel().x() * toPrey.x() + s.vel().z() * toPrey.z() > tune.get("fleeSpeed") && dist <= tune.get("chaseRange");
        if (fleeRaw == fleeOn) fleeRun = 0; else if (++fleeRun >= FLEE_TICKS) { fleeOn = fleeRaw; fleeRun = 0; }
        boolean fleeing = fleeOn;
        // out of reach but seen lately: stalk from cover rather than walk in (an intruder is not stalked, it is charged)
        boolean follow = !lostChase && !provoked && brain.intrusion < .5 && !above && !ambush && !under && !fleeing && last != null
            && now - seenTick < tune.get("followTicks") && flat(body, last.pos()) > tune.get("strikeRange") + 2;
        HuntPlanner.Sit next = new HuntPlanner.Sit(ambush, above, fleeing, last == null ? null : lostChase ? lead() : last.pos(), follow, under || lostChase);
        boolean turned = next.ambush() != sit.ambush() || next.above() != sit.above() || next.fleeing() != sit.fleeing() || next.pursue() != sit.pursue();
        sit = next;
        if (passive) {
            scoreHits(o -> true);
            closeAll(o -> true, MoaCost.Result.CANCELLED, null);
            plan = null; intent = null; issued = null; couldStrike = strike;
            return null;
        }
        if (turned && !committed()) { plan = null; intent = null; planTick = now - (long) tune.get("replan"); }
        // a climb under way finishes on the intent already issued: no replan, no new path, no freeze mid-wall (unless stuck)
        if (p.body().mode().climb() && issued != null && !issued.path().isEmpty() && !failed) {
            couldStrike = strike;
            tally(dist); // attempts keep their clocks during a climb: hits are scored, deadlines close on time
            if (moa != null) attempts(s);
            return null;
        }
        boolean abort = issued != null && issued.act() == Act.ATTACK && !strike;
        if (abort) { scoreHits(o -> strikes(o.a.kind())); closeAll(o -> strikes(o.a.kind()), MoaCost.Result.CANCELLED, s == null ? null : uuid(s.player())); }
        if (failed) exploreLock = null;
        if (failed && plan != null) {
            failedSteps++;
            if (issued != null && issued.act() != Act.ATTACK) banned.add(issued.target());
            plan = null; planTick = now - (long) tune.get("replan");
        }
        if (failed) issued = null; // a failed climb must not stay the climb in progress: the branch above would hold the stuck intent for good
        // seen on the player's screen while peeking: that watch spot is out, plan again
        if (watched && plan != null && plan.goal().name().equals("peek")) {
            for (var a : plan.steps()) if (a.name().startsWith("watch/")) banned.add(spots.get(Integer.parseInt(a.name().split("/")[1])).pos());
            plan = null; planTick = now - (long) tune.get("replan");
        }
        // a strike in progress is not interrupted by routine replanning
        boolean striking = issued != null && issued.act() == Act.ATTACK && plan != null && intent != null && strike && s != null && now - stepTick < STRIKE || committed();
        boolean arrived = done && !doneWas; // the body reached its target just now
        doneWas = done;
        if (!striking && (pending || now - planTick >= (plan == null ? Math.min(20, tune.get("replan")) : tune.get("replan")) || arrived || failed || newSight || damage > 0 || strike != couldStrike
            || learnedNow || heardUnlock || expired)) {
            if (budget != null && !budget.allow(this, now)) { pending = true; budget.deferred++; } // queued: Echoes deferred earlier plan first
            else { long t0 = System.nanoTime(); pending = false; replan(s, strike); if (budget != null) budget.spend(System.nanoTime() - t0); }
        }
        else if (learnedNow) forecasts = forecasts(); // a full sight is kept even mid-attack, so its exit and live forecasts land
        couldStrike = strike;
        // no goal worth its cost (learned factors pushed every chance down) while the player is in reach: never hold an old intent, strike as a
        // recorded attempt so the learners score it (punished when it fails, rewarded when it lands)
        if (plan == null && planless && s != null && strike && flat(body, s.pos()) <= tune.get("strikeRange") + 2 && (noRoute == null || noRoute.dist(s.pos()) > RETARGET)) {
            var go = new Goap.Action<Actions.State>("attack", st -> true, st -> st, st -> 0);
            plan = new Goap.Plan<>(new Goap.Goal<>("hunt", 100, Actions.State::struck), List.of(go), null, 0, 0);
            step = 0; intent = null; stepTick = now; planless = false;
        }
        Intent out = plan == null ? null : advance(s, done, strike);
        if (rockIntent != null && intent != rockIntent) { throwStat[5]++; rockIntent = null; }
        if (climbIntent != null && intent != climbIntent) { climbStat[5]++; climbIntent = null; }
        if (abort && out == null) out = still(Act.FREEZE, null, "goap: hold fire");
        tally(dist);
        if (moa != null) attempts(s);
        // look brain: aims every still intent, and watches when the hunt brain has nothing to do
        Vec gaze = Gaze.at(s, last, seenTick, heard, heardTick);
        Vec dig = out == null && plan == null && (issued == null || issued.act() == Act.BREAK_OBSTRUCTION) ? Nav.digOut(world, config, body, last == null ? null : last.pos()) : null;
        if (dig != null) out = new Intent(Act.BREAK_OBSTRUCTION, dig, List.of(), Mode.WALK, dig, List.of(), null, null, "goap: dig out"); // boxed in: no plan can start from here
        else if (out == null && plan == null && issued == null) out = still(Act.OBSERVE_FROM_COVER, gaze, "goap: look");
        else if (out == null && gaze != null && issued != null && issued.path().isEmpty() && (issued.lookAt() == null || issued.lookAt().dist(gaze) > 1.5))
            out = issued;
        if (out == null) return null;
        if (gaze != null && out.act() != Act.ATTACK) out = new Intent(out.act(), out.target(), out.path(), out.mode(), gaze,
            out.breaks(), out.thing(), out.targetPlayer(), out.reason());
        return issued = out;
    }

    /** Seconds until the next rock throw is allowed (rockWindup + rockRecovery ticks after the last one); 0 = ready. */
    double rockIn() { return Math.max(0, (lastThrow + config.rockWindup + config.rockRecovery - now) / 20.0); }

    /** Seconds since the pack (this Echo or an ally) last hurt the player; with no hit yet, since this hunt's first plan. */
    double stall() {
        if (huntStart <= Long.MIN_VALUE / 4) huntStart = now;
        return Math.max(0, now - Math.max(huntStart, Math.max(lastOwnHit, lastAllyHit))) / 20.0;
    }

    /** Called by the session when the body hits the player; the running attempt scores 1 on the next tick. */
    public void landed() { landed(null); }

    /** Team credit: an ally hit this Echo's target, so its open strikes at that player, within range of the fight, worked. */
    public void allyLanded(String victim) {
        UUID v = uuid(victim);
        lastAllyHit = now;
        boolean near = now - lastOwnHit < TOGETHER_WINDOW;
        if (attemptHit && now - attemptHitAt < TOGETHER_WINDOW) attemptTogether = true;
        if (v == null) return;
        for (Open o : open) {
            if (o.hitAt >= 0 && now - o.hitAt < TOGETHER_WINDOW) o.together = true;
            if (o.hitAt < 0 && o.inRange && v.equals(o.a.target()) && blocks(o)) hit(o, false, near);
        }
    }

    /** Team credit only for a part in the hit: a strike, a spot that covered an escape direction or guarded an exit, or standing within BLOCK_NEAR of the player. */
    private boolean blocks(Open o) {
        if (strikes(o.a.kind())) return true;
        double[] x = o.a.x();
        if (x.length > HuntPlanner.GUARDS_EXIT && (x[HuntPlanner.COVERS_EXIT] == 1 || x[HuntPlanner.GUARDS_EXIT] > 0)) return true;
        return last != null && now - seenTick <= 40 && flat(body, last.pos()) <= BLOCK_NEAR;
    }
    static final double BLOCK_NEAR = 10;

    /** victim: the player hit (D4); only a strike aimed at that player (or at nobody known) is credited. */
    public void landed(String victim) {
        boolean flank = !side().equals("front"), together = now - lastAllyHit < TOGETHER_WINDOW;
        if (!attemptHit) attemptHitAt = now;
        attemptHit = true; attackLanded = true; fightTick = now; lastOwnHit = now;
        attemptFlank |= flank; attemptTogether |= together;
        UUID v = uuid(victim);
        // one shared outcome for every action kind: the player was hurt within the attempt's window (an attempt of the same player, or of nobody known)
        for (Open o : List.copyOf(open)) {
            if (v != null && o.a.target() != null && !v.equals(o.a.target())) continue;
            hit(o, flank, together);
            if (o.assist != null) hit(o.assist, flank, together);
        }
    }

    /**
     * Move tally: an attempt is a stretch of the same first-step kind, ended by a hit or a kind change. A hit scores 1, no hit .1 for every kind (three
     * in a row cool the strategy); dropped when shorter than 40 ticks and never near. died() scores 0.
     */
    private void tally(double dist) {
        String kind = plan == null || plan.steps().isEmpty() ? null : Actions.kind(plan.steps().get(0).name());
        if (attempt != null && (attemptHit && now - attemptHitAt >= STRIKE || !attempt.equals(kind))) {
            if (attemptHit || attemptNear || now - attemptTick >= 40) settle(outcome(attemptHit, attemptFlank, attemptTogether, attemptLoss)); // one outcome for every kind
            attempt = null; attemptHit = false;
        }
        if (attempt == null && kind != null) { attempt = kind; attemptGoal = plan.goal().name(); attemptNear = false; attemptTick = now; attemptLoss = 0; attemptFlank = attemptTogether = false; }
        if (attempt != null && dist <= 6) attemptNear = true;
        if (attempt == null) attemptHit = false;
    }

    /** Ends the running attempt in the move and strategy tallies. Side and mining are read now, from the last sighting. */
    private void settle(double outcome) {
        memory.score(attempt, outcome);
        memory.strategy(attemptGoal, last == null ? "side" : side(), pred != null && pred.activity() == Activity.MINE, attempt, outcome);
        memory.endAttempt(attempt);
    }

    /** Smallest angle in degrees between a viewer's look and the direction to the creature's eye or body middle. */
    static double angleTo(Visibility v, Body b) {
        Vec mid = b.pos().add(0, b.mode().height / 2, 0);
        double a = Double.MAX_VALUE;
        for (Vec part : new Vec[] {b.eye(), mid})
            a = Math.min(a, Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, v.viewerLook().norm().dot(part.sub(v.viewerEye()).norm()))))));
        return a;
    }

    private boolean planless;
    private void replan(Seen s, boolean strike) {
        Intent running = intent != null && !intent.path().isEmpty() ? intent : null;
        Intent held = intent != null && intent.path().isEmpty() ? intent : null;
        planTick = now; step = 0; intent = null; stepTick = now;
        if (banned.size() > 32) banned.clear();
        // lock: the explore target ends at arrival or a ban
        if (exploreLock != null && (flat(body, exploreLock) < 2 || banned.contains(exploreLock))) exploreLock = null;
        forecasts = forecasts();
        boolean known = last != null;
        Goals.Motives m = new Goals.Motives(clamp((.5 + organism.d(Drive.AGGRESSION) + .3 * engrossment + brain.intrusion) * (1 - organism.d(Drive.STRESS))),
            peek(strike) ? .3 + organism.d(Drive.CURIOSITY) : 0, organism.d(Drive.EXPOSURE_AVERSION), now - hurtTick < PROVOKED ? 0 : clamp(danger + organism.d(Drive.PAIN)),
            known ? last.pos() : heard);
        var hunt = new HuntPlanner.Hunt(s == null ? 99 : flat(body, s.pos()), known ? last.pos().y() - body.y() : 0,
            known ? Math.min(60, (now - seenTick) / 20.0) : 60, watchedNow, hpNow, huntModel, true);
        brain.keep = exploreLock != null ? exploreLock : running == null ? null : running.target();
        // director orders only bias the plan: a strike window favours attacking, a quiet side favours spots there
        brain.strikeBoost = now < strikeUntil ? tune.get("strikeBoost") : 1;
        brain.quietSide = quietSide;
        brain.signalReady = tune.get("signalOn") > 0 && now - lastSignal >= tune.get("signalCooldown");
        brain.rockIn = rockIn(); brain.stall = stall();
        for (int k = 0; k < 4; k++) {
            boolean fresh = now - heardAt[k] <= SIGNAL_MEMORY;
            brain.heard[3 * k] = fresh ? heardDist[k] : Double.NaN; brain.heard[3 * k + 1] = fresh ? (now - heardAt[k]) / 20.0 : Double.NaN; brain.heard[3 * k + 2] = fresh ? heardCallerPrey[k] : Double.NaN;
        }
        for (int k = 0; k < 2; k++) {
            boolean fresh = now - replyAt[k] <= SIGNAL_MEMORY;
            brain.reply[2 * k] = fresh ? (now - replyAt[k]) / 20.0 : Double.NaN; brain.reply[2 * k + 1] = fresh ? replyDist[k] : Double.NaN;
        }
        brain.replyReady = tune.get("signalOn") > 0 && !replied && callerId != null && now - callerTick <= REPLY_WINDOW;
        brain.callerDist = brain.replyReady ? callerDist : Double.NaN;
        brain.preyVel = known ? last.vel() : null;
        long newest = Long.MIN_VALUE; // the newest clue to where the player is: a sighting, a sound (or a break), a hint from a mate
        if (known) newest = seenTick;
        if (heard != null) newest = Math.max(newest, heardTick);
        if (hintPos != null) newest = Math.max(newest, hintTick);
        brain.evidenceAge = newest == Long.MIN_VALUE ? Double.NaN : Math.max(0, now - newest) / 20.0;
        brain.lock = exploreLock != null ? "explore" : null;
        brain.noRoute = noRoute; brain.preyId = known ? last.player() : null;
        // exits are room geometry: the last room scan at a sighting of this player stays known after the live view lapses (never one the Echo did not scan)
        if (known && liveView != null && liveView.space() != null) { scannedExits = DirectorHunt.exits(liveView); scannedFor = last.player(); }
        brain.exits = known && scannedExits != null && last.player().equals(scannedFor) ? scannedExits : null;
        var r = brain.think(new HuntPlanner.Query(body, now, forecasts, known ? last.pos().add(0, 1.62, 0) : null, known ? last.look() : null, m, strike,
            banned, visited.stream().filter(v -> now - v.tick() >= EXPLORE_TICKS).map(Stop::pos).toList(), sit), hunt);
        boolean wasThrow = plan != null && !plan.steps().isEmpty() && Actions.kind(plan.steps().get(0).name()).equals("throw");
        altRows = null;
        if (moa != null && !brain.alternatives.isEmpty()) { altRows = new ArrayList<>(); for (String alt : brain.alternatives) altRows.add(Map.entry(Actions.kind(alt), brain.x(alt).clone())); }
        spots = r.spots(); forecasts = r.forecasts(); plan = r.plan(); propensity = r.propensity(); planless = plan == null;
        if (plan != null && !plan.steps().isEmpty()) { int v = VERB_KINDS.indexOf(Actions.kind(plan.steps().get(0).name())); if (v >= 0) chosen[v]++; if (v == 0 && wasThrow) throwStat[6]++; }
        Vec target = firstMove(plan, spots);
        exploreLock = plan != null && plan.goal().name().equals("explore") ? target : null;

        if (huntLog != null && r.features() != null) {
            huntLog.decision(now, r.features(), Actions.kind(plan.steps().get(0).name()), r.explored());
            String[] first = plan.steps().get(0).name().split("/");
            if (first[0].equals("move")) {
                Spot to = spots.get(Integer.parseInt(first[1]));
                huntLog.spot(flat(body, to.pos()), known ? flat(to.pos(), last.pos()) : -1, to.exposure(), to.concealed() ? 1 : 0, to.pos().y() - body.y());
            }
        }
        // an unchanged move must not restart its path on every replan
        if (running != null && plan != null && !plan.steps().isEmpty()) {
            String[] first = plan.steps().get(0).name().split("/");
            if (first[0].equals("move") && spots.get(Integer.parseInt(first[1])).pos().dist(running.target()) < 1.5) intent = running;
        }
        // keeping watch from the same place is not a new decision
        if (held != null && held.act() == Act.WAIT && plan != null && !plan.steps().isEmpty() && plan.steps().get(0).name().startsWith(held.reason().substring(6) + "/")) intent = held;
    }

    /** Player sounds only (sourceId set, no mob "namespace:type"), within HEAR_RANGE. The meter drains each tick and fills by intensity. */
    private void hear(List<Heard> heardNow) {
        noise = Math.max(0, noise - NOISE_DRAIN);
        for (Heard h : heardNow) {
            if (h.sourceId() == null || h.sourceId().indexOf(':') >= 0 || h.center().dist(body) > HEAR_RANGE) continue;
            double w = 1 / Math.max(.1, h.uncertainty());
            hearSum = hearSum == null ? h.center().mul(w) : hearSum.add(h.center().mul(w));
            hearW += w; heardTick = now; hearPlayer = h.sourceId();
            if (h.type() == SoundType.BREAK) hearBreaks = true;
            noise = Math.min(1, noise + h.intensity());
        }
        if (hearSum == null) return;
        if (now - heardTick > HEAR_QUIET) { hearSum = null; hearW = 0; hearBreaks = false; hearVel = null; markAt = null; heard = null; return; }
        heard = hearSum.mul(1 / hearW);
        if (markAt == null) { markAt = heard; markTick = now; }
        else if (now - markTick >= 20) { hearVel = heard.sub(markAt).mul(20.0 / (now - markTick)); markAt = heard; markTick = now; }
    }

    /** Heard-unlock: predictions as a STARE would give them, from the averaged position, its 1 s movement and the sounds' kind. */
    private void unlock(Vec at, Vec vel, Activity act, String player) {
        Vec look = vel.len() > 1e-6 ? vel.norm() : at.sub(body).norm();
        Seen s = new Seen(player, at, vel, look, .5, 0, false, false, act);
        belief = s; beliefTick = now; modelOn |= model != null; pred = s; deep = false; keepUntil = now + KEEP; liveView = null; // hearing never reads the live view
    }

    /** Glance rules. Returns true when this tick changes what is known (the first QUICK_GLANCE or the STARE tick). */
    private boolean learn(Seen s) {
        if (s == null || sightRun < QUICK_GLANCE) return false;
        glanceTick = now;
        belief = s; beliefTick = now;
        if (sightRun >= STARE) { // full sight: velocity, activity and armed are known, predictions unlocked
            modelOn |= model != null;
            pred = s;
            liveView = live == null ? null : live.get();
            deep |= sightRun >= DEEP_STARE;
            keepUntil = now + (deep ? DEEP_KEEP : KEEP);
        } else if (pred != null && !pred.player().equals(s.player())) { // another player (D4): never carry one player's motion onto another
            pred = null; deep = false; liveView = null; keepUntil = now;
        } else if (pred != null) { // quick glance while predictions live: new position and facing, the rest kept, the clock refreshed
            pred = new Seen(s.player(), s.pos(), pred.vel(), s.look(), s.confidence(), s.watchingMe(), pred.armed(), s.sleeping(), pred.activity());
            if (live != null) liveView = live.get();
            keepUntil = now + (deep ? DEEP_KEEP : KEEP);
        }
        return sightRun == QUICK_GLANCE || sightRun == STARE;
    }

    /** DirectorHunt: the side the player looks at least ("behind", "side"), null when unknown. */
    public void quietSide(String side) { quietSide = side; }

    /** DirectorHunt order in force (Orders.Order): a guard or cut-off spot, or a strike window; the plan is replanned only when it changes. */
    public void order(Orders.Order o) {
        Vec pos = o.kind() == Orders.Kind.GUARD_EXIT || o.kind() == Orders.Kind.CUT_OFF ? o.pos() : null;
        long until = o.kind() == Orders.Kind.NONE ? -1 : o.until();
        long strike = o.kind() == Orders.Kind.STRIKE_WINDOW ? o.until() : -1;
        // a re-issued order only extends its deadline: keep the plan (and the strike windup) unless kind or position changed
        boolean same = Objects.equals(pos, orderPos) && (until < 0) == (orderUntil < 0) && (strike < 0) == (strikeUntil < 0);
        orderPos = pos; orderUntil = until; strikeUntil = strike;
        if (!same && !committed()) { plan = null; planTick = Long.MIN_VALUE / 4; }
    }

    /** DirectorHunt hint: the player's position only (no velocity, predictions or combat effect). Starts the lost clock again. */
    public void hint(Vec pos, long tick) { hintPos = pos; hintTick = tick; if (!committed()) { plan = null; planTick = Long.MIN_VALUE / 4; } }


    /** Ticks since the last glance of QUICK_GLANCE or longer, or the last hint; since spawn when never seen. */
    public long lostFor() { return now - Math.max(glanceTick, hintTick); }

    /** Peek motive: not about to strike, and the predictions are locked or about to lapse. */
    private boolean peek(boolean strike) { return !strike && brain.intrusion < .5 && (pred == null || keepUntil - now < PEEK_LEFT); }

    /** Beliefs from hearing, the last glance and, while unlocked, the velocity and learned model on the unlock snapshot. */
    private List<Forecast> forecasts() {
        List<Forecast> out = new ArrayList<>();
        engrossment = 0;
        if (heard != null) out.add(new Forecast(heard, .5 * Math.exp(-(now - heardTick) / (double) DECAY), heardTick, "heard"));
        if (hintPos != null) out.add(new Forecast(hintPos, .5 * Math.exp(-(now - hintTick) / (double) DECAY), hintTick, "director"));
        if (orderPos != null && now < orderUntil) out.add(new Forecast(orderPos, .5, now, "order"));
        if (belief != null) {
            double decay = Math.exp(-(now - beliefTick) / (double) DECAY);
            out.add(new Forecast(belief.pos(), belief.confidence() * decay, beliefTick, "last-seen"));
            if (pred != null) { // predictions: fade slower when deep
                double pdecay = Math.exp(-(now - beliefTick) / (double) (deep ? 2 * DECAY : DECAY));
                if (pred.vel().len() > .5) out.add(new Forecast(belief.pos().add(pred.vel().mul(3)), .6 * belief.confidence() * pdecay, beliefTick + 60, "extrapolated"));
                if (modelOn) {
                    var snap = snapshot(beliefTick, belief.pos(), belief.look(), pred.activity(), pred.armed());
                    for (int horizon : java.util.stream.IntStream.of(15, 30, 60).map(HuntBrain::horizon).distinct().toArray()) {
                        var learned = model.learned(snap, horizon);
                        for (var v : learned.visits()) if (v.destination() != null && v.etaSeconds() >= 0)
                            out.add(new Forecast(centre(v.destination()), v.probability() * pdecay, beliefTick + Math.round(v.etaSeconds() * 20), "model:" + v.technique()));
                        learned.actions().forEach((name, odds) -> { if (name.contains("mine")) engrossment = Math.max(engrossment, odds * pdecay); });
                    }
                }
                if (liveView != null) { // the player's known exits and where the live predictions point: two each, decayed like the learned ones
                    if (liveView.space() != null) liveView.space().exits().stream().limit(2).forEach(e -> out.add(exitForecast(e, pdecay)));
                    liveView.predictions().values().stream().flatMap(List::stream)
                        .filter(v -> !v.technique().equals("rules") && !v.technique().equals("gaze") && v.etaSeconds() >= 0 && v.destination() != null)
                        .sorted(Comparator.comparingDouble(PlayerPredictor.Prediction::probability).reversed()).limit(2)
                        .forEach(v -> out.add(new Forecast(centre(v.destination()), v.probability() * pdecay, beliefTick + Math.round(v.etaSeconds() * 20), "live:" + v.technique())));
                }
            }
        }
        // a belief keeps the tick it was formed (not now), so a wait on it lapses after its window and a stale sighting is dropped
        return out.stream().filter(f -> f.p() > .05 && f.tick() + Actions.window(f) >= now)
            .sorted(Comparator.comparingDouble(Forecast::p).reversed()).limit(TOP).toList();
    }

    /** Exit forecast. With timed odds from at least 3 trials, the first horizon where the odds reach half (else the longest) gives
     *  the probability and the forecast tick; otherwise the exit's own prior and the sighting tick, as before. */
    private Forecast exitForecast(FloodSpace.Exit e, double pdecay) {
        Vec at = new Vec(e.pos().x(), e.pos().y(), e.pos().z());
        var timing = liveView.exitTiming().get(e.key());
        if (timing == null || timing.support() < 3) return new Forecast(at, e.p() * pdecay, beliefTick, "exit");
        int horizon = timing.p().keySet().stream().sorted().filter(h -> timing.p(h) >= .5).findFirst()
            .orElse(timing.p().keySet().stream().max(Integer::compare).orElse(60));
        return new Forecast(at, timing.p(horizon) * pdecay, beliefTick + 20L * horizon, "exit");
    }

    /** Runs the current primitive on the existing body and pathfinder. */
    private Intent advance(Seen s, boolean done, boolean strike) {
        while (step < plan.steps().size()) {
            String[] part = plan.steps().get(step).name().split("/");
            switch (part[0]) {
                case "move" -> {
                    Vec to = spots.get(Integer.parseInt(part[1])).pos();
                    if (flat(body, to) < .8) { next(); continue; }
                    if (intent != null && !done) return null;
                    boolean quiet = part[2].equals("q");
                    var path = Nav.huntPath(world, body, to, eyes(), quiet, config, crowd());
                    if (path.steps().isEmpty()) { banned.add(to); return fail(); }
                    Mode mode = quiet ? Mode.SNEAK : part[2].equals("r") ? Mode.RUN : Mode.WALK;
                    return intent = new Intent(quiet ? Act.FIND_CONCEALMENT : Act.INTERCEPT, to, path.steps(),
                        mode, null, List.of(), null, null, "goap: move");
                }
                case "wait" -> {
                    int fi = Integer.parseInt(part[1]);
                    if (fi >= forecasts.size()) return fail(); // its forecast is gone (an order ran out): the wait has nothing to wait for
                    Forecast f = forecasts.get(fi);
                    if (s != null && flat(body, s.pos()) <= tune.get("strikeRange") + 2) { next(); continue; }
                    if (now > f.tick() + Actions.window(f)) return fail();
                    return intent != null ? null : (intent = still(Act.WAIT, f.pos(), "goap: wait"));
                }
                case "watch" -> { // peek: hold at the watch spot for PEEK_HOLD ticks, facing the player's last place
                    if (now - stepTick >= PEEK_HOLD) { next(); continue; }
                    return intent != null ? null : (intent = still(Act.WAIT, last == null ? null : last.pos(), "goap: peek"));
                }
                case "signalA", "signalB", "signalC", "signalD", "signalE", "signalF" -> { // a call: given once, then on with the plan (the attempt is opened here, the step is over at once)
                    int which = part[0].charAt(6) - 'A';
                    signalOut = which + 1;
                    calls.merge(plan.steps().get(step).name(), 1L, Long::sum);
                    if (which < 4) { // A..D: replies to an earlier call of mine no longer count for this one
                        lastSignal = now;
                        Arrays.fill(replyAt, Long.MIN_VALUE / 4); Arrays.fill(replyDist, Double.NaN);
                        signalTo = which < 2 ? null : brain.recipients(plan.steps().get(step).name(), body).stream().map(HuntPlanner.Mate::id).toList();
                    } else { signalTo = callerId == null ? List.of() : List.of(callerId); replied = true; calls.merge("reply_recipients", (long) signalTo.size(), Long::sum); } // E, F: only the caller hears it
                    if (moa != null) begin(plan.steps().get(step).name(), part[0], s);
                    next(); continue;
                }
                case "ambush", "shadow", "follow" -> {
                    return intent != null ? null : (intent = still(Act.WAIT, last.pos(), "goap: " + part[0]));
                }
                case "feint" -> { // run off out of sight; the plan goes on from there
                    Vec to = spots.get(Integer.parseInt(part[1])).pos();
                    if (flat(body, to) < .8) { next(); continue; }
                    if (intent != null && !done) return null;
                    var path = Nav.huntPath(world, body, to, eyes(), false, config, crowd());
                    if (path.steps().isEmpty()) { banned.add(to); return fail(); }
                    return intent = new Intent(Act.INTERCEPT, to, path.steps(), Mode.RUN, null, List.of(), null, null, "goap: feint");
                }
                case "break" -> { // walk to the block that keeps the player out of reach and break it (the body digs once in reach)
                    Vec c = brain.breach;
                    if (c == null || !world.solid(c.bx(), c.by(), c.bz())) { if (intent != null) { next(); continue; } return fail(); }
                    if (now - stepTick > OPEN_TIMEOUT) return fail();
                    if (intent != null) return null;
                    boolean reach = body.add(0, 1.6, 0).dist(c.add(0, .5, 0)) <= config.reach + 1.5;
                    List<Step> path = reach ? List.of() : Nav.huntPath(world, body, brain.standFor(c, body), eyes(), false, config, crowd()).steps();
                    if (path.isEmpty() && !reach) return fail();
                    return intent = new Intent(Act.BREAK_OBSTRUCTION, c, path, Mode.RUN, c, List.of(), null, last == null ? null : last.player(), "goap: break");
                }
                case "climb" -> { // walk to the foot of the player's pillar and pillar up beside it to its height
                    if (Double.isNaN(brain.climbTo) || last == null) { climbIntent = null; climbStat[1]++; return fail(); }
                    if (body.y() >= brain.climbTo - .5) { if (climbIntent != null) climbStat[4]++; climbIntent = null; next(); continue; }
                    if (now - stepTick > OPEN_TIMEOUT) { climbIntent = null; climbStat[2]++; return fail(); }
                    if (intent != null) return null;
                    Vec base = brain.standFor(Vec.cell(last.pos().bx(), (int) brain.climbTo - 1, last.pos().bz()), body);
                    List<Step> path = flat(body, base) < 1 ? List.of() : Nav.huntPath(world, body, base, eyes(), false, config, crowd()).steps();
                    if (path.isEmpty() && flat(body, base) >= 1) { climbStat[3]++; return fail(); }
                    climbStat[0]++;
                    return climbIntent = intent = new Intent(Act.HUNT_CLIMB, new Vec(base.x(), brain.climbTo, base.z()), path, Mode.RUN, last.pos(), List.of(), null, last.player(), "goap: climb");
                }
                case "throw" -> { // rock: stand, wind up and throw at the player in view; the step is over after the windup and the flight
                    if (s == null || !strike) { rockIntent = null; throwStat[s == null ? 1 : 2]++; return fail(); }
                    double d = flat(body, s.pos());
                    if (d > config.rockMaxRange + 2) { rockIntent = null; throwStat[3]++; return fail(); }
                    if (intent != null && now - stepTick >= config.rockWindup + ROCK_FLIGHT) { if (rockIntent != null) throwStat[4]++; rockIntent = null; next(); continue; }
                    if (intent == null) { lastThrow = now; throwStat[0]++; } // the brain's own cooldown starts with the windup (the body keeps a backstop timer)
                    return intent != null ? null : (rockIntent = intent = new Intent(Act.HUNT_ROCK, s.pos(), List.of(), Mode.FREEZE, s.pos().add(0, 1.2, 0), List.of(), null, s.player(), "goap: throw"));
                }
                case "attack", "chase" -> {
                    if (!strike) { scoreHits(o -> strikes(o.a.kind())); closeAll(o -> strikes(o.a.kind()), MoaCost.Result.CANCELLED, null); }
                    if (!strike || s == null && (last == null || now - seenTick > LOST_CHASE)) return fail();
                    Vec at = s != null ? s.pos() : lead(); // out of sight for a moment: keep running where the player was heading
                    boolean moved = intent != null && flat(intent.target(), at) > RETARGET;
                    if (intent != null && !done && !moved && now - stepTick < STRIKE) return null;
                    if (intent != null && !moved) { next(); continue; }
                    if (moved && budget != null && !budget.allow(now)) return null; // re-target on a later tick, inside the shared budget
                    long t0 = System.nanoTime();
                    var path = Nav.huntPath(world, body, at, eyes(), false, config, crowd());
                    if (budget != null) budget.spend(System.nanoTime() - t0);
                    // no route closer (player in a deep pond, up a pillar, behind a wall): the strike failed, the learners hear it, and the forced strike below is not re-issued for this spot
                    if (path.steps().isEmpty() && flat(body, at) > NEAR) { noRoute = at; return fail(); }
                    return intent = new Intent(Act.ATTACK, at, path.steps(), Mode.RUN, at, List.of(), null, last.player(), "goap: strike");
                }
                default -> { return fail(); }
            }
        }
        plan = null; planTick = now - (long) tune.get("replan") + 10;
        return null;
    }

    /** Last sighting moved on by its horizontal velocity for the time unseen (at most 1.5 s). */
    private Vec lead() { double k = Math.min(now - seenTick, 30); return last.pos().add(new Vec(last.vel().x() * k, 0, last.vel().z() * k)); }

    private List<Eye> eyes() { return last == null ? List.of() : List.of(new Eye(last.pos().add(0, 1.62, 0), last.look(), 1)); }
    private Intent still(Act act, Vec lookAt, String why) { return new Intent(act, body, List.of(), Mode.FREEZE, lookAt, List.of(), null, null, why); }
    private void next() { step++; intent = null; stepTick = now; }
    private Intent fail() {
        if (plan != null && step < plan.steps().size()) {
            String name = plan.steps().get(step).name(), kind = Actions.kind(name);
            // a step that fails on its first tick never reached attempts(): open its attempt as attempts() would have, so the failure is journaled for this decision
            if (moa != null && (strikes(kind) && latest(kind) == null || now - triedAt.getOrDefault(kind, -1L - TRIAL_GAP) >= TRIAL_GAP)) begin(name, kind, null);
            scoreHits(o -> o.a.kind().equals(kind));
            closeAll(o -> o.a.kind().equals(kind), MoaCost.Result.FAILURE, null);
        }
        failedSteps++; plan = null; planTick = now - (long) tune.get("replan") + 10; intent = null; return null;
    }

    /** Something solid within a few blocks overhead: the player went into a mine, a cave or a house. */
    private boolean roofed(Vec at) {
        // a tree canopy is not a roof, the player only walked under a tree
        for (int dy = 2; dy <= 7; dy++) if (world.solid(at.bx(), at.by() + dy, at.bz()) && !world.leaves(at.bx(), at.by() + dy, at.bz())) return true;
        return false;
    }

    /** Any visibility record that shows the creature on screen; without visibility, the old exposed flag. */
    /** Tactics' "watched" cue (D1): exposure counts only while the Echo itself sees someone. */
    static boolean watched(Percept p) { return onScreen(p) && !p.seen().isEmpty(); }
    private static boolean onScreen(Percept p) { return p.visibility() == null ? p.exposed() : p.visibility().stream().anyMatch(v -> v.shown() > 0); }

    /** Target of a plan's first step when it is a move, else null. */
    private static Vec firstMove(Goap.Plan<Actions.State> plan, List<Spot> spots) {
        if (plan == null || plan.steps().isEmpty()) return null;
        String name = plan.steps().get(0).name();
        return name.startsWith("move/") ? spots.get(Integer.parseInt(name.split("/")[1])).pos() : null;
    }

    static double flat(Vec a, Vec b) { return Math.hypot(a.x() - b.x(), a.z() - b.z()); }
    static PlayerPredictor.Cell cell(Vec v) { return new PlayerPredictor.Cell(v.bx(), v.by(), v.bz()); }
    static Vec centre(PlayerPredictor.Cell d) { return new Vec(d.x() + 4, d.y(), d.z() + 4); }
}
