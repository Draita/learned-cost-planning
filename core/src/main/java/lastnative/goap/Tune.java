package lastnative.goap;

import java.util.*;

/** Every hunting knob the training search may change. Distances in blocks, times in ticks. One instance per run or arm. */
public final class Tune {
    private static final Map<String, Double> DEFAULTS = Map.ofEntries(
        Map.entry("strikeRange", 11.259), Map.entry("hiddenStrike", 0.699), Map.entry("openStrike", 0.611),
        Map.entry("quietRisk", 2.077), Map.entry("walkRisk", 0.489), Map.entry("replan", 40.0),
        Map.entry("chaseRange", 35.523), Map.entry("fleeSpeed", 0.207), Map.entry("chaseChance", 0.9),
        Map.entry("ambushPriority", 249.537), Map.entry("ambushDist", 4.132), Map.entry("ambushTicks", 361.7),
        Map.entry("shadowPriority", 65.573), Map.entry("shadowDist", 6.456), Map.entry("shadowHeight", 3.512),
        // a player out of reach, seen within followTicks: keep out of sight at followDist from where they were last seen
        Map.entry("followPriority", 60.0), Map.entry("followDist", 12.0), Map.entry("followTicks", 600.0),
        // peek: a watch spot out of the player's screen; above follow, below hunt (100)
        Map.entry("peekPriority", 80.0),
        // hunt outcome (HuntBrain.outcome): a hit scores hitValue, +flankBonus from behind or the side, +togetherBonus with an ally hit within 20 ticks, minus lossWeight x own health lost
        Map.entry("hitValue", 0.6), Map.entry("flankBonus", 0.2), Map.entry("togetherBonus", 0.2), Map.entry("lossWeight", 1.0),
        // data collection and model use: both 0 keep the hunt behaviour identical to before
        Map.entry("explore", 0.0), Map.entry("modelWeight", 0.0),
        // MOA online learning for hunter, director and player bot: 1 on, 0 learns but changes nothing
        Map.entry("moaWeight", 1.0),
        // plans extended per decision: the best and up to beam-1 other candidates; 0 disables the extension
        Map.entry("beam", 3.0),
        // longer plans: moves before the strike (2nd and later only from cover); the planner depth is maxMoves + 2
        Map.entry("maxMoves", 3.0),
        // 1 = the old "behind" nudge in EchoBehaviour.pack (before arm); 0 = off, the learner has the side as a feature instead
        Map.entry("packNudge", 0.0),
        // 1 = the side / chase-held / packmate / signal features are filled (0 = NaN, as before they existed; journal length is the same)
        Map.entry("feat", 1.0),
        // packmates in the plan: chance x (1 + mateTogether) for a strike within mateWindow ticks of a mate's planned strike, x (1 + mateFace) while
        // the player can see a mate, plus mateCrowd cost for a move to a spot a mate heads for. 0 = off
        Map.entry("mateOn", 1.0), Map.entry("mateTogether", 0.2), Map.entry("mateFace", 0.1), Map.entry("mateCrowd", 0.3), Map.entry("mateWindow", 20.0),
        // signals A and B: meaningless sounds. signalCost = planner cost, signalCooldown ticks between two, signalExplore = chance a
        // plan starts with one when none is chosen, signalRange = blocks a packmate hears it. 0 = off
        Map.entry("signalOn", 1.0), Map.entry("signalCost", 0.05), Map.entry("signalCooldown", 200.0), Map.entry("signalExplore", 0.03), Map.entry("signalRange", 48.0),
        // director orders: 1 on, 0 off (the bench compares); a guard waits at most guardMax ticks (10 minutes) at an exit with odds >= guardOdds
        Map.entry("strikeBoost", 1.3), Map.entry("orders", 1.0), Map.entry("guardMax", 12000.0), Map.entry("guardOdds", 0.3),
        // bot players' registration of the creature (bench and craftground prey): a field of noticeEdgeDeg (horizontal), delay = angle part
        // (0 within noticeCentreDeg, noticeAngleTicks at the edge) + distance part (0 at noticeNear blocks, noticeDistTicks at noticeFar)
        Map.entry("noticeEdgeDeg", 55.0), Map.entry("noticeCentreDeg", 10.0), Map.entry("noticeAngleTicks", 12.0),
        Map.entry("noticeNear", 16.0), Map.entry("noticeFar", 80.0), Map.entry("noticeDistTicks", 16.0), Map.entry("noticeDecay", 2.0));

    private final Map<String, Double> values = new java.util.concurrent.ConcurrentHashMap<>(DEFAULTS);

    /** Used by anything not given its own instance; V, of and set are its static view (live /goap tune). */
    public static final Tune DEFAULT = new Tune();
    public static final Map<String, Double> V = DEFAULT.values;

    public static double of(String name) { return DEFAULT.get(name); }
    public static boolean set(String name, double value) { return DEFAULT.put(name, value); }

    public double get(String name) { return Objects.requireNonNull(values.get(name), name); }

    /** False for an unknown name, so a typo never becomes a silent no-op. */
    public boolean put(String name, double value) { return values.replace(name, value) != null; }

    /** Identifies the knob values in force; written into every journal row. */
    public String hash() { return Integer.toHexString(new TreeMap<>(values).toString().hashCode()); }
}
