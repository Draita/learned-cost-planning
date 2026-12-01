package lastnative.arena;

import java.util.*;

/**
 * Per-episode counters. The first block uses the `echostats=` / CraftGround row names (tools/craftground/scenarios.py, aggregate.py);
 * the rest are arena-only. CPU columns are nanoseconds and the only non-deterministic values.
 */
final class ArenaMetrics {
    /** Tools (ArenaConfig.tools): arrows shot / hits, fire placed, lava deaths, pearls thrown / escapes, doors and fences the raider placed; damage sums. */
    long rocksThrown, rockHits, blocksBroken, blocksClimbed;
    /** Body side of the verbs: rock windups started / released into a blocked line (no rock) / cut off mid-windup; HUNT_CLIMB ticks, of those at the pillar spot, and at the climbMax cap. */
    long rockWindups, rockBlocked, rockCut, climbTicks, climbPillarTicks, climbCapped;
    long arrowsShot, arrowHits, firePlaced, lavaDeathsEcho, lavaDeathsPlayer, pearlsUsed, pearlEscapes, doorsPlaced, fencesPlaced;
    double arrowDmg, fireDmgEcho, fireDmgPlayer;
    long ticks, wallNs, detections, deaths, playerDeaths, strikes, hits, backStrikes, simultaneous, replans, plans, talkCalls, territorySteps, hesitations;
    // v2 counters
    long blocks, avoids, collisions, attempts, strikesAfterLoss, helpSent, helperStrikes, huntAfterN, firstStrike = -1, firstLoss = -1;
    long firstDeath = -1, lastDeath = -1, firstAttempt = -1, firstHit = -1, collTicks, oosPursue, oosGaveUp, oosReacq, oosGiveTicks; // aggression metrics (ticks relative to round start)
    /** HuntBrain replans (planTick == now) and the wall ns of the control call that ran them. */
    long brainPlans, brainPlanNs, brainCtlNs, fallDeaths;
    /** Planner searches the wall clock cut short; signals given (A to F); hits within Arena.SIGNAL_WINDOW ticks of any signal. */
    long brainTimedOut, brainOver, hitsAfterSignal;
    /** Signals given per kind A..F. */
    final long[] signals = new long[6];
    /** HuntPlanner.counters() summed over the round (deepening and search work). */
    final long[] deep = new long[9];
    /** Territory regroup requests sent; seconds the player stood in the territory with no Echo within 8 blocks. */
    long regroupAsks, stallSec;
    double huntAfter;
    /** Tactics metrics (Arena.strike): strikes {tick, echo index, bearing from the player}, strikes from the far side of an earlier one, strikes from behind with another Echo in the player's view. */
    final List<double[]> strikeLog = new ArrayList<>();
    long oppSide, backMateView;
    /** Standard deviation of the strike times of the round, in seconds (-1 with fewer than 2 strikes). */
    double strikeSpread() { int n = strikeLog.size(); if (n < 2) return -1; double mu = 0, v = 0; for (double[] s : strikeLog) mu += s[0]; mu /= n; for (double[] s : strikeLog) v += (s[0] - mu) * (s[0] - mu); return round(Math.sqrt(v / n) / 20); }
    long popStart;
    final java.util.Set<Integer> engaged = new java.util.TreeSet<>();
    double dealt, dealtRaw, taken, spreadSum;
    int spreadN;
    long ttk = -1, escaped = -1, firstDetect = -1, lastStrike = -1, longestGap;
    final long[] cpu = new long[Arena.Cpu.values().length];
    final List<Integer> huntingSeries = new ArrayList<>();
    final Map<String, Integer> vetoes = new TreeMap<>(), status = new TreeMap<>(), orders = new TreeMap<>();

    Map<String, Object> row(Arena a) {
        var c = a.c;
        Map<String, Object> r = new LinkedHashMap<>();
        r.put("scenario", "arena-" + c.player);
        r.put("variant", c.variant);
        r.put("seed", c.seed);
        r.put("ticks", ticks);
        // ---- echostats names ----
        r.put("live", a.echoes.stream().filter(e -> e.hp > 0).count());
        r.put("hunting", a.echoes.stream().filter(e -> e.hp > 0 && e.activity == lastnative.echo.Activity.HUNT).count());
        r.put("hunting_max", huntingSeries.stream().mapToInt(i -> i).max().orElse(0));
        r.put("deaths", deaths);
        r.put("fall_deaths", fallDeaths);
        r.put("detections", detections);
        r.put("dealt", round(dealt));
        r.put("dealt_raw", round(dealtRaw)); // pre-armor Echo damage of the landed hits (CG dealt is the post-armor health delta, PlayerMixin)
        r.put("taken", round(taken));
        r.put("vetoes", vetoes.values().stream().mapToInt(i -> i).sum());
        r.put("msgs", new LinkedHashMap<>(Map.of("s", a.comms.sent, "d", a.comms.delivered, "c", a.comms.consumed, "x", a.comms.dropped)));
        r.put("learning", c.learning);
        r.put("outcomes", new LinkedHashMap<>(Map.of("h", (long) a.hunter.outcomes(), "d", (long) a.learners.bayes.outcomes(), "b", (long) a.learners.talk.outcomes())));
        long brain = Arrays.stream(cpu).sum();
        r.put("mspt", round(brain / 1e6 / Math.max(1, ticks)));
        // ---- arena ----
        r.put("player_dead", playerDeaths > 0 ? 1 : 0);
        r.put("ttk", ttk);
        r.put("escaped", escaped);
        r.put("first_detect", firstDetect);
        r.put("strikes", strikes);
        r.put("hits", hits);
        r.put("back_hit_rate", strikes == 0 ? null : round(backStrikes / (double) strikes));
        r.put("simultaneous", simultaneous);
        List<Long> arr = a.echoes.stream().filter(e -> e.arrivedAt >= 0).map(e -> e.arrivedAt).sorted().toList();
        r.put("arrivals", arr.size());
        r.put("arrival_spread", arr.size() < 2 ? null : arr.get(arr.size() - 1) - arr.get(0));
        r.put("angular_spread", spreadN == 0 ? null : round(spreadSum / spreadN));
        long end = ticks, gap = lastStrike >= 0 ? Math.max(longestGap, end - lastStrike) : firstDetect >= 0 ? end - firstDetect : -1;
        r.put("longest_gap", playerDeaths > 0 && lastStrike >= 0 ? longestGap : gap);
        r.put("hunting_mean", huntingSeries.isEmpty() ? 0 : round(huntingSeries.stream().mapToInt(i -> i).average().orElse(0)));
        r.put("hunting_series", huntingSeries);
        r.put("plans", plans);
        r.put("brain_plans", brainPlans);
        r.put("timed_out", brainTimedOut);
        r.put("over_8ms", brainOver);
        r.put("deep_plans", deep[0]); r.put("deep_full", deep[1]); r.put("deep_cut", deep[2]); r.put("deep_depth_sum", deep[8]);
        r.put("resumes", deep[3]); r.put("resume_finished", deep[4]); r.put("resume_ticks", deep[5]); r.put("resume_dropped", deep[6]); r.put("plan_children", deep[7]);
        r.put("signals", java.util.Arrays.stream(signals).sum()); r.put("signals_by_kind", java.util.Arrays.toString(signals)); r.put("signal_calls", a.calls());
        r.put("hits_after_signal", hitsAfterSignal);
        r.put("brain_plan_ms", round(brainPlanNs / 1e6));
        r.put("replans", replans);
        r.put("talk_calls", talkCalls);
        r.put("territory_steps", territorySteps);
        r.put("hesitations", hesitations);
        r.put("orders", orders);
        r.put("veto_reasons", vetoes);
        r.put("send_status", status);
        Map<String, Long> sig = new TreeMap<>();
        a.comms.stats().forEach((k, v) -> sig.put(k.name(), v[0]));
        r.put("msgs_by_signal", sig);
        Map<String, Long> ns = new LinkedHashMap<>();
        for (var k : Arena.Cpu.values()) ns.put(k.name().toLowerCase(Locale.ROOT), cpu[k.ordinal()]);
        r.put("cpu_ns", ns);
        r.put("wall_ms", round(wallNs / 1e6));
        if (c.tools) tools(r);
        return r;
    }

    /** The tool columns (only with tools=true, appended after the old ones). */
    void tools(Map<String, Object> r) {
        r.put("arrows_shot", arrowsShot); r.put("arrow_hits", arrowHits); r.put("arrow_dmg", round(arrowDmg));
        r.put("fire_placed", firePlaced); r.put("fire_dmg_echo", round(fireDmgEcho)); r.put("fire_dmg_player", round(fireDmgPlayer));
        r.put("lava_deaths_echo", lavaDeathsEcho); r.put("lava_deaths_player", lavaDeathsPlayer);
        r.put("pearls_used", pearlsUsed); r.put("pearl_escapes", pearlEscapes); r.put("doors_placed", doorsPlaced); r.put("fences_placed", fencesPlaced);
    }

    static double round(double v) { return Math.round(v * 1000) / 1000.0; }
}
