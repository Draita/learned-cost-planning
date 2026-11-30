package lastnative.goap;

import lastnative.core.Api.Vec;
import lastnative.goap.Actions.Spot;
import lastnative.goap.Actions.State;
import lastnative.goap.Goap.Goal;
import java.util.*;

/** Hunt brain goals: attacking always comes first, looking is not a goal here (see Gaze). No goal says how to reach it. */
public final class Goals {
    private Goals() {}
    /** All 0..1. threat = believed player position, null when unknown. */
    public record Motives(double aggression, double curiosity, double caution, double danger, Vec threat) {}

    public static List<Goal<State>> all(Motives m, List<Spot> spots, boolean clueless) { return all(m, spots, clueless, Set.of()); }

    /** watch = peek spots (indices into spots), see HuntPlanner.watchSpots. */
    public static List<Goal<State>> all(Motives m, List<Spot> spots, boolean clueless, Set<Integer> watch) { return all(m, spots, clueless, watch, Tune.DEFAULT); }

    public static List<Goal<State>> all(Motives m, List<Spot> spots, boolean clueless, Set<Integer> watch, Tune tune) {
        List<Goal<State>> out = new ArrayList<>(List.of(
            new Goal<>("hunt", 100, State::struck),
            new Goal<>("close-in", 30, s -> s.near() >= 0), // used when no strike is possible yet or the restriction forbids it
            new Goal<>("survive", 400 * Math.max(0, m.danger() - .5), // only when badly threatened
                s -> s.hidden() && (m.threat() == null || spots.get(s.at()).pos().dist(m.threat()) > 16))));
        // explore walks to a fresh spot other than the one it stands on (recent visits no longer make a spot stale, so standing spots can be fresh)
        if (clueless) out.add(new Goal<>("explore", 8, s -> s.at() > 0 && spots.get(s.at()).fresh()));
        // peek: hold at a watch spot out of the player's screen, to get sight of them (curiosity is set only when the motive applies); above follow, below hunt
        if (m.curiosity() > 0 && m.threat() != null && !watch.isEmpty()) out.add(new Goal<>("peek", tune.get("peekPriority"), s -> s.holding() && watch.contains(s.at())));
        return out;
    }
}
