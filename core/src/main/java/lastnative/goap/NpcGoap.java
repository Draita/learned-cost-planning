package lastnative.goap;

import java.util.List;

/** Player NPC plans on the shared planner Goap. Facts: 6 bits seeTree atTree dropNear enough hasTarget atTarget. Costs: look explore approach chop pickup pick_place travel. */
public final class NpcGoap {
    private NpcGoap() {}

    /** MOA for the player bot: action names in cost order, and how many situation numbers the bot sends with each. */
    public static final List<String> ACTIONS = List.of("look", "explore", "approach", "chop", "pickup", "pick_place", "travel");
    public static final int SITUATION = 6;

    public static MoaCost moaFor(java.nio.file.Path log) { return moaFor(log, MoaCost.Learning.LEARN); }
    public static MoaCost moaFor(java.nio.file.Path log, MoaCost.Learning mode) { return new MoaCost(log, ACTIONS, SITUATION, mode); }

    /** MOA scales each cost by 2 - factor: an action that works worse here than usual costs up to 1.5x, a better one down to .5x. */
    public static double[] weigh(double[] costs, MoaCost moa, double[] situation) { return weigh(costs, moa, situation, Tune.DEFAULT); }

    public static double[] weigh(double[] costs, MoaCost moa, double[] situation, Tune tune) {
        if (moa == null || tune.get("moaWeight") == 0) return costs;
        double[] out = costs.clone();
        for (int i = 0; i < out.length && i < ACTIONS.size(); i++) out[i] *= 2 - moa.factor(ACTIONS.get(i), situation);
        return out;
    }

    public record St(boolean seeTree, boolean atTree, boolean dropNear, boolean enough, boolean hasTarget, boolean atTarget) {}

    static List<Goap.Action<St>> actions(double[] c) {
        return List.of(
            new Goap.Action<>("look", s -> !s.seeTree(), s -> new St(true, s.atTree(), s.dropNear(), s.enough(), s.hasTarget(), s.atTarget()), s -> c[0]),
            new Goap.Action<>("explore", s -> !s.seeTree(), s -> new St(true, s.atTree(), s.dropNear(), s.enough(), s.hasTarget(), s.atTarget()), s -> c[1]),
            new Goap.Action<>("approach", s -> s.seeTree() && !s.atTree(), s -> new St(s.seeTree(), true, s.dropNear(), s.enough(), s.hasTarget(), s.atTarget()), s -> c[2]),
            new Goap.Action<>("chop", s -> s.atTree(), s -> new St(s.seeTree(), false, true, s.enough(), s.hasTarget(), s.atTarget()), s -> c[3]),
            new Goap.Action<>("pickup", s -> s.dropNear(), s -> new St(s.seeTree(), s.atTree(), false, true, s.hasTarget(), s.atTarget()), s -> c[4]),
            new Goap.Action<>("pick_place", s -> !s.hasTarget(), s -> new St(s.seeTree(), s.atTree(), s.dropNear(), s.enough(), true, s.atTarget()), s -> c[5]),
            new Goap.Action<>("travel", s -> s.hasTarget() && !s.atTarget(), s -> new St(s.seeTree(), s.atTree(), s.dropNear(), s.enough(), s.hasTarget(), true), s -> c[6]));
    }

    /** Returns the action names of the best plan for goal (goto, wood, wander or the wood subtasks find, navigate, break, collect), or an empty list when none. */
    public static List<String> plan(String goal, String facts, double[] costs) {
        if (facts.length() != 6 || !facts.matches("[01]{6}")) throw new IllegalArgumentException("facts must be 6 bits: " + facts);
        if (costs.length != 7) throw new IllegalArgumentException("costs must have 7 values");
        St start = new St(facts.charAt(0) == '1', facts.charAt(1) == '1', facts.charAt(2) == '1', facts.charAt(3) == '1', facts.charAt(4) == '1', facts.charAt(5) == '1');
        Goap.Goal<St> g = switch (goal) {
            case "goto", "wander" -> new Goap.Goal<>(goal, 1000, St::atTarget);
            case "wood" -> new Goap.Goal<>(goal, 1000, St::enough);
            // HTN subtasks of wood: done checks come from the game state, GOAP picks the actions inside each one
            case "find" -> new Goap.Goal<>(goal, 1000, St::seeTree);
            case "navigate" -> new Goap.Goal<>(goal, 1000, St::atTree);
            case "break" -> new Goap.Goal<>(goal, 1000, St::dropNear);
            case "collect" -> new Goap.Goal<>(goal, 1000, s2 -> !s2.dropNear());
            default -> throw new IllegalArgumentException("unknown goal: " + goal);
        };
        Goap.Plan<St> p = Goap.plan(start, List.of(g), actions(costs), s -> 1.0, 6, 200, 50_000_000L); // node cap bounds the work; 5 ms returned no plan on a busy or cold JVM
        return p == null ? List.of() : p.steps().stream().map(a -> a.name()).toList();
    }
}
