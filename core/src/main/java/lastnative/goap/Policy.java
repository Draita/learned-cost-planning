package lastnative.goap;

import java.util.List;

/**
 * Optional replacement for the hunter's first-step choice (HuntPlanner.policy, null = off, the planner decides as ever).
 * The planner offers the candidates it would consider and the policy picks one; the chosen action becomes a one-step plan.
 */
public interface Policy {
    /** How many of the planner-ranked spots stay on offer for the move actions (each with its gaits). */
    int topSpots();

    /**
     * names[i] = the planner's action name, kinds[i] = index into HuntBrain.KINDS, x[i] = that action's feature vector (HuntPlanner.x, NaN = not applicable).
     * Returns the chosen index, or -1 to keep the planner's own plan.
     */
    int choose(long tick, List<String> names, int[] kinds, double[][] x);

    /** Shadow mode: the planner keeps deciding, choose is never called; observe gets the same candidates and the index the planner's own first step matches (-1 = not among them). */
    default boolean shadow() { return false; }
    default void observe(long tick, List<String> names, int[] kinds, double[][] x, int planned) {}
}
