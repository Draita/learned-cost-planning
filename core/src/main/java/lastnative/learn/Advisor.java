package lastnative.learn;

import lastnative.goap.MoaCost;

/** What Territory and Talk ask of a learner: an uplift on an action's cost (1 = no change) and the outcome to learn from. */
public interface Advisor {
    double factor(String action, double[] x);
    /** Uplift scored at the action's own vector: pool = (kind, vector) of every candidate, and "usual" is the mean p over the pool, each at its own vector. Default: the one-vector factor. */
    default double factor(String action, double[] x, java.util.List<java.util.Map.Entry<String, double[]>> pool) { return factor(action, x); }
    void learn(String action, double[] x, boolean worked);
    /** Probability the action works here (.5 when the advisor has no estimate). */
    default double p(String action, double[] x) { return .5; }

    static Advisor of(MoaCost m) {
        return new Advisor() {
            public double factor(String action, double[] x) { return m.factor(action, x); }
            public void learn(String action, double[] x, boolean worked) { m.learn(action, x, worked); }
        };
    }
}
