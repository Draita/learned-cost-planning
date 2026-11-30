package lastnative.learn;

import lastnative.goap.MoaCost;

/** What Territory and Talk ask of a learner: an uplift on an action's cost (1 = no change) and the outcome to learn from. */
public interface Advisor {
    double factor(String action, double[] x);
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
