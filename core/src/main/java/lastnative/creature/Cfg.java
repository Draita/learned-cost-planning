package lastnative.creature;

import lastnative.core.Config;
import java.util.Map;

/** Typed access to the creature's tunable tables in config/*.json. A missing key is a hard error, never a silent default. */
final class Cfg {
    private Cfg() {}
    static double get(Map<String, Double> m, String key) {
        Double v = m.get(key);
        if (v == null) throw new IllegalStateException("missing config key " + key);
        return v;
    }
    /** Action utility weights and thresholds (dimensionless). */
    static double kw(Config c, String k) { return get(c.actionWeights, k); }
    /** Action distances in blocks. */
    static double kr(Config c, String k) { return get(c.actionRanges, k); }
    /** Action durations in ticks. */
    static double kt(Config c, String k) { return get(c.actionTimes, k); }
    /** Drive dynamics coefficients. */
    static double kd(Config c, String k) { return get(c.driveCoefficients, k); }
    static double kp(Config c, String k) { return get(c.perceptionWeights, k); }
    static double ka(Config c, String k) { return get(c.perceptionAngles, k); }
    static double km(Config c, String k) { return get(c.memoryWeights, k); }
    static double kl(Config c, String k) { return get(c.memoryLimits, k); }
    static double kc(Config c, String k) { return get(c.confinementParams, k); }
    static double kg(Config c, String k) { return get(c.aggressionParams, k); }
    static double ki(Config c, String k) { return get(c.interactionCooldowns, k); }
    static double kf(Config c, String k) { return get(c.cacheTicks, k); }
}
