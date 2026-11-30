package lastnative.nav;

import static lastnative.core.Api.clamp;
import lastnative.core.Api.*;
import lastnative.core.Config;
import java.util.List;

/** Cheap propagation estimate, not calibrated physics. Levels are dimensionless. */
public final class Acoustics {
    private Acoustics() {}

    /** Locomotion source level. Hard zero for silent modes. speed is reserved (cadence is already in Config.noise). */
    public static double source(Mode m, double speed, double surfaceLoudness, Config c) {
        return m.silent ? 0 : clamp(c.noise(m) * surfaceLoudness);
    }

    public static double received(WorldView w, Vec src, double strength, Vec listener, Config c) { return received(w, src, strength, listener, c, true); }

    /** detours = false skips the bent-path estimate (used inside route search). */
    static double received(WorldView w, Vec src, double strength, Vec listener, Config c, boolean detours) {
        if (strength <= 0) return 0;
        Vec a = src.add(0, 1, 0);
        double d = a.dist(listener), direct = occlusion(w, a, listener, c);
        double best = att(strength, d, c) * Math.exp(-c.occlusionGain * c.occlusion * direct);
        if (detours && direct > 0) best = Math.max(best, detour(w, a, listener, strength, c));
        return clamp(best * (1 - c.masking * clamp(w.ambient(listener))));
    }

    /** Probability-like 0..1 that some listener hears it. */
    public static double risk(WorldView w, Vec src, double strength, List<Eye> listeners, Config c) { return risk(w, src, strength, listeners, c, true); }

    static double risk(WorldView w, Vec src, double strength, List<Eye> listeners, Config c, boolean detours) {
        if (strength <= 0) return 0;
        double keep = 1;
        for (Eye e : listeners) {
            double r = received(w, src, strength, e.pos(), c, detours) * e.confidence();
            keep *= 1 - clamp((r / c.hearThreshold - c.audibleOffset) / c.audibleSpan);
        }
        return 1 - keep;
    }

    private static double att(double s, double d, Config c) { return s / (1 + c.attenuation * Math.pow(d, c.attenuationExponent)); }

    /** Sum of absorption of solid samples along the ray (at most 48 samples). */
    private static double occlusion(WorldView w, Vec a, Vec b, Config c) {
        int n = (int) Math.min(c.occlusionSamples, Math.ceil(a.dist(b))); double sum = 0;
        for (int i = 1; i < n; i++) {
            Vec p = a.add(b.sub(a).mul((double) i / n));
            if (w.solid(p)) sum += w.absorb(p.bx(), p.by(), p.bz());
        }
        return sum;
    }

    /** One 2-hop bend through the best of 4 midpoints, with a diffraction penalty. */
    private static double detour(WorldView w, Vec a, Vec b, double s, Config c) {
        Vec h = new Vec(b.x() - a.x(), 0, b.z() - a.z()).norm(), perp = new Vec(-h.z(), 0, h.x()), mid = a.add(b).mul(.5);
        Vec[] cands = { mid.add(perp.mul(c.detourSide)), mid.add(perp.mul(-c.detourSide)), mid.add(0, c.detourUp, 0), mid.add(perp.mul(c.detourWide)) };
        double best = 0;
        for (Vec m : cands) {
            if (w.solid(m)) continue;
            double o = occlusion(w, a, m, c) + occlusion(w, m, b, c);
            best = Math.max(best, c.diffractionLoss * att(s, a.dist(m) + m.dist(b), c) * Math.exp(-c.occlusionGain * c.occlusion * o));
        }
        return best;
    }
}
