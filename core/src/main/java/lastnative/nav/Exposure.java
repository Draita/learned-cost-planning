package lastnative.nav;

import static lastnative.core.Api.clamp;
import lastnative.core.Api.*;
import lastnative.core.Config;
import java.util.List;

/** Chance of being seen at a feet position by believed viewers. 0..1. */
public final class Exposure {
    private Exposure() {}

    public static boolean visible(WorldView w, Vec pos, double height, Vec eye, Vec look, double minDot, Config c) {
        return shown(w, pos, height, c.bodyWidth, eye, look, minDot, c) > 0;
    }

    public static double shown(WorldView w, Vec pos, double height, double width, Vec eye, Vec look, double minDot, Config c) {
        return fraction(w, pos, height, width, eye, look, minDot, c, false);
    }

    public static boolean covered(WorldView w, Vec pos, double height, Vec eye, Config c) {
        return possibleExposure(w, pos, height, eye, c) == 0;
    }

    static double possibleExposure(WorldView w, Vec pos, double height, Vec eye, Config c) {
        return fraction(w, pos, height, c.bodyWidth + c.coverWidthMargin, eye, null, 0, c, true);
    }

    private static double fraction(WorldView w, Vec pos, double height, double width, Vec eye, Vec look, double minDot, Config c, boolean verify) {
        Vec ray = pos.sub(eye);
        Vec side = new Vec(-ray.z(), 0, ray.x()).norm().mul(width / 2);
        int count = 0;
        for (double h : c.exposureSampleHeights) for (int column = -1; column <= 1; column++) {
            Vec sample = pos.add(0, height * h, 0).add(side.mul(column));
            if ((look == null || look.dot(sample.sub(eye).norm()) >= minDot)
                    && (verify ? !w.visualBlocked(eye, sample) : w.visualClear(eye, sample))) count++;
        }
        return (double) count / (3 * c.exposureSampleHeights.length); // const: left, centre, right
    }

    public static double at(WorldView w, Vec pos, double height, List<Eye> eyes, Config c) { return at(w, pos, height, eyes, c, c.exposureSampleHeights.length); }

    /** samples = 1 uses only the middle sample height (search); more uses every configured height. */
    static double at(WorldView w, Vec pos, double height, List<Eye> eyes, Config c, int samples) {
        if (eyes.isEmpty()) return 0;
        double light = c.darkVisibility + (1 - c.darkVisibility) * clamp(w.light(pos.bx(), pos.by(), pos.bz()) / c.fullLightLevel);
        double size = c.smallBodyVisibility + (1 - c.smallBodyVisibility) * clamp(height / Mode.WALK.height);
        double[] hs = samples <= 1 ? new double[] { c.exposureSampleHeights[c.exposureSampleHeights.length / 2] } : c.exposureSampleHeights;
        Vec mid = pos.add(0, height * .5, 0); // const: body centre
        double keep = 1;
        for (Eye e : eyes) {
            double d = e.pos().dist(mid);
            if (d >= c.sightRange) continue;
            double dist = 1 - (d / c.sightRange) * (d / c.sightRange);
            double cone = c.unknownLookCone;
            if (e.look().len() > 1e-6) { double t = clamp(e.look().norm().dot(mid.sub(e.pos()).norm()) + c.viewConeSlack); cone = t * t * (3 - 2 * t); } // const: smoothstep
            double base = dist * cone * light * size * e.confidence();
            if (base < .001) continue; // const: numeric cutoff
            int vis = 0;
            for (double h : hs) if (w.clear(e.pos(), pos.add(0, height * h, 0))) vis++;
            keep *= 1 - clamp(base * vis / hs.length);
        }
        return 1 - keep;
    }
}
