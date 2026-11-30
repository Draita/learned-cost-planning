package lastnative.echo;

import java.util.List;

/**
 * Fallback materialise spot ranking for open ground, where no spot is out of every player's sight. A spot is fair when no player
 * can see it: occluded (terrain, blocks), or behind the player's view (more than BEHIND degrees off the look direction) at 24..48.
 * Never inside the view cone, never closer than MIN. Darker and nearer 36 blocks ranks higher.
 */
public final class SpotChooser {
    public static final double MIN = 24, MAX = 48, NEAR_VIEW = 32, BEHIND = 100, IDEAL = 36;

    public record Viewer(double x, double y, double z, double lx, double ly, double lz) {}
    /** light 0..15 (block/sky as the world reports); occluded: no clear line from any viewer's eye to the spot. */
    public record Candidate(double x, double y, double z, int light, boolean occluded) {}

    private SpotChooser() {}

    static double angle(Viewer v, Candidate c) {
        double dx = c.x() - v.x(), dy = c.y() - v.y(), dz = c.z() - v.z();
        double d = Math.sqrt(dx * dx + dy * dy + dz * dz), l = Math.sqrt(v.lx() * v.lx() + v.ly() * v.ly() + v.lz() * v.lz());
        if (d < 1e-9 || l < 1e-9) return 180;
        return Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, (dx * v.lx() + dy * v.ly() + dz * v.lz()) / (d * l)))));
    }

    /** Fair for every viewer? occluded is read from the candidate (the caller tests it against all viewers). */
    public static boolean fair(Candidate c, List<Viewer> viewers) {
        for (Viewer v : viewers) {
            double d = Math.hypot(c.x() - v.x(), c.z() - v.z());
            if (d < MIN) return false;
            if (c.occluded()) continue;
            if (d > MAX || angle(v, c) <= BEHIND) return false;
        }
        return true;
    }

    /** Higher is better; -inf when unfair. */
    public static double score(Candidate c, List<Viewer> viewers) {
        if (!fair(c, viewers)) return Double.NEGATIVE_INFINITY;
        double nearest = Double.MAX_VALUE;
        for (Viewer v : viewers) nearest = Math.min(nearest, Math.hypot(c.x() - v.x(), c.z() - v.z()));
        return -c.light() - Math.abs(nearest - IDEAL) / 4 + (c.occluded() ? 2 : 0);
    }

    /** Index of the best fair candidate, -1 when none. */
    public static int best(List<Candidate> cs, List<Viewer> viewers) {
        int at = -1;
        double top = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < cs.size(); i++) {
            double s = score(cs.get(i), viewers);
            if (s > top) { top = s; at = i; }
        }
        return at;
    }
}
