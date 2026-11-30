package lastnative.core;

import lastnative.core.Api.Mode;

/**
 * Pose commitments. Entering a standing pose from a standing pose is held HOLD_TICKS, except a run (taken at once), a drop the
 * body cannot avoid, a hit, a strike or a step up. Entering a low pose (crawl, hurried crawl, freeze, sit, sleep) is held HOLD_TICKS
 * from entry, and no override breaks a held low pose. Leaving a crawl (either variant, or into another low pose) is held CRAWL_TICKS;
 * leaving sit or sleep is held HOLD_TICKS; leaving freeze has no hold. The crawl variants switch as one pose.
 * Climb is not held here; Climb.committed guards leaving it.
 */
public final class Posture {
    private Posture() {}

    public static final int HOLD_TICKS = 100; // const: five seconds at 20 ticks per second
    public static final int CRAWL_TICKS = 20; // const: one second at 20 ticks per second, to leave a crawl

    /** Standing ground poses: the ones a body walks in upright. Changes between them are held. */
    public static boolean standing(Mode m) {
        return switch (m) { case WALK, RUN, SNEAK -> true; default -> false; };
    }

    /** Low poses: crawl, hurried crawl, freeze, sit, sleep. */
    public static boolean low(Mode m) {
        return switch (m) { case CRAWL, HURRIED_CRAWL, FREEZE, SIT, SLEEP -> true; default -> false; };
    }

    /** Crawl variants: switching between them is not leaving the crawl. */
    public static boolean crawl(Mode m) { return m == Mode.CRAWL || m == Mode.HURRIED_CRAWL; }

    /** Ground poses for the flip count: standing and crawl variants. */
    public static boolean ground(Mode m) { return standing(m) || crawl(m); }

    /**
     * The pose taken this tick.
     * ticks: ticks since the last pose change. lowTicks: ticks since the body entered its current low pose (any change between
     * different low poses counts as leaving). climbCommitted: a started climb is still inside its commit time.
     * lowGap: the current standing pose does not fit the next cells. headroom: a taller pose is clear. override: a hit or a step up.
     */
    public static Mode next(Mode current, Mode want, int ticks, int lowTicks, boolean lowGap, boolean headroom, boolean override, boolean climbCommitted) {
        if (current == want) return want;
        if (current.climb()) return climbCommitted ? current : want;
        if (want.climb()) return want;
        if (want.height > current.height && !headroom) return current;
        if (low(current)) {
            if (crawl(current) && crawl(want)) return ticks >= CRAWL_TICKS ? want : current; // variant swap, leave-clock untouched
            if (current == Mode.FREEZE) return want; // freeze has no hold on leaving
            return lowTicks >= (crawl(current) ? CRAWL_TICKS : HOLD_TICKS) ? want : current;
        }
        // current is standing
        if (low(want)) {
            if (want == Mode.FREEZE || want == Mode.SIT || want == Mode.SLEEP) return want; // a spotted freeze or a rest is at once
            return override || lowGap || ticks >= HOLD_TICKS ? want : current; // crawl is a standing change
        }
        if (want == Mode.RUN) return want; // a run starts at once
        // walk and sneak of the same height never break the hold: only a height change may be overridden
        if (override && current.height != want.height || lowGap && want.height < current.height || ticks >= HOLD_TICKS) return want;
        return current;
    }
}
