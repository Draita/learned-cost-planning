package lastnative.core;

/** Climb commitment: a started climb runs until it has covered MIN_RISE blocks at its real speed, and a short rise is ordinary stepping. */
public final class Climb {
    private Climb() {}

    public static final int MIN_RISE = 2;      // const: blocks; a climb must go at least this far up
    private static final double TICKS_PER_SECOND = 20.0; // const: Minecraft ticks

    /** Ticks a climb at speedPerSecond (blocks per second, Config.speed) takes to cover MIN_RISE blocks. */
    public static int commitTicks(double speedPerSecond) {
        return speedPerSecond <= 0 ? 0 : (int) Math.ceil(MIN_RISE * TICKS_PER_SECOND / speedPerSecond);
    }

    /** True while a climb in progress must not be left: it has not yet run its commit time. */
    public static boolean committed(boolean climbing, int ticks, int commit) { return climbing && ticks < commit; }

    /**
     * True when a run of climb steps is ordinary stepping instead: it rises less than MIN_RISE and both its first and last cell
     * stand on solid ground. A wall hug with no floor under its first cell is always a climb, so the body can never get stuck below it.
     */
    public static boolean ordinary(int rise, boolean firstSupported, boolean endSupported) {
        return rise < MIN_RISE && firstSupported && endSupported;
    }
}
