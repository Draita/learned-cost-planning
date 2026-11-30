package lastnative.core;

import java.util.List;

/** Shared contract. No Minecraft types. Time is ticks (20/s); distance is blocks; intensities are 0..1. */
public interface Api {
    record Vec(double x, double y, double z) {
        public static final Vec ZERO = new Vec(0, 0, 0);
        public Vec add(Vec o) { return new Vec(x + o.x, y + o.y, z + o.z); }
        public Vec add(double a, double b, double c) { return new Vec(x + a, y + b, z + c); }
        public Vec sub(Vec o) { return new Vec(x - o.x, y - o.y, z - o.z); }
        public Vec mul(double s) { return new Vec(x * s, y * s, z * s); }
        public double dot(Vec o) { return x * o.x + y * o.y + z * o.z; }
        public double len() { return Math.sqrt(dot(this)); }
        public double dist(Vec o) { return sub(o).len(); }
        public Vec norm() { double l = len(); return l < 1e-9 ? ZERO : mul(1 / l); }
        public int bx() { return (int) Math.floor(x); }
        public int by() { return (int) Math.floor(y); }
        public int bz() { return (int) Math.floor(z); }
        /** Feet position standing in the middle of the block cell. */
        public static Vec cell(int x, int y, int z) { return new Vec(x + .5, y, z + .5); }
    }

    /** Silent modes are a hard invariant: source level is always 0 whatever the config says. */
    enum Mode {
        FREEZE(true, 2.7), SNEAK(true, 2.7), CRAWL(true, 1.4), CLIMB_SLOW(true, 2.9),
        WALK(false, 2.9), RUN(false, 2.9), CLIMB_FAST(false, 2.9), HURRIED_CRAWL(false, 1.4),
        SIT(true, 1.9), SLEEP(true, 1.4);
        public final boolean silent;
        public final double height;
        Mode(boolean silent, double height) { this.silent = silent; this.height = height; }
        public boolean climb() { return this == CLIMB_SLOW || this == CLIMB_FAST; }
        public int cells() { return (int) Math.ceil(height); }
    }

    enum Drive { CURIOSITY, EXPOSURE_AVERSION, PERSONAL_SPACE, SUSPICION, STRESS, CONFINEMENT_FEAR, AGGRESSION, FAMILIARITY,
        OBJECT_INTEREST, PREDICTABILITY, IMITATION, PAIN, INJURY_FEAR, SELF_PRESERVATION, RECOVERY }

    enum Act { OBSERVE_FROM_COVER, FOLLOW_UNSEEN, LISTEN, MONITOR_ENTRANCE, INVESTIGATE_REGION, INTERCEPT, FIND_CONCEALMENT, FREEZE,
        REPOSITION, WITHDRAW, INVESTIGATE_STRUCTURE, INVESTIGATE_OBJECT, ENTER_SHELTER, INSPECT_CONTAINER, STEAL_ITEM, MOVE_ITEM,
        INTERFERE_BED, OPEN_ENTRANCE, BREAK_OBSTRUCTION, COLLECT_MATERIAL, IMITATE, ATTACK, DISENGAGE, ESCAPE, RETREAT, REST, RECOVER,
        WAIT, WANDER, HUNT_CALL, HUNT_ROCK, HUNT_CLIMB }

    enum Activity { TRAVEL, EXPLORE, BUILD, MINE, SLEEP, STILL, RETURN_HOME, LEAVE_HOME, FIGHT, APPROACH, PURSUE, AVOID }
    enum Hypothesis { ORDINARY, HARMLESS_UNUSUAL, EXPLORING, CURIOUS, OBSERVING, PROVOKING, DECEIVING, INTERCEPTING, CONFINING, ATTACKING, UNKNOWN }
    enum Goal { NONE, STUDY, INTERCEPT, INVESTIGATE, AVOID, EXPLORE, RECOVER }

    /** Full truth about a player. Only Director and Perception may touch this; the creature brain never does. */
    /** dimension is the world key (e.g. minecraft:overworld) the player stands in; null when the source does not know it. */
    record PlayerTruth(String id, Vec pos, Vec vel, Vec look, Activity activity, boolean armed, boolean sleeping, boolean sneaking, boolean flying, Vec eye, double viewRange, String dimension) {
        public PlayerTruth(String id, Vec pos, Vec vel, Vec look, Activity activity, boolean armed, boolean sleeping, boolean sneaking, boolean flying, Vec eye, double viewRange) {
            this(id, pos, vel, look, activity, armed, sleeping, sneaking, flying, eye, viewRange, null);
        }
        public PlayerTruth(String id, Vec pos, Vec vel, Vec look, Activity activity, boolean armed, boolean sleeping, boolean sneaking, boolean flying, Vec eye) {
            this(id, pos, vel, look, activity, armed, sleeping, sneaking, flying, eye, Double.POSITIVE_INFINITY);
        }
        public double visibleRange(Config c) { return Math.min(viewRange > 0 ? viewRange : c.visibleRange, c.visibleRange); }
        public PlayerTruth(String id, Vec pos, Vec vel, Vec look, Activity activity, boolean armed, boolean sleeping, boolean sneaking, boolean flying) {
            this(id, pos, vel, look, activity, armed, sleeping, sneaking, flying, null);
        }
        public Vec eye() { return eye != null ? eye : pos.add(0, sleeping ? .3 : sneaking ? 1.27 : 1.62, 0); } // const: player pose eye heights
    }
    enum SoundType { STEP, LAND, BREAK, PLACE, DOOR, COMBAT, OTHER }
    record Sound(long id, SoundType type, Vec pos, long tick, double strength, String material, double durationTicks, String sourceId) {}
    /** Generated-structure or learned place. kind is free text; code must not branch on it. */
    record Landmark(String kind, Vec center, double radius, List<Vec> entrances) {}
    enum ThingKind { CONTAINER, BED, DOOR, ITEM, BUILD, LIGHT }
    /** Visible object. key is a block/item category name. */
    record Thing(ThingKind kind, Vec pos, String key) {}
    record BlockChange(Vec pos, String material, boolean placed, String player) {}

    // ---- what the creature itself may know ----
    record Body(Vec pos, Vec look, Vec vel, Mode mode, boolean grounded, boolean stuck, double health, double maxHealth) {
        public Vec eye() { return pos.add(0, mode.height * .88, 0); }
        public double hp() { return health / Math.max(1, maxHealth); }
    }
    /** pos is already noisy; watchingMe is an estimate, not ground truth. */
    record Seen(String player, Vec pos, Vec vel, Vec look, double confidence, double watchingMe, boolean armed, boolean sleeping, Activity activity) {}
    /** Source metadata is valid only when hasSourceMetadata; old constructor sets it false (no tick/ID zero leaks). */
    record Heard(SoundType type, Vec center, double uncertainty, double intensity, String sourceId, long sourceTick, long eventId,
                 boolean hasSourceMetadata) {
        public Heard(SoundType type, Vec center, double uncertainty, double intensity) {
            this(type, center, uncertainty, intensity, null, 0L, 0L, false);
        }
    }
    record Visibility(String player, double shown, boolean onScreen, boolean staredAt, double range, Vec viewerEye, Vec viewerLook,
                      Vec viewerFeet, Vec viewerVelocity) {
        public Visibility(String player, double shown, boolean onScreen, boolean staredAt, double range, Vec viewerEye, Vec viewerLook) {
            this(player, shown, onScreen, staredAt, range, viewerEye, viewerLook, null, Vec.ZERO);
        }
        @Override public String toString() {
            return player + "[shown=" + shown + ", onScreen=" + onScreen + ", staredAt=" + staredAt + ", range=" + range + "]";
        }
    }
    record HuntSight(String player, Seen sighting, String reason) {}
    record Percept(long tick, Body body, List<Seen> seen, List<Heard> heard, List<BlockChange> changes, List<Thing> things,
                   double damage, String attacker, double ambient, boolean exposed, boolean staredAt, List<Visibility> visibility,
                   List<HuntSight> huntSight) {
        public Percept(long tick, Body body, List<Seen> seen, List<Heard> heard, List<BlockChange> changes, List<Thing> things,
                       double damage, String attacker, double ambient, boolean exposed, boolean staredAt, List<Visibility> visibility) {
            this(tick, body, seen, heard, changes, things, damage, attacker, ambient, exposed, staredAt, visibility, null);
        }
        public Percept(long tick, Body body, List<Seen> seen, List<Heard> heard, List<BlockChange> changes, List<Thing> things,
                       double damage, String attacker, double ambient, boolean exposed, boolean staredAt) {
            this(tick, body, seen, heard, changes, things, damage, attacker, ambient, exposed, staredAt, null);
        }
        public Percept(long tick, Body body, List<Seen> seen, List<Heard> heard, List<BlockChange> changes, List<Thing> things,
                       double damage, String attacker, double ambient) {
            this(tick, body, seen, heard, changes, things, damage, attacker, ambient, false, false, null);
        }
    }
    /** Believed viewer used for exposure estimates. */
    record Eye(Vec pos, Vec look, double confidence) {}

    /** Coarse director hint: region, never a track. */
    /** legId 0 = ordinary untracked hint. Non-zero IDs belong to a Director scheme leg. */
    record Objective(Goal goal, String player, Vec center, double radius, double confidence, double risk, double trapRisk,
                     double baitSuspicion, long expiry, long legId) {
        public Objective(Goal goal, String player, Vec center, double radius, double confidence, double risk, double trapRisk,
                         double baitSuspicion, long expiry) {
            this(goal, player, center, radius, confidence, risk, trapRisk, baitSuspicion, expiry, 0L);
        }
    }

    record Step(Vec pos, Mode mode) {}
    record Path(List<Step> steps, double cost, double exposure, double noise, boolean complete) {
        public static final Path EMPTY = new Path(List.of(), 1e9, 1, 0, false);
    }
    /** severity 0 open .. 1 sealed. truncated = flood hit its budget, i.e. effectively open. */
    record Space(int volume, int exits, double severity, boolean truncated) {}
    record Escape(Path path, List<Vec> breaks, double cost, boolean possible) {}

    /** Everything the body is asked to do. breaks = blocks to break in order (server validates each). thing may be null. */
    record Intent(Act act, Vec target, List<Step> path, Mode mode, Vec lookAt, List<Vec> breaks, Thing thing, String targetPlayer, String reason) {}
    /** Discrete feedback shared by director, memory and recorder. */
    enum EventKind { SIGHTED, CLOSE_CONFRONTATION, PURSUED, HURT, ATTACKED, CONFINED, ESCAPED, ESCAPE_FAILED, INVESTIGATED, INTERFERED, BAITED, RECOVERED, OBSERVED_PLAYER, DIED }
    record Event(EventKind kind, long tick, Vec pos, String player, double magnitude) {}

    /** Bounded world access, loaded terrain only. Unloaded cells report solid=true. Main-thread only in Minecraft. */
    interface WorldView {
        default boolean loaded(int x, int z) { return true; }
        default boolean traversable(int x, int z) { return loaded(x, z); }
        /** Changes to terrain or chunk availability invalidate cover scans. */
        default long coverRevision() { return 0; }
        int COVER = 0, DIRECT = 1, UNKNOWN = 2;   // sky state: block above, open sky, chunk not loaded
        default int sky(int x, int y, int z) { return UNKNOWN; }
        boolean solid(int x, int y, int z);
        boolean opaque(int x, int y, int z);
        /** Seconds to break at rate 1; negative = impossible or forbidden. 0 for non-solid. */
        double breakSeconds(int x, int y, int z);
        int light(int x, int y, int z);
        boolean liquid(int x, int y, int z);
        default boolean climbable(int x, int y, int z) { return false; }   // ladder, vine, scaffolding
        default int door(int x, int y, int z) { return 0; }   // 0 none, 1 manual, 2 redstone-only, 3 open
        default boolean glass(int x, int y, int z) { return false; }
        /** Leaves: block sight but are no roof (a player under a tree is not indoors). */
        default boolean leaves(int x, int y, int z) { return false; }
        /** Placeable block items carried, counted from serialized stacks. */
        default int placeable(List<String> stacks) { return 0; }
        boolean hazard(int x, int y, int z);
        /** Acoustic absorption of the block 0..1. */
        double absorb(int x, int y, int z);
        /** Footstep loudness multiplier of the block at the cell, about 0.3 (wool/moss) .. 1.2 (gravel/metal). */
        double loudness(int x, int y, int z);
        /** Ambient masking 0..1 (rain, water, mining). */
        double ambient(Vec p);
        default boolean solid(Vec p) { return solid(p.bx(), p.by(), p.bz()); }
        /** Line of sight: voxel DDA over the cells between a and b (start and end cells excluded); blocked by any opaque cell. */
        default boolean visualClear(Vec a, Vec b) { return clear(a, b); }
        /** A known blocker on this ray. Missing terrain cannot count as a blocker. */
        default boolean visualBlocked(Vec a, Vec b) {
            return trace(a, b, true) == -1;
        }

        default boolean clear(Vec a, Vec b) { return trace(a, b, false) == 1; }

        /** 1 = clear, 0 = unknown, -1 = blocked. */
        private int trace(Vec a, Vec b, boolean checkLoaded) {
            int x = a.bx(), y = a.by(), z = a.bz(), ex = b.bx(), ey = b.by(), ez = b.bz();
            if (checkLoaded && (!loaded(x, z) || !loaded(ex, ez))) return 0;
            double dx = b.x() - a.x(), dy = b.y() - a.y(), dz = b.z() - a.z();
            int sx = dx > 0 ? 1 : -1, sy = dy > 0 ? 1 : -1, sz = dz > 0 ? 1 : -1;
            double inf = Double.POSITIVE_INFINITY;
            double tx = dx == 0 ? inf : (dx > 0 ? x + 1 - a.x() : a.x() - x) / Math.abs(dx), ddx = dx == 0 ? inf : 1 / Math.abs(dx);
            double ty = dy == 0 ? inf : (dy > 0 ? y + 1 - a.y() : a.y() - y) / Math.abs(dy), ddy = dy == 0 ? inf : 1 / Math.abs(dy);
            double tz = dz == 0 ? inf : (dz > 0 ? z + 1 - a.z() : a.z() - z) / Math.abs(dz), ddz = dz == 0 ? inf : 1 / Math.abs(dz);
            for (int n = 0; n < 1024 && Math.min(tx, Math.min(ty, tz)) <= 1; n++) { // const: DDA step bound
                if (tx <= ty && tx <= tz) { x += sx; tx += ddx; } else if (ty <= tz) { y += sy; ty += ddy; } else { z += sz; tz += ddz; }
                if (checkLoaded && !loaded(x, z)) return 0;
                if (x == ex && y == ey && z == ez) return 1;
                if (opaque(x, y, z)) return -1;
            }
            return 1;
        }
    }

    static double clamp(double v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
    static double clamp(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }
}
