package lastnative.sim;

import lastnative.core.*;
import lastnative.core.Api.*;
import lastnative.nav.Acoustics;
import lastnative.sim.SimWorld.*;
import java.util.*;

/** Scripted, seeded player. Small state machines; knows the creature only through sight and hearing it could really have. */
public class SimPlayer {
    public enum Strategy { EXPLORER, BUILDER, UNPREDICTABLE, OBSERVER, AGGRESSIVE, PROVOCATEUR, TRAP_BUILDER, DEFENSIVE, ESCAPER, SEEKER, BACK_TURNED }
    public interface Env {
        SimWorld world(); Config cfg(); long tick();
        Vec creatureEye(); Vec creaturePos(); boolean creatureAlive();
        void sound(Sound s); void change(BlockChange b); void hurtCreature(double d, String by);
        boolean creatureInside(Box b);
        /** True when this player could see the creature right now. */
        boolean sees(SimPlayer p);
        boolean heard(SimPlayer p);
        long nextSoundId();
    }

    public final String id; public final Strategy st; public final Random r;
    public Vec pos, look = new Vec(1, 0, 1).norm(); public Vec vel = Vec.ZERO;
    public Activity activity = Activity.EXPLORE; public boolean armed, sleeping, sneaking, flying;
    public double health;
    double fixedViewRange;
    public Vec home, work, post, roam; public Box trapBox, shelterBox; public List<int[]> closers = List.of(); public Mat closeMat = Mat.WOOD;
    public int[] door; public long sleepAt = Long.MAX_VALUE, wakeAt = Long.MAX_VALUE, leaveAt = -1, redirectAt = Long.MAX_VALUE; public Vec redirect;
    public final ArrayDeque<int[]> queue = new ArrayDeque<>(); // BUILDER placements: x,y,z,matOrdinal(-1 = break)
    public boolean follow, closed, doorShut, standOnRoof;
    Vec wp; long nextAct, cd, seenAt = -1_000_000; double stride; int phase; long phaseAt;
    Vec lastKnown, heading = new Vec(1, 0, 0);

    final SimCfg cfg; final Map<String, Double> kc = new HashMap<>();
    /** player.<STRATEGY>.key, falling back to player.common.key. */
    double k(String n) { return kc.computeIfAbsent(n, x -> cfg.has("player." + st + "." + x) ? cfg.num("player." + st + "." + x) : cfg.num("player.common." + x)); }
    public SimPlayer(SimCfg cfg, String id, Strategy st, Vec pos, long seed) {
        this.cfg = cfg; this.id = id; this.st = st; this.pos = pos; this.r = new Random(seed); armed = cfg.get("player." + st + ".armed").getAsBoolean(); health = k("health");
    }

    public PlayerTruth truth() {
        PlayerTruth p = new PlayerTruth(id, pos, vel, look, sleeping ? Activity.SLEEP : activity, armed, sleeping, sneaking, flying, null, Double.POSITIVE_INFINITY, "minecraft:overworld");
        return fixedViewRange > 0 ? new PlayerTruth(id, pos, vel, look, activity, armed, sleeping, sneaking, flying, p.eye(), fixedViewRange, "minecraft:overworld") : p;
    }
    public Vec eye() { return truth().eye(); }
    public void hurt(double d, long tick) { health -= d; }

    boolean canWalk(double x, double z, Env e) { return !Double.isNaN(e.world().ground(x, z, pos.y() + k("stepUp"))); }
    /** Move toward t at speed (blocks/s); false if blocked. */
    boolean walk(Vec t, double speed, Env e) {
        double dx = t.x() - pos.x(), dz = t.z() - pos.z(), d = Math.hypot(dx, dz);
        if (d < k("arriveDist")) { vel = Vec.ZERO; return true; }
        double mv = Math.min(speed * SimBody.DT, d), nx = pos.x() + dx / d * mv, nz = pos.z() + dz / d * mv;
        double g = e.world().ground(nx, nz, pos.y() + k("stepUp"));
        if (Double.isNaN(g)) { vel = Vec.ZERO; return false; }
        Vec np = new Vec(nx, g, nz); vel = np.sub(pos).mul(1 / SimBody.DT); pos = np; look = new Vec(dx / d, 0, dz / d);
        stride += mv;
        if (stride > k("stepStride")) {
            stride = 0; Mode m = sneaking ? Mode.SNEAK : speed > k("runThreshold") ? Mode.RUN : Mode.WALK;
            double s = Acoustics.source(m, speed, e.world().loudness(pos.bx(), pos.by(), pos.bz()), e.cfg());
            if (s > 0) e.sound(new Sound(e.nextSoundId(), SoundType.STEP, pos, e.tick(), s, e.world().mat(pos.bx(), pos.by() - 1, pos.bz()).name(), k("stepSoundTicks"), id));
        }
        return true;
    }
    void face(Vec t) { Vec l = t.sub(pos); l = new Vec(l.x(), 0, l.z()); if (l.len() > k("arriveDist")) look = l.norm(); }
    void roamTo(double radius, double speed, Env e) {
        if (wp == null || pos.dist(wp) < k("waypointArrive")) { double a = r.nextDouble() * 2 * Math.PI, d = k("roamMin") + r.nextDouble() * radius; Vec o = roam != null ? roam : pos; wp = new Vec(clampX(o.x() + Math.cos(a) * d, e), pos.y(), clampX(o.z() + Math.sin(a) * d, e)); }
        if (!walk(wp, speed, e)) wp = null;
    }
    double clampX(double v, Env e) { return Math.max(k("margin"), Math.min(e.world().sx - k("margin"), v)); }
    void fight(Env e, long tick) {
        if (tick < cd || !e.creatureAlive()) return;
        Vec c = e.creaturePos().add(0, k("targetHeight"), 0);
        if (eye().dist(c) <= e.cfg().reach && e.world().clear(eye(), c)) {
            cd = tick + (long) k("hitCooldown"); e.hurtCreature(k("hitDamage"), id);
            e.sound(new Sound(e.nextSoundId(), SoundType.COMBAT, pos, tick, k("hitSound"), "combat", k("combatSoundTicks"), id));
        }
    }
    void place(Env e, long tick) {
        int[] q = queue.poll(); if (q == null) return;
        Mat m = q[3] < 0 ? Mat.AIR : Mat.values()[q[3]]; // const: queue entry = x,y,z,material ordinal (-1 breaks)
        e.world().set(q[0], q[1], q[2], m);
        e.change(new BlockChange(Vec.cell(q[0], q[1], q[2]), m.name(), q[3] >= 0, id)); // const: queue entry = x,y,z,material ordinal (-1 breaks)
        e.sound(new Sound(e.nextSoundId(), q[3] >= 0 ? SoundType.PLACE : SoundType.BREAK, Vec.cell(q[0], q[1], q[2]), tick, k("placeSound"), m.name(), k("placeSoundTicks"), id)); // const: queue index
    }
    void shut(Env e, long tick) { for (int[] q : closers) { e.world().set(q[0], q[1], q[2], closeMat); e.change(new BlockChange(Vec.cell(q[0], q[1], q[2]), closeMat.name(), true, id)); } e.sound(new Sound(e.nextSoundId(), SoundType.DOOR, pos, tick, k("doorSound"), "WOOD", k("doorSoundTicks"), id)); closed = true; }

    /**
     * A hunter. Counts first, then sweeps its head while patrolling the whole map; runs to wherever it saw or heard
     * the creature and walks round that place looking behind things.
     */
    void seek(Env e, long t, boolean sees, boolean heard, Vec cp) {
        if (t < k("countTicks")) { activity = Activity.STILL; vel = Vec.ZERO; return; }
        if (sees) lastKnown = cp;
        else if (heard && r.nextInt((int) k("hearEvery")) == 0) {
            lastKnown = cp.add((r.nextDouble() - .5) * k("hearError"), 0, (r.nextDouble() - .5) * k("hearError")); // const: centred jitter
            seenAt = t; wp = null;
        }
        boolean hunting = lastKnown != null && t - seenAt < k("memoryTicks");
        activity = hunting ? Activity.PURSUE : Activity.EXPLORE;
        if (wp == null || Math.hypot(wp.x() - pos.x(), wp.z() - pos.z()) < k("waypointArrive") || t >= phaseAt) {
            if (hunting) {
                // first straight to the place, then round it
                double a = r.nextDouble() * 2 * Math.PI, d = pos.dist(lastKnown) < k("searchRadius") ? 2 + r.nextDouble() * k("searchRadius") : 0; // const: step past the spot
                wp = new Vec(clampX(lastKnown.x() + Math.cos(a) * d, e), pos.y(), clampX(lastKnown.z() + Math.sin(a) * d, e));
            } else wp = new Vec(clampX(r.nextDouble() * e.world().sx, e), pos.y(), clampX(r.nextDouble() * e.world().sz, e));
            phaseAt = t + (long) k("giveUpTicks");
        }
        if (sees) { wp = new Vec(cp.x(), pos.y(), cp.z()); }
        Vec to = new Vec(wp.x() - pos.x(), 0, wp.z() - pos.z()).norm();
        double speed = hunting ? k("runSpeed") : k("speed");
        // slide along whatever is in the way before giving up on the waypoint
        boolean moved = false;
        for (double turn : new double[]{0, .8, -.8, 1.6, -1.6}) { // const: radians off the direct line
            Vec d = new Vec(to.x() * Math.cos(turn) - to.z() * Math.sin(turn), 0, to.x() * Math.sin(turn) + to.z() * Math.cos(turn));
            Vec before = pos;
            if (walk(pos.add(d.mul(2)), speed, e) && pos.dist(before) > 0) { moved = true; heading = d; break; }
        }
        if (!moved) wp = null;
        if (sees) { face(cp); return; }
        double sweep = Math.sin(t * k("sweepRate")) * k("sweepAngle");
        look = new Vec(heading.x() * Math.cos(sweep) - heading.z() * Math.sin(sweep), 0, heading.x() * Math.sin(sweep) + heading.z() * Math.cos(sweep));
    }

    public void update(Env e) {
        long t = e.tick();
        if (health <= 0) { activity = Activity.STILL; vel = Vec.ZERO; return; }
        boolean sees = e.creatureAlive() && e.sees(this), heard = e.heard(this);
        if (sees) seenAt = t;
        Vec cp = e.creaturePos(); double cd2 = pos.dist(cp);
        sneaking = false; flying = false;
        if (sleeping) { if (t >= wakeAt || heard && r.nextInt((int) k("wakeHearEvery")) == 0) { sleeping = false; activity = Activity.STILL; } vel = Vec.ZERO; return; }
        if (redirect != null && t >= redirectAt) { roam = redirect; wp = null; work = redirect; redirect = null; }
        switch (st) {
            case SEEKER -> seek(e, t, sees, heard, cp);
            case BACK_TURNED -> { activity = Activity.MINE; vel = Vec.ZERO; Vec away = new Vec(pos.x() - cp.x(), 0, pos.z() - cp.z()); if (away.len() > k("arriveDist")) look = away.norm(); }
            case EXPLORER -> { activity = Activity.EXPLORE; roamTo(k("radius"), k("speed"), e); }
            case UNPREDICTABLE -> {
                activity = Activity.EXPLORE; if (r.nextInt((int) k("turnEvery")) == 0) wp = null; if (r.nextInt((int) k("toggleEvery")) == 0) phase ^= 1;
                if (r.nextInt((int) k("sneakEvery")) == 0) { sneaking = true; } roamTo(k("radius"), phase == 1 ? k("runSpeed") : sneaking ? k("sneakSpeed") : k("speed"), e);
                if (r.nextInt((int) k("lookEvery")) == 0) face(pos.add(r.nextDouble() - .5, 0, r.nextDouble() - .5)); // const: centred jitter
            }
            case BUILDER -> {
                activity = Activity.BUILD;
                if (!queue.isEmpty()) { if (t % (long) k("placeEvery") == 0) place(e, t); face(pos.add(look)); }
                else if (home != null && work != null) {
                    Vec tg = phase == 0 ? work : home;
                    if (leaveAt > t) { vel = Vec.ZERO; }
                    else if (walk(tg, k("speed"), e) && pos.dist(tg) < k("arriveDist2")) { phase ^= 1; leaveAt = t + (long) k("pauseMin") + r.nextInt((int) k("pauseRange")); activity = phase == 1 ? Activity.MINE : Activity.RETURN_HOME; }
                    else activity = phase == 0 ? Activity.TRAVEL : Activity.RETURN_HOME;
                } else roamTo(k("roamRadius"), k("roamSpeed"), e);
            }
            case OBSERVER -> {
                activity = Activity.STILL;
                if (follow && e.creatureAlive() && cd2 < k("followRange")) { activity = Activity.PURSUE; if (cd2 > k("followMin")) walk(cp, k("speed"), e); face(cp); }
                else if (sees || heard && t - seenAt < k("lingerTicks")) face(cp); else if (t % (long) k("spinPeriod") == 0) face(pos.add(Math.cos(t * k("spinRate")), 0, Math.sin(t * k("spinRate"))));
                if (!follow && r.nextInt((int) k("wanderEvery")) == 0) { wp = null; roamTo(k("wanderRadius"), k("wanderSpeed"), e); }
            }
            case AGGRESSIVE -> {
                if (e.creatureAlive() && (sees || t - seenAt < k("memoryTicks") && cd2 < k("memoryRange"))) { activity = Activity.FIGHT; if (cd2 > k("closeDist")) walk(cp, k("speed"), e); face(cp); fight(e, t); }
                else { activity = Activity.EXPLORE; roamTo(k("radius"), k("roamSpeed"), e); }
            }
            case PROVOCATEUR -> {
                activity = Activity.APPROACH;
                if (e.creatureAlive() && (sees || t - seenAt < k("memoryTicks"))) {
                    face(cp);
                    if (cd2 > k("farDist")) walk(cp, k("approachSpeed"), e); else if (cd2 < k("nearDist")) walk(pos.add(pos.sub(cp).norm().mul(k("backoffStep"))), k("backoffSpeed"), e);
                    if (sees && t >= cd && cd2 < k("throwRange")) { cd = t + (long) k("throwEvery"); e.hurtCreature(k("throwDamage"), id); e.sound(new Sound(e.nextSoundId(), SoundType.COMBAT, pos, t, k("throwSound"), "throw", k("placeSoundTicks"), id)); }
                } else roamTo(k("radius"), k("roamSpeed"), e);
            }
            case TRAP_BUILDER -> {
                activity = Activity.STILL;
                if (post != null && pos.dist(post) > k("arriveDist2") && !closed) walk(post, k("speed"), e);
                else if (e.creatureAlive()) face(cp);
                if (!closed && trapBox != null && e.creatureInside(trapBox)) { if (++phase > k("closeAfterTicks")) shut(e, t); } else if (!closed) phase = 0;
            }
            case DEFENSIVE -> {
                if (standOnRoof) { activity = Activity.STILL; return; }
                boolean threat = e.creatureAlive() && (sees || cd2 < k("threatRange"));
                if (threat && cd2 < k("fightDist")) { activity = Activity.FIGHT; face(cp); fight(e, t); }
                else if (threat && home != null) {
                    activity = Activity.RETURN_HOME; walk(home, k("fleeSpeed"), e);
                    if (!doorShut && shelterBox != null && shelterBox.has(pos) && !closers.isEmpty()) { shut(e, t); doorShut = true; }
                } else if (home != null && t >= sleepAt && shelterBox != null && shelterBox.has(pos)) { sleeping = true; activity = Activity.SLEEP; }
                else if (home != null && t >= sleepAt) { activity = Activity.RETURN_HOME; walk(home, k("homeSpeed"), e); }
                else { activity = Activity.EXPLORE; roamTo(k("radius"), k("roamSpeed"), e); }
            }
            case ESCAPER -> {
                if (e.creatureAlive() && cd2 < k("sightRange")) { activity = Activity.TRAVEL; Vec away = pos.add(pos.sub(cp).norm().mul(k("stepAhead"))); if (!walk(away, k("speed"), e)) { wp = null; roamTo(k("radius"), k("speed"), e); } }
                else { activity = Activity.STILL; vel = Vec.ZERO; }
            }
        }
    }
}
