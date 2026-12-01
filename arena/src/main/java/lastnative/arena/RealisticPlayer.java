package lastnative.arena;

import com.google.gson.Gson;
import java.nio.file.*;
import java.util.*;
import lastnative.core.Api.Vec;

/**
 * Opt-in human limits for the Arena player (-Darena.realisticPlayer=true or arena key realisticPlayer; off = no instance, behaviour unchanged).
 * Perception: view cone fovDeg + line of sight, hearing only of moving non-silent or swinging Echoes, heard positions carry a held bias,
 * a lognormal reaction delay before a new stimulus is noticed, memory of unseen Echoes fades (exponential). Body: turn rate cap, aim error
 * from the target's angular size and speed, click timing jitter. Mind: decision delay after a fact change, replan jitter, rare slips.
 * Own Random seeded from the round seed and the player id, so the main streams are untouched and runs stay deterministic.
 * All numbers live in configs/arena/realistic_player.json.
 */
final class RealisticPlayer {
    static final class Params {
        double reactionMs = 250, reactionSdMs = 60, decisionMs = 100, decisionSdMs = 40, fovDeg = 110, sightRange = 64, darkSightRange = 12, hearRange = 12, feelRange = 1.5,
            hearErrBase = 1, hearErrPerBlock = .15, turnRateDegPerSec = 360, aimBaseSdDeg = 2.5, aimSpeedSdPerDegPerSec = .04, aimHalfWidth = .3, clickMs = 80, clickSdMs = 40,
            memoryMeanTicks = 100, mistakeP = .05, microMistakeP = .05;
        int reacquireTicks = 20, planJitterTicks = 6, microJitterTicks = 3, hearBiasHoldTicks = 20;
    }

    static final String FILE = "configs/arena/realistic_player.json";
    private static Params cached;

    static synchronized Params params() {
        if (cached == null) {
            Path f = Path.of(System.getProperty("arena.realisticPlayerConfig", FILE));
            try { cached = new Gson().fromJson(Files.readString(f), Params.class); }
            catch (Exception e) { throw new IllegalStateException("realistic player config " + f.toAbsolutePath() + " unreadable", e); }
        }
        return cached;
    }

    static boolean on(ArenaConfig c) { return c.realisticPlayer || Boolean.getBoolean("arena.realisticPlayer"); }

    /** Per-Echo perceptual state. */
    private static final class Rx {
        long lastRaw = Long.MIN_VALUE / 4, reactAt, forgetAt = Long.MAX_VALUE, biasAt = Long.MIN_VALUE / 4, windStart = -1, windSeenAt;
        boolean aware, seen, heard;
        Vec lastPos, vel = Vec.ZERO;
        double bx, bz;
    }

    final Params P;
    final Random rng;
    final Player p;
    private final Map<Echo, Rx> rx = new IdentityHashMap<>();
    private long senseAt = Long.MIN_VALUE, pendingAt = -1;
    private Player.Sense last;
    private double clickExtra;

    RealisticPlayer(Player p) { this(p, params()); }

    RealisticPlayer(Player p, Params P) {
        this.p = p; this.P = P;
        rng = new Random(p.a.c.seed * 0x9E3779B97F4A7C15L ^ (0x5EA115EL + 1_000_003L * p.a.round) ^ p.uid.getLeastSignificantBits());
        clickExtra = ticks(P.clickMs, P.clickSdMs);
    }

    /** Lognormal sample with the given mean / sd (ms), in whole ticks. */
    long ticks(double meanMs, double sdMs) {
        if (meanMs <= 0) return 0;
        double s2 = Math.log(1 + sdMs * sdMs / (meanMs * meanMs)), mu = Math.log(meanMs) - s2 / 2;
        return Math.round(Math.exp(mu + Math.sqrt(s2) * rng.nextGaussian()) / 50);
    }

    /** The Sense of tick t (computed once per tick; later calls in the same tick get the cached one). */
    Player.Sense sense(long t) {
        if (t == senseAt && last != null) return last;
        senseAt = t;
        Vec eye = p.truth().eye(), lk = p.look();
        double cone = Math.cos(Math.toRadians(P.fovDeg / 2));
        List<Echo> vis = new ArrayList<>(), near = new ArrayList<>();
        double nearest = 1e9, sx = 0, sz = 0; int n = 0;
        for (Echo e : p.a.echoes) {
            Rx r = rx.computeIfAbsent(e, k -> new Rx());
            if (r.lastPos != null) r.vel = e.pos.sub(r.lastPos);
            boolean moved = r.lastPos != null && Echo.flat(e.pos, r.lastPos) > .02;
            r.lastPos = e.pos;
            if (e.hp <= 0) { r.aware = r.seen = r.heard = false; continue; }
            double d = Echo.flat(e.pos, p.pos);
            Vec to = new Vec(e.pos.x() - p.pos.x(), 0, e.pos.z() - p.pos.z()).norm();
            boolean see = d <= (p.a.room.isDark(e.pos) ? P.darkSightRange : P.sightRange) && lk.dot(to) >= cone && p.a.room.visualClear(eye, e.body().eye());
            boolean loud = moved && (e.issued == null || !e.issued.mode().silent) || e.windup > 0;
            boolean hear = !see && (d <= P.feelRange || d <= P.hearRange && loud);
            if (see || hear) {
                if (t - r.lastRaw > P.reacquireTicks) { r.reactAt = t + ticks(P.reactionMs, P.reactionSdMs); r.aware = false; } // a new stimulus
                r.lastRaw = t;
                if (t >= r.reactAt) r.aware = true;
            }
            boolean was = r.seen || r.heard;
            r.seen = see && r.aware; r.heard = hear && r.aware;
            if (r.seen || r.heard) r.forgetAt = Long.MAX_VALUE;
            else if (was && r.forgetAt == Long.MAX_VALUE) r.forgetAt = t + 1 + Math.round(-Math.log(1 - rng.nextDouble()) * P.memoryMeanTicks);
            if (r.heard && t - r.biasAt >= P.hearBiasHoldTicks) { double sd = P.hearErrBase + P.hearErrPerBlock * d; r.bx = rng.nextGaussian() * sd; r.bz = rng.nextGaussian() * sd; r.biasAt = t; }
            if (r.seen && e.windup > 0) { if (r.windStart < 0) { r.windStart = t; r.windSeenAt = t + ticks(P.reactionMs, P.reactionSdMs); } }
            else if (e.windup <= 0) r.windStart = -1;
            if (!r.seen && !r.heard) continue;
            if (r.seen) vis.add(e);
            near.add(e);
            Vec at = posOf(e);
            double da = Echo.flat(at, p.pos);
            nearest = Math.min(nearest, da);
            if (da < 14 && da > 1e-6) { sx += (at.x() - p.pos.x()) / da; sz += (at.z() - p.pos.z()) / da; n++; }
        }
        return last = new Player.Sense(vis, near, nearest, n == 0 ? Vec.ZERO : new Vec(sx, 0, sz).norm());
    }

    /** Where the player believes e is: exact when seen, the held hearing bias added when only heard. */
    Vec posOf(Echo e) { Rx r = rx.get(e); return r == null || !r.heard ? e.pos : e.pos.add(r.bx, 0, r.bz); }

    /** An unseen, unheard Echo has faded from memory. */
    boolean forgot(Echo e, long t) { Rx r = rx.get(e); return r != null && t >= r.forgetAt; }

    /** The Echo's wind-up was seen long enough ago to react to it. */
    boolean windupSeen(Echo e, long t) { Rx r = rx.get(e); return r != null && r.windStart >= 0 && t >= r.windSeenAt; }

    /** Turn cap per tick (deg). */
    double turnCap(double cap) { return Math.min(cap, P.turnRateDegPerSec / 20); }

    /** Replan gate: a fact change acts only after a decision delay; the timer and a missing macro act at once. */
    boolean decide(long t, long nextPlan, boolean changed, boolean none) {
        if (changed && pendingAt < 0) pendingAt = t + ticks(P.decisionMs, P.decisionSdMs);
        boolean go = none || t >= nextPlan || pendingAt >= 0 && t >= pendingAt;
        if (go) pendingAt = -1;
        return go;
    }

    long planJitter() { return P.planJitterTicks <= 0 ? 0 : rng.nextInt(P.planJitterTicks + 1); }
    long microJitter() { return P.microJitterTicks <= 0 ? 0 : rng.nextInt(P.microJitterTicks + 1); }
    boolean slip() { return rng.nextDouble() < P.mistakeP; }
    boolean microSlip() { return rng.nextDouble() < P.microMistakeP; }

    /** The click comes a little after the cooldown is full (sampled once per swing). */
    boolean clickReady(double charge, double cd) { return charge >= cd + clickExtra; }

    /** Swing landed? Aim error sd grows with the target's angular speed; the hit window is the target's angular half-width. Resamples the click delay. */
    boolean aimHits(Echo e) {
        clickExtra = ticks(P.clickMs, P.clickSdMs);
        Rx r = rx.get(e);
        double d = Math.max(.3, e.pos.dist(p.pos));
        Vec rel = (r == null ? Vec.ZERO : r.vel).sub(p.vel), to = e.pos.sub(p.pos).norm();
        double lat = Math.hypot(rel.x() - to.x() * rel.dot(to), rel.z() - to.z() * rel.dot(to)); // blocks/tick across the line of sight
        double angSpeed = Math.toDegrees(lat / d) * 20, sd = P.aimBaseSdDeg + P.aimSpeedSdPerDegPerSec * angSpeed;
        return Math.abs(rng.nextGaussian() * sd) <= Math.toDegrees(Math.atan(P.aimHalfWidth / d));
    }
}
