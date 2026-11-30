package lastnative.sim;

import lastnative.core.*;
import lastnative.core.Api.*;
import lastnative.nav.Acoustics;
import lastnative.nav.Nav;
import lastnative.sim.SimWorld.Mat;
import java.util.*;

/** Physical body: follows an Intent at Config speeds, with gravity, posture clearance, timed breaking and timed attacks. No AI here. */
public class SimBody {
    public static final double DT = .05, DAY = 24000; // const: 20 ticks per second, 24000 ticks per day
    public enum Status { IDLE, RUNNING, DONE, FAILED }
    public record BreakLog(double elapsed, double required) {}

    public final Organism o; public final Config c; public final SimWorld w;
    public Vec pos, look = new Vec(1, 0, 0), vel = Vec.ZERO;
    public Mode mode = Mode.FREEZE; public boolean grounded = true, stuck;
    public double health;
    public Intent intent; public Status status = Status.IDLE; public String failReason = "";
    public final List<Sound> sounds = new ArrayList<>();
    public final List<BreakLog> breakLog = new ArrayList<>();
    public int broken, brokenToday, refusedBreaks, silentSteps, impacts, windups, postureFails, stuckTicks;
    public double pendingDamage; public String pendingAttacker;
    int pi, bi; Vec breakCell; double breakAcc, stride, fallV, climbAcc; long holdUntil = -1, windupAt = -1, recoverUntil = -1, day = 0, breakSound;
    static long soundIds;

    /** body.* from scenarios.json. */
    final Map<String, Double> kc = new HashMap<>(); double K(String n) { return kc.computeIfAbsent(n, x -> w.k.num("body." + x)); }
    public SimBody(Organism o, Config c, SimWorld w, Vec pos) { this.o = o; this.c = c; this.w = w; this.pos = pos; this.health = o.health; }

    public Body asBody() { return new Body(pos, look, vel, mode, grounded, stuck, health, o.maxHealth); }
    public Vec eye() { return pos.add(0, mode.height * .88, 0); } // const: same factor as Api.Body.eye

    public void setIntent(Intent i) { boolean keepAtk = i != null && intent != null && i.act() == Act.ATTACK && intent.act() == Act.ATTACK && Objects.equals(i.targetPlayer(), intent.targetPlayer()); intent = i; pi = 0; bi = 0; if (!keepAtk) windupAt = -1; status = i == null ? Status.IDLE : Status.RUNNING; failReason = ""; }
    public void hurt(double d, String by, long tick) { health -= d; pendingDamage += d; pendingAttacker = by; o.lastHurt = tick; }

    boolean fits(double x, double y, double z, int cells) {
        int bx = (int) Math.floor(x), by = (int) Math.floor(y + 1e-6), bz = (int) Math.floor(z);
        for (int i = 0; i < cells; i++) if (w.solid(bx, by + i, bz)) return false;
        return true;
    }
    void emit(SoundType t, Vec at, double strength, long tick, String mat, double dur) {
        if (strength > 0) sounds.add(new Sound(++soundIds, t, at, tick, strength, mat, dur, o.id));
    }

    /** One 50 ms tick. players only needed for attacks. */
    public void step(long tick, List<SimPlayer> players) {
        sounds.clear(); stuck = false;
        if (!o.alive) { vel = Vec.ZERO; mode = Mode.FREEZE; return; }
        long d = (long) (tick / DAY); if (d != day) { day = d; brokenToday = 0; }
        Vec before = pos;
        if (intent == null || status != Status.RUNNING) { mode = intent == null ? Mode.FREEZE : mode; settle(tick); vel = Vec.ZERO; return; }
        if (tick < recoverUntil) { settle(tick); return; }
        Mode m = intent.mode() != null ? intent.mode() : Mode.WALK;
        if (intent.path() != null && pi < intent.path().size() && intent.path().get(pi).mode() != null) m = intent.path().get(pi).mode();
        if (intent.lookAt() != null) { Vec l = intent.lookAt().sub(eye()); if (l.len() > K("eps")) look = l.norm(); }
        if (intent.act() == Act.ATTACK && attack(tick, players)) { vel = Vec.ZERO; settle(tick); return; }
        if (!fits(pos.x(), pos.y(), pos.z(), m.cells())) {
            // posture change needs headroom: stay in the previous posture if it was smaller
            postureFails++; if (m.cells() > mode.cells() && fits(pos.x(), pos.y(), pos.z(), mode.cells())) m = mode; else { fail("no clearance for " + m); return; }
        }
        mode = m;
        if (breakStep(tick)) { vel = Vec.ZERO; settle(tick); return; }
        double sp = c.speed(m);
        List<Step> path = intent.path();
        if (path == null || pi >= path.size()) {
            if (bi < (intent.breaks() == null ? 0 : intent.breaks().size())) { fail("break target out of reach"); return; }
            settle(tick); vel = Vec.ZERO; status = Status.DONE; return;
        }
        Vec tg = path.get(pi).pos();
        double dx = tg.x() - pos.x(), dz = tg.z() - pos.z(), dy = tg.y() - pos.y(), hd = Math.hypot(dx, dz);
        double nx = pos.x(), ny = pos.y(), nz = pos.z();
        if (m.climb()) {
            double dist = Math.sqrt(hd * hd + dy * dy), mv = Math.min(sp * DT, dist);
            if (dist > 1e-6) { nx += dx / dist * mv; ny += dy / dist * mv; nz += dz / dist * mv; }
        } else if (dy > K("riseMin") && sp > 0) {
            if (dy > K("stepMax") + 1e-6) { fail("step too high"); return; }
            ny = Math.min(tg.y(), ny + K("riseSpeed") * DT);
            holdUntil = tick + (long) K("holdTicks");
            if (!fits(nx, ny, nz, m.cells())) { stuckTick(); if (stuckTicks > K("blockedFailTicks")) fail("blocked"); return; }
            if (!m.silent && grounded) emit(SoundType.STEP, pos, c.jumpNoise * w.loudness((int) Math.floor(nx), (int) Math.floor(ny), (int) Math.floor(nz)), tick, "jump", K("jumpSoundTicks"));
        } else if (hd > 1e-6) {
            double mv = Math.min(sp * DT, hd); nx += dx / hd * mv; nz += dz / hd * mv;
            if (mv > 1e-6) look = new Vec(dx / hd, 0, dz / hd);
        }
        if (!fits(nx, ny, nz, m.cells())) {
            // blocked: only a pending break may open it
            if (!(intent.breaks() != null && bi < intent.breaks().size())) { stuckTick(); if (stuckTicks > K("blockedFailTicks")) fail("blocked"); return; }
            stuckTick(); if (stuckTicks > K("breakFailTicks")) fail("break not in reach"); return;
        }
        stuckTicks = 0;
        double hmove = Math.hypot(nx - pos.x(), nz - pos.z()), vmove = Math.abs(ny - pos.y());
        pos = new Vec(nx, ny, nz);
        if (!m.climb()) settle(tick);
        else {
            grounded = Math.abs(ny - Math.rint(ny)) < 1e-4 && w.solid(pos.bx(), (int) Math.rint(ny) - 1, pos.bz()); // const: vertical position tolerance
            fallV = 0;
        }
        if (hmove > 1e-9 || (m.climb() && vmove > 1e-9)) {
            double moved = m.climb() ? vmove + hmove : hmove; stride += moved; climbAcc += moved;
            double src = Acoustics.source(m, sp, w.loudness(pos.bx(), pos.by(), pos.bz()), c);
            double every = m.climb() ? K("strideClimb") : K("strideWalk");
            if (stride >= every) { stride = 0; if (src > 0) emit(SoundType.STEP, pos, src, tick, w.mat(pos.bx(), pos.by() - 1, pos.bz()).name(), K("stepSoundTicks")); if (m.silent) silentSteps += src > 0 ? 1 : 0; }
        }
        if (m.climb() ? Nav.reached(pos, path.get(pi), c)
                : hd < K("arrive") && Math.abs(tg.y() - pos.y()) < K("arrive")) pi++;
        vel = pos.sub(before).mul(1 / DT);
    }

    void stuckTick() { stuck = true; stuckTicks++; vel = Vec.ZERO; }
    void fail(String why) { status = Status.FAILED; failReason = why; vel = Vec.ZERO; }

    /** Gravity and landing. */
    void settle(long tick) {
        if (mode.climb() && intent != null && status == Status.RUNNING) return;
        if (tick < holdUntil) { grounded = false; return; }
        int bx = (int) Math.floor(pos.x()), bz = (int) Math.floor(pos.z());
        double ground = Math.floor(pos.y() + 1e-6);
        boolean sup = w.solid(bx, (int) ground - 1, bz) && Math.abs(pos.y() - ground) < 1e-3;
        if (sup) { if (fallV > K("landFallMin")) { emit(SoundType.LAND, pos, c.landNoise * Math.min(1, fallV / K("landFallFull")) * w.loudness(bx, (int) ground, bz), tick, "land", K("landSoundTicks")); } fallV = 0; grounded = true; pos = new Vec(pos.x(), ground, pos.z()); return; }
        grounded = false; fallV += K("gravity") * DT;
        double ny = pos.y() - fallV * DT;
        int fl = (int) Math.floor(pos.y() + 1e-6);
        // clamp to first solid below
        for (int y = fl - 1; y >= (int) Math.floor(ny) - 1; y--) if (w.solid(bx, y, bz)) { ny = Math.max(ny, y + 1); break; }
        pos = new Vec(pos.x(), ny, pos.z());
        if (w.solid(bx, (int) Math.floor(ny) - 1, bz) && Math.abs(ny - Math.floor(ny)) < 1e-6) settle(tick);
    }

    /** Returns true if body is busy breaking (stationary). */
    boolean breakStep(long tick) {
        List<Vec> br = intent.breaks();
        if (br == null) return false;
        while (bi < br.size() && !w.solid(br.get(bi).bx(), br.get(bi).by(), br.get(bi).bz())) { bi++; breakAcc = 0; }
        if (bi >= br.size()) return false;
        Vec b = br.get(bi); int x = b.bx(), y = b.by(), z = b.bz();
        if (eye().dist(new Vec(x + .5, y + .5, z + .5)) > K("breakReach")) return false;
        // only break when the path is actually blocked by it (next step cell blocked) or path finished
        List<Step> path = intent.path();
        boolean needed = path == null || pi >= path.size() || !fits(path.get(pi).pos().x(), path.get(pi).pos().y(), path.get(pi).pos().z(), mode.cells());
        if (!needed) return false;
        double sec = w.breakSeconds(x, y, z);
        if (sec < 0) { refusedBreaks++; fail("unbreakable"); return true; }
        if (breakAcc == 0 && brokenToday >= c.breakBudget) { refusedBreaks++; fail("break budget"); return true; }
        if (!b.equals(breakCell)) { breakCell = b; breakAcc = 0; }
        look = new Vec(x + .5, y + .5, z + .5).sub(eye()).norm();
        breakAcc += DT * c.breakRate;
        if (tick - breakSound >= K("breakSoundEvery")) { breakSound = tick; emit(SoundType.BREAK, new Vec(x + .5, y + .5, z + .5), sec > K("heavyBreakSeconds") ? c.breakHeavyNoise : c.breakLightNoise, tick, w.mat(x, y, z).name(), K("breakSoundTicks")); }
        if (breakAcc >= sec) {
            breakLog.add(new BreakLog(breakAcc / c.breakRate, sec / c.breakRate));
            w.set(x, y, z, Mat.AIR); broken++; brokenToday++; bi++; breakAcc = 0;
        }
        return true;
    }

    /** Returns true while the body stands still attacking (windup / recovery). */
    boolean attack(long tick, List<SimPlayer> players) {
        SimPlayer t = players.stream().filter(p -> p.id.equals(intent.targetPlayer()) && p.health > 0).findFirst().orElse(null);
        if (t == null) { windupAt = -1; return false; }
        Vec tc = t.pos.add(0, K("targetHeight"), 0); double dist = eye().dist(tc);
        // GOAP strikes are never planned hunt strikes, so the pre-strike range and the recovery hold do not apply
        double start = c.reach;
        if (tick < recoverUntil) return dist <= start;
        if (windupAt < 0) {
            if (dist > start) return false;
            windupAt = tick; windups++;
        }
        look = tc.sub(eye()).norm();
        if (dist > c.reach * K("attackCancelFactor")) { windupAt = -1; return false; }
        if (tick - windupAt >= c.attackWindup) {
            windupAt = -1; recoverUntil = tick + (long) c.attackRecovery;
            if (dist <= c.reach + K("impactTolerance") && w.clear(eye(), tc)) { impacts++; t.hurt(c.damage, tick); }
            emit(SoundType.COMBAT, pos, c.breakHeavyNoise, tick, "combat", K("combatSoundTicks"));
        }
        return true;
    }
}
