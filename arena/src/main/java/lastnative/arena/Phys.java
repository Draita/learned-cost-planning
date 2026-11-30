package lastnative.arena;

import lastnative.core.Api.Vec;

/** Minecraft-style entity physics on the Room voxels: gravity, per-axis AABB, step-up, jump, ladder, slow swim, fall damage, knockback. Units: blocks and ticks. */
final class Phys {
    static final double EPS = 1e-7;
    final Room r;
    final double w, step, jumpV, g, drag;
    double h; // body height: follows the posture (crawl 1.4) like the mod entity's dimensions, see resize
    double x, y, z, vx, vy, vz, fall, stuckProgress = .16;
    int stuckLimit = 30;
    /** Water: head under = air runs down (AIR ticks, then 1 dmg/s via tick()'s return); swimTo = wished feet y (NaN = none) makes the body swim up. */
    static final int AIR = 600;
    int air = AIR, drownT; double drown, swimTo = Double.NaN;
    boolean ground, hitH, wet, ladder, autoJump, stuck;
    /** instant: velocity is set to the wish (Echo motor) when steer, else only friction (staggered); ladders climb only on request. */
    boolean instant, steer = true;
    private double ax, az;
    int still;

    Phys(Room r, Vec p, double w, double h, double step, double jumpV, double g, double drag) {
        this.r = r; this.w = w; this.h = h; this.step = step; this.jumpV = jumpV; this.g = g; this.drag = drag;
        tp(p);
    }

    /** Player body: 0.6 x 1.8, step-up 0.6, jump 0.42 (1.25 blocks), auto-jump on one-block steps. */
    static Phys player(Room r, Vec p) { Phys q = new Phys(r, p, .6, 1.8, .6, .42, .08, .98); q.autoJump = true; return q; }

    /** Posture height change; growing back needs headroom (an Echo crawling under a ceiling stays low). */
    boolean resize(double nh) { double old = h; h = nh; if (nh > old && hit(x, y, z)) { h = old; return false; } return true; }

    void tp(Vec p) { x = p.x(); y = p.y(); z = p.z(); ax = x; az = z; still = 0; stuck = false; vx = vy = vz = 0; fall = 0; }
    Vec pos() { return new Vec(x, y, z); }
    Vec vel() { return new Vec(vx, vy, vz); }

    private boolean hit(double px, double py, double pz) {
        int x1 = (int) Math.floor(px - w / 2 + EPS), x2 = (int) Math.floor(px + w / 2 - EPS), z1 = (int) Math.floor(pz - w / 2 + EPS), z2 = (int) Math.floor(pz + w / 2 - EPS);
        int y1 = (int) Math.floor(py + EPS), y2 = (int) Math.floor(py + h - EPS);
        for (int i = x1; i <= x2; i++) for (int k = z1; k <= z2; k++) {
            for (int j = y1; j <= y2; j++) if (r.solid(i, j, k)) return true;
            if (py < y1 + .5 - EPS && r.tall(i, y1 - 1, k)) return true; // a fence / gate below is 1.5 high: its top half blocks feet lower than y1 + .5
        }
        return false;
    }

    /** Moves along axis a (0 x, 1 y, 2 z) by d, stopping flush against solids; returns the distance moved. */
    private double sweep(int a, double d) {
        double moved = 0, rem = d, sg = Math.signum(d);
        while (Math.abs(rem) > 1e-9) {
            double lead = a == 0 ? x + sg * w / 2 : a == 1 ? (d > 0 ? y + h : y) : z + sg * w / 2;
            double nb = d > 0 ? Math.floor(lead + EPS) + 1 - lead : lead - (Math.ceil(lead - EPS) - 1);
            double s = Math.min(Math.abs(rem), nb) * sg;
            double nx = x + (a == 0 ? s : 0), ny = y + (a == 1 ? s : 0), nz = z + (a == 2 ? s : 0);
            if (hit(nx, ny, nz)) break;
            x = nx; y = ny; z = nz; moved += s; rem -= s;
        }
        return moved;
    }

    private void slide(double dx, double dz) {
        if (Math.abs(dx) > Math.abs(dz)) { sweep(0, dx); sweep(2, dz); } else { sweep(2, dz); sweep(0, dx); }
    }

    /**
     * One tick. (wx, wz) = wished horizontal velocity in blocks/tick (terminal speed on the ground); climb = NaN for gravity, else the
     * wished vertical speed while climbing (gravity off). Returns the fall damage of this tick's landing (max(0, fall - 3)).
     */
    double tick(double wx, double wz, boolean jump, double climb) {
        boolean was = ground, wishing = Math.hypot(wx, wz) > 1e-4;
        int cx = (int) Math.floor(x), cz = (int) Math.floor(z), cy = (int) Math.floor(y + EPS);
        double y0 = y;
        wet = r.liquid(cx, cy, cz);
        ladder = r.climbable(cx, cy, cz) || r.climbable(cx, cy + 1, cz);
        boolean climbing = !Double.isNaN(climb) || ladder && !instant;
        double k = wet ? .2 : ground ? .454 : .09, f = wet ? .5 : 1;
        if (!instant) { vx += (wx * f - vx) * k; vz += (wz * f - vz) * k; }
        else if (steer) { vx = wx * f; vz = wz * f; }
        else { double fr = ground ? .546 : .91; vx *= fr; vz *= fr; }
        if (jump && ground && !wet) vy = jumpV;
        else if (autoJump && ground && hitH && wishing && stepJumpOk(wx, wz)) vy = jumpV;
        if (wet && (jump || hitH && wishing || swimTo > y + .02)) vy += .04; // swim up: asked, pushing a wall, or the target is higher
        if (wet && wishing && hitH && !r.liquid(cx, cy + 1, cz)) vy = Math.max(vy, jumpV); // at the surface against a bank: hop out
        boolean head = r.liquid((int) Math.floor(x), (int) Math.floor(y + h * .9), (int) Math.floor(z));
        if (head) { if (--air < 0) { air = 0; if (++drownT >= 20) { drownT = 0; drown += 1; } } } else { air = AIR; drownT = 0; }
        if (climbing) {
            if (!instant) { vx = Math.max(-.15, Math.min(.15, vx)); vz = Math.max(-.15, Math.min(.15, vz)); }
            vy = !Double.isNaN(climb) ? climb : jump || hitH && wishing ? .15 : Math.max(vy, -.15);
        }
        double my = sweep(1, vy);
        boolean blockedY = Math.abs(my - vy) > 1e-9;
        ground = blockedY && vy < 0;
        if (blockedY) vy = 0;
        double sx = x, sy = y, sz = z, dx = vx, dz = vz;
        slide(dx, dz);
        double d1 = Math.hypot(x - sx, z - sz), want = Math.hypot(dx, dz);
        if (d1 < want - 1e-6 && (was || ground) && step > 0 && vy <= 0) { // step up (MC: raise, move, settle)
            double px = x, py = y, pz = z;
            x = sx; y = sy; z = sz;
            double up = sweep(1, step);
            slide(dx, dz);
            sweep(1, -up);
            if (Math.hypot(x - sx, z - sz) > d1 + 1e-6 && y >= sy - 1e-6) ground = true;
            else { x = px; y = py; z = pz; }
        }
        double mv = Math.hypot(x - sx, z - sz);
        hitH = mv < want - 1e-6;
        if (hitH) { if (Math.abs(x - sx) < Math.abs(dx) - 1e-6) vx = 0; if (Math.abs(z - sz) < Math.abs(dz) - 1e-6) vz = 0; }
        if (climbing) {} else if (wet) vy = vy * .8 - .02; else vy = (vy - g) * drag;
        double dmg = 0;
        if (wet || climbing) fall = 0;
        else {
            if (y < y0 - 1e-9) fall += y0 - y;
            if (ground) { dmg = Math.max(0, fall - 3); fall = 0; }
        }
        dmg += drown; drown = 0;
        if (!wishing) { still = 0; ax = x; az = z; stuck = false; }
        else {
            if ((x - ax) * (x - ax) + (z - az) * (z - az) >= stuckProgress) { ax = x; az = z; still = 0; } else still++;
            stuck = still >= stuckLimit;
        }
        return dmg;
    }

    /** Obstacle ahead is one block high: the body fits one block up and a little forward. */
    private boolean stepJumpOk(double wx, double wz) {
        double n = Math.hypot(wx, wz);
        return !hit(x + wx / n * .15, y + 1.0 + EPS, z + wz / n * .15);
    }

    /** Knockback away from (dx, dz): half the old motion plus strength; upward kick min(.4, vy/2 + strength). */
    void knock(double dx, double dz, double s) {
        double n = Math.hypot(dx, dz);
        vx /= 2; vz /= 2;
        if (n > 1e-6) { vx += dx / n * s; vz += dz / n * s; }
        vy = Math.min(.4, vy / 2 + s);
        ground = false;
    }
}
