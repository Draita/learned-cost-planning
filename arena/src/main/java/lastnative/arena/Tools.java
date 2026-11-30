package lastnative.arena;

import java.util.*;
import lastnative.core.Api.Vec;

/**
 * Vanilla-like tools of the Arena (ArenaConfig.tools, everything off by default): arrows (gravity arc, travel time, aim noise, charge damage), doors that open for the raider,
 * lava and fire (damage, burning), flint and steel, ender pearls. State lives per Arena; newRound() clears the round's projectiles and fires. Metrics go to Arena.m (ArenaMetrics).
 * Nothing here chooses WHEN a tool is used: the raider's planner actions (PlayerGoap) call shoot / light / throwPearl, the world applies the physics.
 */
final class Tools {
    static final double ARROW_G = .05, ARROW_DRAG = .99, PEARL_V = 1.5, PEARL_G = .03, PEARL_DRAG = .99, FIRE_REACH = 5;
    /** Pearl pitch band (deg) whose flat-ground landing is about 20-40 blocks. */
    static final double PEARL_PITCH_LO = 9, PEARL_PITCH_HI = 16, PEARL_YAW_SPREAD = 5, PEARL_PITCH_SPREAD = 1.5;
    static final class Arrow { double x, y, z, vx, vy, vz, dmg, charge, ox, oz; Player owner; int age; }
    static final class Pearl { double x, y, z, vx, vy, vz; Player owner; int age; boolean threatened; }

    final Arena a;
    final ArenaConfig c;
    final Room room;
    final Random rng;
    final List<Arrow> arrows = new ArrayList<>();
    final List<Pearl> pearls = new ArrayList<>();
    /** {x, y, z, end tick} */
    final List<long[]> fires = new ArrayList<>();

    Tools(Arena a) { this.a = a; c = a.c; room = a.room; rng = new Random(c.seed * 0x51ED27L + 99); }

    ArenaMetrics m() { return a.m; }

    void newRound() {
        arrows.clear(); pearls.clear();
        for (long[] f : fires) if (room.at((int) f[0], (int) f[1], (int) f[2]) == Room.FIRE) room.set((int) f[0], (int) f[1], (int) f[2], Room.AIR);
        fires.clear();
        for (Echo e : a.echoes) { e.burnT = 0; e.burnFire = false; }
    }

    // ---------------- doors ----------------
    /** Before the raider moves: doors, gates and trapdoors within 1.8 blocks of a living raider open, and close again once every raider is 3 blocks away. Echoes never open them (they walk through open ones). */
    void pre(long now) {
        if (room.doors.isEmpty()) return;
        for (var it = room.doors.iterator(); it.hasNext();) {
            int[] d = it.next();
            byte t = room.at(d[0], d[1], d[2]);
            if (!Room.doorLike(t)) { it.remove(); continue; }
            boolean open = !Room.closedDoor(t), near = false, close = false;
            for (Player p : a.players) {
                if (p.dead || p.escaped || p.absent) continue;
                double h = Math.hypot(p.pos.x() - d[0] - .5, p.pos.z() - d[2] - .5), dy = p.pos.y() - d[1];
                if (dy < -1.5 || dy > 1.2) continue;
                if (h < 1.8) near = true;
                if (h < 3) close = true;
            }
            if (near && !open || open && !close) room.set(d[0], d[1], d[2], Room.toggled(t));
        }
    }

    // ---------------- arrows ----------------
    /** Direction an archer at eye aims to hit `tp` moving with (vx, vz) per tick: drop compensated for the flight time, then gaussian aim noise (deg). */
    Vec aim(Vec eye, Vec tp, double vx, double vz, double speed, double noiseDeg) {
        double t = eye.dist(tp) / speed;
        Vec lead = new Vec(tp.x() + vx * t * .8, tp.y() + .5 * ARROW_G * t * t, tp.z() + vz * t * .8);
        Vec d = lead.sub(eye).norm();
        double yaw = Math.atan2(d.z(), d.x()) + Math.toRadians(rng.nextGaussian() * noiseDeg), pitch = Math.asin(Math.max(-1, Math.min(1, d.y()))) + Math.toRadians(rng.nextGaussian() * noiseDeg);
        return new Vec(Math.cos(yaw) * Math.cos(pitch), Math.sin(pitch), Math.sin(yaw) * Math.cos(pitch));
    }

    static Vec eye(Player p) { return p.pos.add(0, 1.62, 0); }

    /** Releases an arrow at tgt after `drawn` ticks of drawing; false when no arrow is left or there is no clear line from the eye to the target. */
    boolean shoot(Player p, Echo tgt, int drawn) {
        if (!c.bowOn() || p.arrows <= 0 || tgt == null || tgt.hp <= 0) return false;
        Vec eye = eye(p), tp = tgt.pos.add(0, .9, 0);
        if (!room.clear(eye, tp)) return false;
        double f = Math.min(1, Math.max(.1, drawn / (double) Math.max(1, c.bowDraw)));
        double sp = c.arrowSpeed * Math.max(.3, f);
        Vec d = aim(eye, tp, tgt.ph != null ? tgt.ph.vx : 0, tgt.ph != null ? tgt.ph.vz : 0, sp, c.arrowNoise);
        return launch(p, eye, d, f, sp);
    }

    /** Arrow along unit direction d (test hook): charge fraction f. */
    boolean launch(Player p, Vec eye, Vec d, double f, double sp) {
        Arrow w = new Arrow();
        w.x = eye.x(); w.y = eye.y(); w.z = eye.z(); w.vx = d.x() * sp; w.vy = d.y() * sp; w.vz = d.z() * sp; w.charge = f; w.owner = p; w.ox = p.pos.x(); w.oz = p.pos.z();
        w.dmg = dmg(f);
        arrows.add(w);
        p.arrows--; m().arrowsShot++;
        return true;
    }

    double dmg(double f) { return c.arrowMinDmg + (c.arrowMaxDmg - c.arrowMinDmg) * f * f; }

    private void stepArrows(long now) {
        for (var it = arrows.iterator(); it.hasNext();) {
            Arrow w = it.next();
            double sp = Math.sqrt(w.vx * w.vx + w.vy * w.vy + w.vz * w.vz);
            int n = Math.max(1, (int) Math.ceil(sp / .4));
            boolean gone = false;
            for (int i = 0; i < n && !gone; i++) {
                w.x += w.vx / n; w.y += w.vy / n; w.z += w.vz / n;
                int bx = (int) Math.floor(w.x), by = (int) Math.floor(w.y), bz = (int) Math.floor(w.z);
                if (room.solid(bx, by, bz) || w.y < Room.Y0 || !inRoom(bx, bz)) { gone = true; break; }
                for (Echo e : a.echoes) {
                    if (e.hp <= 0) continue;
                    double h = e.ph != null ? e.ph.h : 1.9;
                    if (Math.abs(w.x - e.pos.x()) <= .5 && Math.abs(w.z - e.pos.z()) <= .5 && w.y >= e.pos.y() - .05 && w.y <= e.pos.y() + h) {
                        m().arrowHits++; m().arrowDmg += w.dmg;
                        a.hurtEcho(e, w.dmg, w.owner, true, new Vec(w.ox, 0, w.oz), .25 + .5 * w.charge, now);
                        gone = true; break;
                    }
                }
            }
            w.vy -= ARROW_G; w.vx *= ARROW_DRAG; w.vy *= ARROW_DRAG; w.vz *= ARROW_DRAG;
            if (gone || ++w.age > 200) it.remove();
        }
    }

    private boolean inRoom(int x, int z) { return x >= room.x0 && z >= room.z0 && x < room.x0 + room.w && z < room.z0 + room.d; }

    // ---------------- fire ----------------
    /** Flint and steel: fire on the air cell (x, y, z) when it stands on a block top within reach. */
    boolean light(Player p, int x, int y, int z, long now) {
        if (!c.fireOn() || p.fires <= 0 || room.at(x, y, z) != Room.AIR) return false;
        byte below = room.at(x, y - 1, z);
        if (!room.solid(x, y - 1, z) || below == Room.LAVA || Room.tall(below)) return false;
        if (eye(p).dist(new Vec(x + .5, y + .5, z + .5)) > FIRE_REACH) return false;
        room.set(x, y, z, Room.FIRE);
        fires.add(new long[] {x, y, z, now + c.fireLife + rng.nextInt(Math.max(1, c.fireSpread))});
        p.fires--; m().firePlaced++;
        return true;
    }

    private void burnOut(long now) {
        for (var it = fires.iterator(); it.hasNext();) {
            long[] f = it.next();
            if (room.at((int) f[0], (int) f[1], (int) f[2]) != Room.FIRE) { it.remove(); continue; }
            if (now >= f[3]) { room.set((int) f[0], (int) f[1], (int) f[2], Room.AIR); it.remove(); }
        }
    }

    // ---------------- pearls ----------------
    static Vec dir(double yawDeg, double pitchDeg) {
        double y = Math.toRadians(yawDeg), p = Math.toRadians(pitchDeg);
        return new Vec(Math.cos(y) * Math.cos(p), Math.sin(p), Math.sin(y) * Math.cos(p));
    }

    /** Flat-ground landing distance of a pearl thrown at pitch (deg) from eye height h above the ground (no obstacles): used for the angle choice and the tests. */
    static double pearlRange(double pitchDeg, double h) {
        Vec d = dir(0, pitchDeg);
        double x = 0, y = h, vx = d.x() * PEARL_V, vy = d.y() * PEARL_V;
        for (int t = 0; t < 400; t++) { x += vx; y += vy; vx *= PEARL_DRAG; vy *= PEARL_DRAG; vy -= PEARL_G; if (y <= 0) return x; }
        return x;
    }

    /** Throw: yaw is the chosen bearing (atan2(dz, dx) in deg), pitch from pearlPitch(); the spread is random. False without a pearl. */
    boolean throwPearl(Player p, double yawDeg, double pitchDeg, boolean threatened) {
        if (!c.pearlOn() || p.pearls <= 0 || p.pearlFlying) return false;
        Pearl q = new Pearl();
        Vec e = eye(p), d = dir(yawDeg + rng.nextGaussian() * PEARL_YAW_SPREAD, pitchDeg + rng.nextGaussian() * PEARL_PITCH_SPREAD);
        q.x = e.x(); q.y = e.y(); q.z = e.z(); q.vx = d.x() * PEARL_V; q.vy = d.y() * PEARL_V; q.vz = d.z() * PEARL_V; q.owner = p; q.threatened = threatened;
        pearls.add(q);
        p.pearls--; p.pearlFlying = true; m().pearlsUsed++;
        return true;
    }

    /** Drawn pitch of a throw (uniform in the band). */
    double pearlPitch() { return PEARL_PITCH_LO + rng.nextDouble() * (PEARL_PITCH_HI - PEARL_PITCH_LO); }

    private void stepPearls(long now) {
        for (var it = pearls.iterator(); it.hasNext();) {
            Pearl q = it.next();
            double px = q.x, py = q.y, pz = q.z;
            int n = 4;
            boolean landed = false;
            for (int i = 0; i < n && !landed; i++) {
                double nx = q.x + q.vx / n, ny = q.y + q.vy / n, nz = q.z + q.vz / n;
                int bx = (int) Math.floor(nx), by = (int) Math.floor(ny), bz = (int) Math.floor(nz);
                if (room.solid(bx, by, bz) || ny < Room.Y0 || !inRoom(bx, bz)) landed = true; else { px = q.x = nx; py = q.y = ny; pz = q.z = nz; }
            }
            q.vx *= PEARL_DRAG; q.vy *= PEARL_DRAG; q.vz *= PEARL_DRAG; q.vy -= PEARL_G;
            if (landed || ++q.age > 400) { it.remove(); land(q, new Vec(px, py, pz), now); }
        }
    }

    /** Teleport the thrower to the free standing cell at/under the landing point and apply the landing damage. */
    void land(Pearl q, Vec at, long now) {
        Player p = q.owner;
        p.pearlFlying = false;
        if (p.dead || p.escaped) return;
        int x = (int) Math.floor(at.x()), y = (int) Math.floor(at.y()), z = (int) Math.floor(at.z());
        x = Math.max(room.x0 + 1, Math.min(room.x0 + room.w - 2, x)); z = Math.max(room.z0 + 1, Math.min(room.z0 + room.d - 2, z));
        for (int k = 0; k < 6 && (room.solid(x, y, z) || room.solid(x, y + 1, z)); k++) y++;
        for (int k = 0; k < 12 && y > Room.Y0 + 1 && !room.solid(x, y - 1, z) && room.at(x, y - 1, z) != Room.LAVA && room.at(x, y - 1, z) != Room.WATER; k++) y--;
        Vec to = new Vec(x + .5, y, z + .5);
        if (!room.free(to)) to = room.clampIn(to);
        p.ph.tp(to); p.pos = p.ph.pos(); p.way.clear(); p.vel = Vec.ZERO;
        p.hp -= c.pearlDmg; p.takenW += c.pearlDmg; p.recent += c.pearlDmg;
        if (p.hp <= 0) p.dead = true;
        boolean near = false;
        for (Echo e : a.echoes) if (e.hp > 0 && Echo.flat(e.pos, p.pos) < 12) near = true;
        if (q.threatened && !near && !p.dead) m().pearlEscapes++;
    }

    // ---------------- hazards and per-tick ----------------
    /** After the raider acted, before the percepts: arrows and pearls fly, fires burn out, lava / fire / burning hurt every body standing in them. */
    void tick(long now) {
        if (!arrows.isEmpty()) stepArrows(now);
        if (!pearls.isEmpty()) stepPearls(now);
        if (!fires.isEmpty()) burnOut(now);
        if (!c.lavaOn() && !c.fireOn()) return;
        for (Echo e : a.echoes) if (e.hp > 0) hazardEcho(e, now);
        for (Player p : a.players) if (!p.dead && !p.escaped && !p.absent) hazardPlayer(p, now);
    }

    private boolean at(Vec pos, byte t) {
        int x = (int) Math.floor(pos.x()), z = (int) Math.floor(pos.z()), y = (int) Math.floor(pos.y() + .1);
        return room.at(x, y, z) == t || room.at(x, y + 1, z) == t;
    }

    private Player credit() { return a.players.isEmpty() ? null : a.players.get(0); }

    private void hazardEcho(Echo e, long now) {
        boolean lava = at(e.pos, Room.LAVA), fire = at(e.pos, Room.FIRE);
        if (lava) {
            e.burnT = c.burnTicks; e.burnFire = false;
            if (a.hurtEcho(e, c.lavaDmg, null, false, null, 0, now)) { m().lavaDeathsEcho++; return; }
        }
        if (fire) {
            e.burnT = c.burnTicks; e.burnFire = true;
            if (now - e.fireAt >= 10) { e.fireAt = now; m().fireDmgEcho += c.fireDmg; if (a.hurtEcho(e, c.fireDmg, credit(), false, null, 0, now)) return; }
        }
        if (e.burnT > 0 && !lava) {
            if (e.ph != null && e.ph.wet) e.burnT = 0;
            else { e.burnT--; if (e.burnT % 20 == 0) { if (e.burnFire) m().fireDmgEcho += c.burnDmg; a.hurtEcho(e, c.burnDmg, e.burnFire ? credit() : null, false, null, 0, now); } }
        }
    }

    private void hazardPlayer(Player p, long now) {
        boolean lava = at(p.pos, Room.LAVA), fire = at(p.pos, Room.FIRE);
        if (lava) { p.burnT = c.burnTicks; hurt(p, c.lavaDmg, true); }
        if (fire) {
            p.burnT = c.burnTicks;
            if (now - p.fireAt >= 10) { p.fireAt = now; m().fireDmgPlayer += c.fireDmg; hurt(p, c.fireDmg, false); }
        }
        if (p.burnT > 0 && !lava) {
            if (p.ph.wet) p.burnT = 0;
            else { p.burnT--; if (p.burnT % 20 == 0) { m().fireDmgPlayer += c.burnDmg; hurt(p, c.burnDmg, false); } }
        }
    }

    private void hurt(Player p, double d, boolean lava) {
        if (p.dead) return;
        p.hp -= d; p.takenW += d; p.recent += d;
        if (p.hp <= 0) { p.dead = true; if (lava) m().lavaDeathsPlayer++; }
    }
}
