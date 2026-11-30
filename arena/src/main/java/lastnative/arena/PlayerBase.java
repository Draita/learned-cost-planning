package lastnative.arena;

import java.util.*;
import lastnative.core.Api.Vec;

/**
 * Home-base behaviour of the arena raider (personality "base"). A base is a 5x5 stone hut (interior 3x3x2, roof, door on the south wall, bed in a corner)
 * built around the spawn point; a second one with baseTwo. States: HOME (door shut; holds the bed, or the door cell with baseFight), OUT (normal GOAP
 * loot run, ESCAPE leads to the door), RETURN/FLEE (run to a door, hitting back inside 4.5 blocks), ENTER (through the door, close it), ABSENT (baseLogoff:
 * logged off, body parked outside the room). Switches: baseLeave baseFight baseTwo baseLogoff (ArenaConfig). A round succeeds (escaped) when a trip
 * with loot ends inside a base. {@link Base} is plain data: a siege fixture reads {@link #bases(Arena)} and {@link Base#cells()} without touching Room.
 */
final class PlayerBase {
    enum St { HOME, OUT, RETURN, FLEE, ENTER, ABSENT }

    static final byte BED = 100;
    static final Map<Arena, List<Base>> BASES = Collections.synchronizedMap(new WeakHashMap<>());

    /** Bases built for the current round of an arena (empty when no base player). */
    static List<Base> bases(Arena a) { return BASES.getOrDefault(a, List.of()); }

    /** A declared base: cells {x, y, z, type} (STONE walls and roof, DOOR, BED marker). Pure data until apply(Room). */
    static final class Base {
        final int cx, cz, gy;
        final List<int[]> cells = new ArrayList<>();
        final int[] door, bed;
        final List<int[]> undo = new ArrayList<>();
        boolean built, closed = true;

        Base(int cx, int cz, int gy) {
            this.cx = cx; this.cz = cz; this.gy = gy;
            for (int dx = -2; dx <= 2; dx++) for (int dz = -2; dz <= 2; dz++) {
                boolean wall = Math.abs(dx) == 2 || Math.abs(dz) == 2;
                cells.add(new int[] {cx + dx, gy + 2, cz + dz, Room.STONE}); // roof
                if (wall) for (int y = 0; y < 2; y++) cells.add(new int[] {cx + dx, gy + y, cz + dz, dx == 0 && dz == 2 ? Room.DOOR : Room.STONE});
            }
            door = new int[] {cx, gy, cz + 2}; bed = new int[] {cx - 1, gy, cz - 1};
            cells.add(new int[] {bed[0], bed[1], bed[2], BED});
        }

        /** All declared cells (a copy); includes the door and the BED marker. */
        List<int[]> cells() { return new ArrayList<>(cells); }
        Vec doorOut() { return new Vec(cx + .5, gy, cz + 3.5); }
        Vec doorIn() { return new Vec(cx + .5, gy, cz + 1.5); }
        Vec bedPos() { return new Vec(cx - .5, gy, cz - .5); }
        Vec centre() { return new Vec(cx + .5, gy, cz + .5); }
        /** Standing inside the walls. */
        boolean contains(Vec p) { return Math.abs(p.x() - cx - .5) < 1.5 && Math.abs(p.z() - cz - .5) < 1.5 && p.y() > gy - 1 && p.y() < gy + 2; }
        /** True if (x,y,z) is a solid cell of this base (wall, roof or closed door). */
        boolean solidAt(int x, int y, int z) { for (int[] c : cells) if (c[0] == x && c[1] == y && c[2] == z) return c[3] != BED && (c[3] != Room.DOOR || closed); return false; }

        void apply(Room r) {
            if (built) return;
            built = true;
            for (int dx = -2; dx <= 2; dx++) for (int dz = -2; dz <= 2; dz++) {
                int x = cx + dx, z = cz + dz;
                if (Math.abs(dx) < 2 && Math.abs(dz) < 2) { put(r, x, gy - 1, z, Room.STONE); put(r, x, gy, z, Room.AIR); put(r, x, gy + 1, z, Room.AIR); }
                else for (int y = gy - 1; y > gy - 6 && !r.solid(x, y, z); y--) put(r, x, y, z, Room.STONE); // sloped ground: fill under the wall
            }
            for (int[] c : cells) if (c[3] != BED) put(r, c[0], c[1], c[2], (byte) c[3]);
            closed = true;
        }

        private void put(Room r, int x, int y, int z, byte t) { if (r.at(x, y, z) != t) { undo.add(new int[] {x, y, z, r.at(x, y, z)}); r.set(x, y, z, t); } }

        void setDoor(Room r, boolean shut) { closed = shut; for (int y = 0; y < 2; y++) r.set(door[0], door[1] + y, door[2], shut ? Room.DOOR : Room.AIR); }

        void remove(Room r) { for (int i = undo.size() - 1; i >= 0; i--) { int[] u = undo.get(i); r.set(u[0], u[1], u[2], (byte) u[3]); } undo.clear(); built = false; }
    }

    final PlayerGoap g;
    final Player p;
    final Arena a;
    final ArenaConfig c;
    final List<Base> all = new ArrayList<>();
    Base cur, tgt;
    St st = St.HOME;
    long homeSince = -1, backAt;
    boolean loggedOff;
    Echo hit;
    int trips, flees;
    private final Vec far;

    PlayerBase(PlayerGoap g) {
        this.g = g; p = g.p; a = g.a; c = g.c;
        far = new Vec(a.room.x0 - 500, Room.FLOOR, a.room.z0 - 500);
        List<Base> old = BASES.remove(a);
        if (old != null) for (Base b : old) b.remove(a.room); // the Arena constructor builds a throw-away round-0 player first
        cur = make(p.pos);
        all.add(cur);
        if (c.baseTwo) {
            Vec dir = new Vec(p.pos.x() - p.goal.x(), 0, p.pos.z() - p.goal.z()).norm(), perp = new Vec(-dir.z(), 0, dir.x());
            Vec at = null;
            for (Vec d : new Vec[] {dir, perp, perp.mul(-1), dir.mul(-1)}) { Vec v = a.room.clampIn(p.pos.add(d.x() * 26, 0, d.z() * 26)); if (Echo.flat(v, p.pos) > 12) { at = v; break; } }
            if (at != null) all.add(make(at));
        }
        for (Base b : all) b.apply(a.room);
        BASES.put(a, all);
        p.ph.tp(cur.bedPos()); p.pos = p.ph.pos();
    }

    private Base make(Vec at) { int cx = (int) Math.floor(at.x()), cz = (int) Math.floor(at.z()); return new Base(cx, cz, a.room.gy(new Vec(cx + .5, 0, cz + .5))); }

    Vec exitPoint() { return (st == St.FLEE && tgt != null ? tgt : cur).doorOut(); }

    /** Called when the planner's ESCAPE walk reaches the door with loot. */
    void arrive() { if (st == St.OUT || st == St.RETURN) { st = St.ENTER; tgt = cur; } }

    void remove() { for (Base b : all) b.remove(a.room); if (BASES.get(a) == all) BASES.remove(a); }

    private boolean echoInside(Base b) { for (Echo e : a.echoes) if (e.hp > 0 && b.contains(e.pos)) return true; return false; }

    private boolean echoAtDoor(Base b) { for (Echo e : a.echoes) if (e.hp > 0 && Echo.flat(e.pos, b.centre().add(0, 0, 2)) < 1.6) return true; return false; }

    /** Walk straight (no path) towards v inside or at a base. */
    private void step(Vec v, double speed) {
        Vec d = new Vec(v.x() - p.pos.x(), 0, v.z() - p.pos.z());
        if (d.len() < .25) return;
        d = d.norm(); p.turn(d); p.move(d, speed);
    }

    /** True when the base controller drives this tick (hit holds the swing); false = run the normal GOAP tick (OUT). */
    boolean control(long t) {
        hit = null;
        if (homeSince < 0) homeSince = t;
        switch (st) {
            case ABSENT -> {
                p.pos = far; p.absent = true;
                if (p.hp < c.playerHealth) p.hp = Math.min(c.playerHealth, p.hp + c.playerRegen);
                if (t >= backAt) { p.absent = false; p.ph.tp(cur.bedPos()); p.pos = p.ph.pos(); st = St.HOME; homeSince = t; }
                return true;
            }
            case OUT -> {
                if (!g.hasLoot && g.nd < 14 && g.hp01() < .6 && g.dist(cur.doorOut()) < 30) { st = St.RETURN; g.cur = -1; p.way.clear(); }
                else return false;
            }
            default -> { }
        }
        switch (st) {
            case HOME -> home(t);
            case RETURN, FLEE -> {
                Base b = st == St.FLEE ? tgt : cur;
                if (g.nd < 4.5) hit = g.fight(t, false); else g.walk(b.doorOut(), true, t);
                if (g.dist(b.doorOut()) < 2) { tgt = b; st = St.ENTER; }
            }
            case ENTER -> enter(t);
            default -> { }
        }
        return true;
    }

    private void enter(long t) {
        Base b = tgt;
        if (g.nd < 3.5 && !b.contains(p.pos)) { hit = g.fight(t, false); return; } // hit back at the door
        if (b.closed) b.setDoor(a.room, false);
        if (!b.contains(p.pos) || p.pos.z() > b.cz + 1.7) step(b.doorIn(), c.playerWalk);
        else if (!echoAtDoor(b)) {
            b.setDoor(a.room, true); cur = b; st = St.HOME; homeSince = t; trips++;
            if (g.hasLoot && !p.escaped) { p.escaped = true; p.lootT = (int) c.lootTicks; g.rew(t, 15); }
        } else step(b.doorIn(), c.playerWalk);
    }

    private void home(long t) {
        Echo foe = null;
        for (Echo e : g.sense.vis()) if (foe == null || Echo.flat(e.pos, p.pos) < Echo.flat(foe.pos, p.pos)) foe = e;
        if (!cur.closed) cur.setDoor(a.room, true);
        if (c.baseTwo && all.size() > 1 && (echoInside(cur) || g.nd < 7 && g.hp01() < .5)) { // the first base is lost: run to the other
            tgt = all.get(0) == cur ? all.get(1) : all.get(0); st = St.FLEE; flees++; cur.setDoor(a.room, false); g.cur = -1; p.way.clear();
            return;
        }
        if (c.baseLogoff > 0 && !loggedOff && t - homeSince >= 120 && g.nd > 14) { loggedOff = true; st = St.ABSENT; backAt = t + c.baseLogoff; p.pos = far; p.absent = true; return; }
        if (c.baseLeave && !g.hasLoot && t - homeSince >= 150 && g.active.isEmpty() && g.hp01() > .7) { cur.setDoor(a.room, false); st = St.OUT; g.cur = -1; p.way.clear(); return; }
        boolean threat = g.nd < 8, atDoor = c.baseFight && threat;
        step(atDoor ? cur.doorIn() : cur.bedPos(), c.playerWalk * .8);
        if (foe != null && threat) {
            double d = Echo.flat(foe.pos, p.pos); Vec to = new Vec(foe.pos.x() - p.pos.x(), 0, foe.pos.z() - p.pos.z()).norm();
            p.turn(to);
            double wind = foe.windup > 0 ? (double) foe.windup / Math.max(1, a.eWindup()) : 0;
            if (p.shieldOn && wind > 0 && d < p.a.c.playerReach + 1.5) p.blocking = true;
            else if (d <= c.playerReach && Math.abs(p.angleTo(foe)) < 35 && p.charge >= p.cd() && (atDoor || d <= 2)) hit = p.swing(foe, false);
        } else if (g.hp01() < .6 && (p.foods > 0 || p.apples > 0) && g.nd > 6) g.eat(t);
    }
}
