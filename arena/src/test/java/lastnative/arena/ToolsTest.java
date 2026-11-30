package lastnative.arena;

import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.JsonObject;
import java.util.*;
import lastnative.core.Api.Vec;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/** Arena tools (Tools.java): bow, pearl, lava, fire, fences, doors; and "tools off = old behaviour". */
@Tag("arena")
class ToolsTest {
    private static Arena arena(boolean tools, String... kv) {
        JsonObject o = new JsonObject();
        o.addProperty("ticks", 300); o.addProperty("echoes", 1); o.addProperty("player", "idle");
        o.addProperty("pressure", false); o.addProperty("walls", 0); o.addProperty("pillars", 0);
        o.addProperty("tools", tools);
        for (int i = 0; i + 1 < kv.length; i += 2) { try { o.addProperty(kv[i], Double.parseDouble(kv[i + 1])); } catch (NumberFormatException x) { o.addProperty(kv[i], kv[i + 1]); } }
        var t = new JsonObject(); t.addProperty("beam", 0); o.add("tune", t);
        return new Arena(ArenaConfig.of(new JsonObject(), o, "tools").withSeed(3), null);
    }

    private static void place(Player p, Vec v) { p.ph.tp(v); p.pos = p.ph.pos(); }

    @Test void arrowDamageScalesWithChargeAndFliesOnAnArc() {
        Arena a = arena(true);
        Player p = a.players.get(0);
        assertEquals(16, p.arrows, "default quiver");
        assertEquals(3, a.tools.dmg(0), 1e-9);
        assertEquals(10, a.tools.dmg(1), 1e-9);
        assertTrue(a.tools.dmg(.5) > 3 && a.tools.dmg(.5) < 10);
        Vec eye = Tools.eye(p);
        a.tools.launch(p, eye, new Vec(1, 0, 0), 1, 3); // horizontal: gravity must pull it down while it travels
        var w = a.tools.arrows.get(0);
        double y0 = w.y;
        for (int i = 0; i < 6 && !a.tools.arrows.isEmpty(); i++) a.tools.tick(i);
        assertEquals(15, p.arrows);
        if (!a.tools.arrows.isEmpty()) { assertTrue(w.x > eye.x() + 5, "flew forward"); assertTrue(w.y < y0 - .05, "no arc: y=" + w.y + " from " + y0); }
        assertFalse(Double.isNaN(w.y));
    }

    @Test void arrowHurtsEchoWithKnockbackAndCredit() {
        Arena a = arena(true, "arrowNoise", "0");
        Player p = a.players.get(0);
        Echo e = a.echoes.get(0);
        place(p, e.pos.add(-3, 0, 0));
        double hp = e.hp;
        Vec eye = Tools.eye(p), tp = e.pos.add(0, .9, 0);
        a.tools.launch(p, eye, tp.sub(eye).norm(), 1, 3);
        a.tools.tick(1);
        assertEquals(1, a.m.arrowHits);
        assertEquals(10, a.m.arrowDmg, 1e-9);
        assertTrue(e.hp < hp, "Echo not hurt");
    }

    @Test void bowNeedsLineOfSightAndArrows() {
        Arena a = arena(true);
        Player p = a.players.get(0);
        Echo e = a.echoes.get(0);
        place(p, e.pos.add(-4, 0, 0));
        int n = p.arrows;
        // wall between them
        int bx = (int) Math.floor((p.pos.x() + e.pos.x()) / 2);
        for (int y = Room.FLOOR; y < Room.FLOOR + 4; y++) for (int z = (int) e.pos.z() - 2; z <= (int) e.pos.z() + 2; z++) a.room.set(bx, y, z, Room.STONE);
        assertFalse(a.tools.shoot(p, e, 20), "shot through a wall");
        assertEquals(n, p.arrows);
        p.arrows = 0;
        assertFalse(a.tools.shoot(p, e, 20), "shot without arrows");
    }

    @Test void pearlLandsTwentyToFortyBlocksAwayForFivePoints() {
        for (double pitch = Tools.PEARL_PITCH_LO; pitch <= Tools.PEARL_PITCH_HI; pitch += .5) {
            double r = Tools.pearlRange(pitch, 1.62);
            assertTrue(r >= 19 && r <= 40, "pitch " + pitch + " lands " + r);
        }
        Arena a = arena(true);
        Player p = a.players.get(0);
        Vec from = p.pos;
        double hp = p.hp;
        assertTrue(a.tools.throwPearl(p, 45, 15, true));
        assertFalse(a.tools.throwPearl(p, 45, 15, true), "second pearl");
        for (int i = 0; i < 400 && p.pearlFlying; i++) a.tools.tick(i);
        assertFalse(p.pearlFlying);
        assertEquals(5, hp - p.hp, 1e-9);
        assertTrue(p.pos.dist(from) > 8, "moved only " + p.pos.dist(from));
        assertEquals(1, a.m.pearlsUsed);
        // distribution over random throws on a big flat room: median 20..40
        List<Double> d = new ArrayList<>();
        for (int i = 0; i < 40; i++) {
            Arena b = arena(true, "width", "120", "depth", "120", "terrain", "flat");
            Player q = b.players.get(0);
            place(q, new Vec(b.room.x0 + 30.5, Room.FLOOR, b.room.z0 + 30.5));
            Vec s = q.pos;
            b.tools.throwPearl(q, 45, b.tools.pearlPitch(), false);
            for (int k = 0; k < 400 && q.pearlFlying; k++) b.tools.tick(k);
            d.add(q.pos.dist(s));
        }
        Collections.sort(d);
        double med = d.get(d.size() / 2);
        assertTrue(med >= 18 && med <= 42, "median landing " + med);
    }

    @Test void lavaAndFireDamageAndBurn() {
        Arena a = arena(true);
        Player p = a.players.get(0);
        place(p, new Vec(a.room.x0 + 10.5, Room.FLOOR, a.room.z0 + 10.5));
        a.room.set(p.pos.bx(), Room.FLOOR, p.pos.bz(), Room.LAVA);
        double hp = p.hp;
        a.tools.tick(1);
        assertTrue(p.hp < hp, "lava did nothing");
        assertTrue(p.burnT > 0, "not burning");
        assertTrue(a.room.hazard(p.pos.bx(), Room.FLOOR, p.pos.bz()) && a.room.liquid(p.pos.bx(), Room.FLOOR, p.pos.bz()));
        // fire: placed by flint and steel on a block top, damages an Echo, burns it, burns out, does not spread
        Arena b = arena(true);
        Player q = b.players.get(0);
        Echo e = b.echoes.get(0);
        place(q, e.pos.add(-2, 0, 0));
        int fx = e.pos.bx(), fz = e.pos.bz();
        assertTrue(b.tools.light(q, fx, Room.FLOOR, fz, 0));
        assertEquals(Room.FIRE, b.room.at(fx, Room.FLOOR, fz));
        assertTrue(b.room.hazard(fx, Room.FLOOR, fz) && !b.room.liquid(fx, Room.FLOOR, fz));
        double ehp = e.hp;
        for (int t = 1; t <= 40; t++) b.tools.tick(t);
        assertTrue(e.hp < ehp, "fire did not hurt the Echo");
        assertTrue(b.m.fireDmgEcho > 0 && e.burnT > 0);
        int fires = 0;
        for (int x = fx - 3; x <= fx + 3; x++) for (int z = fz - 3; z <= fz + 3; z++) if (b.room.at(x, Room.FLOOR, z) == Room.FIRE) fires++;
        assertEquals(1, fires, "fire spread");
        for (int t = 41; t <= 500; t++) b.tools.tick(t);
        assertEquals(Room.AIR, b.room.at(fx, Room.FLOOR, fz), "fire never burned out");
        assertEquals(7, q.fires);
    }

    @Test void fenceBlocksMovementNotSight() {
        Room r = new Room(48, 48, 0, new Random(1));
        int cx = (int) r.centre.x(), cz = (int) r.centre.z();
        r.set(cx + 2, Room.FLOOR, cz, Room.FENCE);
        Phys p = Phys.player(r, new Vec(cx + .5, Room.FLOOR, cz + .5));
        for (int t = 0; t < 80; t++) p.tick(4.3 / 20, 0, t % 10 == 0, Double.NaN);
        assertTrue(p.x < cx + 2, "walked / jumped over the fence, x=" + p.x);
        Vec a = new Vec(cx - 3.5, Room.FLOOR + 1.6, cz + .5), b = new Vec(cx + 6.5, Room.FLOOR + 1.6, cz + .5);
        assertTrue(r.clear(a, b) && r.visualClear(a, b), "fence blocks sight");
        assertTrue(r.tall(cx + 2, Room.FLOOR, cz));
        r.set(cx + 2, Room.FLOOR, cz, Room.STONE);
        r.set(cx + 2, Room.FLOOR + 1, cz, Room.STONE);
        assertFalse(r.clear(a, b), "stone does not block sight");
    }

    @Test void doorCellsFollowModSemantics() {
        Room r = new Room(48, 48, 0, new Random(1));
        int x = (int) r.centre.x(), z = (int) r.centre.z(), y = Room.FLOOR;
        byte[] ts = {Room.DOOR, Room.DOOR_O, Room.GATE, Room.GATE_O, Room.TRAP, Room.TRAP_O, Room.FENCE};
        int[] want = {1, 3, 0, 0, 1, 3, 0}; // McWorld.doorState: DoorBlock manual closed 1 / open 3; TrapDoor closed 1 / open 3; FenceGate and fence 0
        for (int i = 0; i < ts.length; i++) { r.set(x + i, y, z, ts[i]); assertEquals(want[i], r.door(x + i, y, z), "door state of block " + ts[i]); }
        assertEquals(0, r.door(x + 20, y, z), "air");
        assertTrue(r.solid(x + 6, y, z), "fence solid");
        assertTrue(r.solid(x, y, z), "closed door solid");
        assertFalse(r.solid(x + 1, y, z), "open door passable");
        r.set(x + 8, y, z, Room.LAVA);
        assertTrue(r.liquid(x + 8, y, z) && r.hazard(x + 8, y, z) && !r.solid(x + 8, y, z));
        r.set(x + 9, y, z, Room.FIRE);
        assertTrue(r.hazard(x + 9, y, z) && !r.liquid(x + 9, y, z) && !r.solid(x + 9, y, z));
    }

    @Test void generatedWorldHasStructuresAndLavaWithoutBlockingNests() {
        Arena a = arena(true, "width", "120", "depth", "120");
        int lava = 0, door = 0, fence = 0;
        for (int x = a.room.x0; x < a.room.x0 + a.room.w; x++) for (int z = a.room.z0; z < a.room.z0 + a.room.d; z++) for (int y = Room.Y0; y < Room.Y0 + Room.H; y++) {
            byte t = a.room.at(x, y, z);
            if (t == Room.LAVA) lava++; else if (t == Room.DOOR || t == Room.DOOR_O) door++; else if (t == Room.FENCE || t == Room.GATE) fence++;
        }
        assertTrue(lava > 0 && door > 0 && fence > 0, "lava " + lava + " door " + door + " fence " + fence);
        for (Vec n : a.room.nests) assertTrue(a.room.free(n) && !a.room.hazard(n.bx(), n.by() - 1, n.bz()), "nest blocked");
        for (Echo e : a.echoes) assertTrue(a.room.free(e.pos), "Echo spawned inside a block");
    }

    @Test void toolsOffIsTheOldWorld() {
        Arena base = arena(false);
        // every per-tool switch set, master off: nothing changes
        Arena off = arena(false, "lavaPools", "5", "huts", "5", "fenceLines", "5", "quiver", "4");
        assertNull(off.tools);
        for (int x = base.room.x0; x < base.room.x0 + base.room.w; x++) for (int z = base.room.z0; z < base.room.z0 + base.room.d; z++) for (int y = Room.Y0; y < Room.Y0 + Room.H; y++) {
            byte t = base.room.at(x, y, z);
            assertTrue(t < Room.LAVA, "new block id with tools off: " + t);
            assertEquals(t, off.room.at(x, y, z));
        }
        assertEquals(0, off.players.get(0).arrows);
        assertEquals(0, off.players.get(0).pearls);
        base.run(); off.run();
        assertEquals(base.players.get(0).hp, off.players.get(0).hp, 1e-9);
        assertEquals(base.echoes.get(0).pos.x(), off.echoes.get(0).pos.x(), 1e-9);
        assertEquals(base.echoes.get(0).pos.z(), off.echoes.get(0).pos.z(), 1e-9);
    }
}
