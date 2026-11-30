package lastnative.arena;

import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.JsonObject;
import java.util.*;
import lastnative.core.Api.Vec;
import lastnative.nav.Nav;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/** The voxel arena: MC physics, routing around obstacles, line of sight, and one short episode on the real HuntBrain. */
@Tag("arena")
class ArenaVoxelTest {
    private static Room flat() { return new Room(48, 48, 0, new Random(1)); }
    private static void trunk(Room r, int x, int z) { for (int y = Room.FLOOR; y < Room.FLOOR + 6; y++) r.set(x, y, z, Room.LOG); }

    @Test void physJumpsOntoOneBlockStep() {
        Room r = flat();
        int cx = (int) r.centre.x(), cz = (int) r.centre.z();
        r.set(cx + 2, Room.FLOOR, cz, Room.STONE);
        Phys p = Phys.player(r, new Vec(cx + .5, Room.FLOOR, cz + .5));
        for (int t = 0; t < 60 && p.x <= cx + 2.5; t++) p.tick(4.3 / 20, 0, false, Double.NaN);
        assertTrue(p.x > cx + 2.5, "stopped at the step, x=" + p.x);
        for (int t = 0; t < 5; t++) p.tick(0, 0, false, Double.NaN);
        assertEquals(Room.FLOOR + 1, p.y, 1e-6);
        assertTrue(p.ground);
    }

    @Test void pathAndHuntPathGoAroundATree() {
        Room r = flat();
        int cx = (int) r.centre.x(), cz = (int) r.centre.z();
        trunk(r, cx, cz);
        Vec a = new Vec(cx - 5.5, Room.FLOOR, cz + .5), b = new Vec(cx + 6.5, Room.FLOOR, cz + .5);
        List<Vec> way = r.path(a, b);
        assertFalse(way.isEmpty());
        for (Vec v : way) assertFalse(v.bx() == cx && v.bz() == cz, "path crosses the trunk");
        assertTrue(way.stream().anyMatch(v -> v.bz() != cz), "no detour");
        var cfg = new Arena(ArenaConfig.of(new JsonObject(), new JsonObject(), "t"), null).cfg;
        var steps = Nav.huntPath(r, a, b, List.of(), true, cfg).steps();
        assertFalse(steps.isEmpty());
        for (var s : steps) assertFalse(s.pos().bx() == cx && s.pos().bz() == cz, "huntPath crosses the trunk");
        assertTrue(steps.stream().anyMatch(s -> s.pos().bz() != cz), "huntPath: no detour");
    }

    @Test void visualClearLostBehindTrunk() {
        Room r = flat();
        int cx = (int) r.centre.x(), cz = (int) r.centre.z();
        Vec a = new Vec(cx - 5.5, Room.FLOOR + 1.6, cz + .5), b = new Vec(cx + 6.5, Room.FLOOR + 1.6, cz + .5);
        assertTrue(r.visualClear(a, b));
        trunk(r, cx, cz);
        assertFalse(r.visualClear(a, b));
    }

    /** Real HuntBrain on Phys: an Echo walks up to an idle player and strikes (the player takes damage). */
    @Test void realBrainReachesIdlePlayer() {
        JsonObject o = new JsonObject();
        o.addProperty("ticks", 900); o.addProperty("echoes", 1); o.addProperty("player", "idle");
        o.addProperty("pressure", false); o.addProperty("walls", 0); o.addProperty("pillars", 0);
        var t = new JsonObject(); t.addProperty("beam", 0); o.add("tune", t);
        Arena a = new Arena(ArenaConfig.of(new JsonObject(), o, "episode").withSeed(1), null);
        a.run();
        Player pl = a.players.get(0);
        assertTrue(pl.hp < a.c.playerHealth || pl.dead, "the Echo never reached strike range, hp=" + pl.hp);
    }
}
