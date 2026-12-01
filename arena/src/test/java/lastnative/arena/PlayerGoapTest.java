package lastnative.arena;

import static lastnative.arena.PlayerGoap.*;
import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.util.*;
import lastnative.core.Api.Vec;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/** The arena raider: planner goals, credit labels, run-away cell, bridging, pillar, dig-in, gear, snapshots. */
@Tag("arena")
class PlayerGoapTest {
    private static double[] costs(boolean low, int blocks) { return baseCosts(30, 60, 1, low, blocks, 0, 0, 15); }

    private static List<String> steps(int facts, double[] pr, double[] cs) {
        var plan = PlayerGoap.plan(facts, pr, cs);
        assertNotNull(plan, "no plan for facts " + facts);
        return plan.steps().stream().map(x -> x.name()).toList();
    }

    private static Arena arena(String over) {
        JsonObject o = JsonParser.parseString("{\"player\":\"goap\",\"terrain\":\"flat\",\"echoes\":2,\"brain\":\"scripted\",\"pillars\":0,\"width\":64,\"depth\":64,\"spawnDist\":20,\"tune\":{\"beam\":0}," + over + "}").getAsJsonObject();
        return new Arena(ArenaConfig.of(new JsonObject(), o, "t"), null);
    }

    @Test void everyGoalPlans() {
        int[] facts = {L, L, L | TS | TC | HF | LO, L | TS | TC};
        for (int g = 0; g < 4; g++) {
            double[] pr = new double[4]; pr[g] = 30;
            assertFalse(steps(facts[g], pr, costs(false, 12)).isEmpty(), "goal " + g);
        }
    }

    @Test void lootThenEscapeWhenUnthreatened() {
        assertEquals(List.of("go_loot", "grab_loot"), steps(L | SF | HF, prio("mixed", L | SF | HF, true), costs(false, 12)));
        int held = L | HL | SF | HF; // loot in hand: the escape goal leads
        assertEquals(List.of("go_exit"), steps(held, prio("mixed", held, true), costs(false, 12)));
    }

    @Test void breaksLineOfSightWhenSurroundedAtLowHp() {
        int f = L | TS | TC | SU | LO;
        for (String pers : PERS) { double[] cs = costs(true, 0); cs[GO_LOOT] += 20; cs[GO_EXIT] += 20; assertEquals("break_los", steps(f, prio(pers, f, true), cs).get(0), pers); } // the way to the loot runs through them (the danger term of baseCosts)
    }

    @Test void advantageRewardsTheLootReachingDecision() {
        long[] at = {0, 20, 40, 60}; int[] act = {GO_LOOT, GO_LOOT, GO_LOOT, GRAB};
        double[] base = new double[ACTS.size()]; base[GO_LOOT] = 2; base[GRAB] = 2;
        // hurt twice on the way (-.06 per hp x 10), then the loot (+10) and the escape (+15)
        boolean[] won = label(act, at, new long[] {30, 50, 100, 160}, new double[] {-.6, -.6, 10, 15}, .97, base);
        for (boolean b : won) assertTrue(b, "winning round decision labelled bad");
        boolean[] lost = label(act, at, new long[] {30, 50, 100}, new double[] {-.6, -.6, -15}, .97, base);
        for (boolean b : lost) assertFalse(b, "dying round decision labelled good");
        double[] g = returns(at, new long[] {100}, new double[] {10}, .97);
        assertTrue(g[0] < g[3] && g[3] < 10, "returns grow towards the reward");
    }

    @Test void runAwayPicksACoveredCellAwayFromTwoEchoes() {
        Arena a = arena("\"ticks\":10");
        Player p = a.players.get(0); PlayerGoap gp = p.gp;
        int cx = (int) a.room.centre.x(), cz = (int) a.room.centre.z();
        for (int z = cz - 7; z <= cz + 7; z++) for (int y = Room.FLOOR; y < Room.FLOOR + 4; y++) a.room.set(cx + 5, y, z, Room.STONE); // wall east of the player
        p.ph.tp(new Vec(cx + .5, Room.FLOOR, cz + .5)); p.pos = p.ph.pos();
        a.echoes.get(0).pos = new Vec(cx - 7.5, Room.FLOOR, cz - 2.5); a.echoes.get(1).pos = new Vec(cx - 7.5, Room.FLOOR, cz + 3.5);
        for (Echo e : a.echoes) gp.know(e, 0);
        Vec v = gp.pickCell(RUN);
        assertNotNull(v);
        double cur = Math.min(Echo.flat(a.echoes.get(0).pos, p.pos), Echo.flat(a.echoes.get(1).pos, p.pos));
        for (Echo e : a.echoes) {
            assertTrue(Echo.flat(e.pos, v) > cur + 4, "not away from " + e.pos + " -> " + v);
            assertFalse(a.room.visualClear(e.pos.add(0, 1.6, 0), v.add(0, 1.6, 0)), "cell is in sight of " + e.pos);
        }
    }

    @Test void bridgesAGapWhenThereIsNoRoute() {
        Arena a = arena("\"ticks\":10,\"placeBlocks\":12");
        a.echoes.clear();
        Player p = a.players.get(0);
        int cx = (int) a.room.centre.x(), cz = (int) a.room.centre.z();
        for (int x = cx - 9; x <= cx - 7; x++) for (int z = a.room.z0 + 1; z < a.room.z0 + a.room.d - 1; z++) for (int y = Room.Y0; y < Room.FLOOR; y++) a.room.set(x, y, z, Room.AIR);
        p.ph.tp(new Vec(cx - 12.5, Room.FLOOR, cz + .5)); p.pos = p.ph.pos(); p.goal = a.room.nests[0];
        assertTrue(a.room.path(p.pos, p.goal).isEmpty(), "gap should block the route");
        for (long t = 1; t <= 500 && p.pos.x() < cx - 5; t++) p.tick(t);
        assertTrue(p.pos.x() >= cx - 6, "did not cross: x=" + (p.pos.x() - cx));
        assertTrue(p.gp.placed >= 3 && !p.dead);
    }

    @Test void pillarsUpAndDigsIn() {
        Arena a = arena("\"ticks\":10");
        a.echoes.clear();
        Player p = a.players.get(0); PlayerGoap gp = p.gp;
        int cx = (int) a.room.centre.x(), cz = (int) a.room.centre.z();
        p.ph.tp(new Vec(cx + .5, Room.FLOOR, cz + .5)); p.pos = p.ph.pos();
        long t = 0;
        for (; t < 5; t++) p.tick(t);
        gp.shMode = PILLAR; gp.shPhase = 0; gp.shBase = Room.FLOOR; gp.digAt = t;
        for (; t < 200 && p.pos.y() < Room.FLOOR + 3.9; t++) p.tick(t);
        assertTrue(p.pos.y() >= Room.FLOOR + 3.9, "pillar height " + p.pos.y());
        p.gp.endRound(false);
        assertEquals(Room.AIR, a.room.at(cx, Room.FLOOR, cz), "blocks restored");
        // dig in: two blocks down, seal overhead
        Arena b = arena("\"ticks\":10");
        b.echoes.clear();
        Player q = b.players.get(0);
        q.ph.tp(new Vec(cx + .5, Room.FLOOR, cz + .5)); q.pos = q.ph.pos();
        for (t = 0; t < 5; t++) q.tick(t);
        q.gp.shMode = DIG; q.gp.shPhase = 0; q.gp.digAt = t; q.gp.shBase = Room.FLOOR;
        for (; t < 120 && q.gp.shPhase < 2; t++) q.tick(t);
        assertEquals(2, q.gp.shPhase, "never sealed");
        assertTrue(q.pos.y() <= Room.FLOOR - 1.9, "not in the hole: " + q.pos.y());
        assertEquals(Room.STONE, b.room.at(cx, (int) Math.floor(q.pos.y()) + 2, cz));
    }

    @Test void gearTiersFollowTheTableAndPower() {
        var c = ArenaConfig.of(new JsonObject(), JsonParser.parseString("{\"gear\":\"netherite\"}").getAsJsonObject(), "g");
        c.gearPower = 1;
        var g = Player.gear(c, 0);
        assertEquals(8, g.dmg()); assertEquals(20, g.armor()); assertEquals(12, g.tough()); assertEquals(2, g.apples()); assertEquals(.1, g.kb(), 1e-9); assertTrue(g.shield());
        c.gearPower = 0;
        g = Player.gear(c, 0);
        assertEquals(4, g.dmg()); assertEquals(0, g.armor()); assertEquals(0, g.apples()); assertFalse(g.shield());
        c.gearPower = .5; c.gear = "iron";
        g = Player.gear(c, 0);
        assertEquals(5, g.dmg()); assertEquals(7.5, g.armor());
        c.gear = "progress"; c.rounds = 40;
        assertEquals("none", Player.gear(c, 0).name()); assertEquals("netherite", Player.gear(c, 39).name());
    }

    @Test void snapshotRestoreAndFrozen() {
        Arena a = arena("\"ticks\":10");
        Brain b = brain(a);
        b.mrows.add(new Row(0, new float[MF], true)); b.mb[0] = 1.5; b.rounds = 7; b.version = 2;
        var s = b.snapshot();
        b.mb[0] = 9; b.rounds = 8; b.mrows.clear();
        b.restore(s);
        assertEquals(1.5, b.mb[0]); assertEquals(7, b.rounds); assertEquals(1, b.mrows.size());
        assertTrue(b.eps() > 0);
        a.players.get(0).gp.frozen(true);
        assertEquals(0, b.eps());
    }

    @Test void baseCellsAreRoomIndependent() {
        var b = new PlayerBase.Base(10, 20, 64);
        long walls = b.cells().stream().filter(x -> x[3] == Room.STONE).count(), doors = b.cells().stream().filter(x -> x[3] == Room.DOOR).count();
        assertEquals(25 + 16 * 2 - 2, walls, "roof 25 + 16 wall columns x 2 - 2 door cells");
        assertEquals(2, doors);
        assertTrue(b.solidAt(10, 64, 22) && b.solidAt(8, 65, 20) && b.solidAt(10, 66, 20) && !b.solidAt(10, 64, 20));
        assertTrue(b.contains(b.bedPos()) && !b.contains(b.doorOut()));
    }

    @Test void baseLeavesLootsAndComesBack() {
        Arena a = arena("\"personality\":\"base\",\"spawnDist\":25,\"lootTicks\":60");
        a.echoes.clear();
        Player p = a.players.get(0);
        var bs = PlayerBase.bases(a);
        assertEquals(1, bs.size());
        assertTrue(bs.get(0).contains(p.pos), "starts inside");
        assertTrue(a.room.solid(bs.get(0).cx - 2, bs.get(0).gy, bs.get(0).cz), "walls built");
        boolean out = false;
        for (long t = 1; t < 4000 && !p.escaped; t++) { p.tick(t); out |= !bs.get(0).contains(p.pos); }
        assertTrue(out, "never left");
        assertTrue(p.escaped && p.gp.hasLoot, "no loot trip home: " + p.pos + " st=" + p.gp.bb.st);
        assertTrue(bs.get(0).contains(p.pos));
        p.gp.endRound(false);
        assertEquals(Room.AIR, a.room.at(bs.get(0).cx - 2, bs.get(0).gy, bs.get(0).cz), "base removed");
    }

    @Test void baseLogoffParksTheBodyAndReturns() {
        Arena a = arena("\"personality\":\"base\",\"spawnDist\":25,\"baseLeave\":false,\"baseLogoff\":200");
        a.echoes.clear();
        Player p = a.players.get(0);
        boolean away = false; long back = -1;
        for (long t = 1; t < 800; t++) { p.tick(t); if (p.absent) away = true; else if (away && back < 0) back = t; }
        assertTrue(away && back > 0, "no logoff");
        assertTrue(PlayerBase.bases(a).get(0).contains(p.pos), "back in the bed");
    }
}
