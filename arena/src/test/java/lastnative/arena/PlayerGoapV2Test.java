package lastnative.arena;

import static lastnative.arena.PlayerGoap.*;
import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.util.*;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/** PlayerGoap v2 (playerV2): shelter as planner actions, learned weights, backdated credit. v1 stays the default. */
@Tag("arena")
class PlayerGoapV2Test {
    private static Arena arena(String over) {
        JsonObject o = JsonParser.parseString("{\"player\":\"goap\",\"terrain\":\"flat\",\"echoes\":2,\"brain\":\"scripted\",\"pillars\":0,\"width\":64,\"depth\":64,\"spawnDist\":20,\"tune\":{\"beam\":0}," + over + "}").getAsJsonObject();
        return new Arena(ArenaConfig.of(new JsonObject(), o, "t"), null);
    }

    private static double[] costs() { double[] c = new double[12]; Arrays.fill(c, 5); return c; }

    private static String first(int facts, double[] cs) {
        double[] pr = new double[4]; pr[2] = 30;
        var plan = plan2(facts, pr, cs);
        return plan == null || plan.steps().isEmpty() ? null : plan.steps().get(0).name();
    }

    @Test void v1IsTheDefault() {
        assertFalse(new ArenaConfig().playerV2);
        Arena a = arena("\"ticks\":10");
        assertEquals(ACTS.size(), a.players.get(0).gp.mixA.length);
        for (double x : a.players.get(0).gp.wt) assertEquals(1.0, x);
    }

    @Test void shelterActionsNeedTheirRealPreconditions() {
        int base = L | TS | SU; // surrounded: only shelter / run / cover can reach SURVIVE
        double[] cs = pad(costs()); cs[RUN] = cs[COVER] = cs[BREAK] = cs[ENGAGE] = cs[SNEAK2] = 1000;
        assertEquals("barricade", first(base | BL2, cs));
        cs[PIL2] = 1; assertNotEquals("pillar", first(base | BL3, cs), "pillar needs 4 blocks");
        assertEquals("pillar", first(base | BL2 | BL3 | BL4, cs));
        cs[SHELTER] = .5; cs[PIL2] = 5;
        assertNotEquals("dig", first(base | BL2 | BL3 | BL4, cs), "dig needs to stand on stone");
        assertEquals("dig", first(base | BL2 | BL3 | BL4 | ST, cs));
        assertNotEquals("dig", first(base | TC | BL2 | BL3 | BL4 | ST, cs), "dig is out with an Echo on top of me");
    }

    @Test void v2RoundsPlanAndExposeLearnerFeatures() {
        Arena a = arena("\"ticks\":10,\"playerV2\":true");
        PlayerGoap gp = a.players.get(0).gp;
        assertEquals(ACTS2.size(), gp.mixA.length);
        assertEquals(MF2, gp.macroX(5).length);
        assertEquals(0f, gp.macroX(5)[8], "no echo in strike range at the start");
    }

    @Test void damageIsAlsoCreditedToTheDecisionBeforeContact() {
        long[] at = {0, 40, 80};
        int[] act = {0, 0, 0};
        double[] base = new double[12];
        // hit at tick 90 only: the decision at 0 sees it discounted over 90 ticks; the backdated event at 30 gives it more
        double[] plain = returns(at, new long[] {90}, new double[] {-1}, .985);
        double[] back = returns(at, new long[] {30, 90}, new double[] {-.5, -1}, .985);
        assertTrue(back[0] < plain[0] - .4, "early decision gets the pre-contact blame");
        assertEquals(plain[2], back[2], 1e-12, "decisions after contact are unaffected");
        assertTrue(label(act, at, new long[] {30, 90}, new double[] {-.5, -1}, .985, base)[0] == false);
    }

    @Test void valueBaselineLearnsTheTimeInRoundValue() {
        Value v = new Value();
        Random r = new Random(3);
        for (int i = 0; i < 3000; i++) { double t = r.nextDouble(); v.fit(t, 2 - 4 * t + 3 * t * t + .1 * r.nextGaussian()); }
        assertEquals(2 - 2 + .75, v.v(.5), .05, "V(t) recovers the value curve");
        Value c = v.copy(); c.fit(0, 100);
        assertNotEquals(c.w[0], v.w[0], "copy is independent");
    }

    @Test void stillPlayerAtTheBottomOfAWaterPitSwimsUpInsteadOfDrowning() {
        Arena a = arena("\"ticks\":10");
        Player p = a.players.get(0);
        int bx = p.pos.bx(), by = p.pos.by(), bz = p.pos.bz();
        for (int x = bx - 3; x <= bx + 3; x++) for (int z = bz - 3; z <= bz + 3; z++) for (int y = by - 5; y < by; y++) a.room.set(x, y, z, Room.WATER);
        p.ph.y = by - 5; p.pos = p.ph.pos(); p.wx = p.wz = 0;
        double hp = p.hp; boolean surfaced = false;
        for (int t = 0; t < 900; t++) { p.finish(p.pos); surfaced |= p.ph.air == Phys.AIR && p.pos.y() > by - 3; }
        assertTrue(surfaced, "head came out of the water");
        assertEquals(hp, p.hp, 1e-9, "no drowning damage");
    }

    @Test void weightsMoveAlongThePerturbationWhenTheRoundBeatsTheMean() {
        Arena a = arena("\"ticks\":10,\"playerV2\":true,\"pTuneSigma\":.2,\"pTuneLr\":.1");
        PlayerGoap gp = a.players.get(0).gp;
        assertNotNull(gp.eps);
        Brain b = gp.br;
        b.rs[0] = 0; b.rs[1] = 4; b.rs[2] = 5;
        double[] before = b.theta.clone();
        gp.roundR = 6; // z = 3 (clamped)
        gp.tuneWeights();
        for (int i = 0; i < TH_N; i++) if (gp.eps[i] != 0) assertEquals(Math.signum(gp.eps[i]), Math.signum(b.theta[i] - before[i]), "weight " + i);
        double[] mid = b.theta.clone();
        gp.roundR = -6;
        b.rs[0] = 0; b.rs[1] = 4;
        gp.tuneWeights();
        for (int i = 0; i < TH_N; i++) if (gp.eps[i] != 0) assertTrue(Math.signum(gp.eps[i]) * (b.theta[i] - mid[i]) < 0, "weight " + i + " should move against eps");
        var s = b.snapshot(); b.theta[0] = .9; b.restore(s);
        assertEquals(s.th()[0], b.theta[0]);
    }

    @Test void barricadeDoesNotForceARunInV2() {
        Arena a = arena("\"ticks\":10,\"playerV2\":true,\"personality\":\"turtle\"");
        PlayerGoap gp = a.players.get(0).gp;
        gp.shMode = BARR; gp.shPhase = 0;
        a.echoes.get(0).pos = a.players.get(0).pos.add(3, 0, 0); gp.know(a.echoes.get(0), 0);
        for (long t = 1; t < 30 && gp.shMode >= 0; t++) a.players.get(0).tick(t);
        assertEquals(-1, gp.forced);
    }

    @Test void unfinishedShelterGoesThroughThePlannerInV2ButAbortsInV1() {
        for (boolean v2 : new boolean[] {false, true}) {
            Arena a = arena("\"ticks\":10,\"playerV2\":" + v2 + ",\"personality\":\"turtle\"");
            Player p = a.players.get(0); PlayerGoap gp = p.gp;
            gp.shMode = BARR; gp.shPhase = 0; gp.cur = SHELTER;
            a.echoes.get(0).pos = p.pos.add(2, 0, 0);
            p.tick(1);
            int decisions = Arrays.stream(gp.mixA).sum();
            if (v2) { assertTrue(gp.shDecideAt > 0, "no decision at the trigger"); assertTrue(decisions >= 1); }
            else { assertEquals(0L, gp.shDecideAt); assertTrue(gp.shMode < 0, "v1 must still abort the unfinished shelter"); }
        }
    }

    @Test void knockedOffThePillarTopEndsTheShelterAsAFailedAttempt() {
        Arena a = arena("\"ticks\":10,\"playerV2\":true,\"personality\":\"turtle\"");
        Player p = a.players.get(0); PlayerGoap gp = p.gp;
        assertTrue(gp.learning);
        gp.shMode = PILLAR; gp.shPhase = 1; gp.shBase = p.pos.by(); gp.cur = PIL2; gp.holdUntil = 10_000; // holding, but standing at the base: off the top
        Att o = new Att(PIL2, new float[MF2], 0, 1, false, 0, 0);
        gp.open.add(o);
        p.tick(1);
        assertEquals(1, gp.shFailAt, "broken shelter ends at once");
        assertFalse(gp.holding(), "no hold left to freeze in");
        assertTrue(gp.closed.contains(o) && !o.ok, "its attempt is scored a failure");
    }

    @Test void pillarUnderARoofStallsAndHandsBackToThePlanner() {
        Arena a = arena("\"ticks\":10,\"playerV2\":true,\"personality\":\"turtle\"");
        Player p = a.players.get(0); PlayerGoap gp = p.gp;
        int x = p.pos.bx(), y = p.pos.by(), z = p.pos.bz();
        a.room.set(x, y + 2, z, Room.STONE);
        gp.cur = PIL2; gp.shMode = -1;
        for (int i = 0; i < 4; i++) p.tick(1); // let it settle on the ground
        gp.cur = PIL2; gp.shMode = PILLAR; gp.shPhase = 0; gp.shBase = p.pos.by(); gp.shProgAt = 5; gp.shProgY = gp.shBase;
        for (long t = 5; t < 120 && gp.shFailAt < 0; t++) p.tick(t);
        assertTrue(gp.shFailAt > 0, "a pillar that cannot rise must give up");
    }

    @Test void attemptsAreScoredByTheirOwnTestAndTheLongHorizon() {
        Arena a = arena("\"ticks\":10,\"playerV2\":true");
        PlayerGoap gp = a.players.get(0).gp;
        Brain b = gp.br;
        Att reached = new Att(GO_LOOT, new float[MF2], 0, 1, false, 30, 0); reached.got = true;
        Att hurt = new Att(GO_LOOT, new float[MF2], 0, 1, false, 30, 0); hurt.got = true; hurt.loss = .5;
        Att runLate = new Att(RUN, new float[MF2], 0, 1, false, 5, 0); // never got away, but the loot came 300 ticks later at no cost
        gp.open.addAll(List.of(reached, hurt, runLate));
        gp.tLoot = 300;
        gp.pathLog.add(new long[] {0, RUN}); // RUN ran on the way to the loot; the shelter did not
        int n = b.mrows.size();
        gp.settleAttempts(TRIAL, false);
        assertTrue(reached.ok); assertFalse(hurt.ok, "cost outweighs reaching it"); assertFalse(runLate.ok);
        assertEquals(Math.pow(.5, 300.0 / LONG_HALF), runLate.late, 1e-9);
        assertEquals(List.of(true, false, true), b.mrows.subList(n, n + 3).stream().map(Row::good).toList(), "late credit turns the cheap failure into a success");
        Att off = new Att(BARR2, new float[MF2], 0, 1, false, 5, 0);
        gp.open.add(off); gp.settleAttempts(TRIAL, false);
        assertEquals(0, off.late, "an action that was not on the realised path gets no late credit");
        Att safe = new Att(PIL2, new float[MF2], 0, 1, false, 5, 0);
        gp.open.add(safe);
        gp.settleAttempts(TRIAL + 50, true);
        assertFalse(safe.ok, "a death fails every open attempt");
    }
}
