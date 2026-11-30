package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.core.Organism;
import lastnative.goap.Actions.Spot;
import lastnative.sim.SimCfg;
import lastnative.sim.SimWorld;
import playerpredictor.FloodSpace;
import playerpredictor.PlayerPredictor;
import org.junit.jupiter.api.Test;

class PeekTest {
    static final Vec HOME = HuntBrainTest.HOME, PLAYER = HuntBrainTest.PLAYER;

    /** Peek spots are the clear-sight spots outside the player's screen cone; spots in front or without sight are not. */
    @Test
    void peekSpotIsOutsideTheScreenCone() {
        Config config = new Config();
        HuntPlanner planner = new HuntPlanner(null, config);
        Vec eye = new Vec(40.5, 2.6, 30.5); // the player looks west (-x)
        List<Spot> spots = List.of(
            new Actions.Spot(new Vec(30.5, 1, 30.5), false, 0, true, true),  // 10 blocks ahead: on the screen
            new Actions.Spot(new Vec(40.5, 1, 40.5), true, 0, true, true),   // 10 blocks south: 90 degrees off the look
            new Actions.Spot(new Vec(40.5, 1, 36.5), true, 0, false, true)); // off the look but no clear line
        var q = new HuntPlanner.Query(HOME, 0, List.of(), eye, new Vec(-1, 0, 0), new Goals.Motives(0, .5, 0, 0, eye), false,
            Set.of(), List.of(), new HuntPlanner.Sit(false, false, false, eye));
        assertEquals(Set.of(1), planner.watchSpots(q, spots));
    }

    /** Exits come from a real sighting only: hearing neither reads the live view nor adds exit forecasts. */
    @Test
    void exitsOnlyAfterSightNotHearing() {
        PlayerPredictor.View view = new PlayerPredictor.View(null, Map.of(), List.of(), List.of(), List.of(), List.of(), 0, 0L,
            new PlayerPredictor.Space("ROOM", 1, true, 1, 1, 1, true,
                List.of(new FloodSpace.Exit("door", new FloodSpace.Vec(40.5, 1, 40.5), .9, List.of()))), List.of(), Map.of());
        Config config = new Config();
        Organism o = new Organism();
        o.pos = HOME; o.home = HOME; o.placed = true;
        HuntBrain c = new HuntBrain(o, config, new SimWorld(SimCfg.load(), config, 64, 24, 64), null);
        int[] reads = {0};
        c.live(() -> { reads[0]++; return view; });
        for (long t = 0; t < 60; t++) c.tick(HuntBrainTest.hearing(t, new Heard(SoundType.STEP, PLAYER, 1, .3, "player", t, t, true)), false, false);
        assertEquals(0, reads[0]);
        assertFalse(hasExit(c));
        for (long t = 100; t < 100 + HuntBrain.STARE; t++) c.tick(HuntBrainTest.percept(t, List.of(HuntBrainTest.SIGHT), false), false, false);
        assertTrue(reads[0] >= 1);
        assertTrue(hasExit(c));
    }

    static boolean hasExit(HuntBrain c) { return c.beliefs().stream().anyMatch(f -> f.source().equals("exit")); }
}
