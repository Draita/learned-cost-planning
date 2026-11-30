package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.core.Organism;
import lastnative.sim.SimCfg;
import lastnative.sim.SimWorld;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

/** Hunt outcome values, the side / chase-held / packmate / signal features and the signal action. */
class PackSignalTest {
    static final Vec HOME = new Vec(30.5, 1, 30.5);
    final Config config = new Config();
    final SimWorld world = new SimWorld(SimCfg.load(), config, 64, 24, 64);

    @AfterEach void reset() { Tune.set("maxMoves", 3); Tune.set("feat", 1); Tune.set("signalExplore", .03); }

    HuntBrain brain() {
        Organism o = new Organism();
        o.pos = HOME; o.home = HOME; o.placed = true;
        return new HuntBrain(o, config, world, null);
    }

    @Test void outcomeValues() {
        var b = brain();
        assertEquals(.6, b.outcome(true, false, false, 0), 1e-9);
        assertEquals(.8, b.outcome(true, true, false, 0), 1e-9);
        assertEquals(.8, b.outcome(true, false, true, 0), 1e-9);
        assertEquals(1, b.outcome(true, true, true, 0), 1e-9);
        assertEquals(HuntBrain.NOMISS, b.outcome(false, false, false, 0), 1e-9);
        assertEquals(.3, b.outcome(true, false, false, .3), 1e-9);   // loss scales it
        assertEquals(0, b.outcome(true, true, true, 1), 1e-9);       // a hit that cost the Echo its life: loss 1
        assertEquals(0, b.outcome(false, false, false, 1), 1e-9);
        assertTrue(b.outcome(true, false, false, 0) >= HuntBrain.GOOD);
        assertTrue(b.outcome(true, false, false, .2) < HuntBrain.GOOD);
        assertEquals(60, HuntBrain.STRIKE);
    }

    static HuntPlanner.Query query() {
        return new HuntPlanner.Query(HOME, 0, List.of(new Actions.Forecast(new Vec(40.5, 1, 30.5), .8, 0, "last-seen")),
            new Vec(40.5, 2.6, 30.5), new Vec(-1, 0, 0), new Goals.Motives(.6, .3, 0, 0, new Vec(40.5, 1, 30.5)),
            true, Set.of(), List.of(), new HuntPlanner.Sit(false, false, false, null));
    }

    static HuntPlanner.Hunt hunt() { return new HuntPlanner.Hunt(6, 0, 2, false, 20, null, false); }

    @Test void featuresFilledAndOffIsNaN() {
        var p = new HuntPlanner(world, config);
        p.chaseHeld = 1;
        p.mates = List.of(new HuntPlanner.Mate(new Vec(35.5, 1, 30.5), new Vec(41.5, 1, 30.5), 40));
        p.heard = new double[] {12, 30, Double.NaN, Double.NaN};
        var r = p.think(query(), hunt());
        assertNotNull(r.spots());
        double[] x = p.x("move/1/w");
        assertEquals(HuntPlanner.FEATURES, x.length);
        assertEquals(1, x[HuntPlanner.HELD]);
        assertFalse(Double.isNaN(x[HuntPlanner.SIDE]));
        assertFalse(Double.isNaN(x[HuntPlanner.METEA]));
        assertFalse(Double.isNaN(x[HuntPlanner.MSPOT]));
        assertEquals(12, x[HuntPlanner.SIGA]);
        assertEquals(30, x[HuntPlanner.SIGA + 1]);
        assertTrue(Double.isNaN(x[HuntPlanner.SIGB]));
        Tune.set("feat", 0);
        p.think(query(), hunt());
        x = p.x("move/1/w");
        for (int i = HuntPlanner.SIDE; i < HuntPlanner.FEATURES; i++) assertTrue(Double.isNaN(x[i]), "slot " + i);
    }

    @Test void signalActionSetsSaidOnceAndCostsLittle() {
        var a = Actions.signal("signalA", new Tune());
        var s = new Actions.State(0, 0, 1, -1, false, false, 0, false, false);
        assertTrue(a.pre().test(s));
        var t = a.effect().apply(s);
        assertTrue(t.said());
        assertFalse(a.pre().test(t));
        assertEquals(s.chance(), t.chance(), 1e-12);
        assertEquals(.05, a.cost().applyAsDouble(s), 1e-12);
    }

    @Test void signalsAreOfferedOnlyWhenReadyAndHeardAreKept() {
        Tune.set("signalExplore", 1);
        var p = new HuntPlanner(world, config);
        p.signalReady = false;
        for (int i = 0; i < 20; i++) { var r = p.think(query(), hunt()); if (r.plan() != null) assertTrue(r.plan().steps().stream().noneMatch(a -> a.name().startsWith("signal"))); }
        p.signalReady = true;
        boolean any = false;
        for (int i = 0; i < 20; i++) { var r = p.think(query(), hunt()); any |= r.plan() != null && r.plan().steps().stream().anyMatch(a -> a.name().startsWith("signal")); }
        assertTrue(any, "with exploration 1 a signal step is offered");
    }

    @Test void brainHandsOutOneSignalAndRemembersHearing() {
        var b = brain();
        assertEquals(0, b.takeSignal());
        b.heardSignal(1, 20);
        assertEquals(0, b.takeSignal());
        assertEquals(.2, b.knob("signalCost") * 4, 1e-9);
    }
}
