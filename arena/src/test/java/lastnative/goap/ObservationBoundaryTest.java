package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.core.Organism;
import lastnative.sim.SimCfg;
import lastnative.sim.SimWorld;
import org.junit.jupiter.api.Test;

/** D1 truth-perturbation invariance: a silent player the Echo cannot see may move anywhere; its orders and plans stay the same. */
class ObservationBoundaryTest {
    static final Vec HOME = HuntBrainTest.HOME;
    private static long nanos;
    private static double verbExplore;
    /** The planner's wall-clock guard makes runs host- and JIT-dependent (the Arena lifts it too); the node cap is the deterministic bound this test needs. */
    @org.junit.jupiter.api.BeforeAll static void liftClock() { nanos = HuntPlanner.NANOS; HuntPlanner.NANOS = 1_000_000_000_000L; Tune.set("signalExplore", 0); verbExplore = Tune.of("verbExplore"); Tune.set("verbExplore", 0); } // exploring signals and verbs draw from a per-organism random stream (seeded from a random Organism id)
    @org.junit.jupiter.api.AfterAll static void restoreClock() { HuntPlanner.NANOS = nanos; Tune.set("signalExplore", .03); Tune.set("verbExplore", verbExplore); }
    static final Body BODY = new Body(HOME, new Vec(1, 0, 0), Vec.ZERO, Mode.WALK, true, false, 400, 400);

    /** Unseen tick. truth != null: the player stands at truth with line of sight to the Echo (behind it), which only server truth knows. */
    static Percept unseen(long t, Vec truth) {
        if (truth == null) return new Percept(t, BODY, List.of(), List.of(), List.of(), List.of(), 0, null, 0, false, false, List.of(), List.of());
        Vec eye = truth.add(0, 1.6, 0), look = HOME.sub(truth).norm();
        return new Percept(t, BODY, List.of(), List.of(), List.of(), List.of(), 0, null, 0, true, false,
            List.of(new Visibility("player", .8, true, false, 64, eye, look, truth, Vec.ZERO)),
            List.of(new HuntSight("player", new Seen("player", truth, Vec.ZERO, look, 1, 0, true, false, Activity.TRAVEL), "eye ray")));
    }

    /** One run: a stare at the player, then 600 unseen ticks; returns every intent and director order. */
    static List<Object> run(java.util.function.LongFunction<Vec> truth) {
        Config config = new Config();
        Organism o = new Organism();
        o.pos = HOME; o.home = HOME; o.placed = true;
        HuntBrain c = new HuntBrain(o, config, new SimWorld(SimCfg.load(), config, 64, 24, 64), null);
        DirectorHunt d = new DirectorHunt(config);
        List<Object> out = new ArrayList<>();
        long t = 0;
        for (; t < HuntBrain.STARE + 5; t++) out.add(c.tick(HuntBrainTest.percept(t, List.of(HuntBrainTest.SIGHT), false, false), false, false));
        for (; t < 700; t++) {
            c.order(d.order(t, c.lostFor(), c.lastSeen(), c.seenAge(), HOME, List.of(), null));
            out.add(d.orders().current().kind());
            out.add(c.tick(unseen(t, truth.apply(t)), false, false));
        }
        return out;
    }

    /** The run above may never reach a peek plan, so the gate itself is checked too: an unseen watcher is not "watched". */
    @Test
    void unseenWatcherIsNotWatched() {
        assertFalse(HuntBrain.watched(unseen(0, HOME.add(-6, 0, 0))));
        var seenAndExposed = unseen(0, HOME.add(-6, 0, 0));
        seenAndExposed = new Percept(0, BODY, List.of(HuntBrainTest.SIGHT), List.of(), List.of(), List.of(), 0, null, 0, true, false,
            seenAndExposed.visibility(), List.of());
        assertTrue(HuntBrain.watched(seenAndExposed));
    }

    @Test
    void movingAnUnseenSilentPlayerChangesNothing() {
        var base = run(t -> null);
        assertEquals(base, run(t -> null), "the hunt must be deterministic for this test to mean anything");
        assertEquals(base, run(t -> HOME.add(-6, 0, (t / 40) % 7 - 3)), "a watching player behind the Echo leaked into tactics");
        assertEquals(base, run(t -> HOME.add(20 * Math.cos(t / 30.0), 0, 20 * Math.sin(t / 30.0))), "a circling player leaked into tactics");
    }
}
