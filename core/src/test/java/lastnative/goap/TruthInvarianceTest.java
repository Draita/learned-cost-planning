package lastnative.goap;

import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.core.Organism;
import lastnative.creature.Perception;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/** D1: what a hidden player does must not reach the creature's percept or the director's order. */
class TruthInvarianceTest {
    /** Flat floor and a solid wall across x = 5. */
    static final class Wall implements WorldView {
        public boolean solid(int x, int y, int z) { return y < 0 || x == 5; }
        public boolean opaque(int x, int y, int z) { return solid(x, y, z); }
        public double breakSeconds(int x, int y, int z) { return -1; }
        public int light(int x, int y, int z) { return 15; }
        public boolean liquid(int x, int y, int z) { return false; }
        public boolean hazard(int x, int y, int z) { return false; }
        public double absorb(int x, int y, int z) { return 0; }
        public double loudness(int x, int y, int z) { return 1; }
        public double ambient(Vec p) { return 0; }
    }

    private static Percept sense(Vec pos, Vec look, Activity activity) {
        Body body = new Body(new Vec(0.5, 0, 0.5), new Vec(1, 0, 0), Vec.ZERO, Mode.WALK, true, false, 400, 400);
        PlayerTruth p = new PlayerTruth("p", pos, Vec.ZERO, look, activity, true, false, false, false);
        return Perception.sense(100, body, List.of(p), List.of(), List.of(), List.of(), 0, null, new Wall(), new Organism(), new Config());
    }

    @Test void hiddenPlayerLeavesNothing() {
        for (Percept p : List.of(sense(new Vec(10.5, 0, 0.5), new Vec(-1, 0, 0), Activity.MINE),
                sense(new Vec(20.5, 0, 9.5), new Vec(1, 0, 0), Activity.STILL))) {
            assertTrue(p.seen().isEmpty());
            assertTrue(p.visibility().isEmpty());
            assertFalse(p.staredAt());
        }
    }

    @Test void directorKnowsOnlyTheSighting() {
        DirectorHunt unseen = new DirectorHunt(new Config());
        assertEquals(Orders.Kind.NONE, unseen.order(100, 0, null, Long.MAX_VALUE, Vec.ZERO, List.of(), null).kind());
        Seen mining = new Seen("p", new Vec(3, 0, 0), Vec.ZERO, new Vec(-1, 0, 0), 1, 0, false, false, Activity.MINE);
        assertEquals(Orders.Kind.STRIKE_WINDOW, new DirectorHunt(new Config()).order(100, 0, mining, 0, Vec.ZERO, List.of(), null).kind());
        // an old pose is no cue
        assertEquals(Orders.Kind.NONE, new DirectorHunt(new Config()).order(100, 100, mining, 100, Vec.ZERO, List.of(), null).kind());
    }
}
