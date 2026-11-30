package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import lastnative.core.Api.*;
import lastnative.core.Config;
import org.junit.jupiter.api.Test;

class MenaceTest {
    static final Vec HOME = new Vec(30.5, 1, 30.5);
    static final Body BODY = new Body(HOME, new Vec(1, 0, 0), Vec.ZERO, Mode.WALK, true, false, 400, 400);
    static final Vec EYE = BODY.eye();

    /** A viewer 8 blocks behind the creature looking along the given direction. */
    static Visibility viewer(double shown, Vec look) { return new Visibility("player", shown, shown > 0, false, 64, EYE.add(-8, 0, 0), look); }
    static final Visibility CENTRE = viewer(1, new Vec(1, 0, 0)), OFF = viewer(0, new Vec(0, 0, 1));

    /** One update per tick from tick `from` to `to` inclusive. */
    static void run(Menace m, long from, long to, Visibility v) { for (long t = from; t <= to; t++) m.update(t, List.of(v), BODY); }

    @Test
    void scoreFollowsAngleDurationHiddenViewersAndLock() {
        assertEquals(.08, Menace.gain(0), 1e-9);
        assertEquals(.04, Menace.gain(27.5), 1e-9);
        assertEquals(.01, Menace.gain(55), 1e-9);
        assertEquals(.01, Menace.gain(90), 1e-9);
        Config c = new Config();
        Menace centre = new Menace(c), edge = new Menace(c);
        run(centre, 0, 60, CENTRE);                                    // 3 s dead centre
        assertEquals(.32, centre.score(), .02);
        assertFalse(centre.lieLow());
        run(edge, 0, 60, viewer(1, new Vec(1, 0, .6)));                // about 31 degrees off
        assertTrue(edge.score() < centre.score());
        run(centre, 61, 110, CENTRE);                                  // past 5 s the look triples
        assertTrue(centre.lieLow());
        // a flick away under 2 s keeps the look going; a full 2 s off screen resets it
        Menace flick = new Menace(c);
        run(flick, 0, 20, CENTRE);
        run(flick, 21, 39, OFF);
        assertEquals(20, flick.look());
        run(flick, 40, 60, CENTRE);
        assertEquals(41, flick.look(), "the look carries on instead of starting over");
        run(flick, 61, 100, OFF);
        assertEquals(0, flick.look());
        // hidden but within 15 degrees and 24 blocks: half rate, duration counts, no drain
        Menace hidden = new Menace(c);
        run(hidden, 0, 60, viewer(0, new Vec(1, 0, 0)));
        assertEquals(.16, hidden.score(), .02, "half the visible rate over the same 3 s multiplier");
        assertEquals(60, hidden.look());
        Menace both = new Menace(c);
        for (long t = 0; t <= 60; t++) both.update(t, List.of(viewer(0, new Vec(1, 0, 0)), CENTRE), BODY);
        assertEquals(.32, both.score(), .02, "a visible viewer takes precedence over a hidden one");
        Menace far = new Menace(c);
        run(far, 0, 60, new Visibility("player", 0, false, false, 64, EYE.add(-30, 0, 0), new Vec(1, 0, 0)));
        assertEquals(0, far.score(), 1e-9, "beyond 24 blocks a hidden viewer counts for nothing");
        // lock hysteresis: on at .7, off only below .3
        Menace lock = new Menace(c);
        long t = 0;
        for (; !lock.lieLow(); t++) lock.update(t, List.of(CENTRE), BODY);
        run(lock, t, t + 200, OFF);                                    // 10 s off: about .4 left
        assertTrue(lock.lieLow(), "still above .3 so the lock holds");
        run(lock, t + 201, t + 300, OFF);                              // 15 s off in total: below .3
        assertFalse(lock.lieLow());
    }

    @Test
    void loweredLightCountsHiddenViewersOnlyUntilLockedAndDrainsFaster() {
        Config c = new Config();
        Menace m = new Menace(c);
        long t = 0;
        for (; !m.lieLow(); t++) m.update(t, List.of(CENTRE), BODY);
        double locked = m.score();
        run(m, t, t + 40, viewer(0, new Vec(1, 0, 0)));                // hidden viewer right behind a wall, once lying low
        assertTrue(m.score() < locked, "a hidden viewer does not raise the score once lying low");
        Menace before = new Menace(c);
        run(before, 0, 40, viewer(0, new Vec(1, 0, 0)));
        assertTrue(before.score() > 0, "not locked yet: a hidden viewer still raises the score");
        Menace drain = new Menace(c);
        run(drain, 0, 40, CENTRE);
        double peak = drain.score();
        run(drain, 41, 100, OFF);
        assertEquals(peak - .03 * 60 / 20, drain.score(), 1e-9, "off screen drains .03 per second");
    }
}
