package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import lastnative.core.Api.Vec;
import lastnative.goap.Actions.Spot;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class MemoryTest {
    static final Vec P = new Vec(10, 64, 10);

    static HuntPlanner.Query query() {
        return new HuntPlanner.Query(P, 0, List.of(), null, null, null, false, Set.of(), List.of(),
            new HuntPlanner.Sit(false, false, false, null));
    }

    @Test void emptyMemoryChangesNothing() {
        Memory m = new Memory();
        assertEquals(1.0, m.factor("move/q"));
        assertEquals(1.0, m.goalFactor("hunt"));
        assertFalse(m.risky(P));
        assertFalse(m.checkDue());
        assertFalse(m.favoured(P, new Vec(0, 0, 1), P));
        Spot s = new Spot(P, true, .2, false, true);
        assertSame(s, Spatial.marked(s, m, query()));
    }

    @Test void repeatedFailuresLowerAKindButNotBelowHalf() {
        Memory m = new Memory();
        for (int i = 0; i < 40; i++) m.score("move/w", 1);
        for (int i = 0; i < 60; i++) m.score("move/q", 0);
        double f = m.factor("move/q");
        assertTrue(f < 1 && f >= .5, "factor " + f);
        for (int i = 0; i < 3000; i++) m.score("move/w", 1);
        for (int i = 0; i < 1000; i++) m.score("move/q", 0);
        assertEquals(.5, m.factor("move/q"), 1e-9); // hopeless kind: pinned at the floor, never lower
    }

    @Test void threeFailuresCoolAStrategyAndAGoodResultClearsIt() {
        Memory m = new Memory();
        for (int i = 0; i < 3; i++) m.strategy("hunt", "behind", false, "move/q", 0);
        assertEquals(1, m.cooling().size());
        assertEquals(.3, m.goalFactor("hunt"), 1e-9);
        assertTrue(m.factor("move/q") > 0 && m.factor("move/q") <= 1.5 * .5 + 1e-9, "factor " + m.factor("move/q"));
        m.strategy("hunt", "behind", false, "move/q", 1);
        assertTrue(m.cooling().isEmpty());
        assertNotEquals(.3, m.goalFactor("hunt"));
    }

    @Test void goalFactorFollowsStrategySuccessWithinBounds() {
        Memory m = new Memory();
        for (int i = 0; i < 10; i++) {
            m.strategy("hunt", "front", false, "move/w", 1);
            m.strategy("close-in", "side", false, "move/q", .2);
        }
        assertTrue(m.goalFactor("hunt") > 1 && m.goalFactor("hunt") <= 1.3, "hunt " + m.goalFactor("hunt"));
        assertEquals(.7, m.goalFactor("close-in"), 1e-9);
    }

    @Test void rhythmNeedsFiveRegularSamples() {
        Memory m = new Memory();
        m.advance(0);
        for (int i = 1; i <= 5; i++) { m.advance(i * 100L); m.check(); } // 4 intervals
        assertFalse(m.regular());
        for (int i = 6; i <= 7; i++) { m.advance(i * 100L); m.check(); } // 6 intervals
        assertTrue(m.regular());
        m.advance(780); // 80 ticks after the last check, interval 100: due
        assertTrue(m.checkDue());
    }

    @Test void noticedPlaceMakesNearbySpotNotHidden() {
        Memory m = new Memory();
        m.notice(P);
        m.notice(P.add(1, 0, 0)); // merges with the first: weight 2
        Spot s = Spatial.marked(new Spot(P.add(2, 0, 0), true, .2, false, true), m, query());
        assertFalse(s.concealed());
        assertEquals(.5, s.exposure(), 1e-9);
        assertTrue(Spatial.marked(new Spot(P.add(20, 0, 0), true, .2, false, true), m, query()).concealed());
    }

    @Test void olderFileKeepsPlacesAndRhythmOnlyAndIsBackedUp(@TempDir Path dir) throws Exception {
        Path f = dir.resolve(Memory.FILE);
        Files.writeString(f, "{\"moves\":{\"move/q\":{\"n\":5,\"sum\":4}},\"goals\":{},\"strategies\":{},\"sides\":{},"
            + "\"places\":[{\"x\":10,\"y\":64,\"z\":10,\"w\":2}],\"recent\":[\"move/q\"],\"log\":[\"hunt|behind|free=1.00\"],\"cooldown\":{},"
            + "\"rhythm\":{\"mean\":100,\"dev\":5,\"samples\":6,\"clock\":700,\"lastCheck\":650}}");
        Memory m = new Memory();
        m.load(f);
        assertTrue(m.risky(P), "noticed places survive an old file");
        assertEquals(0, m.n("move/q"), "the move tally is dropped");
        assertEquals(1.0, m.factor("move/q"));
        assertTrue(m.regular(), "the look-back rhythm survives an old file");
        m.save(f);
        Path bak = dir.resolve(Memory.FILE + ".v1.bak");
        assertTrue(Files.readString(bak).contains("\"move/q\""), "the old file is copied aside before the overwrite");
        Memory back = new Memory();
        back.load(f);
        assertTrue(back.risky(P));
    }

    @Test void saveAndLoadRoundTrip(@TempDir Path dir) throws Exception {
        Memory m = new Memory();
        m.advance(0);
        m.score("move/q", .4);
        m.strategy("hunt", "behind", true, "move/q", 1);
        m.notice(P);
        m.endAttempt("move/q");
        for (int i = 1; i <= 7; i++) { m.advance(i * 100L); m.check(); } // 6 intervals
        Path f = dir.resolve(Memory.FILE);
        m.save(f);
        Memory back = new Memory();
        back.load(f);
        assertEquals(m.line(), back.line());
        assertEquals(m.factor("move/q"), back.factor("move/q"), 1e-12);
        assertTrue(back.regular());
        back.load(dir.resolve("missing.json"));
        assertEquals(1.0, back.factor("move/q"));
    }
}
