package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import lastnative.core.Api.*;
import lastnative.echo.Pressure;
import lastnative.goap.HuntBrain;
import org.junit.jupiter.api.Test;

/** V.twoplayer (D4) at record level: budget, recovery and predictions of one player never leak to another. */
class TwoPlayerTest {
    static final UUID A = new UUID(1, 1), B = new UUID(1, 2);
    static UUID echo(int i) { return new UUID(2, i); }

    @Test void pressureIsPerPlayer() {
        var p = new Pressure(new Pressure.Limits(2, 6, 20, 1200, 600));
        assertTrue(p.request(A, echo(1), 0, false));
        assertTrue(p.request(A, echo(2), 0, false));
        assertFalse(p.request(A, echo(3), 0, false), "A is at its cap");
        assertTrue(p.request(B, echo(3), 0, false), "hunters on A do not use B's cap");
        p.playerDown(A, 100);
        assertTrue(p.request(B, echo(4), 101, false), "A's recovery does not shield B");
        assertTrue(p.overBudget(B, 101).isEmpty(), "B's hunters stay");
        assertEquals(Set.of(echo(1), echo(2)), new HashSet<>(p.overBudget(A, 101)), "A's hunters withdraw");
        p.warn(A, 0);
        assertFalse(p.mayStrike(B, echo(3), 50), "a warning to A is no warning to B");
    }

    @Test void aGlanceAtAnotherPlayerDropsThePrediction() {
        var t = new HuntBrainTest();
        HuntBrain b = t.creature(null);
        var a = new Seen(A.toString(), HuntBrainTest.HOME.add(20, 0, 0), new Vec(.3, 0, 0), new Vec(-1, 0, 0), 1, 0, true, false, Activity.TRAVEL);
        var other = new Seen(B.toString(), HuntBrainTest.HOME.add(0, 0, 20), Vec.ZERO, new Vec(0, 0, -1), 1, 0, false, false, Activity.MINE);
        long tick = 0;
        for (int i = 0; i < HuntBrain.STARE + 5; i++) b.tick(HuntBrainTest.percept(tick++, List.of(a), false, false), false, false);
        assertEquals(A.toString(), b.predicted().player(), "a full sight of A unlocks predictions about A");
        for (int i = 0; i < 10; i++) b.tick(HuntBrainTest.percept(tick++, List.of(), false, false), false, false);
        for (int i = 0; i < HuntBrain.QUICK_GLANCE; i++) b.tick(HuntBrainTest.percept(tick++, List.of(other), false, false), false, false);
        var pred = b.predicted();
        assertTrue(pred == null || pred.player().equals(B.toString()) && pred.vel().len() == 0 && !pred.armed(),
            "A's velocity, arms and activity are never relabelled as B's");
    }
}
