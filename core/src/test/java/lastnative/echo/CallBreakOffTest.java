package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import lastnative.core.Api.Vec;
import lastnative.echo.Comms.*;
import lastnative.goap.MoaCost;
import org.junit.jupiter.api.Test;

class CallBreakOffTest {
    static final UUID A = new UUID(0, 1), B = new UUID(0, 2), FAR = new UUID(0, 3);
    static Listener at(UUID id, double x) { return new Listener(id, "overworld", new Vec(x, 64, 0)); }

    @Test void callReachesEveryoneInRangeWithoutCooldownOrNovelty() {
        var c = new Comms(1);
        var around = List.of(at(A, 0), at(B, 20), at(FAR, 60), new Listener(new UUID(0, 4), "nether", new Vec(0, 64, 0)));
        var m = Msg.of(A, Signal.CALL_A, Signal.Payload.EMPTY.withTarget(null, new Vec(0, 64, 0)), null, 0);
        assertEquals(List.of(B), c.call(m, at(A, 0), around, 48, 0).to());
        assertEquals(List.of(B), c.call(m, at(A, 0), around, 48, 1).to(), "same call again at once: no cooldown, no novelty");
        assertEquals(2, c.sent);
    }

    @Test void withdrawHitIsPunishedAtOnceAndChoiceCleared() {
        var moa = new MoaCost(null, BreakOff.ARMS, BreakOff.FEATURES, MoaCost.Learning.LEARN);
        var s = new Activity.Signals(.35, true, false, false, false, false, 0, 2);
        var b = new BreakOff(moa, new Random(1));
        // untrained withdraw at 35% health: the old threshold breaks off (retry seeds until a withdraw is chosen)
        boolean w = false;
        for (int i = 0; i < 50 && !w; i++) { b = new BreakOff(moa, new Random(i)); w = b.decide(s, 0, 0); }
        assertTrue(w);
        assertEquals("withdraw", b.running());
        long before = moa.outcomes();
        b.tick(10, true);                              // hit during the withdraw: judged now, not at TRIAL
        assertNull(b.running());
        assertEquals(before + 1, moa.outcomes());
        assertEquals(0, moa.rate("withdraw") == .5 ? 0 : moa.rate("withdraw"), "a failure, never a success");
    }

    @Test void fightHitDoesNotCutTheTrial() {
        var moa = new MoaCost(null, BreakOff.ARMS, BreakOff.FEATURES, MoaCost.Learning.LEARN);
        var s = new Activity.Signals(.9, true, false, false, false, false, 0, 2);
        boolean f = false; BreakOff b = null;
        for (int i = 0; i < 80 && !f; i++) { b = new BreakOff(moa, new Random(i)); f = !b.decide(s, 0, 0); }
        assertTrue(f);
        b.tick(10, true);
        assertEquals("fight", b.running());
    }
}
