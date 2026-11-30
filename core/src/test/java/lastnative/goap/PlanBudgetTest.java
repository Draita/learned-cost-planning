package lastnative.goap;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PlanBudgetTest {
    static final long MS = 1_000_000L;

    /** Each brain asks in a fixed order, 8 ms per search: true = it planned this tick. */
    static boolean ask(PlanBudget b, Object who, long now) {
        boolean ok = b.allow(who, now);
        if (ok) b.spend(8 * MS);
        return ok;
    }

    @Test void lastInOrderDoesNotStarve() {
        var b = new PlanBudget(10 * MS);
        Object x = "a", y = "b", z = "c";
        assertTrue(ask(b, x, 1)); assertTrue(ask(b, y, 1)); assertFalse(ask(b, z, 1), "over budget");
        assertFalse(ask(b, x, 2), "fresh waits behind the queue"); assertFalse(ask(b, y, 2));
        assertTrue(ask(b, z, 2), "deferred one goes first even though it ticks last");
        assertTrue(ask(b, x, 3)); assertTrue(ask(b, y, 3), "then the next in queue order");
        assertTrue(ask(b, x, 4), "queue empty: back to first come");
    }

    @Test void aWaiterThatStopsAskingBlocksNoOne() {
        var b = new PlanBudget(10 * MS);
        b.allow(1); b.spend(10 * MS); // tick 1 open, budget gone
        assertFalse(ask(b, "gone", 1));
        // "gone" died / went passive: never asks again
        assertFalse(ask(b, "x", 2), "still queued one tick");
        assertTrue(ask(b, "x", 3), "stale waiter dropped");
    }
}
