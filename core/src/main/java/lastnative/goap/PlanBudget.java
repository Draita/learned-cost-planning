package lastnative.goap;

import java.util.HashMap;
import java.util.Map;

/**
 * Live only: planning time all Echoes share per server tick. A replan over budget waits a tick while the current plan runs on.
 * Echoes tick in the same order every tick, so a deferred replan queues: while anyone is still waiting, fresh replans wait behind
 * it, and the waiting ones go in the order they were first deferred. No Echo starves at the back of a long fight.
 */
public final class PlanBudget {
    private final long perTick;
    private long tick = Long.MIN_VALUE, used;
    public int deferred;
    /** Waiting replans: who -> {tick first deferred, tick last asked}. Dropped once served, or when it stopped asking (dead, passive, climbing). */
    private final Map<Object, long[]> waiting = new HashMap<>();

    public PlanBudget(long perTickNanos) { perTick = perTickNanos; }

    /** Budget only, no queue: a cheap re-target that may simply try again next tick. */
    boolean allow(long now) {
        roll(now);
        return used < perTick;
    }

    /** A replan for `who`: true = plan now (then spend), false = it is queued and asks again next tick. */
    boolean allow(Object who, long now) {
        roll(now);
        long[] me = waiting.get(who);
        boolean ok = used < perTick && (me == null ? waiting.isEmpty() : oldest(me[0]));
        if (ok) waiting.remove(who);
        else if (me == null) waiting.put(who, new long[]{now, now});
        else me[1] = now;
        return ok;
    }

    void spend(long nanos) { used += nanos; }

    private void roll(long now) {
        if (now == tick) return;
        tick = now; used = 0;
        waiting.values().removeIf(w -> w[1] < now - 1); // stopped asking: never block the rest on it
    }

    /** No one still waiting was deferred before `since`. */
    private boolean oldest(long since) {
        for (long[] w : waiting.values()) if (w[0] < since) return false;
        return true;
    }
}
