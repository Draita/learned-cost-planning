package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.core.Organism;
import lastnative.sim.SimCfg;
import lastnative.sim.SimWorld;
import org.junit.jupiter.api.Test;

/** V.scale: 12 hunting brains (the actor cap) on one server tick, with and without the live planning budget. */
class ScaleTimingTest {
    static long[] run(boolean budgeted) {
        long nanos = HuntPlanner.NANOS;
        HuntPlanner.NANOS = 8_000_000L; // the mod's live cap (Session)
        try {
            Config config = new Config();
            var world = new SimWorld(SimCfg.load(), config, 64, 24, 64);
            var budget = new PlanBudget(10_000_000L);
            List<HuntBrain> pack = new ArrayList<>();
            for (int i = 0; i < 12; i++) {
                Organism o = new Organism();
                o.pos = HuntBrainTest.HOME.add(i % 4, 0, i / 4); o.home = o.pos; o.placed = true; o.ownStream();
                var b = new HuntBrain(o, config, world, null, new Memory());
                if (budgeted) b.budget = budget;
                pack.add(b);
            }
            long[] tick = new long[400];
            for (int t = 0; t < tick.length; t++) {
                var p = HuntBrainTest.percept(t, t % 50 < 30 ? List.of(HuntBrainTest.SIGHT) : List.of(), false, false); // sight on and off
                long t0 = System.nanoTime();
                for (var b : pack) b.tick(p, false, false);
                tick[t] = System.nanoTime() - t0;
            }
            return Arrays.copyOfRange(tick, 100, tick.length); // after JIT warm-up
        } finally { HuntPlanner.NANOS = nanos; }
    }

    static String stats(long[] t) {
        long[] s = t.clone(); Arrays.sort(s);
        return String.format(Locale.ROOT, "mean=%.2fms p99=%.2fms max=%.2fms", Arrays.stream(s).average().orElse(0) / 1e6, s[s.length * 99 / 100] / 1e6, s[s.length - 1] / 1e6);
    }

    @Test void twelveBrainsFitATick() {
        long[] free = run(false), capped = run(true);
        System.out.println("V.scale 12 brains/tick: unbudgeted " + stats(free) + " | budgeted " + stats(capped));
        long[] s = capped.clone(); Arrays.sort(s);
        assertTrue(s[s.length * 99 / 100] < 50_000_000L, "p99 of 12 budgeted brains must fit a 50 ms tick");
    }
}
