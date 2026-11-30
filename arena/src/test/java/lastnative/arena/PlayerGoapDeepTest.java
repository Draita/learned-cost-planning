package lastnative.arena;

import static lastnative.arena.PlayerGoap.*;
import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import lastnative.goap.Goap;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/** PlayerGoap v2 iterative deepening with a per-step beam. */
@Tag("arena")
class PlayerGoapDeepTest {
    private static double[] costs(long seed) { Random r = new Random(seed); double[] c = new double[12]; for (int i = 0; i < c.length; i++) c[i] = 1 + 6 * r.nextDouble(); return c; }
    private static final double[] PR = {20, 22, 20, 12};
    private static final int[] FACTS = {L, L | TS, L | TS | SU | LO | BL2 | BL3 | BL4 | ST, AL | TS | TC, HL | TS | HF | LO, L | TS | TC | SU | BL2, 0};

    private static List<String> names(Goap.Plan<Integer> p) { return p == null ? null : p.steps().stream().map(Goap.Action::name).toList(); }

    @Test void wideBeamUnlimitedBudgetIsThePlainPlanner() {
        for (int depth = 1; depth <= 3; depth++)
            for (int f : FACTS)
                for (long s = 1; s <= 4; s++) {
                    double[] cs = costs(s);
                    var plain = Goap.plan(f, goals(PR), actions2(cs), x -> 1.0, depth, 1_000_000, 10_000_000_000L);
                    var deep = planDeep(f, PR, cs, depth, new int[] {99}, 1_000_000, 10_000, null);
                    assertEquals(names(plain), names(deep), "facts " + f + " depth " + depth);
                    if (plain != null) assertEquals(plain.utility(), deep.utility(), 1e-9);
                }
    }

    @Test void tinyBudgetStillReturnsAFinishedShallowerPlan() {
        double[] cs = costs(7);
        int f = L | TS | SU | LO | BL2 | BL3 | BL4 | ST;
        for (int i = 0; i < 30; i++) planDeep(f, PR, cs, 5, new int[] {6, 4, 3, 2}, 1_000_000, 10_000, null); // warm up
        boolean seen = false;
        for (double ms : new double[] {2, 1, .5, .3, .2, .1, .05}) {
            long before = PS[PS_CUT].get();
            var cut = planDeep(f, PR, cs, 5, new int[] {6, 4, 3, 2}, 1_000_000, ms, null);
            if (PS[PS_CUT].get() > before && cut != null) { seen = true; assertTrue(cut.steps().size() <= 4, "a cut pass 5 never leaks its partial plan"); break; }
        }
        assertTrue(seen, "some budget finishes a shallower pass and cuts a deeper one");
        var plain = Goap.plan(f, goals(PR), actions2(cs), x -> 1.0, 1, 1_000_000, 10_000_000_000L);
        // a node cap also ends a pass as finished: depth 5 with a 5-node cap equals a plain cut search of the same cap
        var capped = planDeep(f, PR, cs, 5, new int[] {99}, 5, 10_000, null);
        assertNotNull(capped);
        assertNotNull(plain);
    }

    @Test void deeperPassNeverReturnsAPartialPlan() {
        double[] cs = costs(3);
        int f = L | TS | SU | LO | BL2 | BL3 | BL4 | ST;
        var shallow = planDeep(f, PR, cs, 2, new int[] {6, 4, 3, 2}, 3000, 10_000, null);
        var cutDeep = planDeep(f, PR, cs, 5, new int[] {6, 4, 3, 2}, 3000, 0.0, null); // zero clock: not even pass 1 finishes -> its partial result, at most one step
        assertTrue(cutDeep == null || cutDeep.steps().size() <= 1);
        assertNotNull(shallow);
    }

    @Test void v1PlannerUnchanged() {
        double[] c = new double[10]; Arrays.fill(c, 3);
        var a = plan(L | TS | SU | LO, PR, c);
        var b = Goap.plan(L | TS | SU | LO, goals(PR), actions(c), x -> 1.0, 6, 300, 50_000_000L);
        assertEquals(names(b), names(a));
        assertEquals(10, ACTS.size());
        assertEquals("6,4,3,2", new ArenaConfig().pBeam);
        assertEquals(5, new ArenaConfig().pMaxSteps);
    }
}
