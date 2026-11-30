package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.junit.jupiter.api.Test;

class GoapPlannerTest {
    static final List<Goap.Action<Integer>> STEPS = List.of(
        new Goap.Action<>("inc", x -> x < 2, x -> x + 1, x -> 1.0));
    static final List<Goap.Goal<Integer>> REACH_TWO = List.of(new Goap.Goal<>("two", 10, x -> x == 2));

    record St(int step, double chance) {}

    @Test
    void chanceAboveOneIsCappedForUtility() {
        // the action triples the chance; utility uses at most 1, so 10 * 1 - 1 cost = 9
        var boost = new Goap.Action<St>("boost", s -> s.step() == 0, s -> new St(1, s.chance() * 3), s -> 1);
        var goal = new Goap.Goal<St>("done", 10, s -> s.step() == 1);
        var plan = Goap.plan(new St(0, 1), List.of(goal), List.of(boost), St::chance, 2, 100, 1_000_000_000L);
        assertNotNull(plan);
        assertEquals(9, plan.utility(), 1e-9);
    }

    @Test
    void findsMultiStepPlan() {
        Goap.Plan<Integer> plan = Goap.plan(0, REACH_TWO, STEPS, x -> 1.0, 5, 100, 1_000_000_000L);
        assertNotNull(plan);
        assertEquals(2, plan.steps().size());
        assertEquals(Integer.valueOf(2), plan.end());
        assertEquals("two", plan.goal().name());
    }

    @Test
    void depthAndNodeBoundsStopSearch() {
        assertNull(Goap.plan(0, REACH_TWO, STEPS, x -> 1.0, 1, 100, 1_000_000_000L), "depth 1 cannot reach two");
        Goap.Stats stats = new Goap.Stats();
        assertNull(Goap.plan(0, REACH_TWO, STEPS, x -> 1.0, 5, 1, 1_000_000_000L, stats));
        assertTrue(stats.bounded, "node budget of 1 must mark the search bounded");
    }

    /** From 0: "near" reaches goal near (prio 10) in one step; "to2" reaches mid (prio 5) cheaply; "up" from 2 reaches top (prio 30). */
    static final List<Goap.Action<St>> ROUTES = List.of(
        new Goap.Action<>("to1", s -> s.step() == 0, s -> new St(1, s.chance()), s -> 1.0),
        new Goap.Action<>("to2", s -> s.step() == 0, s -> new St(2, s.chance()), s -> .5),
        new Goap.Action<>("up", s -> s.step() == 2, s -> new St(3, s.chance()), s -> .5));
    static final List<Goap.Goal<St>> ROUTE_GOALS = List.of(
        new Goap.Goal<>("near", 10, s -> s.step() == 1), new Goap.Goal<>("mid", 5, s -> s.step() == 2), new Goap.Goal<>("top", 30, s -> s.step() == 3));

    @Test
    void extensionFromSecondCandidateBeatsBestAndChangesFirstStep() {
        // depth 1 cannot see top: the best plan is near (utility 9); mid is the second candidate and top is one step past it
        Goap.Stats<St> stats = new Goap.Stats<>();
        stats.collect = true;
        Goap.Plan<St> best = Goap.plan(new St(0, 1), ROUTE_GOALS, ROUTES, St::chance, 1, 100, 1_000_000_000L, stats);
        assertEquals("near", best.goal().name());
        assertEquals(9, best.utility(), 1e-9);
        assertEquals(2, stats.candidates.size());
        Goap.Plan<St> out = Goap.deepen(best, stats.candidates, 2, ROUTE_GOALS, ROUTES, St::chance, 1, 100, 1_000_000_000L, s -> s, (a, b) -> a.step() == b.step());
        assertEquals("top", out.goal().name());
        assertEquals(List.of("to2", "up"), out.steps().stream().map(Goap.Action::name).toList());
        assertEquals(29, out.utility(), 1e-9);
        assertEquals(1.0, out.cost(), 1e-9);
    }

    @Test
    void extensionLeavesPlanUnchangedWithoutBeamOrHigherGoal() {
        Goap.Stats<St> stats = new Goap.Stats<>();
        stats.collect = true;
        Goap.Plan<St> best = Goap.plan(new St(0, 1), ROUTE_GOALS, ROUTES, St::chance, 1, 100, 1_000_000_000L, stats);
        // beam 1: only the best is picked, and nothing above prio 10 is reachable from it, so it comes back as is
        assertSame(best, Goap.deepen(best, stats.candidates, 1, ROUTE_GOALS, ROUTES, St::chance, 1, 100, 1_000_000_000L, s -> s, (a, b) -> a.step() == b.step()));
        // no goal above the best plan's goal: nothing to search for
        List<Goap.Goal<St>> nearOnly = List.of(ROUTE_GOALS.get(0));
        assertSame(best, Goap.deepen(best, stats.candidates, 3, nearOnly, ROUTES, St::chance, 1, 100, 1_000_000_000L, s -> s, (a, b) -> a.step() == b.step()));
    }

    @Test
    void concurrentPlansAreIndependent() throws Exception {
        Callable<Goap.Plan<Integer>> fromZero = () -> Goap.plan(0, REACH_TWO, STEPS, x -> 1.0, 5, 100, 1_000_000_000L);
        Callable<Goap.Plan<Integer>> fromOne = () -> Goap.plan(1, REACH_TWO, STEPS, x -> 1.0, 5, 100, 1_000_000_000L);
        ExecutorService pool = Executors.newFixedThreadPool(2);
        try {
            var results = pool.invokeAll(List.of(fromZero, fromOne, fromZero, fromOne));
            assertEquals(2, results.get(0).get().steps().size());
            assertEquals(1, results.get(1).get().steps().size());
            assertEquals(2, results.get(2).get().steps().size());
            assertEquals(1, results.get(3).get().steps().size());
        } finally {
            pool.shutdownNow();
        }
    }
}
