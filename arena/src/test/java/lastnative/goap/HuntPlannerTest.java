package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.sim.SimCfg;
import lastnative.sim.SimWorld;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

class HuntPlannerTest {
    static final Vec HOME = new Vec(30.5, 1, 30.5);
    final Config config = new Config();
    final SimWorld world = new SimWorld(SimCfg.load(), config, 64, 24, 64);

    @AfterEach void resetKnobs() { Tune.set("modelWeight", 0); Tune.set("explore", 0); Tune.set("maxMoves", 3); }

    static HuntPlanner.Query query(boolean mayStrike) {
        return new HuntPlanner.Query(HOME, 0, List.of(new Actions.Forecast(new Vec(40.5, 1, 30.5), .8, 0, "last-seen")),
            new Vec(40.5, 2.6, 30.5), new Vec(-1, 0, 0), new Goals.Motives(.6, .3, 0, 0, new Vec(40.5, 1, 30.5)),
            mayStrike, Set.of(), List.of(), new HuntPlanner.Sit(false, false, false, null));
    }

    static HuntPlanner.Hunt hunt(HuntModel model, boolean explore) {
        return new HuntPlanner.Hunt(6, 0, 2, false, 20, model, explore);
    }

    /** Strongly favours attacks (feature 11 is the action id; 4 = attack), so a non-zero weight would move the odds. */
    static HuntModel biased() {
        return HuntModel.parse("""
            {"oblivious_trees": [{"splits": [{"border": 3.5, "float_feature_index": 11, "split_index": 0, "split_type": "FloatFeature"}],
              "leaf_values": [-3.0, 3.0]}], "scale_and_bias": [1.0, [0.0]]}
            """);
    }

    /** The planner has a 10 ms budget; a cold first call can come back without a plan, so warm up first. */
    static void warmUp(HuntPlanner brain) {
        for (int i = 0; i < 5; i++) brain.think(query(true));
    }

    @Test void weightZeroChangesNothing() {
        Tune.set("modelWeight", 0);
        Tune.set("maxMoves", 2); // the plain and the model query start from different states; a 3-move search finds a peek for one of them
        HuntPlanner brain = new HuntPlanner(world, config);
        warmUp(brain);
        String plain = names(brain.think(query(true)).plan());
        HuntPlanner.Result withModel = brain.think(query(true), hunt(biased(), false));
        assertEquals(plain, names(withModel.plan()));
        assertFalse(withModel.explored());
        assertNotNull(withModel.features());
        assertEquals(HuntModel.NAMES.size(), withModel.features().length);
    }

    @Test void weightOneRunsWithAStrongModel() {
        // a strong model can prune non-attack chances below the planner's floor, so only check that it runs
        Tune.set("modelWeight", 1);
        HuntPlanner.Result r = new HuntPlanner(world, config).think(query(true), hunt(biased(), false));
        assertNotNull(r.spots());
        assertFalse(r.explored());
    }

    @Test void actionWeightIsIdentityAtOne() {
        Goap.Action<Actions.State> a = new Goap.Action<>("wait/0", s -> true,
            s -> new Actions.State(s.at(), s.tick() + 1, s.chance() * .5, -1, false, false, 0, false, false), s -> 1);
        Actions.State start = new Actions.State(0, 0, 1, -1, false, false, 0, false, false);
        assertSame(a, Actions.weigh(a, 1));
        assertEquals(0.5, a.effect().apply(start).chance(), 1e-12);
        assertEquals(1.0, Actions.weigh(a, 2).effect().apply(start).chance(), 1e-12);
    }

    @Test void explorationNeverAttacksWithoutTheRestriction() {
        Tune.set("explore", 1);
        HuntPlanner brain = new HuntPlanner(world, config);
        boolean explored = false;
        for (int i = 0; i < 200; i++) {
            HuntPlanner.Result r = brain.think(query(false), hunt(null, true));
            if (r.plan() != null) assertTrue(r.plan().steps().stream().noneMatch(a -> a.name().equals("attack")));
            explored |= r.explored();
        }
        assertTrue(explored);
    }

    @Test void directorPathIgnoresTheHuntKnobs() {
        Tune.set("explore", 1);
        HuntPlanner.Result r = new HuntPlanner(world, config).think(query(false));
        assertFalse(r.explored());
        assertNull(r.features());
    }

    static final Vec EYE = new Vec(40.5, 2.6, 30.5);

    @Test void secondMoveOnlyStartsFromCover() {
        var spots = List.of(new Actions.Spot(HOME, false, 1, true, false), new Actions.Spot(HOME.add(4, 0, 0), true, 0, false, false),
            new Actions.Spot(HOME.add(8, 0, 0), false, 1, true, false));
        var start = Actions.start(0, spots);
        var first = Actions.move(spots, 1, "q", 2, 0, (a, b) -> 0);
        var onward = Actions.move(spots, 2, "q", 2, 0, (a, b) -> 0);
        assertTrue(first.pre().test(start));
        var inCover = first.effect().apply(start);
        assertEquals(1, inCover.moved());
        assertTrue(onward.pre().test(inCover), "a concealed spot may be left on");
        assertEquals(2, onward.effect().apply(inCover).moved());
        var open = List.of(spots.get(0), new Actions.Spot(HOME.add(4, 0, 0), false, 1, true, false), spots.get(2));
        var fromOpen = Actions.move(open, 1, "q", 2, 0, (a, b) -> 0).effect().apply(start);
        assertFalse(Actions.move(open, 2, "q", 2, 0, (a, b) -> 0).pre().test(fromOpen), "a second move from open ground is refused");
    }

    @Test void followsAPlayerOutOfReachWhenCoverIsNear() {
        world.fill(35, 0, 24, 36, 6, 37, SimWorld.Mat.STONE);
        Vec prey = new Vec(40.5, 1, 30.5);
        var q = new HuntPlanner.Query(HOME, 0, List.of(new Actions.Forecast(prey, .8, 0, "last-seen")), new Vec(40.5, 2.6, 30.5), new Vec(-1, 0, 0),
            new Goals.Motives(.6, .3, 0, 0, prey), false, Set.of(), List.of(), new HuntPlanner.Sit(false, false, false, prey, true, false));
        HuntPlanner brain = new HuntPlanner(world, config);
        for (int i = 0; i < 5; i++) brain.think(q);
        Goap.Plan<Actions.State> plan = brain.think(q).plan();
        assertNotNull(plan);
        assertEquals("follow", plan.goal().name(), names(plan));
    }

    static String names(Goap.Plan<Actions.State> plan) {
        return plan == null ? "none" : plan.steps().stream().map(Goap.Action::name).toList().toString();
    }
}
