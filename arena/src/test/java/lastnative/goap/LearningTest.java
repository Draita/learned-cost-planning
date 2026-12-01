package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.core.Organism;
import lastnative.sim.SimCfg;
import lastnative.sim.SimWorld;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class LearningTest {
    /** These check the adaptive random forest, off by default (MoaCost.ARF): on for each test, back to the default after. */
    @org.junit.jupiter.api.BeforeEach void arfOn() { MoaCost.ARF = true; }
    @org.junit.jupiter.api.AfterEach void arfOff() { MoaCost.ARF = Boolean.getBoolean("moa.arf"); }

    static final List<String> ARMS = List.of("go", "stay");

    static MoaCost.Attempt attempt(UUID actor, long id, String kind, double v) {
        return new MoaCost.Attempt(actor, null, id, 0, kind, new double[] {v, Double.NaN}, .5, 1, 0, 200);
    }

    static boolean resolve(MoaCost m, MoaCost.Attempt a, MoaCost.Result r) {
        return m.resolve(a, new MoaCost.Outcome(a.id(), r, 5, null), "cfg");
    }

    /** go works when x0 is 1, stay when it is 0. */
    static void train(MoaCost m, int from, int to) {
        for (int i = from; i < to; i++) {
            double v = i / 2 % 2;
            m.learn(ARMS.get(i % 2), new double[] {v, Double.NaN}, i % 2 == 0 ? v == 1 : v == 0);
        }
    }

    static List<Double> view(MoaCost m) {
        List<Double> out = new ArrayList<>();
        for (String a : ARMS) for (double v : new double[] {0, 1}) {
            double[] x = {v, Double.NaN};
            out.add(m.p(a, x));
            out.add(m.factor(a, x));
        }
        out.add((double) m.outcomes());
        out.add(m.stats().logLoss());
        return out;
    }

    @Test void reopenGivesTheSameAdviceAcrossTheWindowBoundary(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("moa.jsonl");
        var m = new MoaCost(file, ARMS, 2);
        train(m, 0, MoaCost.REPLAY + 150);
        MoaCost.flush();
        var before = view(m);
        assertTrue(Files.exists(dir.resolve("moa.jsonl.1")));
        assertEquals(150, Files.readAllLines(file).size());
        assertEquals(before, view(new MoaCost(file, ARMS, 2)));
        // a damaged row is skipped, the rest still loads
        Files.writeString(file, "{broken", java.nio.file.StandardOpenOption.APPEND);
        assertEquals(before, view(new MoaCost(file, ARMS, 2)));
    }

    @Test void onlySuccessAndFailureTrainAndDuplicatesAreIgnored() {
        var m = new MoaCost(null, ARMS, 2);
        UUID actor = UUID.randomUUID();
        var first = attempt(actor, m.nextId(), "go", 1);
        assertTrue(resolve(m, first, MoaCost.Result.SUCCESS));
        assertFalse(resolve(m, first, MoaCost.Result.FAILURE), "same actor and attempt");
        assertTrue(resolve(m, attempt(UUID.randomUUID(), first.id(), "go", 1), MoaCost.Result.FAILURE), "another actor");
        for (var r : List.of(MoaCost.Result.CENSORED, MoaCost.Result.CANCELLED, MoaCost.Result.RETREAT_CHOSEN, MoaCost.Result.DIRECTOR_INTERRUPT))
            assertTrue(resolve(m, attempt(actor, m.nextId(), "go", 1), r));
        m.advance(5);
        assertEquals(0, m.outcomes(), "not visible in the tick they happened");
        m.advance(6);
        assertEquals(2, m.outcomes());
        assertEquals(new MoaCost.Arm(2, 1, 1, 3), m.stats().arms().get("go"));
    }

    @Test void offAndFreezeWriteNothing(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("moa.jsonl");
        train(new MoaCost(file, ARMS, 2), 0, 40);
        MoaCost.flush();
        String before = Files.readString(file);
        for (var mode : List.of(MoaCost.Learning.OFF, MoaCost.Learning.FREEZE)) {
            var m = new MoaCost(file, ARMS, 2, mode);
            train(m, 0, 10);
            assertFalse(resolve(m, attempt(UUID.randomUUID(), m.nextId(), "go", 1), MoaCost.Result.SUCCESS));
            m.commit();
            m.reset();
            MoaCost.flush();
            assertEquals(before, Files.readString(file), mode.name());
        }
        assertEquals(40, new MoaCost(file, ARMS, 2, MoaCost.Learning.FREEZE).outcomes());
        assertEquals(0, new MoaCost(file, ARMS, 2, MoaCost.Learning.OFF).outcomes());
        assertEquals(0, new MoaCost(file, ARMS, 2, MoaCost.Learning.COLD).outcomes());
        assertFalse(Files.exists(file), "cold sets the old journal aside");
    }

    @Test void zeroInfluenceIsTheBaseline() {
        var m = new MoaCost(null, ARMS, 2);
        train(m, 0, 100);
        assertNotEquals(1, m.factor("go", new double[] {1, 0}));
        m.influence = 0;
        assertEquals(1, m.factor("go", new double[] {1, 0}));
        assertEquals(.5, m.p("go", new double[] {1, 0}));

        var world = new SimWorld(SimCfg.load(), new Config(), 64, 24, 64);
        var advised = HuntBrain.moaFor(null);
        for (int i = 0; i < 60; i++) advised.learn("attack", new double[HuntPlanner.FEATURES], false);
        advised.influence = 0;
        var plain = new HuntPlanner(world, new Config());
        var with = new HuntPlanner(world, new Config());
        with.moa = advised;
        var a = plain.think(HuntPlannerTest.query(true), HuntPlannerTest.hunt(null, false)).plan();
        var b = with.think(HuntPlannerTest.query(true), HuntPlannerTest.hunt(null, false)).plan();
        assertEquals(HuntPlannerTest.names(a), HuntPlannerTest.names(b));
        assertEquals(a.utility(), b.utility());
    }

    @Test void spotsOfTheSameGaitHaveTheirOwnFeatures() {
        var brain = new HuntPlanner(new SimWorld(SimCfg.load(), new Config(), 64, 24, 64), new Config());
        var r = brain.think(HuntPlannerTest.query(true), HuntPlannerTest.hunt(null, false));
        Set<String> seen = new HashSet<>();
        for (int i = 1; i < r.spots().size(); i++) seen.add(Arrays.toString(brain.x("move/" + i + "/w")));
        assertTrue(r.spots().size() > 2);
        assertTrue(seen.size() > 1);
        double[] x = brain.x("move/1/w");
        assertEquals(HuntPlanner.FEATURES, x.length);
        assertTrue(Double.isNaN(x[HuntPlanner.SITUATION + 5]), "reservations unknown");
    }

    @Test void oneModelServesSeveralCreatures(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("moa.jsonl");
        var shared = HuntBrain.moaFor(file);
        var world = new SimWorld(SimCfg.load(), new Config(), 64, 24, 64);
        List<HuntBrain> pack = new ArrayList<>();
        for (int i = 0; i < 2; i++) {
            Organism o = new Organism();
            o.pos = HuntBrainTest.HOME; o.home = HuntBrainTest.HOME; o.placed = true;
            var brain = new HuntBrain(o, new Config(), world, null, new Memory());
            brain.moa(shared);
            pack.add(brain);
        }
        for (long t = 0; t < 500; t++)
            for (var brain : pack) brain.tick(HuntBrainTest.percept(t, List.of(HuntBrainTest.SIGHT), false, false), false, false);
        shared.commit();
        MoaCost.flush();
        Set<String> actors = new HashSet<>(), keys = new HashSet<>();
        for (String line : Files.readAllLines(file)) {
            var row = JsonParser.parseString(line).getAsJsonObject();
            actors.add(row.get("actor").getAsString());
            assertTrue(keys.add(row.get("actor").getAsString() + row.get("id").getAsLong()));
            assertEquals(Tune.DEFAULT.hash(), row.get("cfg").getAsString());
        }
        assertEquals(2, actors.size());
        assertNotSame(pack.get(0).memory(), pack.get(1).memory());
    }

    @Test void tuneInstancesAreIndependent() {
        Tune a = new Tune(), b = new Tune();
        assertEquals(a.hash(), b.hash());
        assertTrue(a.put("replan", a.get("replan") + 1));
        assertNotEquals(a.get("replan"), b.get("replan"));
        assertNotEquals(a.hash(), b.hash());
    }

    @Test void nodeCapAndTiesAreDeterministic() {
        var first = new Goap.Action<Integer>("first", s -> s == 0, s -> 1, s -> 1);
        var second = new Goap.Action<Integer>("second", s -> s == 0, s -> 1, s -> 1);
        var goals = List.of(new Goap.Goal<Integer>("one", 10, s -> s == 1));
        for (int i = 0; i < 20; i++)
            assertEquals("first", Goap.plan(0, goals, List.of(first, second), s -> 1.0, 3, 50, 1_000_000_000L).steps().get(0).name());
        var step = new Goap.Action<Integer>("step", s -> true, s -> s + 1, s -> 1);
        var stats = new Goap.Stats<Integer>();
        Goap.plan(0, List.of(new Goap.Goal<Integer>("far", 100, s -> s == 40)), List.of(step), s -> 1.0, 100, 5, 1_000_000_000L, stats);
        assertTrue(stats.bounded);
        assertFalse(stats.timedOut);
        assertEquals(5, stats.nodes);
    }

    @Test void predictorHorizonsMapByRange() {
        assertEquals(List.of(60, 60, 60, 180, 300), java.util.stream.IntStream.of(15, 30, 60, 180, 300).map(HuntBrain::horizon).boxed().toList());
    }

    @Test void lowHealthIsAStrikeCue() {
        assertTrue(Orders.strikeCue(false, .4, false));
        assertFalse(Orders.strikeCue(false, 1, false));
    }

    @Test void everyActionKindHasACategory() {
        for (String kind : HuntBrain.KINDS) assertTrue(HuntModel.action(kind) >= 0, kind);
        // a split on the one-hot column of "watch" fires for watch only
        int column = HuntModel.NAMES.size() + (int) HuntModel.action("watch");
        var model = HuntModel.parse("{\"oblivious_trees\": [{\"splits\": [{\"border\": 0.5, \"float_feature_index\": " + column
            + "}], \"leaf_values\": [-1.0, 1.0]}], \"scale_and_bias\": [1.0, [0.0]]}");
        double[] x = new double[HuntModel.NAMES.size()];
        x[11] = HuntModel.action("watch");
        double watch = model.p(x);
        x[11] = HuntModel.action("follow");
        assertTrue(watch > .5 && model.p(x) < .5);
    }
}
