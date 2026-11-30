package lastnative.learn;

import static org.junit.jupiter.api.Assertions.*;

import lastnative.goap.MoaCost;
import java.nio.file.*;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class BayesLogitTest {
    static final List<String> A = List.of("surround", "ambush", "pressure", "chase");
    static final double[] X = {.75, .8, 1, 0, .75}, Y = {.1, .2, .1, 0, .5};

    @Test void neutralWithoutDataThenFollowsOutcomesPerContext() {
        var b = new BayesLogit(null, A, 5);
        assertEquals(1, b.factor("ambush", X), 1e-12);
        assertEquals(1, b.factor("nope", X), 1e-12);
        assertEquals(1, b.factor("ambush", new double[2]), 1e-12);
        for (int i = 0; i < 60; i++) { b.learn("pressure", X, false); b.learn("surround", X, true); b.learn("pressure", Y, true); b.learn("surround", Y, false); }
        assertTrue(b.factor("surround", X) > 1.2 && b.factor("pressure", X) < .8, "context X");
        assertTrue(b.factor("pressure", Y) > 1.2 && b.factor("surround", Y) < .8, "context Y");
        assertTrue(b.factor("surround", X) <= b.hi && b.factor("pressure", X) >= b.lo);
        assertEquals(240, b.outcomes());
    }

    @Test void forgetsWhenThePlayerChanges() {
        var b = new BayesLogit(null, A, 5);
        for (int i = 0; i < 200; i++) b.learn("ambush", X, true);
        double before = b.p("ambush", X);
        for (int i = 0; i < 60; i++) b.learn("ambush", X, false);
        assertTrue(before > .9 && b.p("ambush", X) < .3, before + " -> " + b.p("ambush", X));
    }

    @Test void unknownFeaturesCountAsNoEvidence() {
        var b = new BayesLogit(null, A, 5);
        b.learn("chase", new double[] {Double.NaN, .5, Double.NaN, 0, 1}, true);
        assertTrue(Double.isFinite(b.factor("chase", X)));
    }

    @Test void replaysItsOwnAndMoaCostJournals(@TempDir Path dir) throws Exception {
        Path own = dir.resolve("own.csv"), moa = dir.resolve("moa.csv");
        var b = new BayesLogit(own, A, 5);
        var m = new MoaCost(moa, A, 5);
        for (int i = 0; i < 40; i++) { b.learn("chase", X, i % 4 == 0); b.learn("ambush", Y, true); m.learn("chase", X, i % 4 == 0); m.learn("ambush", Y, true); }
        BayesLogit.flush(); MoaCost.flush();
        Files.writeString(own, "garbage\n{\"kind\":\"chase\",\"result\":\"CENSORED\",\"x\":[]}\n", StandardOpenOption.APPEND);
        var again = new BayesLogit(own, A, 5);
        assertEquals(b.factor("chase", X), again.factor("chase", X), 1e-12);
        assertEquals(80, again.outcomes());
        assertEquals(b.factor("chase", X), new BayesLogit(moa, A, 5).factor("chase", X), 1e-12, "shares MoaCost's journal");
        assertEquals(80, new MoaCost(own, A, 5).outcomes(), "MoaCost reads ours");
    }

    @Test void solveMatchesKnownSystem() {
        double[] x = BayesLogit.solve(new double[][] {{4, 1}, {1, 3}}, new double[] {1, 2});
        assertArrayEquals(new double[] {1 / 11.0, 7 / 11.0}, x, 1e-12);
    }
}
