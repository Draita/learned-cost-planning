package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import org.junit.jupiter.api.Test;

/** P3.advisor: weight curve, fallback switch, and the MOA advisor against plain table baselines (prequential log loss). */
class AdvisorBaselineTest {
    /** These check the adaptive random forest, off by default (MoaCost.ARF): on for each test, back to the default after. */
    @org.junit.jupiter.api.BeforeEach void arfOn() { MoaCost.ARF = true; }
    @org.junit.jupiter.api.AfterEach void arfOff() { MoaCost.ARF = Boolean.getBoolean("moa.arf"); }

    static final List<String> ARMS = List.of("go", "stay");

    static double ll(double p, boolean y) { p = Math.min(1 - 1e-6, Math.max(1e-6, p)); return -Math.log(y ? p : 1 - p); }

    @Test void noDataIsNeutralAndHardGateWaitsForMin() {
        var m = new MoaCost(null, ARMS, 2);
        double[] x = {1, 0};
        assertEquals(.5, m.p("go", x));
        assertEquals(1, m.factor("go", x));
        m.hardGate = true;
        for (int i = 0; i < MoaCost.MIN - 1; i++) m.learn("go", x, true);
        assertEquals(1, m.factor("go", x), "fallback: no advice below MIN outcomes");
        m.hardGate = false;
        assertTrue(m.factor("go", x) != 1, "soft weight n/(n+k) advises from the first outcomes");
    }

    /** go works 80% when x0 = 1 and 20% when x0 = 0; stay 30% always. Each model predicts before it learns the row. */
    @Test void moaVersusTables() {
        var rng = new Random(7);
        var m = new MoaCost(null, ARMS, 2);
        int n = 3000;
        double gN = 0, gW = 0;
        double[][] armT = new double[2][2], cellT = new double[4][2]; // {seen, worked}
        double moa = 0, global = 0, arm = 0, cell = 0;
        for (int i = 0; i < n; i++) {
            int a = rng.nextInt(2), x0 = rng.nextInt(2);
            double[] x = {x0, rng.nextDouble()};
            boolean y = rng.nextDouble() < (a == 0 ? (x0 == 1 ? .8 : .2) : .3);
            int c = a * 2 + x0;
            moa += ll(m.p(ARMS.get(a), x), y);
            global += ll((gW + 1) / (gN + 2), y);
            arm += ll((armT[a][1] + 1) / (armT[a][0] + 2), y);
            cell += ll((cellT[c][1] + 1) / (cellT[c][0] + 2), y);
            m.learn(ARMS.get(a), x, y);
            gN++; if (y) gW++;
            armT[a][0]++; if (y) armT[a][1]++;
            cellT[c][0]++; if (y) cellT[c][1]++;
        }
        System.out.printf(Locale.ROOT, "advisor log loss/row: moa=%.4f global=%.4f perAction=%.4f perActionContext=%.4f%n",
            moa / n, global / n, arm / n, cell / n);
        assertTrue(moa < global && moa < arm, "MOA must beat context-free tables");
        // measured 2026-11-29: moa .590, global .672, perAction .652, perActionContext (told the true context) .560
        assertTrue(moa < cell * 1.10, "MOA within 10% of the oracle context table");
    }
}
