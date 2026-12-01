package lastnative.goap;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import java.nio.file.Path;
import java.util.List;
import static org.junit.jupiter.api.Assertions.*;

class MoaCostTest {
    /** These check the adaptive random forest, off by default (MoaCost.ARF): on for each test, back to the default after. */
    @org.junit.jupiter.api.BeforeEach void arfOn() { MoaCost.ARF = true; }
    @org.junit.jupiter.api.AfterEach void arfOff() { MoaCost.ARF = Boolean.getBoolean("moa.arf"); }

    @Test void learnsWhereAnActionWorksAndReplays(@TempDir Path dir) {
        Path log = dir.resolve("moa.csv");
        var m = new MoaCost(log, List.of("go"), 1);
        assertEquals(.5, m.p("go", new double[] {0}));
        assertEquals(1, m.factor("go", new double[] {0}));
        for (int i = 0; i < 300; i++) m.learn("go", new double[] {i % 2}, i % 2 == 1);
        assertTrue(m.p("go", new double[] {1}) > .8);
        assertTrue(m.p("go", new double[] {0}) < .2);
        var again = new MoaCost(log, List.of("go"), 1);
        assertEquals(300, again.outcomes());
        assertTrue(again.factor("go", new double[] {1}) > 1.2);
    }

    @Test void botCostsRiseForAnActionThatFailsHere() {
        var m = NpcGoap.moaFor(null);
        double[] here = {0, 99, 0, 0, 20, 1};
        for (int i = 0; i < 50; i++) {
            m.learn("look", here, false);
            m.learn("explore", here, true);
        }
        double[] costs = NpcGoap.weigh(new double[] {1, 1.2, 1, 1, 1, 1, 1}, m, here);
        assertTrue(costs[0] > costs[1], "failing look should now cost more than explore");
        assertEquals(List.of("explore"), NpcGoap.plan("find", "000000", costs));
    }
}
