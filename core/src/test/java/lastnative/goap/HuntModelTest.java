package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.file.Files;
import org.junit.jupiter.api.Test;

class HuntModelTest {
    // one depth-2 oblivious tree: split 0 on dist > 5, split 1 on height > 2; leaf index bit 0 = split 0
    static final String TINY = """
        {"features_info": {"float_features": []},
         "oblivious_trees": [{"splits": [
             {"border": 5.0, "float_feature_index": 0, "split_index": 0, "split_type": "FloatFeature"},
             {"border": 2.0, "float_feature_index": 1, "split_index": 1, "split_type": "FloatFeature"}],
           "leaf_values": [-1.0, 0.5, 1.0, 2.0]}],
         "scale_and_bias": [1.0, [0.25]]}
        """;

    static double[] x(double dist, double height) {
        double[] v = new double[HuntModel.NAMES.size()];
        v[0] = dist;
        v[1] = height;
        return v;
    }

    @Test void evaluatesLeavesOfAHandWrittenModel() {
        HuntModel m = HuntModel.parse(TINY);
        assertEquals(0.3208213008, m.p(x(0, 0)), 1e-9);   // leaf 0: raw -0.75
        assertEquals(0.6791786992, m.p(x(6, 0)), 1e-9);   // leaf 1: raw 0.75
        assertEquals(0.7772998612, m.p(x(0, 3)), 1e-9);   // leaf 2: raw 1.25
        assertEquals(0.9046505351, m.p(x(6, 3)), 1e-9);   // leaf 3: raw 2.25
    }

    @Test void borderIsStrictlyGreater() {
        HuntModel m = HuntModel.parse(TINY);
        assertEquals(m.p(x(0, 0)), m.p(x(5.0, 2.0)), 1e-12);
    }

    @Test void rejectsWrongWidthAndUnsupportedSplits() {
        HuntModel m = HuntModel.parse(TINY);
        assertThrows(IllegalArgumentException.class, () -> m.p(new double[3]));
        String text = TINY.replace("\"FloatFeature\"", "\"OneHot\"");
        assertThrows(IllegalArgumentException.class, () -> HuntModel.parse(text));
    }

    @Test void loadsFromFile() throws Exception {
        var file = Files.createTempFile("hunt-model", ".json");
        try {
            Files.writeString(file, TINY);
            assertEquals(HuntModel.parse(TINY).p(x(6, 3)), HuntModel.load(file).p(x(6, 3)), 1e-12);
        } finally {
            Files.delete(file);
        }
    }

    @Test void encodesActionsAndGait() {
        assertEquals(0, HuntModel.action("move/q"));
        assertEquals(2, HuntModel.gait("move/w"));
        assertEquals(0, HuntModel.gait("attack"));
        assertEquals(-1, HuntModel.action("unknown"));
    }
}
