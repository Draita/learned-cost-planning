package lastnative.arena.mappo;

import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/** Java forward pass == the Python reference (tools/mappo/parity_check.py writes the fixture), including NaN inputs. */
@Tag("arena")
class MappoNetTest {
    @Test void javaMatchesPython() throws Exception {
        String text = new String(MappoNetTest.class.getResourceAsStream("/mappo/parity.json").readAllBytes(), java.nio.charset.StandardCharsets.UTF_8);
        JsonObject root = JsonParser.parseString(text).getAsJsonObject();
        assertEquals(root.get("xn").getAsInt(), Net.XN, "feature width changed: rerun tools/mappo/parity_check.py");
        assertEquals(root.get("sn").getAsInt(), Net.SN);
        assertEquals(root.get("kinds").getAsInt(), Net.KINDS);
        Path w = Files.createTempFile("mappo-w", ".json");
        Files.writeString(w, root.getAsJsonObject("weights").toString());
        Net net = Net.load(w);
        double worst = 0;
        for (var ce : root.getAsJsonArray("cases")) {
            JsonObject c = ce.getAsJsonObject();
            double[] s = arr(c.getAsJsonArray("s"));
            JsonArray xs = c.getAsJsonArray("x");
            double[][] x = new double[xs.size()][];
            for (int i = 0; i < x.length; i++) x[i] = arr(xs.get(i).getAsJsonArray());
            double[] kk = arr(c.getAsJsonArray("kinds"));
            int[] kinds = new int[kk.length];
            for (int i = 0; i < kinds.length; i++) kinds[i] = (int) kk[i];
            double[] want = arr(c.getAsJsonArray("probs")), got = net.probs(s, x, kinds);
            double sum = 0;
            for (int i = 0; i < want.length; i++) { worst = Math.max(worst, Math.abs(want[i] - got[i])); sum += got[i]; }
            assertEquals(1.0, sum, 1e-9);
        }
        assertTrue(worst < 1e-5, "java vs python probability difference " + worst);
    }

    @Test void nanIsZeroAndFlagged() {
        assertEquals(0, Net.t(Double.NaN));
        assertEquals(-Math.log1p(3), Net.t(-3), 1e-12);
        double[] x = new double[Net.XN]; java.util.Arrays.fill(x, Double.NaN);
        double[] in = Net.input(new double[Net.SN], x, 2);
        assertEquals(Net.IN, in.length);
        assertEquals(1, in[Net.SN + Net.XN], 0);          // NaN flag
        assertEquals(1, in[Net.SN + 2 * Net.XN + 2], 0);  // kind one-hot
    }

    private static double[] arr(JsonArray a) {
        double[] r = new double[a.size()];
        for (int i = 0; i < r.length; i++) r[i] = a.get(i).isJsonNull() ? Double.NaN : a.get(i).getAsDouble();
        return r;
    }
}
