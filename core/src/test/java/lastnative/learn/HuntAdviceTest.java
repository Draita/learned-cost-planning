package lastnative.learn;

import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.*;
import java.io.IOException;
import java.nio.file.*;
import lastnative.goap.HuntBrain;
import lastnative.goap.HuntModel;
import lastnative.goap.HuntSchema;
import lastnative.goap.MoaCost;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class HuntAdviceTest {
    static String res(String name) throws IOException {
        try (var in = HuntAdviceTest.class.getResourceAsStream("/echo/" + name)) { return new String(in.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8); }
    }

    static double[] x(JsonArray a) {
        double[] x = new double[a.size()];
        for (int i = 0; i < x.length; i++) x[i] = a.get(i).isJsonNull() ? Double.NaN : a.get(i).getAsDouble();
        return x;
    }

    @Test void schemaFileMatchesTheCode() throws IOException {
        assertEquals(HuntSchema.text().replace("\r", ""), Files.readString(Path.of(HuntSchema.FILE)).replace("\r", ""), "run: java lastnative.goap.HuntSchema, then tools/train/make_test_fixture.py if the schema changed");
        assertEquals(HuntBrain.KINDS, HuntSchema.ACTIONS);
    }

    @Test void javaEvaluatorEqualsCatBoost() throws IOException {
        HuntModel m = HuntModel.parse(res("hunt_tiny_model.json"));
        assertTrue(m.isSchema());
        int n = 0;
        for (JsonElement e : JsonParser.parseString(res("hunt_tiny_expected.json")).getAsJsonArray()) {
            JsonObject r = e.getAsJsonObject();
            assertEquals(r.get("p").getAsDouble(), m.p(r.get("action").getAsString(), x(r.getAsJsonArray("x"))), 1e-9, "row " + n++);
        }
        assertEquals(40, n);
        // a shorter (older) row is the same as the row padded with NaN
        double[] shortX = {3, .5, 0, 1, 0, .4};
        double[] padded = HuntSchema.fit(shortX);
        assertEquals(m.p("attack", padded), m.p("attack", shortX), 0);
    }

    @Test void correctionStartsNeutralAndShiftsTowardTheResidual() throws IOException {
        HuntModel m = HuntModel.parse(res("hunt_tiny_model.json"));
        HuntAdvice a = new HuntAdvice(m, null);
        double[] row = x(JsonParser.parseString(res("hunt_tiny_expected.json")).getAsJsonArray().get(0).getAsJsonObject().getAsJsonArray("x"));
        for (String k : HuntSchema.ACTIONS) assertEquals(a.base(k, row), a.p(k, row), 1e-12, k);
        double f0 = a.factor("attack", row), base = a.base("attack", row);
        // the model says p = base, but here attack always works: the corrected p must move up and the factor with it
        for (int i = 0; i < 80; i++) a.learn("attack", row, true);
        assertTrue(a.p("attack", row) > base + .05, "p " + a.p("attack", row) + " base " + base);
        assertTrue(a.factor("attack", row) >= f0);
        // another action was not touched
        assertEquals(a.base("wait", row), a.p("wait", row), 1e-12);
        assertEquals(80, a.outcomes());
        // and it forgets: failures bring it back down
        double high = a.p("attack", row);
        for (int i = 0; i < 300; i++) a.learn("attack", row, false);
        assertTrue(a.p("attack", row) < high - .1);
        assertTrue(a.factor("attack", row) >= a.lo && a.factor("attack", row) <= a.hi);
    }

    @Test void journalRestoresTheCorrection(@TempDir Path dir) throws IOException {
        HuntModel m = HuntModel.parse(res("hunt_tiny_model.json"));
        double[] row = x(JsonParser.parseString(res("hunt_tiny_expected.json")).getAsJsonArray().get(1).getAsJsonObject().getAsJsonArray("x"));
        Path j = dir.resolve(HuntAdvice.JOURNAL);
        HuntAdvice a = new HuntAdvice(m, j);
        for (int i = 0; i < 30; i++) a.learn("chase", row, i % 3 == 0);
        HuntAdvice.flush();
        HuntAdvice b = new HuntAdvice(m, j);
        assertEquals(a.p("chase", row), b.p("chase", row), 1e-9);
        assertEquals(30, b.outcomes());
    }

    @Test void fallsBackToMoaCostWithoutAModel(@TempDir Path dir) throws IOException {
        String old = System.getProperty(HuntAdvice.PROPERTY);
        System.setProperty(HuntAdvice.PROPERTY, "catboost");
        try {
            MoaCost moa = new MoaCost(null, HuntBrain.KINDS, 26);
            double[] row = new double[26];
            double p = moa.p("attack", row), f = moa.factor("attack", row);
            assertNull(HuntAdvice.attach(moa, dir.resolve("none.json"), null));
            assertNull(HuntAdvice.attach(moa, "not json", null));
            assertNull(moa.advice);
            assertEquals(p, moa.p("attack", row), 0);
            assertEquals(f, moa.factor("attack", row), 0);
            Path model = dir.resolve("m.json");
            Files.writeString(model, res("hunt_tiny_model.json"));
            HuntAdvice a = HuntAdvice.attach(moa, model, null);
            assertNotNull(a);
            assertSame(a, moa.advice);
            assertEquals(a.p("attack", row), moa.p("attack", row), 0);
            System.setProperty(HuntAdvice.PROPERTY, "moa");
            MoaCost off = new MoaCost(null, HuntBrain.KINDS, 26);
            assertNull(HuntAdvice.attach(off, model, null), "default mode keeps MoaCost");
        } finally {
            if (old == null) System.clearProperty(HuntAdvice.PROPERTY); else System.setProperty(HuntAdvice.PROPERTY, old);
        }
    }
}
