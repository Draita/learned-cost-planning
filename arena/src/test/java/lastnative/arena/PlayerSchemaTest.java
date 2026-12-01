package lastnative.arena;

import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.*;
import java.io.IOException;
import java.nio.file.*;
import lastnative.goap.HuntModel;
import lastnative.goap.MoaCost;
import lastnative.learn.HuntAdvice;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class PlayerSchemaTest {
    static String res(String name) throws IOException {
        try (var in = PlayerSchemaTest.class.getResourceAsStream("/echo/" + name)) { return new String(in.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8); }
    }

    static double[] x(JsonArray a) {
        double[] x = new double[a.size()];
        for (int i = 0; i < x.length; i++) x[i] = a.get(i).isJsonNull() ? Double.NaN : a.get(i).getAsDouble();
        return x;
    }

    @Test void schemaFileMatchesTheCode() throws IOException {
        assertEquals(PlayerSchema.text().replace("\r", ""), Files.readString(Path.of(PlayerSchema.FILE)).replace("\r", ""), "run: java lastnative.arena.PlayerSchema, then tools/train/make_test_fixture.py player if the schema changed");
        assertEquals(PlayerGoap.ACTS2, PlayerSchema.ACTIONS);
        assertEquals(PlayerGoap.MF2, PlayerSchema.NAMES.size());
    }

    @Test void javaEvaluatorEqualsCatBoost() throws IOException {
        HuntModel m = PlayerSchema.model(res("player_tiny_model.json"));
        int n = 0;
        for (JsonElement e : JsonParser.parseString(res("player_tiny_expected.json")).getAsJsonArray()) {
            JsonObject r = e.getAsJsonObject();
            assertEquals(r.get("p").getAsDouble(), m.p(r.get("action").getAsString(), x(r.getAsJsonArray("x"))), 1e-9, "row " + n++);
        }
        assertEquals(40, n);
        // a hunter-shaped model is refused by the player's loader (and the other way round)
        assertThrows(IllegalArgumentException.class, () -> PlayerSchema.model(res("hunt_tiny_model.json")));
        assertThrows(RuntimeException.class, () -> HuntModel.parse(res("player_tiny_model.json")));
    }

    @Test void correctionStartsNeutralAndLearns() throws IOException {
        HuntAdvice a = new HuntAdvice(PlayerSchema.model(res("player_tiny_model.json")), null, PlayerSchema.ACTIONS, PlayerSchema.NAMES.size(), PlayerSchema::phi, PlayerSchema.PHI.length + 1);
        double[] row = x(JsonParser.parseString(res("player_tiny_expected.json")).getAsJsonArray().get(0).getAsJsonObject().getAsJsonArray("x"));
        for (String k : PlayerSchema.ACTIONS) assertEquals(a.base(k, row), a.p(k, row), 1e-12, k);
        double base = a.base("engage", row);
        for (int i = 0; i < 80; i++) a.learn("engage", row, true);
        assertTrue(a.p("engage", row) > base + .05);
        assertEquals(a.base("kite", row), a.p("kite", row), 1e-12);
        assertTrue(a.factor("engage", row) >= a.lo && a.factor("engage", row) <= a.hi);
    }

    @Test void fallsBackWithoutAModel(@TempDir Path dir) throws IOException {
        assertNull(PlayerSchema.advice(null));
        assertNull(PlayerSchema.advice(dir.resolve("none.json").toString()));
        Path bad = dir.resolve("bad.json");
        Files.writeString(bad, "not json");
        assertNull(PlayerSchema.advice(bad.toString()));
        Path good = dir.resolve("good.json");
        Files.writeString(good, res("player_tiny_model.json"));
        HuntAdvice a = PlayerSchema.advice(good.toString());
        assertNotNull(a);
        MoaCost m = PlayerSchema.carrier(a);
        double[] row = new double[PlayerSchema.NAMES.size()];
        assertEquals(a.p("engage", row), m.p("engage", row), 0);
        // no model configured: the Arena brain keeps the MoaCost path (v1 and v2 alike)
        ArenaConfig c = new ArenaConfig();
        c.playerV2 = true;
        assertNull(new PlayerGoap.Brain(c).advice());
    }
}
