package lastnative.arena;

import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.JsonObject;
import java.util.*;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("arena")
class ArenaSmokeTest {
    private static ArenaConfig cfg(String name, String over) {
        JsonObject o = over == null ? new JsonObject() : com.google.gson.JsonParser.parseString(over).getAsJsonObject();
        o.addProperty("ticks", 500);
        if (!o.has("tune")) { var t = new JsonObject(); t.addProperty("beam", 0); o.add("tune", t); } // the real brain plans ~50 ms a call with the beam on
        return ArenaConfig.of(new JsonObject(), o, name);
    }

    /** Same seed, same row (CPU and wall-clock columns aside); metrics are produced. */
    @Test void deterministicAndMeasured() throws Exception {
        var v = new LinkedHashMap<String, ArenaConfig>();
        v.put("baseline", cfg("baseline", null));
        v.put("pressure-off", cfg("pressure-off", "{\"pressure\":false}"));
        var a = ArenaMain.sweep(v, 3, 1, 2);
        var b = ArenaMain.sweep(v, 3, 1, 1);
        for (String k : v.keySet()) for (int i = 0; i < 3; i++) {
            var x = new LinkedHashMap<>(a.get(k).get(i)); var y = new LinkedHashMap<>(b.get(k).get(i));
            for (String drop : List.of("cpu_ns", "wall_ms", "mspt", "brain_plan_ms", "brain_ctl_ms", "over_8ms")) { x.remove(drop); y.remove(drop); }
            assertEquals(x, y, k + " seed " + i);
            assertTrue(x.containsKey("dealt") && x.containsKey("veto_reasons") && x.containsKey("msgs"));
        }
        long detected = a.values().stream().flatMap(List::stream).filter(r -> ((Number) r.get("detections")).longValue() > 0).count();
        assertTrue(detected > 0, "the Echoes never saw the player");
    }
}
