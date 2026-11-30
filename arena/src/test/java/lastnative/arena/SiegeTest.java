package lastnative.arena;

import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.util.*;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("arena")
class SiegeTest {
    private static ArenaConfig cfg(String siege, boolean leave) {
        JsonObject o = JsonParser.parseString("{\"player\":\"goap\",\"terrain\":\"flat\",\"brain\":\"scripted\",\"personality\":\"base\",\"gear\":\"netherite\",\"width\":160,\"depth\":160,\"walls\":4,"
            + "\"territories\":3,\"echoes\":4,\"popMax\":4,\"spawnDist\":72,\"ticks\":700,\"baseFight\":true,\"baseLeave\":" + leave + ",\"siege\":\"" + siege + "\"}").getAsJsonObject();
        return ArenaConfig.of(new JsonObject(), o, "t").withSeed(3);
    }

    /** Same seed, same row; a camper that never leaves stays sealed and unkilled; the row carries every metric. */
    @Test void deterministicAndSealed() {
        var a = Siege.episode(cfg("detect,offer,rally,tactics,war", false));
        var b = Siege.episode(cfg("detect,offer,rally,tactics,war", false));
        assertEquals(a, b);
        for (String k : Siege.COLS) assertTrue(a.containsKey(k), k);
        assertEquals(1, ((Number) a.get("sealed")).intValue());
        assertEquals(0, ((Number) a.get("kill")).intValue());
        assertEquals("siege", a.get("decision"));
    }

    /** The base is plain data the fixture can read: walls, one door, a roof. */
    @Test void baseIsData() {
        var a = new Arena(cfg("base", true), null);
        var bases = PlayerBase.bases(a);
        assertEquals(1, bases.size());
        assertTrue(bases.get(0).cells().stream().anyMatch(c -> c[3] == Room.DOOR));
    }
}
