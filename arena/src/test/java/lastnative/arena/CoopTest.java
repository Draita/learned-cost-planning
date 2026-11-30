package lastnative.arena;

import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.util.*;
import lastnative.echo.Territory;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("arena")
class CoopTest {
    private static ArenaConfig cfg(String over) {
        JsonObject o = JsonParser.parseString(over).getAsJsonObject();
        o.addProperty("ticks", 600);
        var t = new JsonObject(); t.addProperty("beam", 0); o.add("tune", t);
        return ArenaConfig.of(new JsonObject(), o, "coop");
    }

    /** Every idea runs and keeps the episode deterministic. */
    @Test void ideasRunDeterministically() throws Exception {
        String all = "board,alarm,help,ttl60,flank,cutter,ambush,watch,block,guard,reserve,finisher,decoy,byHealth,learned,leader,swap,together,turns,ring,herd,unseen,search,rescue,regroup,angle";
        var v = new LinkedHashMap<String, ArenaConfig>();
        v.put("all", cfg("{\"coop\":\"" + all + "\",\"coopCap\":4}"));
        v.put("live", cfg("{\"coop\":\"alarmLive,three\"}"));
        var a = ArenaMain.sweep(v, 2, 1, 2);
        var b = ArenaMain.sweep(v, 2, 1, 1);
        for (String k : v.keySet()) for (int i = 0; i < 2; i++) {
            var x = new LinkedHashMap<>(a.get(k).get(i)); var y = new LinkedHashMap<>(b.get(k).get(i));
            for (String drop : List.of("cpu_ns", "wall_ms", "mspt", "brain_plan_ms", "over_8ms")) { x.remove(drop); y.remove(drop); }
            assertEquals(x, y, k + " seed " + i);
        }
    }

    /** Echo-side ideas (hunt credit, urgency, ucb, fallback, personalities, retreat) run and stay deterministic. */
    @Test void echoSideIdeasRunDeterministically() throws Exception {
        var v = new LinkedHashMap<String, ArenaConfig>();
        v.put("echo", cfg("{\"coop\":\"hcredit,urgency,fallback,persM,retreat,flank,cutter,ambush,ucb\"}"));
        v.put("pers", cfg("{\"coop\":\"persC,together\",\"player\":\"flee\"}"));
        var a = ArenaMain.sweep(v, 2, 1, 2);
        var b = ArenaMain.sweep(v, 2, 1, 1);
        for (String k : v.keySet()) for (int i = 0; i < 2; i++) {
            var x = new LinkedHashMap<>(a.get(k).get(i)); var y = new LinkedHashMap<>(b.get(k).get(i));
            for (String drop : List.of("cpu_ns", "wall_ms", "mspt", "brain_plan_ms", "over_8ms")) { x.remove(drop); y.remove(drop); }
            assertEquals(x, y, k + " seed " + i);
        }
    }

    /** snapshot/restore puts the learners back; freeze stops learning. */
    @Test void snapshotRestoreFrozen() {
        var c = cfg("{\"coop\":\"learned\"}");
        var L = new Arena.Learners(c);
        var arena = new Arena(c, L);
        var co = Coop.of(arena);
        var M = L.territoryMoa; String act = Territory.STRATEGIES.get(0);
        double[] x = new double[Territory.FEATURES]; java.util.Arrays.fill(x, .5);
        for (int i = 0; i < 40; i++) M.learn(act, x, i % 3 == 0);
        co.reward(Coop.Role.FLANK_L, 1);
        int n0 = M.outcomes(); double v0 = co.val[Coop.Role.FLANK_L.ordinal()];
        var snap = Coop.snapshot(L, co);
        for (int i = 0; i < 60; i++) M.learn(act, x, true);
        co.reward(Coop.Role.FLANK_L, 0);
        assertEquals(n0 + 60, M.outcomes());
        Coop.restore(L, snap, co);
        assertEquals(n0, M.outcomes(), "shallow=" + snap.shallow);
        assertEquals(v0, co.val[Coop.Role.FLANK_L.ordinal()], 1e-12);
        Coop.freeze(L, arena, true);
        for (int i = 0; i < 60; i++) M.learn(act, x, true);
        assertEquals(n0, M.outcomes());
    }
}
