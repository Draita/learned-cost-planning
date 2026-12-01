package lastnative.arena;

import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.util.*;
import lastnative.core.Api.Vec;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/** Opt-in human limits of the Arena player: reaction delay, view cone, hearing, determinism, turn cap, memory. */
@Tag("arena")
class RealisticPlayerTest {
    private static Arena arena(String over) {
        JsonObject o = JsonParser.parseString("{\"player\":\"goap\",\"terrain\":\"flat\",\"echoes\":2,\"brain\":\"scripted\",\"pillars\":0,\"walls\":0,\"dark\":0,\"width\":64,\"depth\":64,\"spawnDist\":20,\"tune\":{\"beam\":0}" + over + "}").getAsJsonObject();
        return new Arena(ArenaConfig.of(new JsonObject(), o, "t"), null);
    }

    private static RealisticPlayer.Params params() { var q = new RealisticPlayer.Params(); q.reactionMs = 250; q.reactionSdMs = 1; return q; }

    /** Player faces +z; Echo 0 is the test Echo at dz blocks (z), every other Echo is dead. */
    private static Echo put(Arena a, double dz) {
        Player p = a.players.get(0); p.yaw = 0;
        for (int i = 1; i < a.echoes.size(); i++) a.echoes.get(i).hp = 0;
        Echo e = a.echoes.get(0); e.windup = 0; e.issued = null;
        e.pos = new Vec(p.pos.x(), p.pos.y(), p.pos.z() + dz);
        return e;
    }

    @Test void reactionDelay() {
        Arena a = arena(""); Echo e = put(a, 6); var rp = new RealisticPlayer(a.players.get(0), params());
        long t0 = 100;
        for (long t = t0; t <= t0 + 3; t++) assertTrue(rp.sense(t).vis().isEmpty(), "seen too early at +" + (t - t0));
        for (long t = t0 + 4; t <= t0 + 6; t++) rp.sense(t);
        assertTrue(rp.sense(t0 + 6).vis().contains(e));
    }

    @Test void fovHidesBehind() {
        Arena a = arena(""); Echo e = put(a, -6); var rp = new RealisticPlayer(a.players.get(0), params());
        for (long t = 0; t < 20; t++) { var s = rp.sense(t); assertFalse(s.vis().contains(e)); assertFalse(s.near().contains(e)); }
        Arena b = arena(""); Echo f = put(b, 6); var rb = new RealisticPlayer(b.players.get(0), params());
        for (long t = 0; t < 8; t++) rb.sense(t);
        assertTrue(rb.sense(8).vis().contains(f));
        Arena c = arena(""); Echo g = put(c, -6); var rc = new RealisticPlayer(c.players.get(0), params());
        Player.Sense s = null;
        for (long t = 0; t < 10; t++) { g.pos = g.pos.add(0, 0, -.2); s = rc.sense(t); }
        assertTrue(s.near().contains(g), "moving Echo behind is heard"); assertFalse(s.vis().contains(g));
    }

    private static List<Object> draw(String over) {
        Arena a = arena(over); Echo e = put(a, 6); var rp = new RealisticPlayer(a.players.get(0), params());
        List<Object> out = new ArrayList<>();
        for (int i = 0; i < 60; i++) out.add(rp.ticks(250, 60));
        for (int i = 0; i < 50; i++) { out.add(rp.aimHits(e)); out.add(rp.planJitter()); }
        return out;
    }

    @Test void determinism() {
        assertEquals(draw(",\"seed\":5"), draw(",\"seed\":5"));
        assertNotEquals(draw(",\"seed\":5").subList(0, 50), draw(",\"seed\":6").subList(0, 50));
    }

    @Test void turnCap() {
        Arena on = arena(",\"realisticPlayer\":true"); Player p = on.players.get(0);
        assertNotNull(p.rp);
        assertEquals(Math.min(on.c.playerTurnMax, 18), p.turnMax(), 1e-9);
        Arena off = arena(""); Player q = off.players.get(0);
        assertNull(q.rp); assertEquals(off.c.playerTurnMax, q.turnMax(), 1e-9);
    }

    @Test void defaultOffUnchanged() {
        for (Player p : arena("").players) assertNull(p.rp);
        for (Player p : arena(",\"realisticPlayer\":true").players) assertNotNull(p.rp);
        assertEquals(110, RealisticPlayer.params().fovDeg, 1e-9);
    }

    @Test void memoryFades() {
        var q = params(); q.memoryMeanTicks = 5;
        Arena a = arena(""); Echo e = put(a, 6); Player p = a.players.get(0); var rp = new RealisticPlayer(p, q);
        long t = 0;
        for (; t < 10; t++) { rp.sense(t); assertFalse(rp.forgot(e, t)); }
        assertTrue(rp.sense(t).vis().contains(e));
        p.yaw = 180; // Echo leaves the view cone
        boolean forgot = false;
        for (long u = t + 1; u < t + 100 && !forgot; u++) { assertTrue(rp.sense(u).vis().isEmpty()); forgot = rp.forgot(e, u); }
        assertTrue(forgot);
    }
}
