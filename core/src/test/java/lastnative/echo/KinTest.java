package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import lastnative.core.Api.Vec;
import java.util.UUID;
import org.junit.jupiter.api.Test;

class KinTest {
    static final UUID ME = new UUID(0, 1), A = new UUID(0, 2), B = new UUID(0, 3);
    static final Population.Key T = new Population.Key(0, 0), U = new Population.Key(1, 0);
    static final Vec ORIGIN = new Vec(0, 64, 0);

    @Test void observeThenDriftAndDecay() {
        var k = new Kin(ME);
        k.observe(A, T, new Vec(10, 64, 0), "overworld", 20, "idle", 0);
        var e = k.get(A);
        assertEquals(1, e.conf(0), 1e-9);
        assertEquals(10, e.distance(ORIGIN, 0), 1e-9);
        assertTrue(e.distance(ORIGIN, 100) > 10);
        assertTrue(e.distance(ORIGIN, 1_000_000) <= 10 + Kin.DRIFT_CAP + 1e-9);
        assertTrue(e.conf(6000) < .6);
    }

    @Test void toldLearnsSenderAndKeepsSharperSighting() {
        var k = new Kin(ME);
        k.told(A, Signal.STATUS, Signal.Payload.EMPTY.withIntent("patrol", null), T, new Vec(5, 64, 0), 10);
        var e = k.get(A);
        assertEquals(.8, e.confidence(), 1e-9);
        assertEquals("patrol", e.intent());
        assertEquals(1, e.received());
        k.observe(B, U, new Vec(1, 64, 0), "overworld", 10, "idle", 20);
        k.told(B, Signal.HUNT_JOIN, Signal.Payload.EMPTY.withRole("flank", 0, 0), T, new Vec(99, 64, 0), 21);
        assertEquals(1, k.get(B).at().x(), 1e-9);
        assertEquals("hunt", k.get(B).activity());
        assertEquals("flank", k.get(B).intent());
    }

    @Test void unknownHealthIsNeverNaN() {
        var k = new Kin(ME);
        k.told(A, Signal.HUNT_JOIN, Signal.Payload.EMPTY, T, ORIGIN, 1);
        k.observe(B, T, ORIGIN, "overworld", Double.NaN, "idle", 1);
        assertEquals(Kin.UNKNOWN, k.get(A).health());
        assertEquals(Kin.UNKNOWN, k.get(B).health());
        assertDoesNotThrow(() -> new com.google.gson.Gson().toJson(k));
    }

    @Test void queriesCountersForget() {
        var k = new Kin(ME);
        k.observe(A, T, new Vec(10, 64, 0), "overworld", 20, "idle", 0);
        k.observe(B, U, new Vec(200, 64, 0), "overworld", 20, "idle", 0);
        assertEquals(1, k.near(ORIGIN, 50, 0, 5).size());
        assertEquals(1, k.territory(T, 0).size());
        assertTrue(k.near(ORIGIN, 50, 100_000, 5).isEmpty());
        k.sentTo(A); k.coop(A, true); k.coop(A, false);
        assertEquals(1, k.get(A).sent());
        assertEquals(1, k.get(A).helped());
        assertEquals(1, k.get(A).failed());
        k.forget(B);
        assertNull(k.get(B));
    }

    @Test void capEvictsLowestConfAndRoundTrips() {
        var k = new Kin(ME);
        for (int i = 0; i < 40; i++) k.observe(new UUID(5, i), T, new Vec(i, 64, 0), "overworld", 20, "idle", i * 100);
        assertEquals(Kin.CAP, k.all().size());
        assertNull(k.get(new UUID(5, 0)));
        var r = Kin.load(ME, k.save());
        assertEquals(k.all().size(), r.all().size());
        assertEquals(k.get(new UUID(5, 39)), r.get(new UUID(5, 39)));
        var f = FactStore.fromJson(new FactStore(ME).toJson());
        f.kin().observe(A, T, ORIGIN, "overworld", 1, "x", 0);
        assertNotNull(FactStore.fromJson(f.toJson()).kin().get(A));
    }
}
