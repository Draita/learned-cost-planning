package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import lastnative.core.Api.Vec;
import lastnative.echo.Fact.Source;
import java.util.UUID;
import org.junit.jupiter.api.Test;

class FactStoreTest {
    static final UUID ME = new UUID(0, 1), ALLY = new UUID(0, 2), THIRD = new UUID(0, 3), PLAYER = new UUID(0, 9);

    static Fact seen(UUID who, UUID subject, double x, long now) {
        return Fact.observed(who, "pos", subject, new Vec(x, 64, 0), "overworld", now, .9f, 2, 1000, Source.SEEN);
    }

    @Test void expiresAndCaps() {
        var m = new FactStore(ME, 3);
        assertTrue(m.add(seen(ME, new UUID(1, 0), 0, 0), 0));
        for (int i = 1; i < 5; i++) m.add(seen(ME, new UUID(1, i), 0, i * 100), i * 100);
        assertEquals(3, m.size());
        assertTrue(m.about(new UUID(1, 0)).isEmpty(), "stalest evicted");
        assertFalse(m.add(seen(ME, PLAYER, 0, 0), 5000));
        m.expire(5000);
        assertEquals(0, m.size());
    }

    @Test void directObservationOverridesAndDiscountsFailingSender() {
        var m = new FactStore(ME);
        assertTrue(m.add(seen(ALLY, PLAYER, 200, 100).relayedBy(ALLY), 100));
        assertTrue(m.add(seen(ME, PLAYER, 0, 120), 120));
        assertEquals(1, m.about(PLAYER).size());
        assertEquals(Source.SEEN, m.best(PLAYER, "pos", 121).source());
        assertTrue(m.trust(ALLY) < 1);
        assertFalse(m.add(seen(ALLY, PLAYER, 300, 110).relayedBy(ALLY), 130), "older report loses to own sight");
        assertTrue(m.add(seen(THIRD, PLAYER, 1, 100).relayedBy(THIRD), 130) || m.trust(THIRD) >= 1);
        assertEquals(1, m.trust(THIRD));
    }

    @Test void relayNeverRaisesConfidenceOrExtendsExpiry() {
        Fact f = seen(ALLY, PLAYER, 0, 0), r = f.relayedBy(ALLY), rr = r.relayedBy(THIRD);
        assertEquals(Source.TOLD, rr.source());
        assertTrue(rr.confidence() < r.confidence() && r.confidence() < f.confidence());
        assertEquals(f.expiry(), rr.expiry());
        assertEquals(f.origin(), rr.origin());
    }

    @Test void sameOriginCountsOnceAndNoSelfConfirmation() {
        var m = new FactStore(ME);
        Fact f = seen(ALLY, PLAYER, 0, 0);
        assertTrue(m.add(f.relayedBy(ALLY), 1));
        assertFalse(m.add(f.relayedBy(THIRD), 2));
        assertEquals(1, m.size());
        var mine = seen(ME, PLAYER, 0, 5);
        var other = new FactStore(ME);
        assertFalse(other.add(mine.relayedBy(ALLY), 6));
        assertEquals(0, other.size());
    }

    @Test void predictedNeverBecomesSeen() {
        var m = new FactStore(ME);
        Fact p = Fact.observed(ME, "pos", PLAYER, new Vec(5, 64, 0), "overworld", 0, .8f, 4, 100, Source.PREDICTED);
        m.add(p, 0);
        assertEquals(Source.PREDICTED, p.relayedBy(ME).relayedBy(ALLY).source());
        m.add(new Fact(p.origin(), ME, ME, "pos", PLAYER, p.at(), p.dim(), 0, 1, 4, 500, Source.SEEN), 1);
        assertEquals(Source.PREDICTED, m.best(PLAYER, "pos", 1).source());
        assertEquals(100, m.best(PLAYER, "pos", 1).expiry());
        m.add(seen(ALLY, PLAYER, 9, 0).relayedBy(ALLY), 2);
        assertEquals(Source.TOLD, m.best(PLAYER, "pos", 2).source(), "report beats forecast");
    }

    @Test void refuteDiscountsAndJsonRoundTrips() {
        var m = new FactStore(ME);
        m.add(seen(ALLY, PLAYER, 0, 0).relayedBy(ALLY), 0);
        m.refute(m.best(PLAYER, "pos", 1), 50);
        assertEquals(0, m.size());
        assertTrue(m.trust(ALLY) < 1);
        assertEquals(1, m.uncertainty(PLAYER, "pos", 50));
        m.add(seen(ME, PLAYER, 3, 60), 60);
        var back = FactStore.fromJson(m.toJson());
        assertEquals(m.all(), back.all());
        assertEquals(m.trust(ALLY), back.trust(ALLY));
        assertEquals(ME, back.owner());
    }
}
