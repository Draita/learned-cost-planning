package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import lastnative.core.Api.Vec;
import lastnative.echo.Comms.*;
import java.util.*;
import org.junit.jupiter.api.Test;

class CommsTest {
    static final UUID A = new UUID(0, 1), B = new UUID(0, 2), FAR = new UUID(0, 3), PLAYER = new UUID(0, 9);

    static Listener at(UUID id, double x) { return new Listener(id, "overworld", new Vec(x, 64, 0)); }
    static final List<Listener> AROUND = List.of(at(A, 0), at(B, 20), at(FAR, 40), new Listener(new UUID(0, 4), "nether", new Vec(0, 64, 0)));
    static Msg sighting(UUID from, long now) {
        return Msg.of(from, Type.SIGHTING, List.of(FactStoreTest.seen(from, PLAYER, 1, now)), null, now + 1000);
    }

    @Test void localRangeNoveltyCooldown() {
        var c = new Comms(1);
        var m = sighting(A, 0);
        assertEquals(List.of(B), c.send(m, at(A, 0), AROUND, 0).to());
        assertEquals(Status.COOLDOWN, c.send(sighting(A, 10), at(A, 0), AROUND, 10).status());
        assertEquals(Status.NOT_NOVEL, c.send(m, at(A, 0), AROUND, 200).status());
        var mem = new FactStore(B);
        assertEquals(1, c.receive(mem, 201).size());
        assertEquals(Fact.Source.TOLD, mem.best(PLAYER, "pos", 201).source());
        assertEquals(1, c.consumed);
    }

    @Test void queueHopExpiry() {
        var c = new Comms(1);
        for (int i = 0; i < Comms.QUEUE + 4; i++) c.send(sighting(new UUID(5, i), 0), at(A, 0), List.of(at(B, 1)), 0);
        assertEquals(4, c.dropped);
        assertEquals(Comms.QUEUE, c.receive(new FactStore(B), 1).size());
        var m = sighting(A, 0);
        for (int i = 0; i <= Comms.MAX_HOPS; i++) m = m.relay(A);
        assertEquals(Status.HOPS, c.send(m, at(A, 0), AROUND, 0).status());
        assertEquals(Status.EXPIRED, c.send(sighting(A, 0), at(A, 0), AROUND, 1000).status());
        c.send(sighting(A, 2000), at(A, 0), AROUND, 2000);
        assertTrue(c.receive(new FactStore(B), 3000).isEmpty(), "expired in queue");
    }

    @Test void claimsLowestCostTiesByIdAndRelease() {
        var claims = new Claims();
        assertTrue(claims.offer(new Claim(PLAYER, "flank", B, 5, 100), 0));
        assertFalse(claims.offer(new Claim(PLAYER, "flank", FAR, 6, 100), 0));
        assertTrue(claims.offer(new Claim(PLAYER, "flank", A, 5, 100), 0), "tie: lower ID");
        assertFalse(claims.offer(new Claim(PLAYER, "flank", B, 5, 100), 0));
        assertTrue(claims.offer(new Claim(PLAYER, "flank", FAR, 1, 100), 0));
        claims.release(FAR);
        assertNull(claims.holder(PLAYER, "flank", 0));
        claims.offer(new Claim(PLAYER, "flank", B, 5, 100), 0);
        assertNull(claims.holder(PLAYER, "flank", 100));

        var c = new Comms(1);
        c.send(Msg.of(A, Type.INTENT, List.of(), new Claim(PLAYER, "flank", A, 2, 500), 500), at(A, 0), AROUND, 0);
        c.receive(new FactStore(B), 1);
        assertEquals(A, c.claims(B).holder(PLAYER, "flank", 1).owner());
        c.forget(A);
        assertNull(c.claims(B).holder(PLAYER, "flank", 1));
    }

    static final Population.Key T1 = new Population.Key(0, 0), T2 = new Population.Key(1, 0);
    static Listener in(UUID id, double x, Population.Key t) { return new Listener(id, "overworld", new Vec(x, 64, 0), t); }
    static Signal.Payload at(double x) { return Signal.Payload.EMPTY.withTarget(PLAYER, new Vec(x, 64, 0)); }

    @Test void scopes() {
        var c = new Comms(1);
        var around = List.of(in(A, 0, T1), in(B, 20, T1), in(FAR, 50, T2));
        assertEquals(List.of(B), c.send(Msg.of(A, Signal.HUNT_JOIN, at(1), T1, 0).to(B), around.get(0), around, 0).to());
        assertEquals(List.of(), c.send(Msg.of(A, Signal.ACK, at(1), T1, 200), around.get(0), around, 200).to(), "direct needs a target");
        assertEquals(List.of(B), c.send(Msg.of(A, Signal.PLAYER_LOST, at(2), T1, 400), around.get(0), around, 400).to());
        var terr = List.of(in(A, 0, T1), in(B, 50, T1), in(FAR, 100, T2), in(PLAYER, 55, T1));
        assertEquals(List.of(B, PLAYER), c.send(Msg.of(A, Signal.DANGER_ZONE, at(3), T1, 600), terr.get(0), terr, 600).to());
    }

    @Test void territoryRelayNoDupAndHopCap() {
        var c = new Comms(1);
        var chain = new ArrayList<Listener>();
        for (int i = 0; i < 6; i++) chain.add(in(new UUID(7, i), i * 60, T1));
        assertEquals(Comms.MAX_HOPS + 1, c.send(Msg.of(chain.get(0).id(), Signal.MIGRATE, at(1), T1, 0), chain.get(0), chain, 0).to().size());
        var mem = new FactStore(chain.get(3).id());
        var got = c.receive(mem, 1);
        assertEquals(1, got.size());
        assertEquals(2, got.get(0).hops());
    }

    @Test void interDelayedAndOnlyToDestination() {
        var c = new Comms(1);
        var all = List.of(in(A, 0, T1), in(B, 0, T2), in(FAR, 0, T1));
        c.send(Msg.of(A, Signal.REINFORCE, at(1), T2, 0), all.get(0), all, 0);
        long eta = (long) Math.ceil(512 / Comms.SPEED);
        c.tick(eta - 1, all);
        assertTrue(c.receive(new FactStore(B), eta - 1).isEmpty());
        c.tick(eta, all);
        c.tick(eta + 1, all);
        assertEquals(1, c.receive(new FactStore(B), eta + 1).size());
        assertTrue(c.receive(new FactStore(FAR), eta + 1).isEmpty());
        assertEquals(1, c.stats().get(Signal.REINFORCE)[1]);
    }

    @Test void urgentBypassesCooldownNotNovelty() {
        var c = new Comms(1);
        var l = List.of(in(A, 0, T1), in(B, 5, T1));
        assertEquals(Status.SENT, c.send(Msg.of(A, Signal.THREAT, at(1), T1, 0), l.get(0), l, 0).status());
        assertEquals(Status.NOT_NOVEL, c.send(Msg.of(A, Signal.THREAT, at(1), T1, 1), l.get(0), l, 1).status());
        assertEquals(Status.SENT, c.send(Msg.of(A, Signal.THREAT, at(500), T1, 2), l.get(0), l, 2).status());
        assertEquals(Status.COOLDOWN, c.send(Msg.of(A, Signal.PLAYER_LOST, at(1), T1, 3), l.get(0), l, 3).status());
        assertEquals(2, c.stats().get(Signal.THREAT)[0]);
    }

    @Test void ablationModes() {
        var silent = new Comms(1);
        silent.mode(Mode.SILENT);
        var sent = silent.send(sighting(A, 0), at(A, 0), AROUND, 0);
        assertEquals(Status.SILENCED, sent.status());
        assertTrue(sent.audible() && silent.receive(new FactStore(B), 1).isEmpty());
        assertEquals(1, silent.sent);

        var shuffled = new Comms(1);
        var first = sighting(A, 0);
        shuffled.send(first, at(A, 0), List.of(), 0);
        shuffled.mode(Mode.SHUFFLED);
        var second = sighting(A, 200);
        shuffled.send(second, at(A, 0), AROUND, 200);
        var got = shuffled.receive(new FactStore(B), 201).get(0).facts();
        assertEquals(1, got.size());
        assertEquals(first.facts().get(0).origin(), got.get(0).origin());
    }
}
