package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import lastnative.core.Api.Vec;
import lastnative.echo.Population.Key;
import lastnative.echo.Signal.*;
import lastnative.echo.Talk.*;
import lastnative.goap.MoaCost;
import org.junit.jupiter.api.Test;

class TalkTest {
    static final UUID PLAYER = new UUID(0, 9);
    static final Key HOME = new Key(0, 0), AWAY = new Key(1, 0);
    static final Vec POS = new Vec(0, 64, 0);

    static Talk talk() { return new Talk(Talk.model(null, MoaCost.Learning.LEARN)); }

    static Situation sit(UUID self, int kin, boolean sawPlayer, boolean hurt, List<Inbox> inbox) {
        var facts = new FactStore(self);
        facts.add(Fact.observed(self, "pos", PLAYER, new Vec(5, 64, 5), "overworld", 90, .9f, 2, 5000, Fact.Source.SEEN), 100);
        var k = new Kin(self);
        for (int i = 0; i < kin; i++) k.observe(new UUID(7, i), i % 2 == 0 ? HOME : AWAY, new Vec(i, 64, 0), "overworld", .8, "explore", 100);
        return new Situation(self, HOME, POS, .8, Activity.EXPLORE, "scout", "ambush", PLAYER, facts, k, sawPlayer, false, hurt, true, true, true, inbox);
    }

    @Test void candidatesStayBounded() {
        var t = talk();
        var in = List.of(new Inbox(UUID.randomUUID(), new UUID(7, 1), Signal.HUNT_CALL, HOME));
        var s = sit(new UUID(1, 1), 20, true, true, in);
        t.choose(s, 100);
        assertTrue(t.candidates > 0 && t.candidates <= 22 * Talk.K, "got " + t.candidates);
        assertTrue(t.candidates < 22 * 20 / 4);
        assertTrue(t.choose(sit(new UUID(1, 2), 20, true, true, in), 100).size() <= 2);
        var calm = new Situation(new UUID(1, 3), HOME, POS, 1, Activity.EXPLORE, null, null, null, new FactStore(new UUID(1, 3)), new Kin(new UUID(1, 3)),
            false, false, false, false, false, false, List.of());
        t.choose(calm, 100);
        assertTrue(t.candidates <= Talk.K * 3);
    }

    @Test void payloadOnlyRelevantFields() {
        var t = talk();
        var s = sit(new UUID(2, 1), 3, true, false, List.of());
        var seen = t.payload(s, Signal.PLAYER_SEEN, null, 100);
        assertEquals(1, seen.facts().size());
        assertEquals(PLAYER, seen.target());
        assertNotNull(seen.at());
        assertFalse(Double.isNaN(seen.health()));
        assertNull(seen.intent()); assertNull(seen.strategy()); assertNull(seen.role()); assertNull(seen.outcome());
        assertEquals(0, seen.count()); assertTrue(Double.isNaN(seen.value()));
        var ack = t.payload(s, Signal.ACK, new UUID(7, 0), 100);
        assertTrue(ack.facts().isEmpty()); assertNull(ack.at()); assertTrue(Double.isNaN(ack.health()));
        assertNull(t.payload(s, Signal.PREDICTION, null, 100), "no forecast, no prediction message");
    }

    @Test void repliesToInbox() {
        var t = talk();
        var from = new UUID(7, 1);
        var out = t.choose(sit(new UUID(3, 1), 4, false, false, List.of(new Inbox(UUID.randomUUID(), from, Signal.ASK, HOME))), 100);
        assertTrue(out.stream().anyMatch(o -> (o.signal() == Signal.STATUS || o.signal() == Signal.ACK) && from.equals(o.to())), out.toString());
    }

    @Test void learningShiftsChoice() {
        var moa = Talk.model(null, MoaCost.Learning.LEARN);
        var t = new Talk(moa);
        var hurt = (java.util.function.Function<Integer, Situation>) i -> sit(new UUID(4, i), 2, false, true, List.of());
        var s0 = hurt.apply(0);
        var first = t.choose(s0, 100).get(0);
        Signal other = first.signal() == Signal.HELP ? Signal.THREAT : Signal.HELP;
        // chosen message is labelled through the public API, the alternative gets labelled useful directly
        assertTrue(t.outcome(first.id(), false));
        double[] x = t.features(s0, first.signal(), first.scope(), false, 100), y = t.features(s0, other, other.scope, false, 100);
        for (int i = 0; i < 60; i++) { moa.learn(first.signal().name(), x, false); moa.learn(other.name(), y, true); }
        var after = t.choose(hurt.apply(1), 5000).get(0);
        assertEquals(other, after.signal(), "learned usefulness reorders the tie");
        // FREEZE: no more learning
        moa.mode(MoaCost.Learning.FREEZE);
        int n = moa.outcomes();
        var o = t.choose(hurt.apply(2), 9000).get(0);
        t.outcome(o.id(), true);
        assertEquals(n, moa.outcomes());
    }
}
