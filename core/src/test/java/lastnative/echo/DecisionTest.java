package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import lastnative.core.Api.Vec;
import lastnative.echo.Activity.*;
import lastnative.echo.Explore.Place;
import java.util.*;
import org.junit.jupiter.api.Test;

/** Activity, Pressure and the exploration domain. */
class DecisionTest {
    static final UUID P = new UUID(0, 9);
    static UUID echo(int i) { return new UUID(1, i); }

    @Test void oneRollPerOpportunityWindow() {
        var o = new Opportunity(600, 1);
        var m = new Motive(.5, 1, 0, 0, 1);
        int[] rolls = {0};
        assertFalse(o.startHunt(P, 0, m, () -> { rolls[0]++; return .9; }));
        for (long t = 1; t < 600; t += 20) assertFalse(o.startHunt(P, t, m, () -> { rolls[0]++; return 0; }));
        assertEquals(1, rolls[0]);
        assertTrue(o.startHunt(P, 600, m, () -> 0));
        assertEquals(0, new Motive(1, 1, 1, 0, 0).chance(1), "no budget beats provocation");
        assertEquals(.5, Activity.hunger(50, 100));
    }

    @Test void dwellAndSelfDefence() {
        var s = new Selector();
        assertEquals(Activity.HUNT, s.update(0, new Signals(1, false, true, false, false, true)));
        assertEquals(Activity.HUNT, s.update(10, new Signals(1, false, false, false, false, true)), "dwell");
        assertEquals(Activity.HUNT, s.update(500, new Signals(1, false, false, true, true, true)), "striking finishes");
        assertEquals(Activity.WITHDRAW, s.update(501, new Signals(1, false, false, true, false, false)));
        assertEquals(Activity.HUNT, s.update(502, new Signals(1, true, false, true, false, false)), "self defence bypass");
        assertEquals(Activity.WITHDRAW, s.update(503, new Signals(.1, true, false, false, false, false)));
        assertEquals(Activity.RECOVER, s.update(800, new Signals(.5, false, true, false, false, true)));
        assertEquals(Activity.EXPLORE, s.update(1100, new Signals(1, false, false, false, false, true)));
    }

    @Test void breakOffIsLearnedFromPunishment() {
        var moa = new lastnative.goap.MoaCost(null, BreakOff.ARMS, BreakOff.FEATURES, lastnative.goap.MoaCost.Learning.LEARN);
        var s = new Signals(.35, true, false, false, false, false, 0, 2);
        // untrained: equal odds, the old threshold (alone, 35% < 45%) breaks off
        var b = new BreakOff(moa, new java.util.Random(1));
        int w = 0;
        for (int i = 0; i < 200; i++) { b = new BreakOff(moa, new java.util.Random(i)); if (b.decide(s, 0, 0)) w++; }
        assertTrue(w > 150, "untrained mostly keeps the threshold: " + w);
        // punish: breaking off at sword range got hit every time, fighting on survived
        double[] x = BreakOff.features(s, 0);
        for (int i = 0; i < 150; i++) { moa.learn("withdraw", x, false); moa.learn("fight", x, true); }
        w = 0;
        for (int i = 0; i < 200; i++) { b = new BreakOff(moa, new java.util.Random(i)); if (b.decide(s, 0, 0)) w++; }
        assertTrue(w < 50, "learned to fight on inside reach: " + w + " p fight " + moa.p("fight", x) + " withdraw " + moa.p("withdraw", x) + " " + moa.stats());
        // a running choice is kept and judged: withdrawing, then hit -> punished; death fails any choice
        var sel = new Selector(); var bo = new BreakOff(moa, new java.util.Random(3));
        sel.breakOff = sig -> bo.decide(sig, 0, 0);
        assertEquals(Activity.HUNT, sel.update(0, new Signals(.9, true, false, false, false, false, 0, 2)), "healthy: no question asked");
    }

    @Test void pressureCapsWarningRecoveryQuietAndLog() {
        var p = new Pressure(new Pressure.Limits(2, 3, 60, 1000, 500));
        assertTrue(p.request(P, echo(1), 0, false));
        assertTrue(p.request(P, echo(2), 0, false));
        assertFalse(p.request(P, echo(3), 0, false), "player cap");
        var other = new UUID(0, 10);
        assertTrue(p.request(other, echo(3), 0, false));
        assertFalse(p.request(other, echo(4), 0, false), "world cap");
        assertFalse(p.mayStrike(P, echo(1), 0));
        p.warn(P, 10);
        assertFalse(p.mayStrike(P, echo(1), 40));
        assertTrue(p.mayStrike(P, echo(1), 70));
        p.playerDown(P, 100);
        assertEquals(List.of(echo(2), echo(1)), p.overBudget(P, 100));
        p.release(P, echo(1), 100);
        p.release(P, echo(2), 100);
        assertFalse(p.request(P, echo(5), 200, false));
        assertEquals(0, p.budget(P, 200));
        assertTrue(p.request(P, echo(5), 1200, false));
        p.forget(echo(5), 1300);
        assertFalse(p.request(P, echo(6), 1400, false), "quiet window");
        var last = p.vetoes().get(p.vetoes().size() - 1);
        assertEquals("pressure", last.owner());
        assertEquals(400, last.duration());
        assertFalse(p.request(P, echo(6), 3000, true));
        assertEquals("menace", p.vetoes().get(p.vetoes().size() - 1).owner());
        p.limits(new Pressure.Limits(2, 0, 60, 1000, 500));
        assertFalse(p.request(P, echo(7), 9000, false), "kill switch");
        for (var m : Pressure.class.getMethods()) assertNotEquals(Vec.class, m.getReturnType(), "director never emits positions");
    }

    static final Explore.Objective OBJECTIVE =new Explore.Objective("scout", new Vec(100, 64, 0), 1, 1000);

    static Explore.World world(double energy, double health, double knownness, boolean news, boolean sound, double uncertainty,
                               Explore.Objective o) {
        Map<Place, Double> d = new EnumMap<>(Place.class);
        for (Place p : Place.values()) if (p != Place.HERE) d.put(p, 16.0);
        return new Explore.World(energy, health, knownness, news, sound, uncertainty, o, false, d, 0);
    }

    static String goal(Explore.World w) { return Explore.plan(w, s -> 1).goal().name(); }

    @Test void territorialZones() {
        var p = new Pressure(new Pressure.Limits(2, 3, 60, 6000, 2400));
        UUID pl = UUID.randomUUID();
        List<UUID> e = new ArrayList<>(); for (int i = 0; i < 6; i++) e.add(UUID.randomUUID());
        for (int i = 0; i < 4; i++) p.zone(e.get(i), -.5, false);         // core: no cap, beats world cap
        for (int i = 0; i < 4; i++) assertTrue(p.request(pl, e.get(i), 0, false));
        p.zone(e.get(4), 2, false);                                        // outside: refused unless provoked
        assertFalse(p.request(pl, e.get(4), 0, false));
        p.zone(e.get(4), 2, true);
        assertTrue(p.request(pl, e.get(4), 0, false));
        p.zone(e.get(5), .5, false);                                       // border: capped (4 core already count)
        assertFalse(p.request(pl, e.get(5), 0, false));
        assertEquals(1.0, p.budget(pl, e.get(0), 0));
        p.playerDown(pl, 100);                                             // core grace is short, border keeps full recovery
        assertTrue(p.overBudget(pl, 200).contains(e.get(0)));
        e.forEach(x -> p.release(pl, x, 300));
        assertFalse(p.request(pl, e.get(0), 100 + Pressure.CORE_GRACE - 1, false));
        assertTrue(p.request(pl, e.get(0), 100 + Pressure.CORE_GRACE, false));
        assertFalse(p.request(pl, e.get(5), 100 + Pressure.CORE_GRACE, false));
    }

    @Test void everyExplorationGoalPlansAndRoamIsOnlyFallback() {
        assertEquals(Explore.ROAM, goal(world(1, 1, 1, false, false, 0, null)));
        assertEquals(Explore.REST, goal(world(.05, 1, 1, false, false, 0, null)));
        assertEquals(Explore.RECOVER, goal(world(1, .1, 1, false, false, 0, null)));
        assertEquals(Explore.SCOUT, goal(world(1, 1, 0, false, false, 0, null)));
        assertEquals(Explore.CHECK, goal(world(1, 1, 1, false, true, 0, null)));
        assertEquals(Explore.OBSERVE, goal(world(1, 1, 1, false, false, .9, null)));
        assertEquals(Explore.DELIVER, goal(world(1, 1, 1, true, false, 0, null)));
        assertEquals(Explore.OBJECTIVE, goal(world(1, 1, 1, false, false, 0, OBJECTIVE)));
        var rest = Explore.plan(world(.05, 1, 1, false, false, 0, null), s -> 1);
        assertEquals(List.of("go-COVER", "rest"), rest.steps().stream().map(a -> a.name()).toList());
    }

    @Test void doneTestsAndTimeouts() {
        var w = world(.5, .5, .5, true, true, .9, OBJECTIVE);
        assertFalse(Explore.done(Explore.REST, w, true));
        assertFalse(Explore.done(Explore.RECOVER, w, true));
        assertFalse(Explore.done(Explore.OBSERVE, w, true));
        assertFalse(Explore.done(Explore.DELIVER, w, true));
        assertFalse(Explore.done(Explore.OBJECTIVE, w, true));
        assertTrue(Explore.done(Explore.SCOUT, w, true));
        assertTrue(Explore.done(Explore.CHECK, w, true));
        var ok = world(1, 1, 1, false, false, 0, null);
        for (String g : Explore.TIMEOUT.keySet()) {
            assertTrue(Explore.done(g, ok, true), g);
            assertFalse(Explore.timedOut(g, 0, Explore.TIMEOUT.get(g) - 1));
            assertTrue(Explore.timedOut(g, 0, Explore.TIMEOUT.get(g)));
        }
        assertEquals(8, Explore.TIMEOUT.size());
    }
}
