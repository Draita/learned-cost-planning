package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import lastnative.core.Api.Vec;
import lastnative.echo.Population.*;
import lastnative.goap.MoaCost;
import java.util.*;
import org.junit.jupiter.api.Test;

class TerritoryTest {
    static final Rules R = Rules.DEFAULT;

    static String goal(Territory.View v) { return Territory.plan(v).goal().name(); }

    @Test void plannerPicksGoals() {
        assertEquals("hold", goal(new Territory.View(5, 5, 10, 0, true, false, false, 0, false, false)));
        assertEquals("scout", goal(new Territory.View(5, 5, 10, 0, true, false, false, 0, false, true)));
        var defend = Territory.plan(new Territory.View(3, 3, 10, .7, true, false, false, 0, true, false));
        assertEquals(List.of("request-aid", "issue-defend"), defend.steps().stream().map(a -> a.name()).toList());
        assertEquals("reinforce", goal(new Territory.View(8, 8, 10, 0, true, true, false, 0, true, false)));
        assertNotEquals("reinforce", goal(new Territory.View(3, 3, 10, 0, true, true, false, 0, true, false)), "donor keeps members");
        assertEquals("migrate", goal(new Territory.View(1, 1, 10, .9, false, false, false, 0, true, false)));
        assertEquals("recolonise", goal(new Territory.View(8, 8, 10, 0, true, false, true, 0, true, false)));
        assertEquals("expand", goal(new Territory.View(10, 10, 10, 0, true, false, false, 0, true, false)));
    }

    static List<Key> grid(Population p, int n) {
        List<Key> out = new ArrayList<>();
        for (int i = 8; i < 8 + n; i++) for (int j = 0; j < n; j++) out.add(p.instantiate(new Key(i, j), 0, null).key());
        return out;
    }

    @Test void aidArrivesAfterTravelDonorPaysObjectivesExpire() {
        var p = new Population(3, R, 0);
        Cell victim = null, donor = null;
        for (int i = 8; donor == null; i++) {
            Cell a = p.instantiate(new Key(i, 0), 0, null), b = p.instantiate(new Key(i + 1, 0), 0, null);
            if (a.size() >= 1 && a.size() <= 6 && b.size() >= 5 && a.capacity() - a.size() >= 2) { victim = a; donor = b; }
            else { p = new Population(3 + i, R, 0); }
        }
        Key v = victim.key();
        var t = new Territory(false);
        int before = donor.size(), victimBefore = victim.size();
        List<Event> events = new ArrayList<>();
        t.step(p, 0, k -> k.equals(v) ? .8 : 0, events);
        assertEquals("defend", t.objective(v, 1).kind());
        assertEquals(1, t.requests().size());
        assertEquals(before, donor.size(), "request not delivered yet");
        long walk = t.requests().get(0).deliverAt();
        assertEquals((long) Math.ceil(R.regionSize() / R.speed()), walk);
        t.step(p, walk, k -> k.equals(v) ? .8 : 0, events);
        assertEquals(before - 2, donor.size(), "donor pays at departure");
        assertEquals(victimBefore, victim.size(), "aid still walking");
        var aid = p.travelling().stream().filter(g -> g.why().equals("aid")).findFirst().orElseThrow();
        assertEquals(walk, aid.arrives() - aid.departed());
        p.advance(aid.arrives() + R.step(), k -> true, 1000);
        assertTrue(victim.arrivals >= 2);
        assertNull(t.objective(v, walk + Territory.OBJECTIVE_TTL + 1));
    }

    static final Key HOME = new Key(8, 0);
    static final UUID PLAYER = new UUID(1, 1);

    /** Region (8,0) with a populated neighbour (donor) when withDonor, else alone. */
    static Population hunting(boolean withDonor) {
        for (long seed = 1; ; seed++) {
            var p = new Population(seed, R, 0);
            Cell a = p.instantiate(HOME, 0, null);
            Cell b = withDonor ? p.instantiate(new Key(9, 0), 0, null) : null;
            if (a.size() >= 1 && (b == null || b.size() >= 5)) return p;
        }
    }

    /** Known members at x = 10, 20, ... (health as given), and a target at the origin. */
    static Territory.Source src(double targetHp, double... health) {
        List<Territory.Known> mem = new ArrayList<>();
        for (int i = 0; i < health.length; i++) mem.add(new Territory.Known(new UUID(0, i), new Vec(10 + 10 * i, 64, 0), health[i]));
        return new Territory.Source() {
            public Territory.Sighting target(Key r) { return r.equals(HOME) ? new Territory.Sighting(PLAYER, new Vec(4000, 64, 0), targetHp) : null; }
            public List<Territory.Known> members(Key r) { return r.equals(HOME) ? mem : List.of(); }
        };
    }

    static Territory.Step step(Territory t, Population p, long now, double threat, Territory.Source s) {
        return t.step(p, now, k -> k.equals(HOME) ? threat : 0, new ArrayList<>(), s);
    }

    @Test void intrusionRaisesAggressionDefeatLowersItThenItRecovers() {
        var p = hunting(false);
        var t = new Territory(false);
        step(t, p, 1200, 0, Territory.Source.NONE);
        double calm = t.aggression(HOME, 1200);
        step(t, p, 2400, .9, Territory.Source.NONE);
        double intruded = t.aggression(HOME, 2400);
        assertTrue(intruded > calm + .3);
        t.knownBase(HOME, true);
        double top = t.aggression(HOME, 2400);
        assertTrue(top > intruded);
        t.result(HOME, "chase", false, new Vec(0, 64, 0), 3000);
        assertEquals(top * .6, t.aggression(HOME, 3001), 1e-9, "recovery period: 60%");
        double later = t.aggression(HOME, 3000 + Territory.RECOVERY + Territory.RAMP / 2);
        assertTrue(later > t.aggression(HOME, 3001) && later < top);
        assertEquals(top, t.aggression(HOME, 3000 + Territory.RECOVERY + Territory.RAMP), 1e-9);
    }

    @Test void huntPicksStrategyAllocatesNearestHealthyAndSignals() {
        var p = hunting(false);
        var t = new Territory(false);
        var s = src(20, .9, .1, 1, .5, .8, 1);
        var r = step(t, p, 1200, .8, s);
        assertEquals(1, r.hunts().size());
        var o = r.hunts().get(0);
        for (String mv : o.strategy().split("\\+")) assertTrue(Territory.STRATEGIES.contains(mv.replaceAll("\\d", "")), o.strategy());
        assertEquals(PLAYER, o.target());
        assertEquals(1200 + Territory.HUNT_TTL, o.expiry());
        assertEquals(5, o.participants().size(), "every healthy member has a job");
        assertEquals(o.participants(), List.copyOf(o.roles().keySet()));
        assertFalse(o.participants().contains(new UUID(0, 1)), "wounded member (.1) stays home");
        assertEquals(1, r.out().stream().filter(x -> x.signal() == Signal.HUNT_CALL && x.payload().strategy().equals(o.strategy()) && x.fromTerritory().equals(HOME)).count());
        assertTrue(step(t, p, 1300, .8, s).hunts().stream().allMatch(h -> h.expiry() == o.expiry() && h.strategy().equals(o.strategy())), "one active hunt per territory (only its strike goes out)");
    }

    @Test void defeatAvoidsFailedStrategyAndPlaceThenTriesAnother() {
        var p = hunting(false);
        var t = new Territory(false);
        var s = src(20, 1, 1, 1, 1, 1, 1);
        var first = step(t, p, 1200, .8, s).hunts().get(0);
        Vec at = new Vec(4000, 64, 0);
        t.result(HOME, first.strategy(), false, at, 1300);
        var res = step(t, p, 1400, .8, s);
        assertTrue(res.hunts().isEmpty(), "recovering");
        assertTrue(res.out().stream().anyMatch(x -> x.signal() == Signal.STRATEGY_RESULT && "defeat".equals(x.payload().outcome()) && first.strategy().equals(x.payload().strategy())));
        var second = step(t, p, 1300 + Territory.RECOVERY + Territory.RAMP / 4 + 100, .8, s).hunts().get(0);
        assertNotEquals(first.strategy(), second.strategy());
        if (second.strategy().contains("gather")) assertTrue(second.rally().dist(at) >= 24, "meets away from the failed place");
    }

    @Test void oneDeathCostsButOnlyHalfThePackDeadFailsTheHunt() {
        var t = new Territory(false);
        var o = step(t, hunting(false), 1200, .8, src(20, 1, 1, 1, 1)).hunts().get(0);
        var who = o.participants();
        assertTrue(t.died(who.get(0), new Vec(0, 64, 0), 1250));
        assertNotNull(t.hunt(HOME), "one death: the hunt goes on");
        assertTrue(t.died(who.get(1), new Vec(0, 64, 0), 1260));
        assertNull(t.hunt(HOME), "half the pack dead: failed");
        assertFalse(t.died(UUID.randomUUID(), new Vec(0, 64, 0), 1270), "not in a hunt");
    }

    @Test void runOutFailsGatherStrikesTogetherAndRegroupMayReplan() {
        var t = new Territory(false);
        var s = src(20, 1, 1, 1, 1, 1, 1);
        var o = step(t, hunting(false), 1200, .8, s).hunts().get(0);
        if (!o.strike()) { // members never reach the spot: the pack still goes in once GATHER_MAX has passed
            var later = step(t, hunting(false), 1200 + Territory.GATHER_MAX, .8, s);
            assertTrue(later.hunts().stream().anyMatch(Territory.HuntOrder::strike));
            assertTrue(later.out().stream().anyMatch(x -> x.signal() == Signal.ATTACK_NOW));
        }
        long t1 = 1200 + Territory.GATHER_MAX + Territory.MIN_SWITCH;
        for (UUID id : o.participants()) t.regroup(id, t1);
        var re = step(t, hunting(false), t1, .8, s).hunts();
        re.forEach(h -> assertTrue(h.strategy().contains("gather"), "a re-plan regroups"));
        step(t, hunting(false), 1200 + Territory.HUNT_TTL + 1000, .8, s);
        assertTrue(t.hunt(HOME) == null || t.hunt(HOME).expiry() > 1200 + Territory.HUNT_TTL + 1000, "the run-out hunt failed");
    }

    @Test void shortHandedAsksNeighbourForReinforcementInsteadOfHuntingWeak() {
        var p = hunting(true);
        var t = new Territory(false);
        var r = step(t, p, 1200, 0, src(20, 1));
        assertTrue(r.hunts().isEmpty());
        var req = r.out().stream().filter(x -> x.signal() == Signal.REINFORCE && x.payload().at() != null && x.payload().count() >= 1).findFirst().orElseThrow();
        assertEquals(HOME, req.fromTerritory());
        assertEquals(new Key(9, 0), req.toTerritory());
        assertEquals(Signal.Scope.INTER, req.signal().scope);
    }

    @Test void moaAdviceChangesStrategyChoice() {
        double[] x = {.75, .8, 1, 0, .75};
        var moa = new MoaCost(null, Territory.STRATEGIES, Territory.FEATURES);
        for (int i = 0; i < 60; i++) { moa.learn("gather", x, false); moa.learn("flank", x, true); }
        moa.commit();
        var s = src(20, 1, 1, 1, 1, 1, 1);
        var plain = step(new Territory(false), hunting(false), 1200, .8, s).hunts().get(0).strategy();
        var advised = step(new Territory(false).moa(moa), hunting(false), 1200, .8, s).hunts().get(0).strategy();
        assertNotEquals(plain, advised);
        assertTrue(plain.contains("gather") && !advised.contains("gather"), plain + " -> " + advised);
    }

    /** Raids on random regions: a raided cluster loses members faster the more it is outnumbered. */
    static double[] run(boolean fixed, long seed, double raidChance, double lethality) {
        var p = new Population(seed, R, 0);
        var keys = grid(p, 5);
        var t = new Territory(fixed);
        Random raids = new Random(seed), losses = new Random(seed + 1);
        Map<Key, Long> until = new HashMap<>();
        Map<Key, Double> strength = new HashMap<>();
        double population = 0, emptied = 0;
        int samples = 0;
        List<Event> events = new ArrayList<>();
        for (long now = 1200; now <= 24000L * 20; now += 1200) {
            long at = now;
            if (raids.nextDouble() < raidChance) {
                Key k = keys.get(raids.nextInt(keys.size()));
                until.put(k, now + 24000);
                strength.put(k, .4 + raids.nextDouble() * .6);
            }
            p.advance(now, k -> until.getOrDefault(k, 0L) > at, 1);
            for (Key k : keys) {
                if (until.getOrDefault(k, 0L) <= now) continue;
                Cell c = p.cell(k);
                if (c.size() > 0 && losses.nextDouble() < lethality * Math.max(.1, strength.get(k) - c.size() / 12.0))
                    p.die(c.members().get(0).id(), now);
            }
            if (now % 6000 == 0) t.step(p, now, k -> until.getOrDefault(k, 0L) > at ? strength.get(k) : 0, events);
            population += p.total();
            emptied += keys.stream().filter(k -> p.cell(k).size() == 0).count();
            samples++;
            for (Cell c : p.cells()) assertTrue(c.balanced() && c.size() <= R.hardMax()); // capacity may fall below size when crowded: the excess migrates
        }
        return new double[] {population / samples, emptied / samples, p.total()};
    }

    @Test void compareAgainstFixedAidRule() {
        compare("light", .08, .5);
        compare("heavy", .5, 1);
    }

    static void compare(String name, double raidChance, double lethality) {
        double[] goap = new double[3], fixed = new double[3];
        int seeds = 6, wins = 0;
        for (long seed = 1; seed <= seeds; seed++) {
            double[] g = run(false, seed, raidChance, lethality), f = run(true, seed, raidChance, lethality);
            if (g[0] > f[0]) wins++;
            for (int i = 0; i < 3; i++) { goap[i] += g[i] / seeds; fixed[i] += f[i] / seeds; }
        }
        System.out.printf("TERRITORY %s %d seeds, 20 days: goap meanPop=%.1f emptied=%.2f end=%.1f | fixed meanPop=%.1f emptied=%.2f end=%.1f | goap higher pop in %d/%d%n",
            name, seeds, goap[0], goap[1], goap[2], fixed[0], fixed[1], fixed[2], wins, seeds);
        // same seeds and raids for both arms (deterministic): the planner must keep more members on average, and in most paired runs
        assertTrue(goap[0] >= fixed[0], name + ": goap mean population " + goap[0] + " < fixed " + fixed[0]);
        assertTrue(wins * 2 > seeds, name + ": goap higher in only " + wins + "/" + seeds);
    }

    /** Territory with a hunted strategy and a learner; returns [territory, moa]. */
    static Object[] fed() {
        var moa = new MoaCost(null, Territory.STRATEGIES, Territory.FEATURES);
        var t = new Territory(false).moa(moa);
        var g = step(t, hunting(false), 1200, .8, src(20, 1, 1, 1, 1, 1, 1)).hunts().get(0).strategy();
        return new Object[] {t, moa, g};
    }
    static int[] arm(MoaCost m) {
        m.commit();
        int[] r = new int[2];
        m.stats().arms().values().forEach(a -> { r[0] += a.support(); r[1] += a.worked(); });
        return r;
    }

    @Test void driveOutLabelsPositiveStayPenalisesSecureOnlyAfterIntrusion() {
        var f = fed(); var t = (Territory) f[0]; var m = (MoaCost) f[1];
        int k = moves(f); // every move of the plan gets the label
        for (long n = 0; n < 5 * Territory.SECURE; n += 1200) t.observe(HOME, null, true, 2000 + n);
        assertArrays(0, 0, arm(m), "no intrusion: no free secure reward");
        t.observe(HOME, HOME, true, 20000);
        for (long n = 1200; n <= 3600; n += 1200) t.observe(HOME, HOME, true, 20000 + n);
        int[] stay = arm(m);
        assertTrue(stay[0] >= 3 && stay[1] == 0, "staying only penalises");
        t.observe(HOME, new Key(9, 0), true, 24000);
        int[] out = arm(m);
        assertEquals(k * Territory.DRIVEN, out[1], "driven out is positive");
        t.observe(HOME, null, true, 24000 + Territory.SECURE);
        assertEquals(k * (Territory.DRIVEN + Territory.SECURE_W), arm(m)[1], "secure after the intrusion");
        t.observe(HOME, null, true, 24000 + 3 * Territory.SECURE);
        assertEquals(k * (Territory.DRIVEN + Territory.SECURE_W), arm(m)[1], "once per intrusion");
        assertEquals("terr:1/1/3/1", t.stats());
    }

    @Test void deathOutweighsDriveOutAndUnseenIsNotLabelled() {
        assertTrue(Territory.DEATH > Territory.DRIVEN && Territory.WIN > Territory.DRIVEN, "a kill pays more than driving out");
        var f = fed(); var t = (Territory) f[0]; var m = (MoaCost) f[1];
        int k = moves(f);
        t.observe(HOME, null, true, 30000);
        t.observe(HOME, null, true, 40000);
        assertEquals(0, arm(m)[0], "no observed sighting, no label");
        t.result(HOME, (String) f[2], false, new Vec(0, 64, 0), 50000);
        int[] r = arm(m);
        assertArrays(k * Territory.DEATH, 0, r, "death label");
        t.injured(HOME, 50001);
        assertEquals(k * Territory.INJURED, arm(m)[1], "injury is positive");
    }

    static int moves(Object[] fed) { return ((String) fed[2]).split("\\+").length; }

    static void assertArrays(int a, int b, int[] r, String msg) { assertEquals(a, r[0], msg); assertEquals(b, r[1], msg); }
}
