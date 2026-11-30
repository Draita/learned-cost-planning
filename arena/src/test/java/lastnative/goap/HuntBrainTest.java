package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.core.Organism;
import lastnative.sim.SimCfg;
import lastnative.sim.SimWorld;
import playerpredictor.PlayerPredictor;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

class HuntBrainTest {
    /** These tests assume this replan time, hiding distance and strike range, not whatever training last chose. */
    private final java.util.Map<String, Double> trained = new java.util.HashMap<>(Tune.V);
    @org.junit.jupiter.api.BeforeEach void pin() { Tune.set("replan", 100); Tune.set("strikeRange", 8.553); }
    @org.junit.jupiter.api.AfterEach void unpin() { trained.forEach(Tune::set); }

    static final Vec HOME = new Vec(30.5, 1, 30.5), PLAYER = new Vec(40.5, 1, 30.5);
    static final Seen SIGHT = new Seen("player", PLAYER, Vec.ZERO, new Vec(-1, 0, 0), 1, 0, false, false, Activity.MINE);
    final Config config = new Config();
    final SimWorld world = new SimWorld(SimCfg.load(), config, 64, 24, 64);

    HuntBrain creature(HuntBrain.Model model) {
        Organism o = new Organism();
        o.pos = HOME; o.home = HOME; o.placed = true;
        return new HuntBrain(o, config, world, model);
    }

    static Percept percept(long tick, List<Seen> seen, boolean staredAt) { return percept(tick, seen, staredAt, staredAt); }

    static Percept percept(long tick, List<Seen> seen, boolean staredAt, boolean exposed) {
        return new Percept(tick, new Body(HOME, new Vec(1, 0, 0), Vec.ZERO, Mode.WALK, true, false, 400, 400), seen,
            List.of(), List.of(), List.of(), 0, null, 0, exposed, staredAt);
    }

    static final double STRIKE_RANGE = Tune.of("strikeRange");

    @AfterEach void restoreKnobs() { Tune.set("strikeRange", STRIKE_RANGE); }

    static Vec firstTarget(HuntBrain c) { return c.plan().steps().get(0).name().startsWith("move/") ? c.spots().get(Integer.parseInt(c.plan().steps().get(0).name().split("/")[1])).pos() : null; }

    /** Player two blocks off, looking at the creature from the front: on view, or a hit by the player when damage is set. */
    static Percept close(long tick, boolean onView, double damage) {
        Seen near = new Seen("player", HOME.add(2, 0, 0), Vec.ZERO, new Vec(-1, 0, 0), 1, 0, false, false, Activity.MINE);
        List<Visibility> vis = onView ? List.of(new Visibility("player", 1, true, false, 64, HOME.add(2, 1.62, 0), new Vec(-1, 0, 0))) : List.of();
        return new Percept(tick, new Body(HOME, new Vec(1, 0, 0), Vec.ZERO, Mode.WALK, true, false, 400, 400), List.of(near), List.of(), List.of(), List.of(),
            damage, damage > 0 ? "Steve" : null, 0, false, false, vis);
    }

    /** Ticks a creature near the player and reports whether any intent was an attack. */
    static boolean strikesWhile(boolean onView, double damage) {
        HuntBrain c = new HuntBrainTest().creature(null);
        boolean attack = false;
        for (long t = 0; t < 30; t++) {
            Intent out = c.tick(close(t, onView, t == 0 ? damage : 0), false, false);
            attack |= out != null && out.act() == Act.ATTACK;
        }
        return attack;
    }

    @Test
    void exploreTargetIsHeldAcrossReplans() {
        HuntBrain c = creature(null);
        c.tick(percept(0, List.of(), false), false, false);
        Vec target = firstTarget(c);
        assertNotNull(target);
        assertEquals("explore", c.plan().goal().name());
        for (long t = 1; t < 350; t++) {
            c.tick(percept(t, List.of(), false), false, false);
            Vec now = firstTarget(c);
            assertTrue(now != null && target.dist(now) <= 1.5, "explore target changed at tick " + t);
        }
    }

    // 30 blocks out: the creature never strikes, so a replan from a new sight is not held back by a strike in progress
    static final Seen MOVING = new Seen("player", HOME.add(30, 0, 0), new Vec(1, 0, 0), new Vec(-1, 0, 0), 1, 0, false, false, Activity.MINE);

    /** Sight of MOVING for sightTicks continuous ticks, then idle ticks with no sight. */
    static HuntBrain sighted(int sightTicks, int idleTicks) { return sighted(sightTicks, idleTicks, new int[1]); }

    /** Same, with a model that counts its queries: queries only happen while the predictions are alive. */
    static HuntBrain sighted(int sightTicks, int idleTicks, int[] calls) {
        HuntBrain c = new HuntBrainTest().creature((s, seconds) -> { calls[0]++; return new PlayerPredictor.Learned(List.of(), Map.of()); });
        for (long t = 0; t < sightTicks; t++) c.tick(percept(t, List.of(MOVING), false), false, false);
        for (long t = sightTicks; t < sightTicks + idleTicks; t++) c.tick(percept(t, List.of(), false), false, false);
        return c;
    }

    static boolean extrapolated(HuntBrain c) { return c.beliefs().stream().anyMatch(f -> f.source().equals("extrapolated")); }

    @Test
    void modelStaysLockedUntilAStareOfFortyTicks() {
        int[] calls = {0};
        HuntBrain c = creature((s, seconds) -> { calls[0]++; return new PlayerPredictor.Learned(List.of(), Map.of()); });
        for (long t = 0; t < 100; t++) c.tick(percept(t, List.of(), false), false, false);
        assertEquals(0, calls[0]);
        for (long t = 100; t < 140; t++) c.tick(percept(t, List.of(SIGHT), false), false, false);
        assertTrue(c.modelGranted() && calls[0] > 0);
    }

    @Test
    void modelOnlyReceivesTheUnlockObservationAndConfidenceFades() {
        List<playerpredictor.Sensors.Snapshot> asked = new ArrayList<>();
        HuntBrain c = creature((s, seconds) -> { asked.add(s); return new PlayerPredictor.Learned(List.of(), Map.of()); });
        for (long t = 0; t <= 39; t++) c.tick(percept(t, List.of(SIGHT), false), false, false);
        double fresh = c.beliefs().stream().filter(f -> f.source().equals("last-seen")).findFirst().orElseThrow().p();
        for (long t = 40; t <= 240; t++) c.tick(percept(t, List.of(), false), false, false);
        assertTrue(asked.stream().allMatch(s -> s.tick() == 39 && s.x() == PLAYER.bx() && s.z() == PLAYER.bz()));
        var later = c.beliefs().stream().filter(f -> f.source().equals("last-seen")).findFirst().orElseThrow();
        assertEquals(PLAYER, later.pos());
        assertTrue(later.p() < fresh);
    }

    @Test
    void plansWithoutDirectorEvenBeforeAnySighting() {
        HuntBrain c = creature(null);
        c.tick(percept(0, List.of(), false), false, false);
        assertNotNull(c.plan());
        assertEquals("explore", c.plan().goal().name());
    }

    @Test
    void huntsAndLooksWhenItSeesAnUnwatchingPlayer() {
        HuntBrain c = creature(null);
        Intent in = null;
        for (long t = 0; t < HuntBrain.QUICK_GLANCE; t++) { Intent next = c.tick(percept(t, List.of(SIGHT), false), false, false); if (next != null) in = next; } // null means keep the current one
        assertEquals("hunt", c.plan().goal().name());
        assertNotNull(in);
        assertNotNull(in.lookAt());
    }

    static final Seen NEAR = new Seen("player", HOME.add(2, 0, 0), Vec.ZERO, new Vec(-1, 0, 0), 1, 0, false, false, Activity.MINE);

    @Test
    void composesMoveWaitAttackFromAForecast() {
        Tune.set("strikeRange", 8.553); // the move is only needed while the spot is out of strike range; the trained knob varies
        var spots = List.of(new Actions.Spot(HOME, false, .5, true, false), new Actions.Spot(PLAYER.add(2, 0, 0), true, 0, false, false));
        var forecasts = List.of(new Actions.Forecast(PLAYER, .9, 600, "test"));
        var plan = Goap.plan(Actions.start(0, spots), Goals.all(new Goals.Motives(1, 0, 0, 0, null), spots, false),
            Actions.build(spots, forecasts, 3, 4, 0, true), Actions.State::chance, 4, 1000, 1_000_000_000L);
        assertNotNull(plan);
        assertEquals(List.of("move", "wait", "attack"), plan.steps().stream().map(a -> a.name().split("/")[0]).toList());
    }

    @Test
    void twoSecondStareUnlocksPredictionsAndAShorterOneDoesNot() {
        int[] calls = {0};
        HuntBrain c = creature((s, seconds) -> { calls[0]++; return new PlayerPredictor.Learned(List.of(), Map.of()); });
        for (long t = 0; t < 39; t++) c.tick(percept(t, List.of(MOVING), false), false, false);
        assertEquals(0, calls[0]);
        assertFalse(extrapolated(c));
        c.tick(percept(39, List.of(MOVING), false), false, false);
        assertTrue(c.modelGranted());
        // a chase under way holds replanning until the strike ends, so the first query can come up to STRIKE ticks later
        for (long t = 40; t <= 40 + HuntBrain.STRIKE && calls[0] == 0; t++) c.tick(percept(t, List.of(MOVING), false), false, false);
        assertTrue(calls[0] > 0);
        assertTrue(extrapolated(c));
    }

    @Test
    void shortGlanceWithinAMinuteKeepsPredictions() {
        int[] calls = {0};
        HuntBrain c = sighted(40, 1160, calls);       // the unlock would lapse at 1239: the glance at 1200 renews it
        for (long t = 1200; t < 1204; t++) c.tick(percept(t, List.of(MOVING), false), false, false);
        for (long t = 1204; t < 1900; t++) c.tick(percept(t, List.of(), false), false, false);
        int mark = calls[0];
        for (long t = 1900; t < 2000; t++) c.tick(percept(t, List.of(), false), false, false);
        assertTrue(calls[0] > mark, "predictions still queried 1900 ticks after the unlock");
    }

    @Test
    void sixtySecondsWithoutAGlanceLosesPredictions() {
        int[] calls = {0};
        HuntBrain c = sighted(40, 1200, calls);       // idle to 1239: the unlock lapses at 1239
        int mark = calls[0];
        for (long t = 1240; t < 1400; t++) c.tick(percept(t, List.of(), false), false, false);
        assertEquals(mark, calls[0], "no queries after 60 s without a glance");
    }

    @Test
    void fiveSecondDeepStareLastsLongerThanAStareOfFortyTicks() {
        int[] deep = {0}, shallow = {0};
        HuntBrain d = sighted(100, 1200, deep);       // deep unlock: alive to 3699
        for (long t = 1300; t < 1400; t++) d.tick(percept(t, List.of(), false), false, false);
        int before = deep[0];
        for (long t = 1400; t < 1450; t++) d.tick(percept(t, List.of(), false), false, false);
        assertTrue(deep[0] > before, "a deep stare is still queried 1450 ticks after it started");
        HuntBrain s = sighted(40, 1200, shallow);     // shallow unlock: lapsed at 1239
        int lapsed = shallow[0];
        for (long t = 1300; t < 1400; t++) s.tick(percept(t, List.of(), false), false, false);
        assertEquals(lapsed, shallow[0], "a 2 s stare is no longer queried 60 s on");
    }

    @Test
    void peekGoalNeedsCuriosityAndAKnownThreat() {
        assertTrue(Goals.all(new Goals.Motives(0, .5, 0, 0, PLAYER), List.of(), false, Set.of(0)).stream().anyMatch(g -> g.name().equals("peek")));
        assertFalse(Goals.all(new Goals.Motives(0, .5, 0, 0, PLAYER), List.of(), false).stream().anyMatch(g -> g.name().equals("peek")));
        assertFalse(Goals.all(new Goals.Motives(0, 0, 0, 0, PLAYER), List.of(), false).stream().anyMatch(g -> g.name().equals("peek")));
        assertFalse(Goals.all(new Goals.Motives(0, .5, 0, 0, null), List.of(), false).stream().anyMatch(g -> g.name().equals("peek")));
    }

    /** DirectorHunt hint: after 6 minutes unseen (7200 ticks) one hint; the clock starts again after a glance or a hint. */
    @Test
    void noHintBeforeSixMinutesThenOneAtSix() {
        HuntBrain c = creature(null);
        for (long t = 0; t < DirectorHunt.LOST_HINT; t++) c.tick(percept(t, List.of(), false), false, false); // now = 7199: 7199 ticks unseen
        assertNull(DirectorHunt.hint(c.lostFor(), List.of(PLAYER), HOME), "7199 ticks unseen: no hint");
        c.tick(percept(DirectorHunt.LOST_HINT, List.of(), false), false, false);
        Vec at = DirectorHunt.hint(c.lostFor(), List.of(PLAYER), HOME);
        assertEquals(PLAYER, at);
        c.hint(at, DirectorHunt.LOST_HINT);
        c.tick(percept(DirectorHunt.LOST_HINT + 1, List.of(), false), false, false);
        assertTrue(c.beliefs().stream().anyMatch(f -> f.source().equals("director") && f.pos().equals(PLAYER)));
        assertNull(DirectorHunt.hint(c.lostFor(), List.of(PLAYER), HOME), "the clock starts again after a hint");
    }

    @Test
    void hintClockRestartsAfterAGlance() {
        HuntBrain c = sighted(4, 3000 - 4);       // glance at ticks 0..3, then 2996 idle ticks: now 2999
        for (long t = 3000; t < DirectorHunt.LOST_HINT; t++) c.tick(percept(t, List.of(), false), false, false);
        assertNull(DirectorHunt.hint(c.lostFor(), List.of(PLAYER), HOME), "the glance at tick 3 restarts the clock");
        for (long t = DirectorHunt.LOST_HINT; t <= 3 + DirectorHunt.LOST_HINT; t++) c.tick(percept(t, List.of(), false), false, false);
        assertNotNull(DirectorHunt.hint(c.lostFor(), List.of(PLAYER), HOME));
    }

    /** In view with a partly exposed way out, running beats sneaking and walking. */
    @Test
    void spottedInTheOpenRunsRatherThanSneaks() {
        var spots = List.of(new Actions.Spot(HOME, false, 1, true, false), new Actions.Spot(HOME.add(0, 0, 8), true, .6, false, false));
        var goals = List.of(new Goap.Goal<Actions.State>("hide", 300, s -> s.at() == 1));
        var plan = Goap.plan(Actions.start(0, spots), goals, Actions.build(spots, List.of(), 2, 4, 6, false), Actions.State::chance, 4, 1000,
            1_000_000_000L);
        assertEquals("move/1/r", plan.steps().get(0).name());
    }

    static Percept hearing(long tick, Heard... heard) {
        return new Percept(tick, new Body(HOME, new Vec(1, 0, 0), Vec.ZERO, Mode.WALK, true, false, 400, 400), List.of(), List.of(heard), List.of(),
            List.of(), 0, null, 0, false, false);
    }

    @Test
    void mobSoundsAreIgnored() {
        HuntBrain c = creature(null);
        Vec near = HOME.add(3, 0, 0);
        c.tick(hearing(0, new Heard(SoundType.BREAK, near, 1, 1, "minecraft:zombie", 0, 1, true)), false, false);
        assertNull(c.heardAt());
        assertEquals(0, c.noise(), 1e-9);
        c.tick(hearing(1, new Heard(SoundType.BREAK, near, 1, .3, "player", 1, 2, true)), false, false);
        assertNotNull(c.heardAt());
        assertTrue(c.noise() > 0);
    }

    /** Sounds fill the meter; full, it unlocks predictions from the averaged sound and resets; quiet, it drains to 0 over 600 ticks. */
    @Test
    void noiseMeterUnlocksPredictionsAndDrains() {
        HuntBrain full = creature(null);
        Vec near = HOME.add(3, 0, 0);
        for (long t = 0; t < 4; t++) full.tick(hearing(t, new Heard(SoundType.STEP, near, 1, .3, "player", t, t, true)), false, false);
        assertTrue(full.beliefs().stream().anyMatch(f -> f.source().equals("last-seen")), "a full meter unlocks a belief from the average");
        assertEquals(0, full.noise(), 1e-9, "the meter resets on unlock");

        HuntBrain half = creature(null);
        half.tick(hearing(0, new Heard(SoundType.STEP, near, 1, .5, "player", 0, 1, true)), false, false);
        for (long t = 1; t <= 150; t++) half.tick(percept(t, List.of(), false), false, false);
        assertEquals(.25, half.noise(), .01, "half drained after 150 quiet ticks");
        for (long t = 151; t <= 300; t++) half.tick(percept(t, List.of(), false), false, false);
        assertEquals(0, half.noise(), 1e-6, "drained after 300 quiet ticks");
    }
}
