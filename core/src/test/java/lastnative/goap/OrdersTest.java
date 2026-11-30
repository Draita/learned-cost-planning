package lastnative.goap;

import lastnative.core.Api.Vec;
import lastnative.core.Config;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class OrdersTest {
    static final Vec HOME = new Vec(0, 64, 0), PLAYER = new Vec(30, 64, 30), EXIT = new Vec(-10, 64, 4);
    private double savedOrders, savedGuardMax, savedGuardOdds;

    @BeforeEach void pin() {
        savedOrders = Tune.of("orders"); savedGuardMax = Tune.of("guardMax"); savedGuardOdds = Tune.of("guardOdds");
        Tune.set("orders", 1); Tune.set("guardMax", 12000); Tune.set("guardOdds", 0.3);
    }

    @AfterEach void restore() {
        Tune.set("orders", savedOrders); Tune.set("guardMax", savedGuardMax); Tune.set("guardOdds", savedGuardOdds);
    }

    static Orders.Input in(long tick, long lostFor, boolean spotted, List<Vec> players, Vec creature, List<Orders.Exit> exits,
                           Vec guess, boolean cue, String side) {
        return new Orders.Input(tick, lostFor, spotted, players, creature, exits, guess, cue, side);
    }

    @Test void guardExitIssuedAfterSilenceWithGoodOddsAndEndsAtTwelveThousandTicks() {
        Orders o = new Orders();
        Orders.Order got = o.update(in(5000, 1300, false, List.of(PLAYER), HOME, List.of(new Orders.Exit(EXIT, 0.5)), null, false, null));
        assertEquals(Orders.Kind.GUARD_EXIT, got.kind());
        assertEquals(EXIT, got.pos());
        assertEquals(5000 + 12000, got.until());
    }

    @Test void noOrderWithinTwentySecondsOfSilence() {
        Orders o = new Orders();
        assertEquals(Orders.Kind.NONE, o.update(in(5000, 1199, false, List.of(PLAYER), HOME, List.of(new Orders.Exit(EXIT, 0.9)), PLAYER, false, null)).kind());
    }

    @Test void weakExitFallsBackToCutOffOnAnEightBlockGrid() {
        Orders o = new Orders();
        Orders.Order got = o.update(in(5000, 1300, false, List.of(PLAYER), HOME, List.of(new Orders.Exit(EXIT, 0.1)), new Vec(13, 64, 21), false, null));
        assertEquals(Orders.Kind.CUT_OFF, got.kind());
        assertEquals(new Vec(16, 64, 24), got.pos());
        assertEquals(5000 + 1200, got.until());
    }

    @Test void orderEndsWhenTheCreatureSeesThePlayer() {
        Orders o = new Orders();
        o.update(in(5000, 1300, false, List.of(PLAYER), HOME, List.of(new Orders.Exit(EXIT, 0.5)), null, false, null));
        assertEquals(Orders.Kind.NONE, o.update(in(5010, 3, false, List.of(PLAYER), HOME, List.of(new Orders.Exit(EXIT, 0.5)), null, false, null)).kind());
    }

    @Test void orderEndsWhenPlayerLeavesOrCreatureDriftsFromTheExit() {
        Orders o = new Orders();
        o.update(in(5000, 1300, false, List.of(PLAYER), HOME, List.of(new Orders.Exit(EXIT, 0.5)), null, false, null));
        assertEquals(Orders.Kind.NONE, o.update(in(5001, 1301, false, List.of(), HOME, List.of(), null, false, null)).kind());
        Orders far = new Orders();
        far.update(in(5000, 1300, false, List.of(PLAYER), new Vec(0, 64, 0), List.of(new Orders.Exit(EXIT, 0.5)), null, false, null));
        assertEquals(Orders.Kind.NONE, far.update(in(5100, 1400, false, List.of(PLAYER), new Vec(90, 64, 0), List.of(new Orders.Exit(EXIT, 0.5)), null, false, null)).kind());
    }

    @Test void spottedKeepsOrdersOffAndTwoSpottingsBanAKind() {
        Orders o = new Orders();
        List<Orders.Exit> exits = List.of(new Orders.Exit(EXIT, 0.5));
        long t = 5000;
        for (int round = 0; round < 2; round++) {
            assertEquals(Orders.Kind.GUARD_EXIT, o.update(in(t, 1300, false, List.of(PLAYER), HOME, exits, null, false, null)).kind(), "round " + round);
            assertEquals(Orders.Kind.NONE, o.update(in(t + 1, 1300, true, List.of(PLAYER), HOME, exits, null, false, null)).kind(), "spotted drops it");
            t += 100;
        }
        // two spottings under guard exit: the kind is skipped for BAN ticks, a cut-off takes its place
        Orders.Order got = o.update(in(t, 1300, false, List.of(PLAYER), HOME, exits, new Vec(0, 64, 0), false, null));
        assertEquals(Orders.Kind.CUT_OFF, got.kind());
        assertEquals(Orders.Kind.NONE, o.update(in(t + 11800, 1300, false, List.of(PLAYER), HOME, exits, null, false, null)).kind(), "guard still banned");
        assertEquals(Orders.Kind.GUARD_EXIT, o.update(in(t + 12000 + 100, 1300, false, List.of(PLAYER), HOME, exits, null, false, null)).kind(), "ban lapsed");
    }

    @Test void strikeWindowIsFlagOnlyForTwoHundredTicks() {
        Orders o = new Orders();
        Orders.Order got = o.update(in(900, 0, false, List.of(PLAYER), HOME, List.of(), null, true, null));
        assertEquals(Orders.Kind.STRIKE_WINDOW, got.kind());
        assertNull(got.pos());
        assertEquals(900 + 200, got.until());
        assertEquals(Orders.Kind.NONE, o.update(in(1101, 0, false, List.of(PLAYER), HOME, List.of(), null, false, null)).kind());
    }

    @Test void strikeCueFromMiningHurtOrFacingAway() {
        assertTrue(Orders.strikeCue(true, 1, false));
        assertTrue(Orders.strikeCue(false, .4, false));
        assertTrue(Orders.strikeCue(false, 1, true));
        assertFalse(Orders.strikeCue(false, 1, false));
    }

    @Test void quietSideIsTheLeastLookedAt() {
        assertEquals("behind", Orders.quietSide(Map.of("behind", 2.0, "side", 9.0, "front", 50.0)));
        assertEquals("side", Orders.quietSide(Map.of("behind", 9.0, "side", 2.0)));
        assertNull(Orders.quietSide(Map.of()));
    }

    @Test void ordersOffMeansNoOrder() {
        Tune.set("orders", 0);
        Orders o = new Orders();
        assertEquals(Orders.Kind.NONE, o.update(in(5000, 1300, false, List.of(PLAYER), HOME, List.of(new Orders.Exit(EXIT, 0.5)), PLAYER, true, null)).kind());
    }

    @Test void ordersNeverGiveThePlayersExactPosition() {
        Orders o = new Orders();
        Orders.Order got = o.update(in(5000, 1300, false, List.of(PLAYER), HOME, List.of(), PLAYER.add(0, 0, 3), false, null));
        assertEquals(Orders.Kind.CUT_OFF, got.kind());
        assertNotEquals(PLAYER, got.pos());
        assertEquals(0, got.pos().x() % 8);
        assertEquals(0, got.pos().z() % 8);
    }

    @Test void directorDropsNothingWhenOrdersAreOff() {
        Tune.set("orders", 0);
        DirectorHunt d = new DirectorHunt(new Config());
        assertEquals(Orders.Kind.NONE, d.order(5000, 1300, List.of(PLAYER), HOME, List.of(), null, true).kind());
    }
}
