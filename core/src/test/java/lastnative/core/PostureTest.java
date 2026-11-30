package lastnative.core;

import static lastnative.core.Api.Mode.*;
import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

class PostureTest {
    static final int HOLD = Posture.HOLD_TICKS, CT = Posture.CRAWL_TICKS;

    // next(current, want, ticks, lowTicks, lowGap, headroom, override, climbCommitted)

    @Test void standToCrawlIsHeldForHoldTicks() {
        for (int t = 0; t < HOLD; t++) assertEquals(WALK, Posture.next(WALK, CRAWL, t, 0, false, true, false, false), "tick " + t);
        assertEquals(CRAWL, Posture.next(WALK, CRAWL, HOLD, 0, false, true, false, false));
    }

    @Test void standingChangesAreHeldAndSneakAndWalkDoNotFlicker() {
        for (int t = 0; t < HOLD; t++) {
            assertEquals(WALK, Posture.next(WALK, SNEAK, t, 0, false, true, false, false), "walk to sneak tick " + t);
            assertEquals(SNEAK, Posture.next(SNEAK, WALK, t, 0, false, true, false, false), "sneak to walk tick " + t);
        }
        assertEquals(RUN, Posture.next(SNEAK, RUN, 0, 0, false, true, false, false), "a run starts at once");
    }

    @Test void runStartsAtOnceButStopsOnlyAfterTheHold() {
        for (int t = 0; t < HOLD; t++) assertEquals(RUN, Posture.next(RUN, WALK, t, 0, false, true, false, false), "run to walk tick " + t);
        assertEquals(WALK, Posture.next(RUN, WALK, HOLD, 0, false, true, false, false));
        assertEquals(RUN, Posture.next(WALK, RUN, 0, 0, false, true, false, false));
    }

    @Test void crawlIsNotBrokenByHurtStrikeOrStepUp() {
        // the bypass: before the fix hurt/strike/step-up returned the want at once, so a crawl could stand up in one tick
        assertEquals(CRAWL, Posture.next(CRAWL, WALK, 0, 0, false, true, true, false), "hurt or strike");
        assertEquals(CRAWL, Posture.next(CRAWL, WALK, 10, CT - 1, false, true, true, false), "override inside the crawl hold");
        assertEquals(HURRIED_CRAWL, Posture.next(HURRIED_CRAWL, WALK, 3, 3, false, true, true, false), "hurried crawl under override");
        assertEquals(CRAWL, Posture.next(CRAWL, SNEAK, 0, 0, false, true, true, false));
        assertEquals(WALK, Posture.next(CRAWL, WALK, CT, CT, false, true, false, false), "after the crawl hold it stands");
    }

    @Test void crawlIsNotBrokenByLowGap() {
        assertEquals(CRAWL, Posture.next(CRAWL, WALK, 0, 10, true, true, false, false));
        assertEquals(WALK, Posture.next(CRAWL, WALK, HOLD, CT, false, true, false, false));
    }

    @Test void crawlVariantsSwitchAsOneAndKeepTheLeaveClock() {
        assertEquals(CRAWL, Posture.next(CRAWL, HURRIED_CRAWL, CT - 1, CT - 1, false, true, false, false), "variant swap held");
        assertEquals(HURRIED_CRAWL, Posture.next(CRAWL, HURRIED_CRAWL, CT, CT, false, true, false, false), "variant swap after the crawl hold");
        assertEquals(HURRIED_CRAWL, Posture.next(CRAWL, HURRIED_CRAWL, HOLD, HOLD, false, true, false, false));
        // after a variant swap the leave clock is untouched: the crawl ends as soon as lowTicks reaches the crawl hold
        assertEquals(WALK, Posture.next(HURRIED_CRAWL, WALK, 0, CT, false, true, false, false));
    }

    @Test void crawlToFreezeOrSitWaitsForTheCrawlHold() {
        assertEquals(CRAWL, Posture.next(CRAWL, FREEZE, 0, CT - 1, false, true, false, false));
        assertEquals(FREEZE, Posture.next(CRAWL, FREEZE, 0, CT, false, true, false, false));
        assertEquals(CRAWL, Posture.next(CRAWL, SIT, 0, CT - 1, false, true, false, false));
        assertEquals(SIT, Posture.next(CRAWL, SIT, 0, CT, false, true, false, false));
    }

    @Test void freezeSitAndSleepAreHeldFromEntry() {
        assertEquals(FREEZE, Posture.next(WALK, FREEZE, 0, 0, false, true, false, false), "a spotted freeze is at once");
        assertEquals(WALK, Posture.next(FREEZE, WALK, 0, 0, false, true, true, false), "leaving freeze has no hold, even when hurt");
        assertEquals(FREEZE, Posture.next(FREEZE, WALK, 0, 0, false, false, true, false), "leaving freeze still needs headroom");
        assertEquals(WALK, Posture.next(FREEZE, WALK, 0, HOLD, false, true, false, false));
        assertEquals(SIT, Posture.next(WALK, SIT, 0, 0, false, true, false, false));
        assertEquals(SIT, Posture.next(SIT, WALK, 50, 50, false, true, false, false));
        assertEquals(SLEEP, Posture.next(WALK, SLEEP, 0, 0, false, true, false, false));
        assertEquals(WALK, Posture.next(SLEEP, WALK, 0, HOLD, false, true, false, false));
    }

    @Test void noHeadroomForbidsStandingEvenWhenHeldLongEnough() {
        assertEquals(CRAWL, Posture.next(CRAWL, WALK, HOLD * 5, HOLD * 5, false, false, false, false));
        assertEquals(SNEAK, Posture.next(SNEAK, WALK, HOLD, 0, false, false, true, false), "no headroom beats hold and override");
    }

    @Test void walkAndRunOfSameHeightNeverFlickerUnderAttackOrHurt() {
        // the bypass seen in the container log: ATTACK intents flipped WALK and RUN every 6 to 26 ticks
        // a run starts at once when hurt, but dropping back to a walk stays held
        for (int t = 0; t < HOLD; t++) {
            assertEquals(RUN, Posture.next(WALK, RUN, t, 0, false, true, true, false), "hurt, walk to run tick " + t);
            assertEquals(RUN, Posture.next(RUN, WALK, t, 0, false, true, true, false), "hurt, run to walk tick " + t);
        }
    }

    @Test void standingHurtOverridesTheHold() {
        assertEquals(CRAWL, Posture.next(WALK, CRAWL, 0, 0, false, true, true, false));
        assertEquals(WALK, Posture.next(SNEAK, WALK, 0, 0, false, true, true, false));
    }

    @Test void lowGapStillDropsAStandingBody() {
        assertEquals(SNEAK, Posture.next(WALK, SNEAK, 0, 0, true, true, false, false));
        assertEquals(SNEAK, Posture.next(SNEAK, WALK, 3, 0, true, true, false, false), "lowGap never stands a body up");
    }

    @Test void climbIsLeftOnlyWhenNotCommitted() {
        assertEquals(CLIMB_SLOW, Posture.next(CLIMB_SLOW, WALK, 0, 0, false, true, false, true));
        assertEquals(WALK, Posture.next(CLIMB_SLOW, WALK, 0, 0, false, true, false, false));
        assertEquals(CLIMB_FAST, Posture.next(WALK, CLIMB_FAST, 0, 0, false, true, false, false), "climb entry is at once");
    }

    @Test void sameModeIsKept() {
        assertEquals(WALK, Posture.next(WALK, WALK, 0, 0, false, true, false, false));
        assertEquals(CRAWL, Posture.next(CRAWL, CRAWL, 0, 0, false, true, false, false));
    }

    @Test void climbCommitIsTwoBlocksAtRealSpeed() {
        // Navigation: climbSlowSpeed 0.6 and climbFastSpeed 3.2 blocks per second
        assertEquals(67, Climb.commitTicks(0.6), "two blocks at 0.6 b/s is 66.7 ticks");
        assertEquals(13, Climb.commitTicks(3.2), "two blocks at 3.2 b/s is 12.5 ticks");
        assertEquals(0, Climb.commitTicks(0));
        assertTrue(Climb.committed(true, 0, 67));
        assertTrue(Climb.committed(true, 66, 67));
        assertFalse(Climb.committed(true, 67, 67));
        assertFalse(Climb.committed(false, 0, 67));
    }

    @Test void climbNeedsTwoBlocksOrAnUnsupportedEnd() {
        assertFalse(Climb.ordinary(2, true, true), "two blocks is a climb");
        assertFalse(Climb.ordinary(3, true, true));
        assertFalse(Climb.ordinary(1, false, true), "wall hug with no floor under its first cell must climb");
        assertFalse(Climb.ordinary(1, true, false));
        assertTrue(Climb.ordinary(1, true, true), "single step onto a ledge is ordinary stepping");
        assertTrue(Climb.ordinary(0, true, true), "level ledge arrival is ordinary stepping");
        assertTrue(Climb.ordinary(-1, true, true), "one block drop is ordinary stepping");
    }
}
