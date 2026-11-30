package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;
import org.junit.jupiter.api.Test;

class NpcGoapTest {
    static final double[] ONE = {1, 1, 1, 1, 1, 1, 1};

    @Test void woodFromNothingUsesLook() {
        assertEquals(List.of("look", "approach", "chop", "pickup"), NpcGoap.plan("wood", "000000", new double[] {1, 2, 1, 1, 1, 1, 1}));
    }

    @Test void cheaperExploreWins() {
        assertEquals(List.of("explore", "approach", "chop", "pickup"), NpcGoap.plan("wood", "000000", new double[] {2, 1, 1, 1, 1, 1, 1}));
    }

    @Test void woodWithTreeInViewSkipsSeeing() {
        assertEquals(List.of("approach", "chop", "pickup"), NpcGoap.plan("wood", "100000", ONE));
    }

    @Test void gotoWithTargetTravels() {
        assertEquals(List.of("travel"), NpcGoap.plan("goto", "000010", ONE));
    }

    @Test void gotoWithoutTargetPlacesFirst() {
        assertEquals(List.of("pick_place", "travel"), NpcGoap.plan("goto", "000000", ONE));
    }

    @Test void subtaskFindUsesLookOnly() {
        assertEquals(List.of("look"), NpcGoap.plan("find", "000000", ONE));
    }

    @Test void subtaskNavigateApproaches() {
        assertEquals(List.of("approach"), NpcGoap.plan("navigate", "100000", ONE));
    }

    @Test void subtaskBreakChops() {
        assertEquals(List.of("chop"), NpcGoap.plan("break", "010000", ONE));
    }

    @Test void subtaskCollectPicksUp() {
        assertEquals(List.of("pickup"), NpcGoap.plan("collect", "001000", ONE));
    }

    @Test void subtaskDoneGivesEmpty() {
        assertEquals(List.of(), NpcGoap.plan("collect", "000000", ONE));
    }

    @Test void alreadyDoneGivesEmpty() {
        assertEquals(List.of(), NpcGoap.plan("goto", "000001", ONE));
    }
}
