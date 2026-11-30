package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;
import lastnative.echo.SpotChooser.Candidate;
import lastnative.echo.SpotChooser.Viewer;
import org.junit.jupiter.api.Test;

class SpotChooserTest {
    static final List<Viewer> P = List.of(new Viewer(0, 1.6, 0, 1, 0, 0)); // looking +x

    @Test void inViewIsRejectedOnOpenGround() {
        assertFalse(SpotChooser.fair(new Candidate(30, 0, 0, 0, false), P));
        assertFalse(SpotChooser.fair(new Candidate(0, 0, 40, 0, false), P)); // 90 degrees off: still in the cone
    }

    @Test void behindAtRangeIsFair() {
        assertTrue(SpotChooser.fair(new Candidate(-30, 0, 0, 0, false), P));
        assertFalse(SpotChooser.fair(new Candidate(-10, 0, 0, 0, false), P)); // too close
        assertFalse(SpotChooser.fair(new Candidate(-60, 0, 0, 0, false), P)); // beyond 48 and unproven
    }

    @Test void occludedInFrontIsFairButNeverClose() {
        assertTrue(SpotChooser.fair(new Candidate(40, 0, 0, 0, true), P));
        assertFalse(SpotChooser.fair(new Candidate(12, 0, 0, 0, true), P));
    }

    @Test void prefersDarkAndBestIsMinusOneWhenNone() {
        var cs = List.of(new Candidate(-36, 0, 0, 15, false), new Candidate(-36, 0, 3, 2, false), new Candidate(30, 0, 0, 0, false));
        assertEquals(1, SpotChooser.best(cs, P));
        assertEquals(-1, SpotChooser.best(List.of(cs.get(2)), P));
    }

    @Test void everyViewerMustAgree() {
        var two = List.of(P.get(0), new Viewer(-40, 1.6, 0, 1, 0, 0));
        assertFalse(SpotChooser.fair(new Candidate(-30, 0, 0, 0, false), two)); // second viewer looks straight at it
    }
}
