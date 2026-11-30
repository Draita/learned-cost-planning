package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

/** U.judge: a player that killed Echoes repeatedly is avoided until enough Echoes are at hand. */
class JudgeTest {
    @Test void strongPlayerNeedsAPack() {
        assertFalse(Activity.outmatched(0, 1), "unknown player: hunt alone");
        assertFalse(Activity.outmatched(Activity.JUDGE - 1, 1), "a death or two is not judgement yet");
        assertTrue(Activity.outmatched(Activity.JUDGE, 1), "three deaths: not alone");
        assertTrue(Activity.outmatched(4, 3), "four deaths need four");
        assertFalse(Activity.outmatched(4, 4), "population grew: attack again");
        assertFalse(Activity.outmatched(6, 9));
    }
}
