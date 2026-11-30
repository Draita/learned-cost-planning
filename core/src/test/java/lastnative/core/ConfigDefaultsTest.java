package lastnative.core;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

class ConfigDefaultsTest {
    /** The shipped defaults must pass their own validator, or Overseer.loadConfig falls back on every start. */
    @Test void defaultsAreValid() {
        var c = new Config();
        assertEquals(java.util.List.of(), c.problems());
        assertEquals(30, c.health, 1e-9);
        assertEquals(4, c.damage, 1e-9);
        assertDoesNotThrow(() -> Config.parse(c.tree().toString()));
    }
}
