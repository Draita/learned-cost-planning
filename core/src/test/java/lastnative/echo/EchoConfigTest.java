package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import java.io.IOException;
import java.nio.file.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class EchoConfigTest {
    @Test void missingFileWritesDefaults(@TempDir Path dir) throws IOException {
        Path f = dir.resolve("echo_entity.json");
        EchoConfig c = EchoConfig.load(f);
        assertTrue(Files.exists(f));
        assertEquals(6, c.averageColonySize);
        assertEquals(12, c.maxColonySize);
        assertTrue(c.enabled && c.ecology);
        assertEquals(c.averageColonySize, EchoConfig.load(f).averageColonySize, "written defaults reload");
    }

    @Test void clampsBadValues(@TempDir Path dir) throws IOException {
        Path f = dir.resolve("c.json");
        Files.writeString(f, "{\"averageColonySize\":50,\"maxColonySize\":10,\"aggression\":7,\"deathPenalty\":-3,\"territorySize\":1}");
        EchoConfig c = EchoConfig.load(f);
        assertEquals(50, c.averageColonySize);
        assertEquals(50, c.maxColonySize, "max never below average");
        assertEquals(1, c.aggression, 1e-9);
        assertEquals(0, c.deathPenalty, 1e-9);
        assertEquals(128, c.territorySize, 1e-9);
        assertTrue(c.expansionDistance >= c.territorySize);
    }

    @Test void brokenJsonThrows(@TempDir Path dir) throws IOException {
        Path f = dir.resolve("c.json");
        Files.writeString(f, "{\"averageColonySize\": 4,");
        assertThrows(IOException.class, () -> EchoConfig.load(f));
        Files.writeString(f, "{\"averageColonySize\": \"many\"}");
        assertThrows(IOException.class, () -> EchoConfig.load(f));
    }

    @Test void mapsToRulesLimitsAndPopulation(@TempDir Path dir) throws IOException {
        Path f = dir.resolve("c.json");
        Files.writeString(f, "{\"maxColonySize\":9,\"birthInterval\":12000,\"ecologyScale\":2,\"aggression\":1,\"enabled\":true}");
        EchoConfig c = EchoConfig.load(f);
        Population.Rules r = c.rules();
        assertEquals(9, r.hardMax());
        assertEquals(12000, r.birthInterval());
        assertEquals(Population.Rules.DEFAULT.envDeath() * 2, r.envDeath(), 1e-12);
        Pressure.Limits l = c.limits();
        assertEquals(4, l.perPlayer());
        assertEquals(12, l.world());
        EchoConfig off = new EchoConfig();
        off.enabled = false;
        assertEquals(0, off.limits().world(), "disabled: no hunts");
        assertEquals(Pressure.Limits.DEFAULT.perPlayer(), new EchoConfig().limits().perPlayer(), "defaults match pressure defaults");
    }
}
