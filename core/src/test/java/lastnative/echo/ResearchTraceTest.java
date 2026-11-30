package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ResearchTraceTest {
    @Test void rowHasOneFieldPerColumnAndQuotes() {
        var r = new ResearchTrace.Row().set("tick", 7L).set("plan", "move/1,attack").set("dist", 3.14159).set("zone", Double.NaN).set("strike", true);
        String l = r.line();
        assertTrue(l.startsWith("7,"));
        assertTrue(l.contains("\"move/1,attack\""));
        assertTrue(l.contains(",3.14,"));
        assertThrows(IllegalArgumentException.class, () -> r.set("nope", "x"));
    }

    @Test void headerOnceAndCap(@TempDir Path dir) throws Exception {
        Path f = dir.resolve("sub/t.csv");
        try (var t = new ResearchTrace(f)) { t.write(new ResearchTrace.Row().set("tick", 1L)); }
        try (var t = new ResearchTrace(f)) { t.write(new ResearchTrace.Row().set("tick", 2L)); }
        var lines = Files.readAllLines(f);
        assertEquals(3, lines.size());
        assertEquals(ResearchTrace.header(), lines.get(0));
        Path g = dir.resolve("cap.csv");
        try (var t = new ResearchTrace(g, 300)) { for (int i = 0; i < 100; i++) t.write(new ResearchTrace.Row().set("tick", (long) i)); assertTrue(t.full()); }
        assertTrue(Files.size(g) <= 300);
    }
}
