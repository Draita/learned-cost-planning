package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;

class HuntLogTest {
    @Test void labelsCoverOnlyTheNextWindowTicks() throws Exception {
        Path file = Files.createTempDirectory("hunt-log").resolve("hunt.jsonl");
        try (HuntLog log = new HuntLog(file)) {
            log.episode("flee", "e1");
            log.decision(100, new double[HuntModel.NAMES.size()], "move/q", false);
            log.tick(100, true, false, false);   // same tick as the decision: not in its window
            log.tick(150, true, false, true);    // damage and sighting inside the window
            log.tick(300, false, false, false);  // window closes at 300
            log.tick(301, true, false, false);   // after the window: must not count
            log.decision(400, new double[HuntModel.NAMES.size()], "wait", true);
            log.episode("stare", "e2");          // ends the open row as incomplete
        }
        List<String> lines = Files.readAllLines(file);
        assertTrue(lines.get(0).contains("\"names\""));
        assertEquals(3, lines.size());
        String done = lines.get(1), open = lines.get(2);
        assertTrue(done.contains("\"damaged\":true") && done.contains("\"spotted\":true") && done.contains("\"complete\":true"), done);
        assertTrue(done.contains("\"killed\":false") && done.contains("\"scenario\":\"flee\""), done);
        assertTrue(open.contains("\"damaged\":false") && open.contains("\"complete\":false") && open.contains("\"explored\":true"), open);
    }

    @Test void damageAfterTheWindowIsIgnored() throws Exception {
        Path file = Files.createTempDirectory("hunt-log").resolve("hunt.jsonl");
        try (HuntLog log = new HuntLog(file)) {
            log.decision(0, new double[HuntModel.NAMES.size()], "freeze", false);
            log.tick(HuntLog.WINDOW, false, false, false);
            log.tick(HuntLog.WINDOW + 1, true, true, true);
        }
        String row = Files.readAllLines(file).get(1);
        assertTrue(row.contains("\"damaged\":false") && row.contains("\"complete\":true"), row);
    }
}
