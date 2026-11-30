package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.file.*;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** Deaths against a player are capped, cancelled by team damage, cleared by a kill, and all of it survives a restart. */
class DeathCreditTest {
    static final UUID A = UUID.randomUUID(), B = UUID.randomUUID();

    static MoaCost moa(Path log) { return HuntBrain.moaFor(log); }

    @Test
    void damageOffsetsDeathsAndAKillClearsThem(@TempDir Path dir) {
        Path log = dir.resolve("hunter.csv");
        MoaCost m = moa(log);
        for (int i = 0; i < 5; i++) m.death(A, "front");
        m.death(B, "front");
        assertEquals(MoaCost.MAX_DEATHS, m.deaths(A, "front"), "capped: no permanent cowardice");
        m.hurt(A, 12, false); // 12 hp: one death cancelled (raw 5 - 1 = 4, still capped)
        m.hurt(A, 20, false); // 32 hp total: four cancelled -> 1
        assertEquals(1, m.deaths(A, "front"));
        assertEquals(1, m.deaths(B, "front"), "damage to A never offsets deaths against B");
        MoaCost.flush();
        assertEquals(1, moa(log).deaths(A, "front"), "credit survives a restart");
        m.hurt(A, 4, true);
        assertEquals(0, m.deaths(A, "front"), "a kill clears the player's deaths");
        assertEquals(1, m.deaths(B, "front"));
        MoaCost.flush();
        MoaCost r = moa(log);
        assertEquals(0, r.deaths(A, "front"));
        assertEquals(1, r.deaths(B, "front"));
    }
}
