package lastnative.goap;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.file.Path;
import java.util.UUID;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** Territorial predator: attacks while watched, recovers after a fight, and stops repeating an approach that keeps killing it. */
class CombatTest {
    private final java.util.Map<String, Double> saved = new java.util.HashMap<>(Tune.V);
    @org.junit.jupiter.api.BeforeEach void pin() { Tune.set("replan", 100); Tune.set("strikeRange", 8.553); Tune.set("explore", 0); Tune.set("verbExplore", 0); Tune.set("modelWeight", 0); } // verbExplore: a random explored verb (per-organism stream, random id) is not what these tests check
    @AfterEach void restore() { Tune.V.putAll(saved); }

    static HuntBrain creature(MoaCost moa) {
        HuntBrain c = new HuntBrainTest().creature(null);
        if (moa != null) c.moa(moa);
        return c;
    }

    /** Ticks from..to-1 next to a player who is watching; true if an attack was issued. */
    static boolean attacks(HuntBrain c, long from, long to) {
        boolean attack = false;
        for (long t = from; t < to; t++) {
            c.tick(HuntBrainTest.close(t, true, 0), false, false);
            attack |= c.current() != null && c.current().act() == lastnative.core.Api.Act.ATTACK;
        }
        return attack;
    }

    @Test void attacksWhileWatched() {
        assertTrue(attacks(creature(null), 0, 30));
    }

    @Test void keepsAttackingAfterAFight() {
        HuntBrain c = creature(null);
        c.landed();
        long from = HuntBrain.PROVOKED + 1;
        assertTrue(attacks(c, from, from + 30), "no fixed recovery pause after a hit");
    }

    /** Deaths carry no hand-set penalty: the tally reaches the learners as the side_deaths feature (whether that changes the charge is learned). */
    @Test void deathsAgainstTheChargeReachTheLearnersAsAFeature(@TempDir Path dir) {
        Path log = dir.resolve("moa.jsonl");
        MoaCost moa = HuntBrain.moaFor(log);
        HuntBrain fresh = creature(moa);
        assertTrue(attacks(fresh, 0, 30));
        assertEquals(0, fresh.brain().x("attack")[HuntPlanner.SDEATHS], "no deaths yet");
        for (int i = 0; i < 4; i++) {
            HuntBrain c = creature(moa);
            attacks(c, 0, 30);
            c.died("player");
        }
        HuntBrain after = creature(moa);
        attacks(after, 0, 30);
        assertTrue(after.brain().x("attack")[HuntPlanner.SDEATHS] > 0, "the deaths show up in the attack's features");
        UUID player = UUID.nameUUIDFromBytes("player".getBytes(java.nio.charset.StandardCharsets.UTF_8));
        int remembered = moa.deaths(player, "front");
        assertEquals(remembered, HuntBrain.moaFor(log).deaths(player, "front"), "the tally survives a reload");
    }

    @Test void aMobKillIsNotTalliedAgainstAPlayer(@TempDir Path dir) {
        MoaCost moa = HuntBrain.moaFor(dir.resolve("moa.jsonl"));
        for (int i = 0; i < 4; i++) {
            HuntBrain c = creature(moa);
            attacks(c, 0, 30);
            c.died("minecraft:zombie");
            c = creature(moa);
            attacks(c, 0, 30);
            c.died(null);
        }
        for (String id : new String[] {"player", "minecraft:zombie"})
            assertEquals(0, moa.deaths(UUID.nameUUIDFromBytes(id.getBytes(java.nio.charset.StandardCharsets.UTF_8)), "front"), id);
        MoaCost.flush();   // async journal writes must land before @TempDir is deleted
    }
}
