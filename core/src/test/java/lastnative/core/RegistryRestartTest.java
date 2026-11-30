package lastnative.core;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import org.junit.jupiter.api.Test;

/** D3 proof at the record level: spawn 5, kill 2, restart twice (the JSON codec OrganismData stores): 3 live, health kept, own RNG streams. */
class RegistryRestartTest {
    /** A restart: every record through save/load, then only the living come back as actors (Actors' constructor rule). */
    static Map<String, Organism> restart(Map<String, Organism> all) {
        Map<String, Organism> out = new LinkedHashMap<>();
        for (Organism o : all.values()) { Organism n = Organism.load(o.save()); out.put(n.id, n); }
        return out;
    }

    @Test
    void spawnFiveKillTwoRestartTwice() {
        Map<String, Organism> all = new LinkedHashMap<>();
        for (int i = 0; i < 5; i++) { Organism o = new Organism(); o.ownStream(); o.health = 100 + i * 10; all.put(o.id, o); }
        var ids = List.copyOf(all.keySet());
        all.get(ids.get(1)).die("player");
        all.get(ids.get(3)).die("player");
        for (Organism o : all.values()) o.rand(); // streams advance before the save
        Map<String, Long> rngBefore = new HashMap<>();
        all.values().forEach(o -> rngBefore.put(o.id, o.rng));

        all = restart(restart(all));

        var live = all.values().stream().filter(o -> o.alive).toList();
        assertEquals(3, live.size());
        assertEquals(Set.of(ids.get(0), ids.get(2), ids.get(4)), live.stream().map(o -> o.id).collect(java.util.stream.Collectors.toSet()));
        for (int i : new int[]{0, 2, 4}) assertEquals(100 + i * 10, all.get(ids.get(i)).health, 1e-9, "health kept");
        for (int i : new int[]{1, 3}) {
            Organism d = all.get(ids.get(i));
            assertFalse(d.alive, "death is terminal");
            d.die("again");
            assertEquals("player", d.deathCause, "die is idempotent (D5): a dead ID is never revived or re-killed");
        }
        for (Organism o : all.values()) assertEquals(rngBefore.get(o.id), o.rng, "stream position survives the restart");
        Set<Double> next = new HashSet<>();
        for (Organism o : live) next.add(o.rand());
        assertEquals(3, next.size(), "distinct RNG streams");
    }

    @Test
    void ownStreamIsSetOnceFromTheId() {
        Organism a = new Organism();
        a.ownStream();
        long first = a.rng;
        a.rand(); a.ownStream();
        assertNotEquals(first, a.rng, "ownStream never reseeds a running stream");
        assertNotEquals(42, first);
    }
}
