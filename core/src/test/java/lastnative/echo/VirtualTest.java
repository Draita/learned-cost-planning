package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import lastnative.core.Api.Vec;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class VirtualTest {
    static final Explore.Objective EAST = new Explore.Objective("scout", new Vec(200, 64, 0), 1, 1_000_000);

    static Virtual at(int id, double x, double z) { return Virtual.fresh(new UUID(2, id), "overworld", new Vec(x, 64, z), 0); }
    static VirtualSim.Terrain known(float cost) {
        var t = new VirtualSim.Terrain();
        for (int x = -64; x < 640; x += 16) for (int z = -64; z < 64; z += 16) t.record("overworld", x, z, cost);
        return t;
    }

    @Test void walksAtSpeedTimesTerrainCost() {
        var v = at(1, 0, 0).withObjective(EAST);
        var easy = VirtualSim.advance(v, 500, known(1), 1000).state();
        var hard = VirtualSim.advance(v, 500, known(2), 1000).state();
        assertEquals(100, easy.pos().x(), 1);
        assertEquals(50, hard.pos().x(), 1);
        assertEquals(0, easy.posError());
        var unknown = VirtualSim.advance(v, 500, new VirtualSim.Terrain(), 1000).state();
        assertEquals(50, unknown.pos().x(), 1, "unknown is pessimistic");
        assertTrue(unknown.posError() > 4);
    }

    @Test void cadenceIndependentAndWorkCapCarries() {
        var terrain = known(1);
        var once = VirtualSim.advance(at(1, 0, 0).withObjective(EAST), 900, terrain, 1000).state();
        Virtual v = at(1, 0, 0).withObjective(EAST);
        for (long t = 7; t <= 900; t += 7) v = VirtualSim.advance(v, t, terrain, 1000).state();
        v = VirtualSim.advance(v, 900, terrain, 1000).state();
        assertEquals(once.pos().x(), v.pos().x(), 3);

        var capped = VirtualSim.advance(at(1, 0, 0).withObjective(EAST), 900, terrain, 3);
        assertEquals(3, capped.work());
        assertTrue(capped.state().lastSimTick() < 900);
        v = capped.state();
        while (v.lastSimTick() < 900) v = VirtualSim.advance(v, 900, terrain, 3).state();
        assertEquals(once.pos().x(), v.pos().x(), 1e-6);
    }

    @Test void neverTeleportsAndStopsAtBlockedColumn() {
        var terrain = known(1);
        for (int z = -64; z < 64; z += 16) terrain.record("overworld", 96, z, -1);
        Virtual v = at(1, 0, 0).withObjective(EAST);
        for (long t = 20; t <= 6000; t += 20) {
            Virtual n = VirtualSim.advance(v, t, terrain, 1000).state();
            assertTrue(Math.hypot(n.pos().x() - v.pos().x(), n.pos().z() - v.pos().z()) <= 20 * VirtualSim.WALK + .01);
            assertFalse(terrain.cost("overworld", n.pos().x(), n.pos().z()) != null && terrain.cost("overworld", n.pos().x(), n.pos().z()) < 0, "inside blocked column");
            v = n;
        }
        assertNull(v.objective(), "detours around the wall and arrives, never passes through");
    }

    @Test void healsAndCensorsOpenAttempts() {
        var f = at(1, 0, 0);
        var hurt = new Virtual(f.id(), f.dim(), f.pos(), 0, 4, f.activity(), null, List.of(), 0, 0, f.memory(), 1,
            List.of(new Virtual.Attempt(1, "peek", 100), new Virtual.Attempt(2, "peek", 100000)));
        var out = VirtualSim.advance(hurt, 8000, new VirtualSim.Terrain(), 1000).state();
        assertTrue(out.health() > 18);
        assertEquals(1, out.open().size());
    }

    @Test void oneLiveRepresentation() {
        var w = new VirtualWorld(known(1));
        var v = at(1, 0, 0).withObjective(EAST);
        assertTrue(w.add(v));
        assertFalse(w.add(v), "duplicate ID");
        assertTrue(w.activate(v.id(), 100, (p, e) -> null).isEmpty(), "no legal spot: stays virtual");
        assertFalse(w.isLive(v.id()));
        assertTrue(w.activate(v.id(), 100, (p, e) -> p.add(500, 0, 0)).isEmpty(), "far placement is a teleport");
        var body = w.activate(v.id(), 100, (p, e) -> p).orElseThrow();
        assertTrue(w.isLive(v.id()));
        assertTrue(w.activate(v.id(), 101, (p, e) -> p).isEmpty());
        assertFalse(w.mayAttack(v.id(), 100));
        assertTrue(w.mayAttack(v.id(), 101));
        assertEquals(0, w.tick(5000, List.of(), 1000), "live bodies are not simulated");
        var moved = new Virtual(body.id(), body.dim(), new Vec(30, 64, 0), 0, 7, body.activity(), null, List.of(), 5000, 5000,
            body.memory(), body.rngState(), body.open());
        w.deactivate(moved);
        assertFalse(w.isLive(v.id()));
        assertEquals(7, w.get(v.id()).health());
        assertEquals(30, w.get(v.id()).pos().x());
        w.kill(v.id());
        assertFalse(w.add(v), "dead stays dead");
    }

    @Test void persistsPerRegionWithTombstones(@TempDir Path dir) throws IOException {
        var w = new VirtualWorld(known(1));
        var a = at(1, 0, 0).withObjective(EAST);
        a.memory().add(FactStoreTest.seen(a.id(), FactStoreTest.PLAYER, 5, 0), 0);
        w.add(a);
        w.add(at(2, 3000, 3000));
        var gone = at(3, 10, 10);
        w.add(gone);
        w.kill(gone.id());
        w.terrain().record("overworld", 5000, 0, -1);
        w.tick(300, List.of(), 1000);
        w.save(dir);
        try (var files = Files.newDirectoryStream(dir, "region_*.json")) {
            int n = 0;
            for (Path ignored : files) n++;
            assertEquals(2, n);
        }
        var back = VirtualWorld.load(dir);
        assertEquals(2, back.size());
        var r = back.get(a.id());
        var o = w.get(a.id());
        assertEquals(o.pos(), r.pos());
        assertEquals(o.plan(), r.plan());
        assertEquals(o.objective(), r.objective());
        assertEquals(o.memory().all(), r.memory().all());
        assertTrue(back.isDead(gone.id()) && !back.add(gone));
        assertEquals(-1f, back.terrain().cost("overworld", 5000, 0));
        back.kill(at(2, 0, 0).id());
        back.save(dir);
        assertEquals(1, VirtualWorld.load(dir).size());
        assertEquals(0, VirtualWorld.load(dir.resolve("missing")).size());
        Files.writeString(dir.resolve("dead.json"), "{broken");
        assertThrows(IOException.class, () -> VirtualWorld.load(dir));
    }

    @Test void thousandsOfRecordsInsideBudget(@TempDir Path dir) throws IOException {
        var w = new VirtualWorld(new VirtualSim.Terrain());
        int n = 5000, budget = 256;
        Random r = new Random(1);
        for (int i = 0; i < n; i++) w.add(at(i, r.nextDouble() * 20000 - 10000, r.nextDouble() * 20000 - 10000));
        var viewers = List.of(new VirtualWorld.Viewer("overworld", new Vec(0, 64, 0)));
        for (long t = 1; t <= 2000; t++) w.tick(t, viewers, budget); // warm up
        long total = 0, worst = 0;
        int ticks = 4000, maxUsed = 0;
        for (long t = 2001; t <= 2000 + ticks; t++) {
            long s = System.nanoTime();
            maxUsed = Math.max(maxUsed, w.tick(t, viewers, budget));
            long d = System.nanoTime() - s;
            total += d;
            worst = Math.max(worst, d);
        }
        long lag = w.lag(6000);
        long s = System.nanoTime();
        w.save(dir);
        long save = System.nanoTime() - s;
        s = System.nanoTime();
        assertEquals(n, VirtualWorld.load(dir).size());
        long load = System.nanoTime() - s;
        System.out.printf("VIRTUAL n=%d budget=%d meanTickMs=%.3f worstTickMs=%.3f maxWork=%d lagTicks=%d saveMs=%.0f loadMs=%.0f%n",
            n, budget, total / 1e6 / ticks, worst / 1e6, maxUsed, lag, save / 1e6, load / 1e6);
        assertTrue(maxUsed <= budget);
        assertTrue(lag < VirtualWorld.CADENCE * 4, "no starvation: " + lag);
        assertTrue(total / 1e6 / ticks < 20, "mean tick far under a server tick");
    }
}
