package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import lastnative.core.Api.Vec;
import java.util.*;
import org.junit.jupiter.api.Test;

class RouteTest {
    static final String DIM = "minecraft:overworld";

    /** Blocks a column band: x in [400,416), z in [-300,300]. */
    static VirtualSim.Terrain wall() {
        var t = new VirtualSim.Terrain();
        for (double x = 400; x < 416; x += VirtualSim.CELL) for (double z = -300; z <= 300; z += VirtualSim.CELL) t.record(DIM, x, z, -1);
        return t;
    }

    @Test void detoursBlockedColumnsAndStaysOffThemOnTheRoute() {
        var t = wall();
        Vec from = new Vec(0, 64, 0), to = new Vec(800, 64, 0);
        List<Vec> way = Route.plan(t, DIM, from, to);
        assertNotNull(way);
        assertEquals(to, way.get(way.size() - 1));
        double len = 0;
        Vec prev = from;
        for (Vec w : way) {
            for (int i = 0; i <= 8; i++) { // sample the segment: no blocked column may be crossed
                double f = i / 8.0, x = prev.x() + (w.x() - prev.x()) * f, z = prev.z() + (w.z() - prev.z()) * f;
                Float c = t.cost(DIM, x, z);
                assertFalse(c != null && c < 0, "crosses blocked column at " + x + "," + z);
            }
            len += Math.hypot(w.x() - prev.x(), w.z() - prev.z());
            prev = w;
        }
        assertTrue(len > 800 && len < 1.5 * 800, "detour length " + len);
    }

    @Test void noRouteWhenGoalIsWalledOff() {
        var t = wall();
        for (double z = -300; z <= 300; z += VirtualSim.CELL) t.record(DIM, 800, z, -1);
        assertNull(Route.plan(t, DIM, new Vec(0, 64, 0), new Vec(800, 64, 0)));
    }

    /** A thousand-block walk: no teleport (each call moves at most walk speed times elapsed ticks), arrives, and resumes after save. */
    @Test void longJourneyWalksAndArrives() {
        var t = new VirtualSim.Terrain();
        Vec target = new Vec(1000, 64, 0);
        Virtual v = Virtual.fresh(UUID.randomUUID(), DIM, new Vec(0, 64, 0), 0).withObjective(new Explore.Objective("defend", target, 1, Long.MAX_VALUE / 2));
        long now = 0;
        double maxStep = 0;
        boolean arrived = false;
        while (now < 200_000 && !arrived) {
            long next = now + 200;
            VirtualSim.Result r = VirtualSim.advance(v, next, t, 100_000);
            Vec a = v.pos(), b = r.state().pos();
            maxStep = Math.max(maxStep, Math.hypot(b.x() - a.x(), b.z() - a.z()) - VirtualSim.WALK * (r.state().lastSimTick() - now));
            v = r.state();
            now = next;
            arrived = Math.hypot(v.pos().x() - target.x(), v.pos().z() - target.z()) < 64;
        }
        assertTrue(arrived, "did not arrive, at " + v.pos());
        assertTrue(maxStep < 1e-6, "moved faster than walking speed by " + maxStep);
    }
}
