package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import lastnative.echo.Population.*;
import java.util.*;
import org.junit.jupiter.api.Test;

class PopulationTest {
    static final Rules R = Rules.DEFAULT;

    /** First region at or past index x that seeds with at least min members. */
    static Cell seeded(Population p, int x, int min) {
        for (int i = x; ; i++) {
            Cell c = p.instantiate(new Key(i, 0), 0, null);
            if (c.size() >= min) return c;
        }
    }

    @Test void deterministicSeedingDensityAndCap() {
        var a = new Population(42, R, 0);
        var b = new Population(42, R, 0);
        a.around(0, 0, 8000, 0);
        for (int i = 15; i >= -16; i--) for (int j = 15; j >= -16; j--) b.instantiate(new Key(i, j), 0, null);
        double near = 0, far = 0;
        int nearN = 0, farN = 0;
        for (Cell c : a.cells()) {
            Cell o = b.cell(c.key());
            if (o != null) assertEquals(c.members().stream().map(Member::id).toList(), o.members().stream().map(Member::id).toList());
            assertTrue(c.size() <= c.capacity() && c.capacity() <= R.hardMax());
            double d = Math.hypot(c.key().x() + .5, c.key().z() + .5) * R.regionSize();
            if (d < R.safeRadius()) assertEquals(0, c.size(), "safe start");
            else if (d < 2500) { near += c.size(); nearN++; }
            else if (d > 6000) { far += c.size(); farN++; }
        }
        assertTrue(far / farN > near / nearN, "denser further out");
        assertNotEquals(a.total(), new Population(43, R, 0).around(0, 0, 8000, 0).size());
    }

    @Test void tombstoneSurvivesReloadAndRefillsOnlyByTravel() {
        var p = new Population(7, R, 0);
        Cell c = seeded(p, 8, 2);
        Key k = c.key();
        for (Member m : List.copyOf(c.members())) assertTrue(p.die(m.id(), 100));
        assertFalse(p.die(UUID.randomUUID(), 100));
        assertTrue(c.tombstone() && c.balanced());
        var q = Population.fromJson(p.toJson());
        q.instantiate(k, 500, null);
        assertEquals(0, q.cell(k).size());
        q.advance(R.step() * 200, x -> false, 200);
        assertEquals(0, q.cell(k).size(), "no neighbour, no respawn");

        Cell donor = seeded(q, 20, 2);
        var g = q.send(donor.key(), k, 2, R.step() * 200, "test", null);
        long travel = (long) Math.ceil(donor.key().blocks(k, R.regionSize()) / R.speed());
        assertEquals(travel, g.arrives() - g.departed());
        assertTrue(travel > R.step());
        q.advance(g.arrives() - R.step(), x -> false, 100000);
        assertEquals(0, q.cell(k).size(), "still on the road");
        q.advance(g.arrives() + R.step(), x -> false, 100000);
        assertTrue(q.cell(k).arrivals > 0 && !q.cell(k).tombstone());
    }

    @Test void resistanceDecaysAndExpeditionsHaveAnInterval() {
        var p = new Population(7, R, 0);
        Cell c = seeded(p, 12, 5);
        p.die(c.members().get(0).id(), 0);
        assertEquals(1, p.resistance(c, 0), 1e-9);
        assertEquals(.5, p.resistance(c, (long) R.resistanceHalfLife()), 1e-9);

        UUID base = UUID.randomUUID();
        Key to = new Key(c.key().x() + 1, 5);
        List<Long> sent = new ArrayList<>();
        for (long t = 0; t < R.expeditionInterval() * 6 && c.size() >= 3; t += 1200)
            if (p.expedition(base, c.key(), to, t, null) != null) sent.add(t);
        assertFalse(sent.isEmpty());
        for (int i = 1; i < sent.size(); i++) assertTrue(sent.get(i) - sent.get(i - 1) >= R.expeditionInterval());
    }

    @Test void longSimulationConservesAndNeitherDiesNorRunsAway() {
        int days = 1000;
        StringBuilder report = new StringBuilder();
        for (long seed = 1; seed <= 8; seed++) {
            var p = new Population(seed, R, 0);
            for (int i = 8; i < 13; i++) for (int j = 0; j < 5; j++) p.instantiate(new Key(i, j), 0, null);
            int start = p.total(), maxCap = 0, min = start, max = start, failed = 0;
            for (int day = 1; day <= days; day++) {
                for (Event e : p.advance(day * 24000L, k -> false, 20)) if (e.what() == What.FAILED) failed++;
                min = Math.min(min, p.total());
                max = Math.max(max, p.total());
                maxCap = Math.max(maxCap, p.cells().stream().mapToInt(Cell::capacity).sum() + p.travelling().stream().mapToInt(g -> g.members().size()).sum());
                int opened = 0, births = 0, arrivals = 0, deaths = 0, departures = 0;
                for (Cell c : p.cells()) {
                    assertTrue(c.balanced(), "cell " + c.key());
                    assertTrue(c.size() <= R.hardMax(), "overcrowding is bounded by max");
                    opened += c.opened; births += c.births; arrivals += c.arrivals; deaths += c.deaths; departures += c.departures;
                }
                int road = p.travelling().stream().mapToInt(g -> g.members().size()).sum();
                assertEquals(departures - arrivals - failed, road);
                assertEquals(opened + births - deaths - failed, p.total(), "open+births-deaths-lost=close");
            }
            report.append("seed ").append(seed).append(": start ").append(start).append(" min ").append(min).append(" max ").append(max)
                .append(" end ").append(p.total()).append(" maxCap ").append(maxCap).append(" lost ").append(failed).append('\n');
            assertTrue(min > 0, "no extinction");
            assertTrue(max <= maxCap, "no runaway");
        }
        System.out.print("POPULATION " + days + " days\n" + report);
    }
}
