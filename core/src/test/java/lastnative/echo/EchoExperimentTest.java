package lastnative.echo;

import static org.junit.jupiter.api.Assertions.*;

import lastnative.core.Api.Vec;
import lastnative.echo.Population.*;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import org.junit.jupiter.api.Test;

/**
 * Empty-world ecology experiments (no players): fixed seeds, short runs, every criterion measured and asserted.
 * Writes ../docs/echoes-experiments.md. The comm layer plugs in through Hook (called after every population step).
 */
class EchoExperimentTest {
    static final int DAYS = 200, SEEDS = 8;
    static final long DAY = 24000, STEP = Rules.DEFAULT.step();
    static final String DIM = "minecraft:overworld";

    /** Called after each population step with the step's events; the lead plugs Comms/Territory here. */
    interface Hook { void step(long tick, Population p, List<Event> events); }
    static final Hook NONE = (t, p, e) -> { };

    record Row(String name, double meanPop, int minPop, int endPop, int clusters, int births, int deaths, int lost, int extinct,
               int maxSize, int maxTotal, Map<String, Integer> why, double maxFoundBlocks) {}

    static EchoConfig cfg(java.util.function.Consumer<EchoConfig> tune) { EchoConfig c = new EchoConfig(); tune.accept(c); return c.clamp(); }

    /** Seeds a grid of territories at x 8.., z 0.. and runs it; asserts conservation and the colony cap every step. */
    static Row grid(String name, EchoConfig cfg, int w, int h, Hook hook) {
        double meanSum = 0, maxFound = 0;
        int minPop = Integer.MAX_VALUE, endSum = 0, clusters = 0, births = 0, deaths = 0, lost = 0, extinct = 0, maxSize = 0, maxTotal = 0;
        Map<String, Integer> why = new TreeMap<>();
        for (long seed = 1; seed <= SEEDS; seed++) {
            var p = new Population(seed, cfg.rules(), 0);
            cfg.apply(p);
            for (int i = 0; i < w; i++) for (int j = 0; j < h; j++) p.instantiate(new Key(8 + i, j), 0, null);
            int seedMin = p.total(), failed = 0, b = 0, d = 0;
            double sum = 0;
            Set<String> seen = new HashSet<>();
            long steps = DAYS * DAY / STEP;
            for (long s = 1; s <= steps; s++) {
                List<Event> ev = p.advance(s * STEP, k -> false, 1);
                for (Event e : ev) { if (e.what() == What.FAILED) failed++; if (e.what() == What.BIRTH) b++; if (e.what() == What.DEATH) d++; }
                for (Group g : p.travelling()) if (seen.add(g.from() + ">" + g.to() + "@" + g.departed())) {
                    why.merge(g.why(), 1, Integer::sum);
                    if (g.why().equals("found")) maxFound = Math.max(maxFound, g.from().blocks(g.to(), cfg.territorySize));
                }
                hook.step(s * STEP, p, ev);
                seedMin = Math.min(seedMin, p.total());
                maxTotal = Math.max(maxTotal, p.total());
                sum += p.total();
                if (s % 20 == 0) check(p, name, failed);
                for (Cell c : p.cells()) maxSize = Math.max(maxSize, c.size());
            }
            check(p, name, failed);
            meanSum += sum / steps;
            minPop = Math.min(minPop, seedMin);
            endSum += p.total();
            clusters += (int) p.cells().stream().filter(c -> c.size() > 0).count();
            births += b; deaths += d; lost += failed;
            if (seedMin == 0) extinct++;
        }
        return new Row(name, meanSum / SEEDS, minPop, endSum / SEEDS, clusters / SEEDS, births / SEEDS, deaths / SEEDS, lost / SEEDS, extinct,
            maxSize, maxTotal, why, maxFound);
    }

    static void check(Population p, String name, int failed) {
        int opened = 0, bi = 0, ar = 0, de = 0, dp = 0;
        for (Cell c : p.cells()) {
            assertTrue(c.balanced(), name + " cell " + c.key());
            opened += c.opened; bi += c.births; ar += c.arrivals; de += c.deaths; dp += c.departures;
        }
        int road = p.travelling().stream().mapToInt(g -> g.members().size()).sum();
        assertEquals(dp - ar - failed, road, name + " road");
        assertEquals(opened + bi - de - failed, p.total(), name + " conservation");
    }

    /** Birth rate per adult per step, split by how full the cell is at the start of the step. Isolated cell, no founding. */
    static double[] birthRateByFill() {
        double[] births = new double[3], adults = new double[3];
        EchoConfig c = cfg(x -> { x.maxPopulation = 1; x.ecologyScale = 0; x.averageColonySize = 10; x.maxColonySize = 24; });
        for (long seed = 1; seed <= SEEDS; seed++) {
            var p = new Population(seed, c.rules(), 0);
            c.apply(p);
            Cell cell = null;
            for (int i = 10; cell == null; i++) { Cell t = p.instantiate(new Key(i, 40), 0, null); if (t.size() >= 2) cell = t; }
            while (cell.size() > 2) p.die(cell.members().get(0).id(), 0);
            for (long s = 1; s <= DAYS * DAY / STEP; s++) {
                double r = cell.size() / (double) Math.max(1, cell.capacity());
                int bin = r < .4 ? 0 : r < .7 ? 1 : 2, ad = p.adults(cell, s * STEP - STEP);
                int before = cell.births;
                p.advance(s * STEP, k -> false, 1);
                births[bin] += cell.births - before;
                adults[bin] += ad;
            }
        }
        return new double[] {births[0] / adults[0], births[1] / adults[1], births[2] / adults[2]};
    }

    /** Centre colony over capacity, empty (tombstoned) neighbours: excess migrates there. Returns {seeds that migrated, mean centre size drop}. */
    static double[] migration() {
        int migrated = 0;
        double drop = 0;
        EchoConfig c = cfg(x -> { });
        for (long seed = 1; seed <= SEEDS; seed++) {
            var p = new Population(seed, c.rules(), 0);
            c.apply(p);
            Key mid = null;
            for (int i = 10; mid == null; i += 3) if (p.instantiate(new Key(i, 10), 0, null).size() >= 6) mid = new Key(i, 10);
            for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) if (i != 0 || j != 0) {
                Cell n = p.instantiate(new Key(mid.x() + i, mid.z() + j), 0, null);
                for (Member m : List.copyOf(n.members())) p.die(m.id(), 0);
            }
            p.colony(1, 1, 1500); // capacity falls: centre is overcrowded
            Cell centre = p.cell(mid);
            int start = centre.size();
            boolean saw = false;
            for (long s = 1; s <= 10 * DAY / STEP; s++) {
                p.advance(s * STEP, k -> false, 1);
                for (Group g : p.travelling()) saw |= g.why().equals("migrate");
            }
            if (saw) migrated++;
            drop += start - centre.size();
        }
        return new double[] {migrated, drop / SEEDS};
    }

    /** {isolated tombstone refilled seeds, adjacent tombstone recolonised seeds, earliest recolonise delay in ticks after emptying}. */
    static double[] deadStaysDead() {
        int isoRefilled = 0, recol = 0;
        double earliest = Double.MAX_VALUE;
        EchoConfig c = cfg(x -> { });
        for (long seed = 1; seed <= SEEDS; seed++) {
            var p = new Population(seed, c.rules(), 0);
            c.apply(p);
            Cell iso = null;
            for (int i = 10; iso == null; i += 5) { Cell t = p.instantiate(new Key(i, 60), 0, null); if (t.size() >= 2) iso = t; }
            for (Member m : List.copyOf(iso.members())) p.die(m.id(), 0);
            for (long s = 1; s <= DAYS * DAY / STEP; s++) p.advance(s * STEP, k -> false, 1);
            if (iso.size() > 0) isoRefilled++;
            // adjacent: a thriving colony beside a tombstone
            Key a = null;
            for (int i = 10; a == null; i += 5) { Cell t = p.instantiate(new Key(i, 80), 0, null); Cell n = p.instantiate(new Key(i + 1, 80), 0, null); if (t.size() >= 5) a = new Key(i, 80); }
            Cell dead = p.cell(new Key(a.x() + 1, 80));
            for (Member m : List.copyOf(dead.members())) p.die(m.id(), DAYS * DAY);
            long from = DAYS * DAY;
            for (long s = 1; s <= DAYS * DAY / STEP; s++) {
                p.advance(from + s * STEP, k -> false, 1);
                if (dead.size() > 0) { assertTrue(dead.arrivals > 0, "refilled without a traveller"); recol++; earliest = Math.min(earliest, s * STEP); break; }
            }
        }
        return new double[] {isoRefilled, recol, earliest == Double.MAX_VALUE ? -1 : earliest};
    }

    /** Walks a 1500 block journey over known flat terrain with a wall in the way; returns {declared ticks, physical ticks}. */
    static double[] routeTime() {
        var t = new VirtualSim.Terrain();
        for (double x = -64; x < 1700; x += VirtualSim.CELL) for (double z = -400; z <= 400; z += VirtualSim.CELL)
            t.record(DIM, x, z, (x >= 700 && x < 716 && z > -250 && z < 250) ? -1 : 1);
        Vec target = new Vec(1500, 64, 0);
        long declared = (long) Math.ceil(1500 / Rules.DEFAULT.speed());
        Virtual v = Virtual.fresh(UUID.randomUUID(), DIM, new Vec(0, 64, 0), 0).withObjective(new Explore.Objective("expedition", target, 1, Long.MAX_VALUE / 2));
        long now = 0;
        while (now < 100_000 && Math.hypot(v.pos().x() - 1500, v.pos().z()) >= 8) { now += 200; v = VirtualSim.advance(v, now, t, 100_000).state(); }
        return new double[] {declared, now};
    }

    /** Independent wandering of n echoes from one point for 20 days: {distinct 64-block cells per echo, mean pairwise overlap, mean displacement}. */
    static double[] coverage() {
        int n = 6;
        double cells = 0, overlap = 0, disp = 0;
        int pairs = 0;
        for (long seed = 1; seed <= SEEDS; seed++) {
            var terrain = new VirtualSim.Terrain();
            List<Set<Long>> visited = new ArrayList<>();
            for (int k = 0; k < n; k++) {
                Virtual v = Virtual.fresh(new UUID(seed, k), DIM, new Vec(0, 64, 0), 0);
                Set<Long> seen = new HashSet<>();
                for (long now = 600; now <= 20 * DAY; now += 600) {
                    v = VirtualSim.advance(v, now, terrain, 100_000).state();
                    seen.add(Route.node(v.pos().x(), v.pos().z()));
                }
                visited.add(seen);
                cells += seen.size() / (double) n / SEEDS;
                disp += Math.hypot(v.pos().x(), v.pos().z()) / n / SEEDS;
            }
            for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) {
                Set<Long> u = new HashSet<>(visited.get(a)); u.addAll(visited.get(b));
                Set<Long> in = new HashSet<>(visited.get(a)); in.retainAll(visited.get(b));
                overlap += in.size() / (double) u.size(); pairs++;
            }
        }
        return new double[] {cells, overlap / pairs, disp};
    }

    /** Mean ms per VirtualWorld.tick at n records, budget 256, one viewer. */
    static double perf(int n) {
        var w = new VirtualWorld(new VirtualSim.Terrain());
        Random r = new Random(1);
        for (int i = 0; i < n; i++) w.add(Virtual.fresh(new UUID(3, i), DIM, new Vec(r.nextDouble() * 20000 - 10000, 64, r.nextDouble() * 20000 - 10000), 0));
        var viewers = List.of(new VirtualWorld.Viewer(DIM, new Vec(0, 64, 0)));
        for (long t = 1; t <= 1500; t++) w.tick(t, viewers, 256);
        long s = System.nanoTime();
        for (long t = 1501; t <= 3500; t++) w.tick(t, viewers, 256);
        return (System.nanoTime() - s) / 1e6 / 2000;
    }

    static String pf(boolean ok) { return ok ? "PASS" : "FAIL"; }

    @Test void experiments() throws IOException {
        List<Row> rows = new ArrayList<>();
        rows.add(grid("medium colony, 4 territories", cfg(c -> { }), 2, 2, NONE));
        rows.add(grid("medium colony, 6 territories", cfg(c -> { }), 3, 2, NONE));
        rows.add(grid("medium colony, 9 territories", cfg(c -> { }), 3, 3, NONE));
        rows.add(grid("small colony (avg 3, max 6), 9 territories", cfg(c -> { c.averageColonySize = 3; c.maxColonySize = 6; }), 3, 3, NONE));
        rows.add(grid("large colony (avg 12, max 24), 9 territories", cfg(c -> { c.averageColonySize = 12; c.maxColonySize = 24; }), 3, 3, NONE));
        rows.add(grid("harsh ecology x2, 9 territories", cfg(c -> c.ecologyScale = 2), 3, 3, NONE));
        double[] birth = birthRateByFill(), mig = migration(), dead = deadStaysDead(), route = routeTime(), cov = coverage();
        double p100 = perf(100), p1000 = perf(1000), p5000 = perf(5000);

        int cap = new EchoConfig().maxPopulation;
        Map<String, Integer> why = new TreeMap<>();
        double found = 0;
        int extinct = 0, maxTotal = 0, overMax = 0;
        for (Row r : rows) { r.why().forEach((k, v) -> why.merge(k, v, Integer::sum)); found = Math.max(found, r.maxFoundBlocks()); extinct += r.extinct(); maxTotal = Math.max(maxTotal, r.maxTotal()); }
        for (Row r : rows) if (r.maxSize() > (r.name().startsWith("small") ? 6 : r.name().startsWith("large") ? 24 : 12)) overMax++;

        StringBuilder md = new StringBuilder("# Echoes ecology experiments (empty world, no players)\n\n");
        md.append("Generated by `EchoExperimentTest` (").append(SEEDS).append(" fixed seeds x ").append(DAYS).append(" days, step ").append(STEP)
            .append(" ticks). Conservation (opened + births - deaths - lost = alive, per cell and in total) is asserted every 20 steps. ")
            .append("Comms/Territory hook: `Hook.step(tick, population, events)` runs after every step.\n\n## Criteria\n\n")
            .append("| # | criterion | measured | result |\n|---|---|---|---|\n");
        List<Boolean> ok = new ArrayList<>();
        String[][] crit = {
            {"No extinction with 4-9 territories (all colony sizes, 2x ecology)", extinct + " extinct runs", pf(extinct == 0)},
            {"No runaway: total <= 1.5 x world cap " + cap + ", cell <= max colony size", "max total " + maxTotal + ", cells over max " + overMax, pf(maxTotal <= cap * 1.5 && overMax == 0)},
            {"Births slow near capacity: rate at fill >= .7 <= 25% of rate at < .4 (per adult-step)", String.format(Locale.ROOT, "%.5f / %.5f / %.5f (<.4 / .4-.7 / >=.7)", birth[0], birth[1], birth[2]), pf(birth[2] <= .25 * birth[0])},
            {"Overcrowding migrates the excess to empty neighbours (>= 7/8 seeds)", String.format(Locale.ROOT, "%d/%d seeds, mean colony drop %.1f", (int) mig[0], SEEDS, mig[1]), pf(mig[0] >= 7 && mig[1] > 0)},
            {"Splitting/expansion into neighbours and founding clusters occur", why.toString(), pf(why.getOrDefault("split", 0) > 0 && why.getOrDefault("found", 0) > 0)},
            {"Long-distance expeditions reach >= 1000 blocks", String.format(Locale.ROOT, "farthest found %.0f blocks", found), pf(found >= 1000)},
            {"Route journey (1500 blocks, wall detour) within 25% of declared travel time", String.format(Locale.ROOT, "declared %.0f ticks, walked %.0f (x%.2f)", route[0], route[1], route[1] / route[0]), pf(route[1] <= route[0] * 1.25 && route[1] >= route[0] * .95)},
            {"Isolated cleared region stays dead", (int) dead[0] + "/" + SEEDS + " refilled in " + DAYS + " days", pf(dead[0] == 0)},
            {"Adjacent cleared region recolonised only by travellers with travel time", String.format(Locale.ROOT, "%d/%d recolonised, earliest %.0f ticks", (int) dead[1], SEEDS, dead[2]), pf(dead[1] >= 1 && dead[2] >= 1200)},
            {"Independent exploration: 20 days from one point, pairwise overlap < .5, >= 30 cells (64 blocks) per echo", String.format(Locale.ROOT, "%.1f cells, overlap %.2f, displacement %.0f blocks", cov[0], cov[1], cov[2]), pf(cov[1] < .5 && cov[0] >= 30)},
            {"Virtual tick < 5 ms at 100 / 1000 / 5000 records (budget 256)", String.format(Locale.ROOT, "%.3f / %.3f / %.3f ms", p100, p1000, p5000), pf(p100 < 5 && p1000 < 5 && p5000 < 5)},
        };
        int n = 1;
        for (String[] c : crit) { md.append("| ").append(n++).append(" | ").append(c[0]).append(" | ").append(c[1]).append(" | ").append(c[2]).append(" |\n"); ok.add(c[2].equals("PASS")); }
        md.append("\n## Scenarios (population sizes x territory counts)\n\n")
            .append("| scenario | mean pop | min pop | end pop | clusters at end | births | deaths | lost on road | extinct | max cell | max total |\n|---|---|---|---|---|---|---|---|---|---|---|\n");
        for (Row r : rows) md.append(String.format(Locale.ROOT, "| %s | %.1f | %d | %d | %d | %d | %d | %d | %d/%d | %d | %d |%n", r.name(), r.meanPop(), r.minPop(),
            r.endPop(), r.clusters(), r.births(), r.deaths(), r.lost(), r.extinct(), SEEDS, r.maxSize(), r.maxTotal()));
        md.append("\nMigration kinds seen (summed over scenarios and seeds): ").append(why).append("\n");
        md.append("\nNotes: `lost on road` = travellers who found the destination full on arrival (declared FAILED, never silently kept). ")
            .append("Travel targets that the player never approached are founded empty: travellers never conjure native populations (the earlier behaviour grew without bound). ")
            .append("`EchoConfig.maxPopulation` (default ").append(cap).append(") is the ecological cap on founding new clusters.\n");
        System.out.print(md);
        Path docs = Path.of("..", "docs");
        if (Files.isDirectory(docs)) Files.writeString(docs.resolve("echoes-experiments.md"), md.toString());
        for (int i = 0; i < crit.length; i++) assertTrue(ok.get(i), crit[i][0] + " -> " + crit[i][1]);
    }
}
