package lastnative.arena;

import java.nio.file.*;
import java.util.*;
import lastnative.core.Api.Vec;
import lastnative.echo.*;

/** Headless big-map territory sim on a dense voxel world: Population + Territory + VirtualWorld, player = dummy walker with line-of-sight sightings. */
public final class BigMap {
    static final String DIM = "minecraft:overworld";
    static BigTerrain T;
    record Sight(UUID echo, long tick, Vec pos) {}
    static final UUID PLAYER = new UUID(0xB16, 0xB0B);

    public static void main(String[] a) throws Exception {
        int size = 2048, region = 256; long ticks = 216000, seed = 1; int budget = 256; String player = "walk"; boolean seedAll = false; String out = null; Map<String, Double> hv = new HashMap<>();
        for (int i = 0; i < a.length; i++) switch (a[i]) {
            case "--size" -> size = Integer.parseInt(a[++i]);
            case "--region" -> region = Integer.parseInt(a[++i]);
            case "--ticks" -> ticks = Long.parseLong(a[++i]);
            case "--seed" -> seed = Long.parseLong(a[++i]);
            case "--player" -> player = a[++i];
            case "--budget" -> budget = Integer.parseInt(a[++i]);
            case "--seedAll" -> seedAll = true;
            case "--out" -> out = a[++i];
            default -> {
                if (!a[i].startsWith("--hive.") || !a[i].contains("=")) throw new IllegalArgumentException(a[i]);
                hv.put(a[i].substring(7, a[i].indexOf('=')), Double.parseDouble(a[i].substring(a[i].indexOf('=') + 1)));
            }
        }
        String label = "s" + size + "_r" + region + "_" + player + "_b" + budget + (seedAll ? "_seedAll" : "") + "_seed" + seed;
        Path dir = Path.of(out != null ? out : "build/bigmap/" + label);
        Files.createDirectories(dir);
        double sight = 64;
        try {
            var m = java.util.regex.Pattern.compile("\"sightRange\"\\s*:\\s*([0-9.]+)").matcher(Files.readString(Path.of("core/src/main/resources/last_native_config/perception.json")));
            if (m.find()) sight = Double.parseDouble(m.group(1));
        } catch (Exception ignored) { }
        final double SIGHT = sight;
        final var hives = new Hives(Hives.Params.DEFAULT.with(hv), Math.max(1, size / region));
        final Random hr = new Random(seed * 131 + 17);
        Population.capacityOverride = hives::cap;
        System.out.println("HIVEPARAMS " + Hives.Params.DEFAULT.with(hv));
        T = new BigTerrain(size, seed);
        System.out.printf("TERRAIN gen=%.1fs caveVoxels=%d%n", T.genSeconds, T.caveVoxels);
        final int fsize = size, freg = region;
        Population.inWorld = k -> k.x() >= 0 && k.z() >= 0 && (k.x() + 1) * (long) freg <= fsize && (k.z() + 1) * (long) freg <= fsize;
        { final int g0 = Math.max(1, size / region); final double[] lf = new double[g0 * g0];
          for (int cz = 0; cz < g0; cz++) for (int cx = 0; cx < g0; cx++) { int n = 0; for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) if (!T.isWater(Math.min(size - 1, cx * region + (i * 2 + 1) * region / 16), Math.min(size - 1, cz * region + (j * 2 + 1) * region / 16))) n++; lf[cz * g0 + cx] = n / 64.0; }
          hives.land = k -> k.x() >= 0 && k.z() >= 0 && k.x() < g0 && k.z() < g0 ? lf[k.z() * g0 + k.x()] : 0; }
        BigViz.images(T, dir);
        var d = Population.Rules.DEFAULT;
        var rules = new Population.Rules(region, d.safeRadius(), d.ramp(), d.hardMax(), d.emptyChance(), d.step(), d.maturity(), d.birthInterval(),
            d.birthChance(), d.envDeath(), d.expeditionInterval(), d.expeditionChance(), d.speed(), d.resistanceHalfLife());
        var pop = new Population(seed, rules, 0);
        var simTerrain = new VirtualSim.Terrain();
        var world = new VirtualWorld(simTerrain);
        var territory = new Territory(false);
        Random pr = new Random(seed * 31 + 7);
        double px = size / 2.0, pz = size / 2.0, heading = pr.nextDouble() * 6.28;
        for (int r = 4; r < size / 2 && T.isWater((int) px, (int) pz); r += 4) { px = size / 2.0 + pr.nextInt(2 * r + 1) - r; pz = size / 2.0 + pr.nextInt(2 * r + 1) - r; }
        if (player.equals("corner")) { px = 128; pz = 128; }
        else if (!player.equals("walk") && !player.equals("still")) throw new IllegalArgumentException("--player " + player);
        boolean walk = player.equals("walk");
        final int BUDGET = budget;
        RS = region; GRID = Math.max(1, size / region);
        firstOcc = new long[GRID * GRID]; Arrays.fill(firstOcc, -1);
        StringBuilder bandCsv = new StringBuilder("tick,band,occupied,echoes,births,deaths,departs,arrivals,expand,meanLag,maxLag\n");
        StringBuilder expCsv = new StringBuilder("tick,occupied,newlyOccupied,emptied,meanPopCap,travellers,meanTravelDist,completedMoves,frontier\n");
        boolean[] prevOcc = new boolean[GRID * GRID];
        double[] lastMean = new double[3]; long[] lastMax = new long[3]; int[] lastOcc = new int[3], lastEch = new int[3];
        long t50 = -1, t90 = -1; int expandTotal = 0, lastOccAll = 0, lastFrontier = 0;
        int births = 0, deaths = 0, departs = 0, arrivals = 0, hunts = 0, failed = 0, sightings = 0;
        Map<String, Integer> sig = new TreeMap<>();
        for (var s : Signal.values()) sig.put(s.name(), 0);
        StringBuilder csv = new StringBuilder("tick,cells,liveCells,total,travelling,virtual,lag,births,deaths,departs,arrivals,failed,hunts,sightings,ms");
        for (var k : sig.keySet()) csv.append(',').append(k);
        csv.append('\n');
        StringBuilder snaps = new StringBuilder("[");
        List<int[]> winSights = new ArrayList<>(), winHunts = new ArrayList<>();
        Map<Population.Key, Sight> lastSight = new HashMap<>();
        BitSet recorded = new BitSet(); int lastChunk = -1;
        final int grid = Math.max(1, size / region);
        List<String> frames = new ArrayList<>(); List<int[]> fSights = new ArrayList<>(), fSigs = new ArrayList<>(); List<Territory.HuntOrder> active = new ArrayList<>();
        final Signal[] sigVals = Signal.values();
        long t0 = System.nanoTime(), peak = 0; int exceptions = 0;
        final double R = region;
        CX = px; CZ = pz;
        if (seedAll) {
            int[] c = apply(pop.around(size / 2.0, size / 2.0, size * .75, 0), world, pop, R);
            births += c[0]; deaths += c[1]; departs += c[2]; arrivals += c[3]; failed += c[4];
        }
        markOcc(pop, 0);
        hives.update(pop, List.of(), 0, hr);
        for (long tick = 1; tick <= ticks; tick++) {
            if (walk) {
                if (tick % 200 == 0) heading += (pr.nextDouble() - .5) * .8;
                double best = Double.NaN;
                for (int i = 0; i < 16 && Double.isNaN(best); i++) {
                    double h = heading + (i == 0 ? 0 : (i % 2 == 1 ? 1 : -1) * ((i + 1) / 2) * .4);
                    double nx = px + Math.cos(h) * .1, nz = pz + Math.sin(h) * .1;
                    if (nx >= 3 && nz >= 3 && nx < size - 3 && nz < size - 3 && !T.isWater((int) nx, (int) nz)) best = h;
                }
                if (!Double.isNaN(best)) heading = best;
                double nx = px + Math.cos(heading) * .1, nz = pz + Math.sin(heading) * .1; // wades when no dry step exists
                if (nx >= 3 && nz >= 3 && nx < size - 3 && nz < size - 3) { px = nx; pz = nz; } else heading += Math.PI / 2;
            }
            CX = px; CZ = pz;
            final double fx = px, fz = pz;
            final long now = tick;
            var cnt = new int[5];
            try {
                if (tick % 20 == 0) {
                    int ch = ((int) fz / 16) * T.chunks + (int) fx / 16;
                    if (ch != lastChunk) { // "loaded" = within 160 blocks of the player; the mod fills cost only from loaded chunks
                        lastChunk = ch;
                        int c0x = Math.max(0, ((int) fx - 160) / 16), c1x = Math.min(T.chunks - 1, ((int) fx + 160) / 16), c0z = Math.max(0, ((int) fz - 160) / 16), c1z = Math.min(T.chunks - 1, ((int) fz + 160) / 16);
                        for (int cz = c0z; cz <= c1z; cz++) for (int cx = c0x; cx <= c1x; cx++) {
                            double ccx = cx * 16 + 8, ccz = cz * 16 + 8;
                            if (Math.hypot(ccx - fx, ccz - fz) <= 160 && !recorded.get(cz * T.chunks + cx)) { recorded.set(cz * T.chunks + cx); simTerrain.record(DIM, ccx, ccz, T.cost(cx, cz)); }
                        }
                    }
                    var near = world.nearby(DIM, new Vec(fx, 0, fz), SIGHT);
                    if (!near.isEmpty()) {
                        Map<UUID, Population.Key> home = new HashMap<>();
                        for (var c : pop.cells()) for (var m : c.members()) home.put(m.id(), c.key());
                        Vec pe = new Vec(fx, T.surfaceY((int) fx, (int) fz) + 1 + 1.62, fz);
                        for (var e : near) {
                            var key = home.get(e.id()); if (key == null) continue;
                            double ex = e.pos().x(), ez = e.pos().z();
                            Vec ee = new Vec(ex, T.surfaceY((int) ex, (int) ez) + 1 + 1.6, ez);
                            if (ee.dist(pe) > SIGHT || !T.losClear(ee, pe)) continue;
                            lastSight.put(key, new Sight(e.id(), now, new Vec(fx, pe.y() - 1.62, fz)));
                            sightings++;
                            if (winSights.size() < 60) winSights.add(new int[]{(int) ex, (int) ez, (int) now});
                            if (fSights.size() < 40) fSights.add(new int[]{(int) ex, (int) ez});
                        }
                    }
                }
                if (tick % 100 == 1) add(cnt, apply(pop.around(fx, fz, 384, now), world, pop, R));
                if (tick % 1200 == 0) {
                    var pk = pop.keyAt(fx, fz);
                    var adv = pop.advance(now, k -> k.equals(pk), 4);
                    add(cnt, apply(adv, world, pop, R));
                    Population.Key seenCell = null; long newest = -1;
                    for (var s : lastSight.values()) if (now - s.tick() < 1200 && s.tick() > newest) { newest = s.tick(); seenCell = pop.keyAt(s.pos().x(), s.pos().z()); }
                    for (var c : pop.cells()) {
                        boolean echoNear = false;
                        for (var m : c.members()) { var v = world.get(m.id()); if (v != null && Math.hypot(v.pos().x() - fx, v.pos().z() - fz) <= 160) { echoNear = true; break; } }
                        territory.observe(c.key(), seenCell, echoNear, now);
                    }
                    List<Population.Event> events = new ArrayList<>();
                    var src = new Territory.Source() {
                        @Override public Territory.Sighting target(Population.Key k) {
                            var s = lastSight.get(k);
                            return s != null && now - s.tick() < 1200 ? new Territory.Sighting(PLAYER, s.pos(), 20) : null;
                        }
                        @Override public List<Territory.Known> members(Population.Key k) {
                            var cell = pop.cell(k); List<Territory.Known> r = new ArrayList<>();
                            if (cell != null) for (var m : cell.members()) { var v = world.get(m.id()); if (v != null) r.add(new Territory.Known(m.id(), v.pos(), v.health() / 20.0)); }
                            return r;
                        }
                    };
                    var step = territory.step(pop, now, k -> pop.cell(k) == null ? 0 : Math.min(1, pop.resistance(pop.cell(k), now) / 4), events, src);
                    for (var is : step.issued()) {
                        var cell = pop.cell(is.region());
                        if (cell != null) for (var m : cell.members()) world.objective(m.id(), is.objective());
                    }
                    for (var h : step.hunts()) {
                        for (var id : h.participants()) world.objective(id, new Explore.Objective("hunt", h.rally(), .9, h.expiry()));
                        winHunts.add(new int[]{(int) h.rally().x(), (int) h.rally().z(), (int) now});
                    }
                    hunts += step.hunts().size();
                    active.addAll(step.hunts());
                    for (var o : step.out()) fSigs.add(new int[]{o.signal().ordinal(), o.fromTerritory() == null ? -1 : cellId(o.fromTerritory(), grid), o.toTerritory() == null ? -1 : cellId(o.toTerritory(), grid)});
                    for (var o : step.out()) sig.merge(o.signal().name(), 1, Integer::sum);
                    for (var o : step.out()) if (o.signal() == Signal.EXPAND && o.fromTerritory() != null) { bandExp[bandOf(o.fromTerritory())]++; expandTotal++; }
                    add(cnt, apply(events, world, pop, R));
                    List<Population.Event> allEv = new ArrayList<>(adv); allEv.addAll(events);
                    for (var id : hives.update(pop, allEv, now, hr)) world.kill(id);
                    add(cnt, apply(hives.drain(), world, pop, R));
                }
                world.tick(now, List.of(new VirtualWorld.Viewer(DIM, new Vec(fx, 64, fz))), BUDGET);
                if (tick % 100 == 0) {
                    int oc = markOcc(pop, now);
                    if (t50 < 0 && oc * 2 >= GRID * GRID) t50 = now;
                    if (t90 < 0 && oc * 10 >= GRID * GRID * 9) t90 = now;
                }
            } catch (Throwable e) {
                if (exceptions++ < 3) { System.err.println("EXC at tick " + tick); e.printStackTrace(); }
                if (exceptions > 50) break;
            }
            if (tick % 100 == 0) {
                active.removeIf(h -> h.expiry() <= now);
                frames.add(frame(now, px, pz, pop, world, active, fSights, fSigs, grid));
                fSights.clear(); fSigs.clear();
            }
            births += cnt[0]; deaths += cnt[1]; departs += cnt[2]; arrivals += cnt[3]; failed += cnt[4];
            if (tick % 1200 == 0) {
                double[] lagSum = new double[3]; int[] lagN = new int[3]; long[] lagMax = new long[3]; int[] occ = new int[3], ech = new int[3];
                boolean[] oc = new boolean[GRID * GRID]; int occAll = 0, newly = 0, emptied = 0, front = 0; double pc = 0;
                for (var c : pop.cells()) {
                    int id = cellId(c.key(), GRID); int b = bandOf(c.key());
                    if (c.size() > 0) { occ[b]++; oc[id] = true; occAll++; pc += c.capacity() > 0 ? c.size() / (double) c.capacity() : 0; }
                    for (var m : c.members()) {
                        var v = world.get(m.id()); if (v == null) continue;
                        long lg = Math.max(0, now - v.lastSimTick());
                        ech[b]++; lagSum[b] += lg; lagN[b]++; lagMax[b] = Math.max(lagMax[b], lg);
                    }
                }
                for (int i = 0; i < oc.length; i++) { if (oc[i] && !prevOcc[i]) newly++; if (!oc[i] && prevOcc[i]) emptied++; }
                int[][] nb = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
                for (int z = 0; z < GRID; z++) for (int xx = 0; xx < GRID; xx++) {
                    if (!oc[z * GRID + xx]) continue;
                    for (var d2 : nb) { int nx2 = xx + d2[0], nz2 = z + d2[1]; if (nx2 >= 0 && nz2 >= 0 && nx2 < GRID && nz2 < GRID && !oc[nz2 * GRID + nx2]) { front++; break; } }
                }
                prevOcc = oc;
                for (int b = 0; b < 3; b++) {
                    double ml = lagN[b] == 0 ? 0 : lagSum[b] / lagN[b];
                    bandCsv.append(tick).append(',').append(BAND[b]).append(',').append(occ[b]).append(',').append(ech[b]).append(',').append(bandEv[0][b]).append(',').append(bandEv[1][b]).append(',')
                        .append(bandEv[2][b]).append(',').append(bandEv[3][b]).append(',').append(bandExp[b]).append(',').append(String.format(Locale.ROOT, "%.1f", ml)).append(',').append(lagMax[b]).append('\n');
                    lastMean[b] = ml; lastMax[b] = lagMax[b]; lastOcc[b] = occ[b]; lastEch[b] = ech[b];
                    for (var r : bandEv) r[b] = 0;
                    bandExp[b] = 0;
                }
                expCsv.append(tick).append(',').append(occAll).append(',').append(newly).append(',').append(emptied).append(',').append(String.format(Locale.ROOT, "%.3f", occAll == 0 ? 0 : pc / occAll)).append(',')
                    .append(pop.travelling().stream().mapToInt(g -> g.members().size()).sum()).append(',').append(String.format(Locale.ROOT, "%.1f", moveN == 0 ? 0 : moveSum / moveN)).append(',').append(moveN).append(',').append(front).append('\n');
                lastOccAll = occAll; lastFrontier = front;
            }
            if (tick % 1200 == 0) {
                long live = pop.cells().stream().filter(c -> c.size() > 0).count();
                csv.append(tick).append(',').append(pop.cells().size()).append(',').append(live).append(',').append(pop.total()).append(',')
                    .append(pop.travelling().size()).append(',').append(world.size()).append(',').append(world.lag(now)).append(',')
                    .append(births).append(',').append(deaths).append(',').append(departs).append(',').append(arrivals).append(',').append(failed).append(',')
                    .append(hunts).append(',').append(sightings).append(',').append((System.nanoTime() - t0) / 1_000_000);
                for (var v : sig.values()) csv.append(',').append(v);
                csv.append('\n');
                Runtime rt = Runtime.getRuntime(); peak = Math.max(peak, rt.totalMemory() - rt.freeMemory());
            }
            if (tick % 6000 == 0) {
                if (snaps.length() > 1) snaps.append(',');
                snaps.append("{\"t\":").append(tick).append(",\"px\":").append((int) fx).append(",\"pz\":").append((int) fz).append(",\"age\":").append(Arrays.toString(firstOcc).replace(" ", "")).append(",\"c\":[");
                boolean first = true;
                for (var c : pop.cells()) {
                    if (!first) snaps.append(',');
                    first = false;
                    snaps.append('[').append(c.key().x()).append(',').append(c.key().z()).append(',').append(c.size()).append(',').append(c.capacity()).append(']');
                }
                snaps.append("],\"s\":").append(pairs(winSights)).append(",\"h\":").append(pairs(winHunts)).append('}');
                winSights.clear(); winHunts.clear();
            }
        }
        snaps.append("]");
        double wall = (System.nanoTime() - t0) / 1e9;
        hives.write(dir, ticks);
        System.out.println(hives.summary(ticks));
        Files.writeString(dir.resolve("timeline.csv"), csv);
        Files.writeString(dir.resolve("snapshots.json"), snaps);
        Files.writeString(dir.resolve("bands.csv"), bandCsv);
        Files.writeString(dir.resolve("expansion.csv"), expCsv);
        int step = 1; long bytes = 0; for (var f : frames) bytes += f.length() + 1;
        if (bytes > 60_000_000L) step = 2;
        StringBuilder fj = new StringBuilder("const SIG=[");
        for (int i = 0; i < sigVals.length; i++) fj.append(i > 0 ? "," : "").append('"').append(sigVals[i].name()).append('"');
        fj.append("];const FSTEP=").append(100 * step).append(";const FR=[");
        for (int i = 0, n = 0; i < frames.size(); i += step, n++) { if (n > 0) fj.append(",\n"); fj.append(frames.get(i)); }
        fj.append("];\n");
        Files.writeString(dir.resolve("frames.js"), fj);
        Files.writeString(dir.resolve("map.html"), BigViz.html(label + (seedAll ? " (dishonest overview mode)" : ""), size, region, SIGHT));
        System.out.printf("BANDS occ=%s echoes=%s meanLag=%s maxLag=%s occupiedAll=%d frontier=%d expand=%d t50=%d t90=%d budget=%d%n", Arrays.toString(lastOcc), Arrays.toString(lastEch),
            Arrays.toString(Arrays.stream(lastMean).mapToLong(Math::round).toArray()), Arrays.toString(lastMax), lastOccAll, lastFrontier, expandTotal, t50, t90, BUDGET);
        System.out.printf("RESULT %s wall=%.1fs ticks/s=%.0f peakHeapMB=%d cells=%d total=%d travelling=%d virtual=%d lag=%d births=%d deaths=%d departs=%d arrivals=%d sightings=%d hunts=%d exceptions=%d signals=%s out=%s%n",
            label, wall, ticks / wall, peak >> 20, pop.cells().size(), pop.total(), pop.travelling().size(), world.size(), world.lag(ticks),
            births, deaths, departs, arrivals, sightings, hunts, exceptions, sig, dir.toAbsolutePath());
    }

    static final String[] BAND = {"near", "mid", "far"};
    static int RS = 256, GRID = 8; static double CX, CZ;
    static long[] firstOcc = new long[0];
    static final int[][] bandEv = new int[4][3]; static final int[] bandExp = new int[3];
    static final Map<UUID, Double> moveDist = new HashMap<>(); static double moveSum; static int moveN;

    static int bandOf(Population.Key k) {
        double d = Math.hypot((k.x() + .5) * RS - CX, (k.z() + .5) * RS - CZ);
        return d < 256 ? 0 : d <= 768 ? 1 : 2;
    }

    /** Records first-occupied tick per cell; returns occupied cell count. */
    static int markOcc(Population pop, long now) {
        int n = 0;
        for (var c : pop.cells()) if (c.size() > 0) { int id = cellId(c.key(), GRID); if (id >= 0 && id < firstOcc.length) { n++; if (firstOcc[id] < 0) firstOcc[id] = now; } }
        return n;
    }

    static int cellId(Population.Key k, int grid) { return k.z() * grid + k.x(); }

    static String frame(long t, double px, double pz, Population pop, VirtualWorld world, List<Territory.HuntOrder> active, List<int[]> sights, List<int[]> sigs, int grid) {
        StringBuilder b = new StringBuilder("[").append(t).append(',').append((int) px).append(',').append((int) pz).append(",[");
        boolean first = true;
        int[] cells = new int[grid * grid * 2]; Arrays.fill(cells, -1);
        for (var c : pop.cells()) {
            int id = cellId(c.key(), grid);
            if (id >= 0 && id < grid * grid) { cells[id * 2] = c.size(); cells[id * 2 + 1] = c.capacity(); }
            for (var m : c.members()) {
                var v = world.get(m.id()); if (v == null) continue;
                int act = 0;
                var o = v.objective();
                if (o != null && o.expiry() > t) act = switch (o.kind()) { case "hunt", "cutoff" -> 3; case "expand", "migrate", "recolonise", "expedition", "reinforce" -> 2; default -> 1; };
                else if (o != null) act = 1;
                if (!first) b.append(','); first = false;
                b.append(Math.max(0, Math.min(T.size - 1, (int) v.pos().x()))).append(',').append(Math.max(0, Math.min(T.size - 1, (int) v.pos().z()))).append(',').append(id).append(',').append(act);
            }
        }
        b.append("],").append(flat(sights)).append(",[");
        first = true;
        for (var h : active) { if (!first) b.append(','); first = false; b.append(cellId(h.region(), grid)).append(',').append((int) h.rally().x()).append(',').append((int) h.rally().z()).append(',').append(h.participants().size()).append(',').append(h.expiry()); }
        b.append("],").append(flat(sigs)).append(",[");
        for (int i = 0; i < cells.length; i++) b.append(i > 0 ? "," : "").append(cells[i]);
        b.append("],[");
        for (int i = 0; i < firstOcc.length; i++) b.append(i > 0 ? "," : "").append(firstOcc[i]);
        return b.append("]]").toString();
    }

    static String flat(List<int[]> l) {
        StringBuilder b = new StringBuilder("[");
        boolean first = true;
        for (var p : l) for (int v : p) { if (!first) b.append(','); first = false; b.append(v); }
        return b.append(']').toString();
    }

    static String pairs(List<int[]> l) {
        StringBuilder b = new StringBuilder("[");
        for (int i = 0; i < l.size(); i++) { if (i > 0) b.append(','); var p = l.get(i); b.append('[').append(p[0]).append(',').append(p[1]).append(',').append(p[2]).append(']'); }
        return b.append(']').toString();
    }

    static void add(int[] t, int[] c) { for (int i = 0; i < t.length; i++) t[i] += c[i]; }

    /** Mirrors Ecology.apply; returns births, deaths, departs, arrivals, failed. */
    static int[] apply(List<Population.Event> events, VirtualWorld world, Population pop, double size) {
        int[] c = new int[5];
        for (var e : events) switch (e.what()) {
            case SEEDED -> world.add(fresh(e.id(), e.region(), size));
            case BIRTH -> { world.add(fresh(e.id(), e.region(), size)); c[0]++; bandEv[0][bandOf(e.region())]++; }
            case DEATH -> { world.kill(e.id()); c[1]++; bandEv[1][bandOf(e.region())]++; }
            case FAILED -> { world.kill(e.id()); c[4]++; }
            case DEPART -> {
                c[2]++; bandEv[2][bandOf(e.region())]++;
                pop.travelling().stream().filter(g -> g.members().stream().anyMatch(m -> m.id().equals(e.id()))).findFirst().ifPresent(g -> {
                    moveDist.put(e.id(), Math.hypot(g.to().x() - g.from().x(), g.to().z() - g.from().z()) * size);
                    world.objective(e.id(), new Explore.Objective(g.why(), new Vec((g.to().x() + .5) * size, 64, (g.to().z() + .5) * size), .8, g.arrives() + Territory.OBJECTIVE_TTL)); });
            }
            case ARRIVE -> { c[3]++; bandEv[3][bandOf(e.region())]++; Double md = moveDist.remove(e.id()); if (md != null) { moveSum += md; moveN++; } }
        }
        return c;
    }

    /** Spawns on a land column of the region (up to 12 tries), standing on the surface. */
    static Virtual fresh(UUID id, Population.Key region, double size) {
        var r = new Random(id.getMostSignificantBits() ^ id.getLeastSignificantBits());
        double x = 0, z = 0;
        for (int i = 0; i < 12; i++) {
            x = Math.min(T.size - 1, (region.x() + r.nextDouble()) * size); z = Math.min(T.size - 1, (region.z() + r.nextDouble()) * size);
            if (!T.isWater((int) x, (int) z)) break;
        }
        return Virtual.fresh(id, DIM, new Vec(x, T.surfaceY((int) x, (int) z) + 1, z), 0);
    }
}
