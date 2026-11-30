package lastnative.arena;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import lastnative.echo.Population;
import lastnative.echo.Population.Key;
import lastnative.echo.Population.What;

/** Number-only hive/clan/war layer on top of Population. Every occupied cell belongs to one clan; main hive sets capacity; clans claim free land first, fight only winnable wars, empires drift apart. */
final class Hives {
    record Params(double warRate, double oddsMin, double hiveBonus, double hiveValue, double threatWeight, double lossCost, double flank, double capture,
                  double claimMin, double claimSize, double garrison, double landMin, double adjW, double distW, double rndW,
                  double capBase, double capPerLevel, double perCell, double d0, double outBase, double outMax,
                  double maxLevel, double xpBase, double xpExp, double xpRate, double shatterDrop,
                  double upkeepRate, double splitBase, double cutSplit) {
        static final Params DEFAULT = new Params(.15, 1.3, 1, .3, .5, .15, .5, 1.6,
            2, 2, 2, .15, .5, .3, .2,
            4, 3, 1.5, 3, 4, 7,
            6, 600, 1.1, 1, 2,
            .01, .002, .3);
        Params with(Map<String, Double> o) throws Exception {
            var rc = Params.class.getRecordComponents(); Object[] v = new Object[rc.length]; Set<String> names = new HashSet<>();
            for (int i = 0; i < rc.length; i++) { names.add(rc[i].getName()); v[i] = o.getOrDefault(rc[i].getName(), (Double) rc[i].getAccessor().invoke(this)); }
            for (var k : o.keySet()) if (!names.contains(k)) throw new IllegalArgumentException("--hive." + k);
            return (Params) Params.class.getDeclaredConstructors()[0].newInstance(v);
        }
    }

    static final class Clan {
        final int id, colour; Key main; int level = 1, parent; double xp; final Set<Key> outposts = new LinkedHashSet<>();
        Clan(int id, Key main, int parent) { this.id = id; this.main = main; this.parent = parent; this.colour = rgb(id); }
    }
    static int rgb(int id) { // golden-angle hue
        double h = (id * 137.508) % 360 / 60, s = .7, l = .55, c = (1 - Math.abs(2 * l - 1)) * s, x = c * (1 - Math.abs(h % 2 - 1)), m = l - c / 2, r, g, b;
        switch ((int) h) { case 0 -> { r = c; g = x; b = 0; } case 1 -> { r = x; g = c; b = 0; } case 2 -> { r = 0; g = c; b = x; } case 3 -> { r = 0; g = x; b = c; } case 4 -> { r = x; g = 0; b = c; } default -> { r = c; g = 0; b = x; } }
        return ((int) ((r + m) * 255) << 16) | ((int) ((g + m) * 255) << 8) | (int) ((b + m) * 255);
    }
    static final Comparator<Key> ORD = Comparator.comparingInt(Key::z).thenComparingInt(Key::x);
    static final int[][] N4 = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    final Params p; final int grid, maxL;
    final Map<Integer, Clan> clans = new LinkedHashMap<>(); final Map<Key, Integer> own = new HashMap<>(); final Map<Integer, Integer> colours = new LinkedHashMap<>();
    final Map<UUID, Key> from = new HashMap<>(); final Map<UUID, String> why = new HashMap<>(); final List<UUID> killed = new ArrayList<>();
    final List<Population.Event> out = new ArrayList<>();
    /** Terrain value of a cell in 0..1 (land share); set by BigMap. */
    java.util.function.ToDoubleFunction<Key> land = k -> 1;
    int nextId = 1; long now;
    int wars, captures, shatters, splits, levelups, claims, weak, attWins, upkeep;
    int totWars, totCaptures, totShatters, totSplits, totLevelups, totClaims, totWeak, totAttWins, totUpkeep;
    final StringBuilder csv = new StringBuilder(), snaps = new StringBuilder(), evs = new StringBuilder(), log = new StringBuilder();
    final List<Integer> totals = new ArrayList<>(); double lastMean, lastShare, lastEmpty, lastTop3; int lastMax, lastClans, lastLargest;

    Hives(Params p, int grid) {
        this.p = p; this.grid = grid; this.maxL = (int) p.maxLevel();
        csv.append("tick,clans,largestCells,largestEchoes,largestShare,meanLevel,maxLevel");
        for (int l = 1; l <= maxL; l++) csv.append(",L").append(l);
        csv.append(",wars,captures,shatters,splits,levelups,totalEchoes,occupiedCells,emptyShare,claims,weakWars,attWinRate,upkeepDeaths,top1Share,top3Share\n");
    }

    /** Population.capacityOverride: 0 = not owned, use the default. Main: base + level + diminishing per-cell bonus; outpost: base + adjacent own cells (capped). */
    int cap(Key k) {
        Integer o = own.get(k); if (o == null) return 0;
        Clan c = clans.get(o); if (c == null) return 0;
        if (c.main.equals(k)) {
            double w = 0; for (Key q : c.outposts) w += dist(c, q) > p.d0() ? .5 : 1;
            return (int) Math.round(p.capBase() + p.capPerLevel() * c.level + p.perCell() * w);
        }
        return (int) Math.min(p.outMax(), p.outBase() + adjOwn(k, c.id));
    }
    double dist(Clan c, Key k) { return Math.hypot(k.x() - c.main.x(), k.z() - c.main.z()); }
    int adjOwn(Key k, int clan) { int n = 0; for (var d : N4) if (Integer.valueOf(clan).equals(own.get(new Key(k.x() + d[0], k.z() + d[1])))) n++; return n; }
    /** Events of Population.send calls made by the hive layer; the caller must apply them to the world (DEPART objectives). */
    List<Population.Event> drain() { var r = List.copyOf(out); out.clear(); return r; }
    double need(int level) { return p.xpBase() * Math.pow(level - 1, p.xpExp()); }

    /** Call after pop.advance + territory step with all their events. Returns ids killed (caller must kill the virtual records) and fills drain(). */
    List<UUID> update(Population pop, List<Population.Event> ev, long now, Random rng) {
        killed.clear(); this.now = now;
        for (var e : ev) if (e.what() == What.DEPART) from.put(e.id(), e.region());
        for (var g : pop.travelling()) for (var m : g.members()) { why.put(m.id(), g.why()); from.putIfAbsent(m.id(), g.from()); }
        for (var e : ev) switch (e.what()) {
            case ARRIVE -> arrive(pop, e);
            case DEATH, FAILED -> { from.remove(e.id()); why.remove(e.id()); }
            default -> { }
        }
        sync(pop);
        if (now > 0) grow(pop);
        if (now > 0) turns(pop, rng);
        sync(pop);
        if (now > 0) upkeep(pop, rng);
        sync(pop);
        if (now > 0) splits(pop, rng);
        snapshot();
        if (now > 0) sample(pop);
        return List.copyOf(killed);
    }

    int size(Population pop, Key k) { var c = pop.cell(k); return c == null ? 0 : c.size(); }
    boolean empty(Population pop, Key k) { return size(pop, k) == 0; }

    Clan newClan(Key k, int parent, int level) {
        Clan c = new Clan(nextId++, k, parent); c.level = level; c.xp = need(level);
        clans.put(c.id, c); own.put(k, c.id); colours.put(c.id, c.colour); return c;
    }
    void outpost(Clan c, Key k) { c.outposts.add(k); own.put(k, c.id); }

    void arrive(Population pop, Population.Event e) {
        Key to = e.region(), fr = from.remove(e.id()); String w = why.remove(e.id());
        if (own.containsKey(to) || empty(pop, to)) return;
        Integer fc = fr == null ? null : own.get(fr);
        if (fc != null && clans.containsKey(fc) && !"found".equals(w) && !"expedition".equals(w)) outpost(clans.get(fc), to); else newClan(to, 0, 1);
    }

    /** Emptied cells lose ownership (a main hive shatters, its cell becomes free land); occupied unowned cells found new clans. */
    void sync(Population pop) {
        for (Clan c : new ArrayList<>(clans.values())) {
            if (!clans.containsKey(c.id)) continue;
            for (Key k : new ArrayList<>(c.outposts)) if (empty(pop, k)) { c.outposts.remove(k); own.remove(k); }
            if (empty(pop, c.main)) shatter(c, c.main, "emptied");
        }
        List<Key> fresh = new ArrayList<>();
        for (var c : pop.cells()) if (c.size() > 0 && !own.containsKey(c.key())) fresh.add(c.key());
        fresh.sort(ORD);
        for (Key k : fresh) newClan(k, 0, 1);
    }

    void shatter(Clan c, Key at, String reason) {
        own.remove(c.main); clans.remove(c.id);
        List<Key> os = new ArrayList<>(c.outposts); os.sort(ORD);
        int lvl = Math.max(1, c.level - (int) p.shatterDrop());
        for (Key k : os) newClan(k, c.id, lvl);
        shatters++; totShatters++;
        event("SHATTER", at, at, "clan " + c.id + " lvl " + c.level + " " + reason + " -> " + os.size() + " clans (lvl " + lvl + ")");
    }

    int members(Population pop, Clan c) { int n = size(pop, c.main); for (Key k : c.outposts) n += size(pop, k); return n; }

    void grow(Population pop) {
        for (Clan c : new ArrayList<>(clans.values())) {
            c.xp += members(pop, c) * p.xpRate();
            while (c.level < maxL && c.xp >= need(c.level + 1)) { c.level++; levelups++; totLevelups++; event("LEVELUP", c.main, c.main, "clan " + c.id + " -> lvl " + c.level); }
        }
    }

    boolean isFree(Population pop, Key t) {
        if (!Population.inWorld.test(t) || own.containsKey(t) || land.applyAsDouble(t) < p.landMin()) return false;
        var c = pop.cell(t); return c == null || (c.size() == 0 && c.reserved() == 0);
    }

    /** Per clan per 1200 ticks: claim the best free adjacent cell if a border cell has spare Echoes, else maybe attack (only if no free land, or the prize beats it by 1.5x). */
    void turns(Population pop, Random rng) {
        List<Clan> cl = new ArrayList<>(clans.values()); Collections.shuffle(cl, rng);
        for (Clan c : cl) {
            if (!clans.containsKey(c.id) || empty(pop, c.main)) continue;
            List<Key> mine = new ArrayList<>(c.outposts); mine.add(c.main); mine.sort(ORD);
            Set<Key> seen = new HashSet<>(); Key bt = null, bs = null; double bv = -1e9, anyFree = Double.NEGATIVE_INFINITY;
            for (Key k : mine) for (var d : N4) {
                Key t = new Key(k.x() + d[0], k.z() + d[1]);
                if (!seen.add(t) || !isFree(pop, t)) continue;
                double v = land.applyAsDouble(t) + p.adjW() * adjOwn(t, c.id) - p.distW() * dist(c, t) + p.rndW() * rng.nextDouble();
                anyFree = Math.max(anyFree, v);
                Key src = null; int sp = 0;
                for (var d2 : N4) {
                    Key s2 = new Key(t.x() + d2[0], t.z() + d2[1]); int spare = size(pop, s2) - (int) p.garrison();
                    if (Integer.valueOf(c.id).equals(own.get(s2)) && spare >= p.claimMin() && spare > sp) { src = s2; sp = spare; }
                }
                if (src != null && v > bv) { bv = v; bt = t; bs = src; }
            }
            if (bt != null) {
                var g = pop.send(bs, bt, (int) p.claimSize(), now, "expand", out);
                if (g != null) {
                    for (var m : g.members()) { from.put(m.id(), bs); why.put(m.id(), "expand"); }
                    claims++; totClaims++;
                    event("CLAIM", bs, bt, "c" + c.id + " claims " + bt.x() + "," + bt.z() + " from " + bs.x() + "," + bs.z() + " (" + g.members().size() + ")");
                    continue;
                }
            }
            war(pop, c, anyFree, rng);
        }
    }

    /** Cell size plus flank-weighted sizes of the clan's 4-neighbour cells. */
    double local(Population pop, Key k, int clan) {
        double s = size(pop, k);
        for (var d : N4) { Key o = new Key(k.x() + d[0], k.z() + d[1]); if (Integer.valueOf(clan).equals(own.get(o))) s += p.flank() * size(pop, o); }
        return s;
    }

    void war(Population pop, Clan ac, double claimV, Random rng) {
        double bu = 0, bMy = 0, bTh = 0; Key ba = null, bd = null; Clan bdc = null;
        List<Key> mine = new ArrayList<>(ac.outposts); mine.add(ac.main); mine.sort(ORD);
        int myE = Math.max(1, members(pop, ac));
        for (Key a : mine) {
            int sa = size(pop, a); if (sa == 0) continue;
            for (var d : N4) {
                Key t = new Key(a.x() + d[0], a.z() + d[1]); Integer oi = own.get(t); Clan dc = oi == null ? null : clans.get(oi);
                if (dc == null || dc == ac || size(pop, t) == 0) continue;
                boolean dm = dc.main.equals(t);
                double my = local(pop, a, ac.id), th = local(pop, t, dc.id) + (dm ? p.hiveBonus() * dc.level : 0);
                if (my < p.oddsMin() * th) continue;
                double val = land.applyAsDouble(t);
                if (claimV > Double.NEGATIVE_INFINITY && val <= claimV * 1.5) continue;
                double u = val + (dm ? dc.level * p.hiveValue() : 0) + p.threatWeight() * members(pop, dc) / (double) myE - p.lossCost() * .3 * sa;
                if (u > bu) { bu = u; ba = a; bd = t; bdc = dc; bMy = my; bTh = th; }
            }
        }
        if (ba == null || rng.nextDouble() >= p.warRate()) return;
        var att = pop.cell(ba); var def = pop.cell(bd);
        double sa = bMy * (.6 + .8 * rng.nextDouble()), sd = bTh * (.6 + .8 * rng.nextDouble());
        boolean attWon = sa > sd;
        wars++; totWars++; if (bMy < bTh) { weak++; totWeak++; } if (attWon) { attWins++; totAttWins++; }
        double winLoss = .1 + .3 * rng.nextDouble(), loseLoss = .3 + .4 * rng.nextDouble();
        int la = lose(pop, attWon ? winLoss : loseLoss, att, rng), ld = lose(pop, attWon ? loseLoss : winLoss, def, rng);
        event("WAR", ba, bd, String.format(Locale.ROOT, "c%d@%d,%d (%.1f) vs c%d@%d,%d (%.1f) %s wins, lost %d/%d", ac.id, ba.x(), ba.z(), sa, bdc.id, bd.x(), bd.z(), sd, attWon ? "attacker" : "defender", la, ld));
        if (attWon && (def.size() == 0 || sa > p.capture() * sd)) {
            captures++; totCaptures++;
            boolean wasMain = bdc.main.equals(bd);
            if (wasMain) shatter(bdc, bd, "destroyed by c" + ac.id); else { bdc.outposts.remove(bd); own.remove(bd); }
            if (def.size() > 0 && clans.containsKey(ac.id)) outpost(ac, bd);
            event("CAPTURE", ba, bd, "c" + ac.id + " captures " + bd.x() + "," + bd.z() + " from c" + bdc.id + (wasMain ? " (main hive)" : "") + (def.size() == 0 ? " (emptied, free)" : ""));
        }
    }

    int lose(Population pop, double frac, Population.Cell c, Random rng) {
        int n = (int) Math.round(frac * c.size());
        List<UUID> ids = new ArrayList<>(); for (var m : c.members()) ids.add(m.id());
        Collections.shuffle(ids, rng);
        int done = 0;
        for (int i = 0; i < n && i < ids.size(); i++) if (pop.die(ids.get(i), now)) { killed.add(ids.get(i)); done++; }
        return done;
    }

    /** Far, weakly connected outposts starve: chance d*upkeepRate*(cells/10) of losing an Echo per minute unless 2+ own neighbours. */
    void upkeep(Population pop, Random rng) {
        for (Clan c : new ArrayList<>(clans.values())) {
            if (!clans.containsKey(c.id)) continue;
            double scale = (1 + c.outposts.size()) / 10.0;
            List<Key> os = new ArrayList<>(c.outposts); os.sort(ORD);
            for (Key k : os) {
                if (adjOwn(k, c.id) >= 2 || rng.nextDouble() >= dist(c, k) * p.upkeepRate() * scale) continue;
                var cell = pop.cell(k); if (cell == null || cell.size() == 0) continue;
                var id = cell.members().get(rng.nextInt(cell.size())).id();
                if (pop.die(id, now)) { killed.add(id); upkeep++; totUpkeep++; }
            }
        }
    }

    /** Far outposts of big empires break away with their farther connected outposts (new clan, kin of the parent); cut-off outposts break away fast. */
    void splits(Population pop, Random rng) {
        for (Clan c : new ArrayList<>(clans.values())) {
            if (!clans.containsKey(c.id) || c.outposts.isEmpty()) continue;
            List<Key> os = new ArrayList<>(c.outposts); os.sort(ORD);
            for (Key k : os) {
                if (!c.outposts.contains(k)) continue;
                Set<Key> all = new HashSet<>(c.outposts); all.add(c.main);
                Set<Key> reach = flood(all, c.main); boolean cut = !reach.contains(k);
                double chance = cut ? p.cutSplit() : p.splitBase() * dist(c, k) * Math.pow((1 + c.outposts.size()) / 8.0, 1.5);
                if (rng.nextDouble() >= chance) continue;
                Set<Key> sset = new HashSet<>();
                for (Key q : c.outposts) if (cut ? !reach.contains(q) : dist(c, q) > dist(c, k)) sset.add(q);
                sset.add(k);
                Set<Key> comp = flood(sset, k);
                for (Key q : comp) { c.outposts.remove(q); own.remove(q); }
                Clan n = newClan(k, c.id, 1);
                for (Key q : comp) if (!q.equals(k)) outpost(n, q);
                splits++; totSplits++;
                event("SPLIT", k, k, "clan " + c.id + " outpost " + k.x() + "," + k.z() + " -> new clan " + n.id + " (+" + (comp.size() - 1) + " outposts)" + (cut ? " [cut off]" : ""));
            }
        }
    }

    Set<Key> flood(Set<Key> within, Key start) {
        Set<Key> seen = new HashSet<>(); Deque<Key> q = new ArrayDeque<>(); seen.add(start); q.add(start);
        while (!q.isEmpty()) {
            Key k = q.poll();
            for (var d : N4) { Key o = new Key(k.x() + d[0], k.z() + d[1]); if (within.contains(o) && seen.add(o)) q.add(o); }
        }
        return seen;
    }

    void event(String type, Key a, Key b, String text) {
        if (evs.length() > 0) evs.append(",\n");
        evs.append('[').append(now).append(",\"").append(type).append("\",").append(a.x()).append(',').append(a.z()).append(',').append(b.x()).append(',').append(b.z()).append(",\"").append(text.replace("\"", "'")).append("\"]");
        log.append(now).append(' ').append(type).append(' ').append(text).append('\n');
    }

    void snapshot() {
        int[] clan = new int[grid * grid], code = new int[grid * grid]; Arrays.fill(clan, -1);
        for (var e : own.entrySet()) {
            int id = e.getKey().z() * grid + e.getKey().x(); Clan c = clans.get(e.getValue());
            if (id < 0 || id >= clan.length || c == null) continue;
            clan[id] = c.id; code[id] = c.main.equals(e.getKey()) ? c.level : -c.level;
        }
        if (snaps.length() > 0) snaps.append(",\n");
        snaps.append('[').append(now).append(',').append(Arrays.toString(clan).replace(" ", "")).append(',').append(Arrays.toString(code).replace(" ", "")).append(']');
    }

    void sample(Population pop) {
        int[] hist = new int[maxL + 1]; double sum = 0; int mx = 0, bigCells = 0, bigEch = 0, occ = 0;
        for (var c : pop.cells()) if (c.size() > 0) occ++;
        boolean any = false; List<Integer> ech = new ArrayList<>();
        for (Clan c : clans.values()) {
            hist[c.level]++; sum += c.level; mx = Math.max(mx, c.level);
            int cells = 1 + c.outposts.size(), e = members(pop, c); ech.add(e);
            if (!any || cells > bigCells || (cells == bigCells && e > bigEch)) { any = true; bigCells = cells; bigEch = e; }
        }
        ech.sort(Comparator.reverseOrder());
        int total = pop.total(), t1 = ech.isEmpty() ? 0 : ech.get(0), t3 = 0; for (int i = 0; i < Math.min(3, ech.size()); i++) t3 += ech.get(i);
        double top1 = total == 0 ? 0 : t1 / (double) total, top3 = total == 0 ? 0 : t3 / (double) total, empt = 1 - occ / (double) (grid * grid);
        lastClans = clans.size(); lastMax = mx; lastMean = clans.isEmpty() ? 0 : sum / clans.size(); lastShare = top1; lastTop3 = top3; lastEmpty = empt; lastLargest = bigCells;
        totals.add(total);
        csv.append(now).append(',').append(clans.size()).append(',').append(bigCells).append(',').append(bigEch).append(',').append(String.format(Locale.ROOT, "%.3f", top1)).append(',')
            .append(String.format(Locale.ROOT, "%.2f", lastMean)).append(',').append(mx);
        for (int l = 1; l <= maxL; l++) csv.append(',').append(hist[l]);
        csv.append(',').append(wars).append(',').append(captures).append(',').append(shatters).append(',').append(splits).append(',').append(levelups).append(',').append(total).append(',').append(occ)
            .append(',').append(String.format(Locale.ROOT, "%.3f", empt)).append(',').append(claims).append(',').append(weak).append(',').append(String.format(Locale.ROOT, "%.2f", wars == 0 ? 0 : attWins / (double) wars))
            .append(',').append(upkeep).append(',').append(String.format(Locale.ROOT, "%.3f", top1)).append(',').append(String.format(Locale.ROOT, "%.3f", top3)).append('\n');
        wars = captures = shatters = splits = levelups = claims = weak = attWins = upkeep = 0;
    }

    String summary(long ticks) {
        double h = ticks / 72000.0; int n = totals.size();
        int mn = Integer.MAX_VALUE, mx = 0; for (int t : totals) { mn = Math.min(mn, t); mx = Math.max(mx, t); }
        return String.format(Locale.ROOT, "HIVES clans=%d largestCells=%d largestShare=%.3f top3Share=%.3f emptyShare=%.3f maxLevel=%d meanLevel=%.2f perHour wars=%.1f captures=%.1f shatters=%.1f splits=%.1f levelups=%.1f claims=%.1f upkeepDeaths=%.1f weakWars=%d attackerWinRate=%.2f total start=%d mid=%d end=%d min=%d max=%d clansEver=%d",
            lastClans, lastLargest, lastShare, lastTop3, lastEmpty, lastMax, lastMean, totWars / h, totCaptures / h, totShatters / h, totSplits / h, totLevelups / h, totClaims / h, totUpkeep / h, totWeak, totWars == 0 ? 0 : totAttWins / (double) totWars,
            n > 0 ? totals.get(0) : 0, n > 0 ? totals.get(n / 2) : 0, n > 0 ? totals.get(n - 1) : 0, n > 0 ? mn : 0, mx, nextId - 1);
    }

    void write(Path dir, long ticks) throws IOException {
        Files.writeString(dir.resolve("hives.csv"), csv);
        StringBuilder c = new StringBuilder("const CL={");
        boolean f = true;
        for (var e : colours.entrySet()) { if (!f) c.append(','); f = false; c.append(e.getKey()).append(":\"#").append(String.format("%06x", e.getValue())).append('"'); }
        Files.writeString(dir.resolve("hives.js"), c + "};\nconst HV=[" + snaps + "];\nconst HEV=[" + evs + "];\n");
        Files.writeString(dir.resolve("hives_events.log"), log);
        Files.writeString(dir.resolve("hives_summary.txt"), summary(ticks) + "\n");
    }
}
