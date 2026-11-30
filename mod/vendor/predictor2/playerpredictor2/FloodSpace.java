package playerpredictor2;

import java.util.*;

/** Flood-fill room/exit detection ported from last-native Spatial. Pure logic; world access via World. */
public final class FloodSpace {
    private FloodSpace() {}

    static final int RADIUS = 32, RAYS = 16, ROOM_CELLS = 400, CELLS = 16384, WIDE = 4, MAX_OPENINGS = 8, MAX_DROP = 8, CACHE_TICKS = 100, TRAIL = 40, DROP_HEIGHT = 3, MAX_KNOWN = 32;
    static final double CLIMB_COST = 1.5;
    static final int[][] DIR4 = { { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 } };
    static final String[] COMPASS = { "E", "SE", "S", "SW", "W", "NW", "N", "NE" };

    public record Vec(double x, double y, double z) {
        static Vec cell(int x, int y, int z) { return new Vec(x + .5, y, z + .5); }
        int bx() { return (int) Math.floor(x); }
        int by() { return (int) Math.floor(y); }
        int bz() { return (int) Math.floor(z); }
        double len() { return Math.sqrt(x * x + y * y + z * z); }
        double dist(Vec o) { return new Vec(x - o.x, y - o.y, z - o.z).len(); }
        Vec norm() { double l = len(); return l < 1e-9 ? new Vec(0, 0, 0) : new Vec(x / l, y / l, z / l); }
    }

    /** Minimal world access. Unloaded cells: loaded=false, solid=true. */
    public interface World {
        int COVER = 0, DIRECT = 1, UNKNOWN = 2;
        default boolean loaded(int x, int z) { return true; }
        default long coverRevision() { return 0; }
        default int sky(int x, int y, int z) { return UNKNOWN; }
        boolean solid(int x, int y, int z);
        boolean liquid(int x, int y, int z);
        boolean climbable(int x, int y, int z);
        int door(int x, int y, int z);
        boolean glass(int x, int y, int z);
        double breakSeconds(int x, int y, int z);
    }

    public record Opening(String key, Vec pos, Vec gap, Vec dir, int steps, double cost, List<String> route, List<String> need, int sky, int width, int span) {
        Opening with(List<String> n) { return new Opening(key, pos, gap, dir, steps, cost, route, n, sky, width, span); }
    }
    public record Scan(String kind, double confidence, int visited, int solid, int unexplored, long micros, boolean complete, int sky,
                int wide, List<Opening> openings, Set<Long> cells) {
        boolean covered() { return sky == World.COVER; }
    }
    record Region(String key, String kind, int visits, long lastTick) {}

    public static final class Memory {
        transient Scan scan; transient long scanRev = Long.MIN_VALUE, scanTick = -1;
        Vec entrance, roomOutside; boolean skyVisited = true, wasCovered, entryOneWay;
        String region = "", prevRegion = "", entryKey;
        public String left; // exit the player last left the room by; read once by the predictor
        final TreeMap<String, Region> regions = new TreeMap<>();
        final TreeMap<String, Opening> known = new TreeMap<>();
        final TreeMap<String, Double> transitions = new TreeMap<>(), exitUse = new TreeMap<>();
        double same, leaves;
    }

    private static final class Node {
        final int x, y, z, steps, sky; final double cost; final Node parent; final String mode;
        Node(int x, int y, int z, int steps, double cost, Node parent, String mode, int sky) {
            this.x = x; this.y = y; this.z = z; this.steps = steps; this.cost = cost; this.parent = parent; this.mode = mode; this.sky = sky;
        }
    }

    private static final class Search {
        final World w; final int sx, sy, sz;
        final Map<Long, Node> best = new HashMap<>(), exposed = new HashMap<>();
        final Map<String, Opening> blocked = new LinkedHashMap<>();
        final PriorityQueue<Node> open = new PriorityQueue<>(Comparator.comparingDouble((Node n) -> n.cost));
        boolean outdoor, big;
        Search(World w, int sx, int sy, int sz) { this.w = w; this.sx = sx; this.sy = sy; this.sz = sz; }

        void push(Node n, int tx, int ty, int tz, String mode, double cost) {
            int s = w.sky(tx, ty, tz); long k = id(tx, ty, tz);
            if (s == World.DIRECT && n.sky == World.DIRECT) outdoor = true;
            Node t = new Node(tx, ty, tz, n.steps + 1, n.cost + cost, n, mode, s);
            boolean exposure = n.sky == World.COVER && s == World.DIRECT;
            Node old = exposure ? exposed.get(k) : best.get(k);
            if (exposure) { if (old == null || t.cost < old.cost) exposed.put(k, t); return; }
            if (Math.sqrt(Math.pow(tx - sx, 2) + Math.pow(ty - sy, 2) + Math.pow(tz - sz, 2)) > RADIUS) { big = true; return; }
            if (old == null || t.cost < old.cost) { best.put(k, t); open.add(t); }
        }
    }

    static long id(int x, int y, int z) { return ((long) (x & 0x1FFFFF) << 42) | ((long) (z & 0x1FFFFF) << 21) | (y & 0x1FFFFF); }
    static String gridKey(Vec v) { return (v.bx() >> 2) + "," + (v.by() >> 2) + "," + (v.bz() >> 2); }
    static boolean stuck(World w, int x, int lo, int hi, int z) { for (int k = lo; k <= hi; k++) if (w.solid(x, k, z)) return true; return false; }
    static String skyName(int s) { return s == World.DIRECT ? "direct" : s == World.COVER ? "cover" : "unknown"; }
    static boolean wall(World w, int x, int y, int z) { return w.solid(x, y, z) && w.door(x, y, z) != 3; }
    static double sum(Map<String, Double> m) { return m.values().stream().mapToDouble(Double::doubleValue).sum(); }
    static Vec dir(Vec pos, int sx, int sz) { return new Vec(pos.x() - sx, 0, pos.z() - sz).norm(); }

    public static Scan observe(Memory m, World w, Vec p, long tick, List<Vec> trail, int blocks) {
        int sx = (int) Math.floor(p.x()), sy = (int) Math.floor(p.y()), sz = (int) Math.floor(p.z());
        Scan prev = m.scan;
        boolean reuse = prev != null && m.scanRev == w.coverRevision() && tick - m.scanTick < CACHE_TICKS && prev.cells().contains(id(sx, sy, sz));
        Scan sc = reuse ? prev : scan(w, sx, sy, sz, m.known.values(), blocks);
        if (!reuse) { m.scan = sc; m.scanRev = w.coverRevision(); m.scanTick = tick; }
        String rk = (sx >> 3) + "," + (sy >> 2) + "," + (sz >> 3);
        boolean moved = !rk.equals(m.region);
        if (moved && !m.region.isEmpty()) m.transitions.merge(m.region + ">" + rk, 1d, Double::sum);
        if (moved) { m.prevRegion = m.region; m.region = rk; }
        Region old = m.regions.get(rk);
        m.regions.put(rk, new Region(rk, sc.kind(), (old == null ? 0 : old.visits()) + (moved ? 1 : 0), tick));
        for (Opening o : sc.openings()) if (m.known.containsKey(o.key()) || m.known.size() < MAX_KNOWN) m.known.put(o.key(), o);
        boolean inRoom = enclosed(sc.kind()), wasRoom = prev != null && enclosed(prev.kind());
        if (wasRoom && !inRoom) {
            String out = nearestKey(prev.openings(), p);
            if (out != null) { m.exitUse.merge(out, 1d, Double::sum); m.left = out; if (m.entryKey != null) { m.leaves++; if (out.equals(m.entryKey)) m.same++; } }
            m.entryKey = null;
        }
        if (!inRoom) m.roomOutside = p;
        else if (!wasRoom && m.roomOutside != null) { m.entryKey = nearestKey(sc.openings(), m.roomOutside); m.entryOneWay = m.roomOutside.y() - p.y() > DROP_HEIGHT; }
        if (!sc.covered()) m.skyVisited = true;
        else if (!m.wasCovered && m.skyVisited) { Vec e = entranceFrom(w, trail); if (e != null) { m.entrance = e; m.skyVisited = false; } }
        m.wasCovered = sc.covered();
        return sc;
    }

    static Vec entranceFrom(World w, List<Vec> trail) {
        for (int i = trail.size() - 1; i >= 0 && i >= trail.size() - TRAIL; i--) {
            Vec v = trail.get(i);
            if (w.sky(v.bx(), v.by(), v.bz()) != World.COVER) return i + 1 < trail.size() ? trail.get(i + 1) : null;
        }
        return null;
    }

    static String nearestKey(List<Opening> os, Vec p) { return os.stream().min(Comparator.comparingDouble(o -> o.pos().dist(p))).map(Opening::key).orElse(null); }

    static double leaveSame(Memory m) { return (m.same + 1) / (m.leaves + 2); }

    static double exitPrior(Memory m, String key) {
        if (key.equals(m.entryKey)) return leaveSame(m);
        double t = sum(m.exitUse);
        return t <= 0 ? 0 : m.exitUse.getOrDefault(key, 0d) / t;
    }

    /** Wall rays at body height. Null unless mostly walled; each clear run between two wall hits is a gap. */
    static List<Opening> gaps(World w, int sx, int sy, int sz) {
        Vec[] hit = new Vec[RAYS];
        for (int i = 0; i < RAYS; i++) {
            double a = 2 * Math.PI * i / RAYS, dx = Math.cos(a), dz = Math.sin(a);
            for (double t = .5; t <= RADIUS && hit[i] == null; t += .5) {
                double x = sx + .5 + dx * t, z = sz + .5 + dz * t;
                if (w.solid((int) Math.floor(x), sy + 1, (int) Math.floor(z))) hit[i] = new Vec(x, sy + 1, z);
            }
        }
        if (Arrays.stream(hit).filter(Objects::nonNull).count() < RAYS * 5 / 8) return null;
        Vec from = new Vec(sx, sy, sz);
        List<Opening> gaps = new ArrayList<>();
        for (int i = 0; i < RAYS; i++) {
            int left = (i + RAYS - 1) % RAYS;
            if (hit[i] != null || hit[left] == null) continue;
            int right = i;
            while (hit[right] == null) right = (right + 1) % RAYS;
            Vec a = hit[left], b = hit[right];
            Vec pos = Vec.cell((int) Math.floor((a.x() + b.x()) / 2), sy, (int) Math.floor((a.z() + b.z()) / 2));
            gaps.add(new Opening(gridKey(pos), pos, pos, dir(pos, sx, sz), (int) Math.round(pos.dist(from)), pos.dist(from),
                List.of(), List.of(), World.DIRECT, (int) Math.round(a.dist(b)), 2));
        }
        return gaps;
    }

    static Scan scan(World w, int sx, int sy, int sz, Collection<Opening> known, int blocks) {
        long t0 = System.nanoTime();
        Search s = new Search(w, sx, sy, sz);
        Set<Long> done = new HashSet<>();
        Node start = new Node(sx, sy, sz, 0, 0, null, "", w.sky(sx, sy, sz));
        s.best.put(id(sx, sy, sz), start); s.open.add(start);
        int solid = 0, unexplored = 0; boolean budget = false;
        while (!s.open.isEmpty()) {
            Node n = s.open.poll();
            if (!done.add(id(n.x, n.y, n.z))) continue;
            if (done.size() >= CELLS) { budget = true; break; }
            for (int[] d : DIR4) {
                int tx = n.x + d[0], tz = n.z + d[1];
                if (!w.loaded(tx, tz)) { unexplored++; continue; }
                if (n.sky == World.COVER) blockedOpening(s, n, d, blocks);
                boolean landed = false;
                for (int ty = n.y + 1; ty >= n.y - MAX_DROP; ty--) {
                    if (wall(w, tx, ty, tz)) { if (ty == n.y) solid++; continue; }
                    boolean floor = w.solid(tx, ty - 1, tz), water = w.liquid(tx, ty, tz) || w.liquid(tx, ty - 1, tz);
                    String mode; double cost;
                    if (ty > n.y) {
                        if (!floor || w.solid(n.x, n.y + 2, n.z)) continue;
                        mode = "jump"; cost = 1.5;
                    } else if (ty == n.y) {
                        if (!floor && !water) continue;
                        if (!floor) { mode = "swim"; cost = 2; }
                        else if (wall(w, tx, ty + 1, tz)) { mode = "crawl"; cost = 3; }
                        else { mode = "walk"; cost = 1; }
                    } else {
                        if (landed) break;
                        if (stuck(w, tx, ty + 1, n.y + 1, tz)) break;
                        if (!floor) continue;
                        mode = "fall"; cost = 1 + .25 * (n.y - ty);
                    }
                    if (!mode.equals("fall")) landed = true;
                    s.push(n, tx, ty, tz, mode, cost);
                }
            }
            for (int dy : new int[] { 1, -1 }) {
                int ty = n.y + dy; boolean up = w.climbable(n.x, ty, n.z);
                if ((up || w.climbable(n.x, n.y, n.z)) && !w.solid(n.x, ty, n.z) && (dy < 0 || !w.solid(n.x, n.y + 2, n.z))) s.push(n, n.x, ty, n.z, "climb", CLIMB_COST);
            }
        }
        boolean complete = !budget && unexplored == 0;
        List<Opening> ops = new ArrayList<>(); Set<Long> seen = new HashSet<>();
        for (long k : s.exposed.keySet()) {
            if (!seen.add(k)) continue;
            List<Node> comp = new ArrayList<>(); Deque<Node> q = new ArrayDeque<>(List.of(s.exposed.get(k)));
            while (!q.isEmpty()) {
                Node c = q.poll(); comp.add(c);
                for (int[] d : DIR4) for (int dy = -1; dy <= 1; dy++) {
                    long nk = id(c.x + d[0], c.y + dy, c.z + d[1]);
                    if (s.exposed.containsKey(nk) && seen.add(nk)) q.add(s.exposed.get(nk));
                }
            }
            ops.add(opening(comp, sx, sy, sz, blocks));
        }
        Set<String> have = new HashSet<>(); for (Opening o : ops) have.add(o.key());
        for (Opening b : s.blocked.values()) if (have.add(b.key())) ops.add(b);
        for (Opening k : known) if (!have.contains(k.key()) && shut(w, k.gap())) ops.add(k.with(blockNeed(w, k, sx, sy, sz, blocks)));
        List<Opening> gap = s.outdoor ? gaps(w, sx, sy, sz) : null;
        boolean roofless = gap != null && !gap.isEmpty() && gap.size() <= 2 && unexplored == 0;
        if (roofless) { ops.clear(); ops.addAll(gap); }
        String kind = s.outdoor ? (roofless ? "ROOFLESS" : "OPEN") : ops.size() > MAX_OPENINGS && start.sky != World.COVER ? "OPEN" : unexplored > 0 ? "UNKNOWN"
            : s.big || budget || done.size() > ROOM_CELLS ? "CAVE" : "ROOM";
        return new Scan(kind, done.size() / (done.size() + unexplored + 1.0), done.size(), solid, unexplored,
            (System.nanoTime() - t0) / 1000, complete, start.sky, (int) ops.stream().filter(o -> o.width() > WIDE).count(), ops, done);
    }

    static void blockedOpening(Search s, Node n, int[] d, int blocks) {
        World w = s.w;
        int bx = n.x + d[0], bz = n.z + d[1], ox = bx + d[0], oz = bz + d[1];
        if (!w.solid(bx, n.y, bz) || !(w.glass(bx, n.y, bz) || w.door(bx, n.y, bz) > 0)) return;
        if (w.loaded(ox, oz) && (w.solid(ox, n.y, oz) || w.sky(ox, n.y, oz) == World.COVER)) return;
        Vec pos = Vec.cell(ox, n.y, oz);
        String key = gridKey(pos);
        if (s.blocked.containsKey(key)) return;
        Opening o = new Opening(key, pos, Vec.cell(bx, n.y, bz), dir(pos, s.sx, s.sz), n.steps + 1, n.cost + 1, route(n), List.of(), w.sky(ox, n.y, oz), 1, 1);
        s.blocked.put(key, o.with(blockNeed(w, o, s.sx, s.sy, s.sz, blocks)));
    }

    static Opening opening(List<Node> comp, int sx, int sy, int sz, int blocks) {
        Node b = comp.stream().min(Comparator.comparingDouble(c -> c.cost)).get();
        var X = comp.stream().mapToInt(c -> c.x).summaryStatistics();
        var Y = comp.stream().mapToInt(c -> c.y).summaryStatistics();
        var Z = comp.stream().mapToInt(c -> c.z).summaryStatistics();
        Vec pos = Vec.cell(b.x, b.y, b.z);
        int n = sy - b.y;
        List<String> need = n <= 1 ? List.of() : blocks >= n ? List.of("build-up:" + n) : List.of("build-up:" + n + "-short:" + (n - blocks));
        return new Opening(gridKey(pos), pos, Vec.cell(b.parent.x, b.parent.y, b.parent.z), dir(pos, sx, sz), b.steps, b.cost, route(b), need,
            World.DIRECT, (int) Math.max(X.getMax() - X.getMin(), Z.getMax() - Z.getMin()) + 1, Y.getMax() - Y.getMin() + 1);
    }

    static boolean shut(World w, Vec g) { return w.solid(g.bx(), g.by(), g.bz()) || w.solid(g.bx(), g.by() + 1, g.bz()); }

    static boolean canPlace(World w, int sx, int sy, int sz, boolean hasBlocks) { return hasBlocks && w.solid(sx, sy - 1, sz) && !w.solid(sx, sy + 1, sz) && !w.solid(sx, sy + 2, sz); }

    static boolean stackable(World w, int sx, int sy, int sz, Vec pos, int blocks) {
        int px = pos.bx(), py = pos.by(), pz = pos.bz();
        return canPlace(w, sx, sy, sz, blocks >= py - sy) && w.solid(px, sy - 1, pz) && !stuck(w, px, sy, py + 1, pz);
    }

    static List<String> blockNeed(World w, Opening k, int sx, int sy, int sz, int blocks) {
        List<String> r = new ArrayList<>(); double s = 0; boolean imp = false, glass = false, door = false;
        for (int dy = 0; dy < 2; dy++) {
            int x = k.gap().bx(), y = k.gap().by() + dy, z = k.gap().bz();
            if (w.door(x, y, z) == 1) { door = true; continue; }
            if (!w.solid(x, y, z)) continue;
            glass |= w.glass(x, y, z);
            double b = w.breakSeconds(x, y, z);
            if (b < 0) imp = true; else s += b;
        }
        if (door) r.add("open");
        else if (imp) r.add("impassable");
        else if (glass) r.add(String.format(Locale.ROOT, "break-glass:%.1fs", s));
        else if (s > 0) r.add(String.format(Locale.ROOT, "break:%.1fs", s));
        if (k.pos().by() - sy > 1 && stackable(w, sx, sy, sz, k.pos(), blocks)) r.add("place:" + (k.pos().by() - sy));
        return r;
    }

    static List<String> route(Node n) {
        List<String> all = new ArrayList<>(), r = new ArrayList<>();
        for (Node q = n; q.parent != null; q = q.parent) all.add(q.mode);
        Collections.reverse(all);
        for (String s : all) if (r.isEmpty() || !r.get(r.size() - 1).equals(s)) r.add(s);
        return r;
    }

    public record Exit(String key, Vec pos, double p, List<String> need) {}

    public static List<Exit> ranked(Memory m) {
        return m.scan == null ? List.of() : m.scan.openings().stream().map(o -> new Exit(o.key(), o.pos(), exitPrior(m, o.key()), o.need())).sorted(Comparator.comparingDouble(Exit::p).reversed()).toList();
    }

    public static List<Exit> exits(Memory m) { return m.scan != null && enclosed(m.scan.kind()) ? ranked(m) : List.of(); }
    static boolean enclosed(String kind) { return "ROOM".equals(kind) || "CAVE".equals(kind) || "ROOFLESS".equals(kind); }

    static String compass(Vec d) {
        if (d.len() < 1e-6) return "here";
        double a = (Math.toDegrees(Math.atan2(d.z(), d.x())) + 360) % 360;
        return COMPASS[(int) Math.round(a / 45) % 8];
    }

    static List<String> report(Memory m) {
        List<String> out = new ArrayList<>();
        Scan s = m.scan;
        if (s == null) { out.add("  spatial: unknown (no scan yet)"); return out; }
        out.add(String.format(Locale.ROOT, "  spatial: kind=%s confidence=%.2f visited=%d solidBoundaries=%d unexplored=%d scan=%.1fms complete=%s sky=%s",
            s.kind(), s.confidence(), s.visited(), s.solid(), s.unexplored(), s.micros() / 1000.0, s.complete() ? "yes" : "no", skyName(s.sky())));
        Region cur = m.regions.get(m.region);
        out.add(String.format(Locale.ROOT, "  regions: current=%s kind=%s visits=%d previous=%s remembered=%d routes=%.0f",
            m.region, cur == null ? "-" : cur.kind(), cur == null ? 0 : cur.visits(), m.prevRegion.isEmpty() ? "none" : m.prevRegion, m.regions.size(), sum(m.transitions)));
        out.add("  entrance: " + (m.entrance == null ? "none yet (no sky-to-covered transition seen)" : "exterior " + m.entrance.bx() + "," + m.entrance.by() + "," + m.entrance.bz())
            + " | entry: " + (m.entryKey == null ? "none (unknown)" : "opening " + m.entryKey + (m.entryOneWay ? " one-way (drop, reverse obstructed)" : "")));
        long acc = s.openings().stream().filter(o -> o.need().isEmpty()).count();
        out.add(String.format(Locale.ROOT, "  openings: %d accessible, %d need env change, %d wider than %d, maxWidth=%d, remembered=%d",
            acc, s.openings().size() - acc, s.wide(), WIDE, s.openings().stream().mapToInt(Opening::width).max().orElse(0), m.known.size()));
        for (Opening o : s.openings())
            out.add(String.format(Locale.ROOT, "  opening %s: dist=%d cost=%.1f heading=%s sky=%s size=%dx%d route=%s need=%s exit_%s=%.2f",
                o.key(), o.steps(), o.cost(), compass(o.dir()), skyName(o.sky()), o.width(), o.span(), String.join(",", o.route()),
                o.need().isEmpty() ? "none" : String.join(",", o.need()), o.key().replace(',', '_'), exitPrior(m, o.key())));
        out.add("  ranked: " + (ranked(m).isEmpty() ? "none" : ranked(m).stream().map(e -> String.format(Locale.ROOT, "%s=%.2f", e.key(), e.p())).collect(java.util.stream.Collectors.joining(" "))));
        out.add(String.format(Locale.ROOT, "  rules: sameOpening=%.2f from %.0f leaves, %.0f uses recorded", leaveSame(m), m.leaves, sum(m.exitUse)));
        return out;
    }
}
