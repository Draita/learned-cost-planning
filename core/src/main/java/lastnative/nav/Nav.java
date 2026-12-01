package lastnative.nav;

import static lastnative.core.Api.clamp;
import lastnative.core.Api.*;
import lastnative.core.Config;
import java.util.*;

/** Bounded concealment-aware navigation over block cells. Cell (x,y,z) = feet cell; body occupies y..y+cells-1. */
public final class Nav {
    private Nav() {}

    private static final Mode[] STAND = { Mode.WALK, Mode.RUN, Mode.SNEAK }, LOW = { Mode.CRAWL, Mode.HURRIED_CRAWL }, UP = { Mode.CLIMB_SLOW, Mode.CLIMB_FAST };
    private static final int[][] DIRS = { {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1} };

    public static boolean fits(WorldView w, int x, int y, int z, int cells) {
        for (int i = 0; i < cells; i++) if (w.solid(x, y + i, z)) return false;
        return true;
    }
    public static boolean walkable(WorldView w, int x, int y, int z, int cells) { return w.solid(x, y - 1, z) && fits(w, x, y, z, cells); }

    private static boolean wallAdj(WorldView w, int x, int y, int z) {
        for (int i = 0; i < 4; i++) { // const: 4 orthogonal neighbours
            int nx = x + DIRS[i][0], nz = z + DIRS[i][1];
            if (w.solid(nx, y, nz) || w.solid(nx, y + 1, nz)) return true;
        }
        return false;
    }

    private static boolean ledge(WorldView w, int x, int y, int z, int n) {
        for (int i = 0; i < 4; i++) { // const: orthogonal wall faces
            int nx = x + DIRS[i][0], nz = z + DIRS[i][1];
            if (w.traversable(nx, nz) && walkable(w, nx, y, nz, n) && !bad(w, nx, y, nz) && !w.liquid(nx, y, nz)) return true;
        }
        return false;
    }

    public static boolean climbContact(WorldView w, int x, int y, int z, int n) {
        return w.traversable(x, z) && fits(w, x, y, z, n) && !bad(w, x, y, z) && !w.liquid(x, y, z)
            && (wallAdj(w, x, y, z) || w.solid(x, y - 1, z) || ledge(w, x, y, z, n));
    }
    /** A body shut in a pocket (under 48 reachable cells, e.g. inside a canopy): the breakable block in reach on the pocket's edge nearest `to`, else null. */
    public static Vec digOut(WorldView w, Config c, Vec pos, Vec to) {
        if (c.echoBreakRate <= 0) return null;
        ArrayDeque<int[]> q = new ArrayDeque<>(); Set<Long> seen = new HashSet<>(); q.add(new int[] {pos.bx(), pos.by(), pos.bz()}); seen.add(key(pos.bx(), pos.by(), pos.bz()));
        while (!q.isEmpty() && seen.size() < 48) { // const: a pocket, not a room
            int[] a = q.poll();
            for (Mode[] ms : new Mode[][] { STAND, LOW, UP }) expand(w, a[0], a[1], a[2], ms[0].cells(), ms == UP, 1, (x, y, z) -> { if (seen.add(key(x, y, z))) q.add(new int[] {x, y, z}); });
        }
        if (seen.size() >= 48) return null;
        for (int dy = 0; dy < STAND[0].cells(); dy++) { // the body's own column first: a head in the leaves fits nowhere, so nothing else is reachable
            int y = pos.by() + dy; double s = w.breakSeconds(pos.bx(), y, pos.bz());
            if (w.solid(pos.bx(), y, pos.bz()) && s > 0 && s / c.echoBreakRate <= c.breakMax) return Vec.cell(pos.bx(), y, pos.bz());
        }
        Vec eye = pos.add(0, 1.6, 0), best = null; double bd = Double.MAX_VALUE; int r = (int) Math.ceil(c.reach);
        for (int x = pos.bx() - r; x <= pos.bx() + r; x++) for (int y = pos.by() - 1; y <= pos.by() + 3; y++) for (int z = pos.bz() - r; z <= pos.bz() + r; z++) {
            double s = w.breakSeconds(x, y, z); Vec v = Vec.cell(x, y, z);
            if (!w.solid(x, y, z) || s <= 0 || s / c.echoBreakRate > c.breakMax || eye.dist(v.add(0, .5, 0)) > c.reach + 1) continue;
            boolean edge = false;
            for (int i = 0; i < 4 && !edge; i++) for (int dy = -2; dy <= 0 && !edge; dy++) edge = seen.contains(key(x + DIRS[i][0], y + dy, z + DIRS[i][1])); // const: orthogonal, body height
            if (!edge) continue;
            double d = (to == null ? -v.dist(pos) : v.dist(to)) + (y - pos.by()) * .1;
            if (d < bd) { bd = d; best = v; }
        }
        return best;
    }
    private static boolean bad(WorldView w, int x, int y, int z) { return w.hazard(x, y, z) || w.hazard(x, y - 1, z); }
    static long key(int x, int y, int z) { return ((long) (x & 0x1FFFFF) << 42) | ((long) (z & 0x1FFFFF) << 21) | (y & 0x1FFFFF); } // const: 21 bit packed cell coordinates
    private static double d3(int ax, int ay, int az, int bx, int by, int bz) {
        return Math.sqrt((double) (ax - bx) * (ax - bx) + (ay - by) * (ay - by) + (double) (az - bz) * (az - bz));
    }

    interface Sink { void move(int x, int y, int z); }

    /** Neighbour cells for an n-cell body, including vertical wall steps and climbing onto a supported ledge. */
    static void expand(WorldView w, int x, int y, int z, int n, boolean climb, int drop, Sink s) {
        if (!fits(w, x, y, z, n)) return;
        if (climb) {
            boolean besideWall = wallAdj(w, x, y, z);
            if (besideWall && fits(w, x, y + 1, z, n) && (wallAdj(w, x, y + 1, z) || ledge(w, x, y + 1, z, n)))
                s.move(x, y + 1, z);
            if ((besideWall || ledge(w, x, y, z, n)) && fits(w, x, y - 1, z, n)
                    && (wallAdj(w, x, y - 1, z) || w.solid(x, y - 2, z))) s.move(x, y - 1, z);
            if (!w.solid(x, y - 1, z)) for (int i = 0; i < 4; i++) { // const: climb onto ledge
                int nx = x + DIRS[i][0], nz = z + DIRS[i][1];
                if (w.traversable(nx, nz) && walkable(w, nx, y, nz, n) && !bad(w, nx, y, nz) && !w.liquid(nx, y, nz)) s.move(nx, y, nz);
            }
            else for (int i = 0; i < 4; i++) { // const: lower itself over an edge onto the wall below
                int nx = x + DIRS[i][0], nz = z + DIRS[i][1];
                if (!w.solid(nx, y - 1, nz) && !w.solid(nx, y - 2, nz) && climbContact(w, nx, y, nz, n)) s.move(nx, y, nz);
            }
            return;
        }
        if (!w.solid(x, y - 1, z) && !w.liquid(x, y, z) && (wallAdj(w, x, y, z) || ledge(w, x, y, z, n))) return; // a swimmer beside the bank still swims on
        for (int[] d : DIRS) {
            int nx = x + d[0], nz = z + d[1];
            boolean diag = d[0] != 0 && d[1] != 0;
            if (w.solid(nx, y, nz)) { // step up onto it
                if (w.solid(x, y + n, z) || !walkable(w, nx, y + 1, nz, n)) continue;
                if (diag && (!fits(w, x + d[0], y + 1, z, n) || !fits(w, x, y + 1, z + d[1], n))) continue;
                s.move(nx, y + 1, nz);
                continue;
            }
            if (diag && (!fits(w, x + d[0], y, z, n) || !fits(w, x, y, z + d[1], n))) continue;
            for (int k = 0; k <= drop; k++) {
                if (!fits(w, nx, y - k, nz, n + k)) break;
                if (w.solid(nx, y - k - 1, nz) || w.liquid(nx, y - k, nz)) { s.move(nx, y - k, nz); break; } // water carries the body: a swimmer in a pond is reachable (liquidDanger prices it)
            }
        }
    }

    // ---------------------------------------------------------------- path

    private static final class Ctx {
        final WorldView w; final List<Eye> eyes; final Config c; final double wt, we, wn, wc, u;
        Set<Long> crowd; // columns packmates stand on or are about to walk (key(x, 0, z)); null = none
        @SuppressWarnings("unchecked") final LMap<Double>[] ex = new LMap[3] /* const: cell-count classes 1..3 */, no = new LMap[Mode.values().length]; // const: cell-count classes 1..3
        double e, n, dist, fixed, fall, climbScale = 1; long seq;
        final LMap<Boolean> bare = new LMap<>();
        /** A wall in plain view of a player, wherever they happen to be looking. */
        boolean bare(int x, int y, int z, Mode m) {
            long id = key(x, y, z); Boolean v = bare.get(id);
            if (v == null) {
                Vec mid = Vec.cell(x, y, z).add(0, m.height * .5, 0); // const: body centre
                v = eyes.stream().anyMatch(eye -> eye.pos().dist(mid) < c.sightRange && w.clear(eye.pos(), mid));
                bare.put(id, v);
            }
            return v;
        }
        Ctx(WorldView w, List<Eye> eyes, Config c, double urgency) {
            this.w = w; this.eyes = eyes; this.c = c; u = clamp(urgency);
            wt = c.timeWeightCalm + (c.timeWeightUrgent - c.timeWeightCalm) * u; we = 1 - c.urgentExposureRelief * u; wn = 1 - c.urgentNoiseRelief * u; wc = 1 - c.urgentConfinementRelief * u;
        }
        /** Cheap estimates for search: one body sample, shared by 2x2 columns. Exact values come from Exposure/Acoustics elsewhere. */
        double exposure(int x, int y, int z, Mode m) {
            if (eyes.isEmpty()) return 0;
            int cl = m.cells() - 1; if (ex[cl] == null) ex[cl] = new LMap<>();
            long id = key(x >> 1, y, z >> 1); Double v = ex[cl].get(id);
            if (v == null) { v = Exposure.at(w, Vec.cell(x, y, z), m.height, eyes, c, (int) c.searchExposureSamples); ex[cl].put(id, v); }
            return v;
        }
        double noise(int x, int y, int z, Mode m) {
            if (eyes.isEmpty() || m.silent) return 0;
            int cl = m.ordinal(); if (no[cl] == null) no[cl] = new LMap<>();
            long id = key(x >> 1, y, z >> 1); Double v = no[cl].get(id);
            if (v == null) { v = Acoustics.risk(w, Vec.cell(x, y, z), Acoustics.source(m, c.speed(m), w.loudness(x, y - 1, z), c), eyes, c, false); no[cl].put(id, v); }
            return v;
        }
        double conf(int x, int y, int z) {
            int s = 0;
            for (int i = 0; i < 4; i++) if (w.solid(x + DIRS[i][0], y + 1, z + DIRS[i][1])) s++; // const: 4 orthogonal neighbours
            return s * s / 16.0; // const: squared fraction of the 4 side cells
        }
        /** Mode independent part of a move's cost: distance, danger, confinement. */
        void dest(int sx, int sy, int sz, int dx, int dy, int dz) {
            dist = d3(sx, sy, sz, dx, dy, dz);
            fall = Math.max(0, sy - dy);
            double danger = (w.liquid(dx, dy, dz) ? c.liquidDanger : 0) + (fall > 1 ? c.dropDanger * fall : 0);
            for (int i = 0; i < 4; i++) if (w.hazard(dx + DIRS[i][0], dy, dz + DIRS[i][1])) { danger += c.hazardNearDanger; break; } // const: 4 orthogonal neighbours
            fixed = danger * c.dangerCost + wc * conf(dx, dy, dz) * c.confinementCost * c.confinementStepScale * dist
                + (crowd != null && crowd.contains(key(dx, 0, dz)) ? c.crowdCost * dist : 0); // a packmate's body or its next steps: walking through costs, so routes bend around each other
        }
        /** Cost of the move prepared by dest() in mode m; leaves exposure/noise in e/n. */
        double edge(int dx, int dy, int dz, Mode m) {
            double t = dist / c.speed(m);
            e = exposure(dx, dy, dz, m); n = noise(dx, dy, dz, m);
            return wt * t + we * e * c.exposureCost * Math.max(t, c.exposureMinSeconds) + wn * n * c.noiseCost * dist
                + (fall > 1 && !eyes.isEmpty() ? wn * Acoustics.risk(w, Vec.cell(dx, dy, dz), c.landNoise * w.loudness(dx, dy - 1, dz), eyes, c, false) * c.noiseCost : 0)
                + (1 - u) * c.noise(m) * c.noiseCost * c.noisePrecaution * dist // precaution: loud movement is unattractive even with no known listener
                + (m.climb() && bare(dx, dy, dz, m) ? climbScale * c.climbExposedCost * dist : 0)
                + fixed;
        }
    }

    private static final class Node {
        final int x, y, z; double g, f, e, n; int cnt; Node parent; Mode mode; boolean closed; long seq;
        Node(int x, int y, int z) { this.x = x; this.y = y; this.z = z; }
    }

    public static Path path(WorldView world, Vec from, Vec to, List<Eye> eyes, double urgency, Config c) {
        return path(world, from, to, eyes, urgency, c, 1);
    }

    /** climbScale scales the cost of climbing a wall in plain view (a fleeing creature that must get over a wall takes it anyway). */
    public static Path path(WorldView world, Vec from, Vec to, List<Eye> eyes, double urgency, Config c, double climbScale) {
        return path(world, from, to, eyes, urgency, c, climbScale, c.maxDrop, false, null);
    }

    public static Path huntPath(WorldView world, Vec from, Vec to, List<Eye> eyes, boolean quiet, Config c) { return huntPath(world, from, to, eyes, quiet, c, null); }

    /** crowd: columns from {@link #crowd} that cost navigation.crowdCost per block to cross (packmates and their next steps). */
    public static Path huntPath(WorldView world, Vec from, Vec to, List<Eye> eyes, boolean quiet, Config c, Set<Long> crowd) {
        return path(world, from, to, eyes, quiet ? c.reachCheckUrgency : 1, c, 1, Math.min(c.maxDrop, c.huntMaxDrop), quiet, crowd);
    }

    /** Columns packmates occupy: each body (pos[0]) with its 8 neighbours, and the first `ahead` blocks of the line to where it is going (pos[1], null = standing). */
    public static Set<Long> crowd(List<Vec[]> mates, int ahead) {
        Set<Long> out = new HashSet<>();
        for (Vec[] m : mates) {
            Vec p = m[0];
            for (int dx = -1; dx <= 1; dx++) for (int dz = -1; dz <= 1; dz++) out.add(key(p.bx() + dx, 0, p.bz() + dz));
            if (m[1] == null) continue;
            double hx = m[1].x() - p.x(), hz = m[1].z() - p.z(), hd = Math.hypot(hx, hz);
            for (int i = 1; i <= Math.min(ahead, (int) hd); i++) out.add(key((int) Math.floor(p.x() + hx / hd * i), 0, (int) Math.floor(p.z() + hz / hd * i)));
        }
        return out;
    }

    private static Path path(WorldView world, Vec from, Vec to, List<Eye> eyes, double urgency, Config c,
                             double climbScale, double maxDrop, boolean quiet, Set<Long> crowd) {
        WorldView w = Cached.of(world, from.bx(), from.by(), from.bz(), c);
        Ctx k = new Ctx(w, eyes, c, urgency); k.climbScale = climbScale; k.crowd = crowd == null || crowd.isEmpty() ? null : crowd;
        double hd = Math.hypot(to.x() - from.x(), to.z() - from.z());
        boolean far = hd > c.pathFarRange; // hierarchical: aim at a straight-line subgoal, the best frontier node becomes the partial path
        Vec goal = far ? from.add(to.sub(from).mul(c.pathFarRange / hd)) : to;
        int gx = goal.bx(), gy = goal.by(), gz = goal.bz(), sx = from.bx(), sy = from.by(), sz = from.bz();
        for (int i = 0; i < 2 && w.solid(sx, sy, sz); i++) sy++;
        double hw = c.pathHeuristicWeight, vmax = Math.max(Math.max(c.runSpeed, c.climbFastSpeed), Math.max(c.hurriedCrawlSpeed, c.walkSpeed));
        LMap<Node> all = new LMap<>();
        PriorityQueue<Node> open = new PriorityQueue<>(Comparator.<Node>comparingDouble(a -> a.f).thenComparingLong(a -> a.seq));
        Node start = new Node(sx, sy, sz); start.f = hw * k.wt * d3(sx, sy, sz, gx, gy, gz) / vmax;
        all.put(key(sx, sy, sz), start); open.add(start);
        Node best = start, reached = null; double bestH = start.f;
        int drop = (int) maxDrop; Mode[][] sets = { STAND, LOW, UP }; int[] ns = { STAND[0].cells(), LOW[0].cells(), UP[0].cells() };
        for (int exp = 0, budget = (int) c.pathBudget; !open.isEmpty() && exp < budget; exp++) {
            Node a = open.poll();
            if (a.closed) { exp--; continue; }
            a.closed = true;
            boolean supported = a.mode == null || !a.mode.climb() || w.solid(a.x, a.y - 1, a.z);
            if (supported && a.x == gx && a.z == gz && Math.abs(a.y - gy) <= 1) { reached = a; break; }
            double h = k.wt * d3(a.x, a.y, a.z, gx, gy, gz) / vmax;
            if (supported && (h < bestH - 1e-9 || (Math.abs(h - bestH) <= 1e-9 && a.g < best.g))) { best = a; bestH = h; }
            for (int i = 0; i < 3; i++) { // const: stand, low, climb
                Mode[] ms = sets[i];
                expand(w, a.x, a.y, a.z, ns[i], i == 2, drop, (nx, ny, nz) -> {
                    if (bad(w, nx, ny, nz)) return;
                    Mode bm = null; double bc = Double.MAX_VALUE, be = 0, bn = 0;
                    k.dest(a.x, a.y, a.z, nx, ny, nz);
                    for (Mode m : ms) {
                        if (quiet && !m.silent) continue;
                        double cst = k.edge(nx, ny, nz, m);
                        if (cst < bc) { bc = cst; bm = m; be = k.e; bn = k.n; }
                    }
                    double g2 = a.g + bc; long id = key(nx, ny, nz);
                    Node b = all.get(id);
                    if (b == null) { b = new Node(nx, ny, nz); all.put(id, b); } else if (g2 >= b.g) return;
                    b.g = g2; b.f = g2 + hw * k.wt * d3(nx, ny, nz, gx, gy, gz) / vmax; b.parent = a; b.mode = bm; b.closed = false; b.seq = k.seq++;
                    b.e = a.e + be; b.n = a.n + bn; b.cnt = a.cnt + 1;
                    open.add(b);
                });
            }
        }
        boolean complete = reached != null && !far;
        Node end = reached != null ? reached : best;
        if (end == start) return reached != null ? new Path(List.of(), 0, 0, 0, complete) : Path.EMPTY;
        LinkedList<Step> steps = new LinkedList<>();
        for (Node q = end; q.parent != null; q = q.parent) steps.addFirst(new Step(Vec.cell(q.x, q.y, q.z), q.mode));
        return new Path(List.copyOf(steps), end.g, end.e / end.cnt, end.n / end.cnt, complete);
    }

    /** Per-call memo of solid(): a direct-indexed window around the start (generation stamped, reused per thread), a hash memo outside it. */
    private static final class Cached implements WorldView {
        static final class Win { short[] st; int r = -1, h = -1, gen; }
        static final ThreadLocal<Win> WIN = ThreadLocal.withInitial(Win::new);
        final WorldView w; final Win win = WIN.get(); final int ox, oy, oz, gen, W, D; LMap<Boolean> memo;
        Cached(WorldView w, int x, int y, int z, int r, int h) {
            this.w = w; W = 2 * r + 1; D = 2 * h + 1; ox = x - r; oy = y - h; oz = z - r;
            if (win.r != r || win.h != h) { win.st = new short[W * W * D]; win.r = r; win.h = h; win.gen = 0; }
            if (++win.gen > 32000) { Arrays.fill(win.st, (short) 0); win.gen = 1; } // const: stamp fits a signed short with the solid bit
            gen = win.gen;
        }
        static WorldView of(WorldView w, int x, int y, int z, Config c) { return w instanceof Cached ? w : new Cached(w, x, y, z, (int) c.searchWindowRadius, (int) c.searchWindowHeight); }
        public boolean solid(int x, int y, int z) {
            int dx = x - ox, dy = y - oy, dz = z - oz;
            if (dx >= 0 && dx < W && dz >= 0 && dz < W && dy >= 0 && dy < D) {
                int i = (dx * W + dz) * D + dy; short v = win.st[i];
                if ((v & 0xFFFF) >>> 1 == gen) return (v & 1) != 0;
                boolean b = w.solid(x, y, z); win.st[i] = (short) (gen << 1 | (b ? 1 : 0)); return b;
            }
            if (memo == null) memo = new LMap<>();
            long k = key(x, y, z); Boolean b = memo.get(k);
            if (b == null) { b = w.solid(x, y, z); memo.put(k, b); }
            return b;
        }
        public boolean opaque(int x, int y, int z) { return w.opaque(x, y, z); }
        public boolean visualClear(Vec a, Vec b) { return w.visualClear(a, b); }
        public double breakSeconds(int x, int y, int z) { return w.breakSeconds(x, y, z); }
        public int light(int x, int y, int z) { return w.light(x, y, z); }
        public boolean liquid(int x, int y, int z) { return w.liquid(x, y, z); }
        public boolean hazard(int x, int y, int z) { return w.hazard(x, y, z); }
        public double absorb(int x, int y, int z) { return w.absorb(x, y, z); }
        public double loudness(int x, int y, int z) { return w.loudness(x, y, z); }
        public double ambient(Vec p) { return w.ambient(p); }
    }

    /** Feet cell for a position: a point just inside a block top stands on the cell above that block. */
    public static Vec footCell(WorldView w, Vec p) {
        int x = p.bx(), y = p.by(), z = p.bz();
        if (p.y() > y && w.solid(x, y, z) && !w.solid(x, y + 1, z)) return Vec.cell(x, y + 1, z);
        return Vec.cell(x, y, z);
    }

    /** True when a body at pos has reached path step s. */
    public static boolean reached(Vec pos, Step s, Config c) {
        Vec delta = s.pos().sub(pos);
        if (s.mode().climb()) return Math.hypot(delta.x(), delta.z()) < c.reachClimbH
            && Math.abs(delta.y()) < 1e-4 && pos.bx() == s.pos().bx() && pos.bz() == s.pos().bz(); // const: ledge height precision
        return Math.hypot(delta.x(), delta.z()) < c.reachWalkH && Math.abs(delta.y()) < c.reachWalkV;
    }
}
