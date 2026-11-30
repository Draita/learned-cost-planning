package lastnative.echo;

import lastnative.core.Api.Vec;
import java.util.*;

/**
 * Coarse route for long journeys (spec 4.7): A* over 64-block nodes, detouring blocked columns from the known terrain only.
 * Own code (~50 lines): JGraphT would add a dependency for one search. Output is waypoints the virtual Echo walks, so
 * progress is the plan list and persists with the record. Never teleports, never loads chunks.
 */
public final class Route {
    private Route() {}
    public static final double NODE = 64;
    static final int MAX_NODES = 20000;

    private record Open(double f, long node) {}

    /** True when the straight segment crosses no known blocked column (sampled every 8 blocks). */
    public static boolean clear(VirtualSim.Terrain terrain, String dim, Vec from, Vec to) {
        double len = Math.hypot(to.x() - from.x(), to.z() - from.z());
        int n = (int) Math.ceil(len / 8);
        for (int i = 0; i <= n; i++) {
            double f = n == 0 ? 0 : i / (double) n;
            Float c = terrain.cost(dim, from.x() + (to.x() - from.x()) * f, from.z() + (to.z() - from.z()) * f);
            if (c != null && c < 0) return false;
        }
        return true;
    }

    /** Waypoints after from up to and including to (nodes at block centres, then the exact goal), or null when blocked or over budget. */
    public static List<Vec> plan(VirtualSim.Terrain terrain, String dim, Vec from, Vec to) {
        long start = node(from.x(), from.z()), goal = node(to.x(), to.z());
        Map<Long, Double> g = new HashMap<>();
        Map<Long, Long> parent = new HashMap<>();
        PriorityQueue<Open> open = new PriorityQueue<>(Comparator.comparingDouble(Open::f));
        g.put(start, 0.0);
        open.add(new Open(h(start, goal), start));
        int expanded = 0;
        while (!open.isEmpty() && expanded++ < MAX_NODES) {
            long cur = open.poll().node();
            if (cur == goal) return path(parent, cur, start, to);
            double gc = g.get(cur);
            int ci = (int) (cur >> 32), cj = (int) cur;
            for (int di = -1; di <= 1; di++) for (int dj = -1; dj <= 1; dj++) {
                if (di == 0 && dj == 0) continue;
                long nx = pack(ci + di, cj + dj);
                double cx = centre(ci), cz = centre(cj);
                double nxc = centre(ci + di), nzc = centre(cj + dj);
                Float here = terrain.cost(dim, nxc, nzc);
                if (!clear(terrain, dim, new Vec(cx, 0, cz), new Vec(nxc, 0, nzc))) continue; // detour around blocked columns
                double step = Math.hypot(di, dj) * NODE * (here == null ? VirtualSim.UNKNOWN_COST : Math.max(1, here));
                double ng = gc + step;
                if (ng < g.getOrDefault(nx, Double.MAX_VALUE)) {
                    g.put(nx, ng);
                    parent.put(nx, cur);
                    open.add(new Open(ng + h(nx, goal), nx));
                }
            }
        }
        return null;
    }

    private static List<Vec> path(Map<Long, Long> parent, long end, long start, Vec to) {
        Deque<Long> nodes = new ArrayDeque<>();
        for (long n = end; n != start; n = parent.get(n)) nodes.addFirst(n);
        List<Vec> out = new ArrayList<>();
        for (long n : nodes) out.add(new Vec(centre((int) (n >> 32)), to.y(), centre((int) n)));
        out.add(to);
        return out;
    }

    static long node(double x, double z) { return pack((int) Math.floor(x / NODE), (int) Math.floor(z / NODE)); }
    static long pack(int i, int j) { return ((long) i << 32) | (j & 0xffffffffL); }
    static double centre(int i) { return (i + .5) * NODE; }
    static double h(long a, long b) {
        int ai = (int) (a >> 32), aj = (int) a, bi = (int) (b >> 32), bj = (int) b;
        return Math.hypot(ai - bi, aj - bj) * NODE;
    }
}
