package lastnative.goap;

import lastnative.core.Api.*;
import lastnative.core.Config;
import lastnative.goap.Actions.Forecast;
import lastnative.goap.Actions.Spot;
import lastnative.nav.Nav;
import playerpredictor.FloodSpace;
import java.util.*;

/** Bounded candidate generation: current cell, keep target, room openings (FloodSpace) and rings. No special places. */
public final class Spatial {
    private Spatial() {}

    /** 28 (was 40): every spot is up to three moves the advice must price each think, and pricing was most of the 8 ms planning budget. */
    static final int MAX_SPOTS = 28, TOP = 3, ANGLES = 6, OPENINGS = 6;

    public static List<Spot> spots(WorldView w, Config c, HuntPlanner.Query q) { return spots(w, c, q, new Memory()); }

    public static List<Spot> spots(WorldView w, Config c, HuntPlanner.Query q, Memory m) { return spots(w, c, q, m, new FloodSpace.Memory(), null); }

    /** keep = the target being walked to (first candidate), fm = the brain's flood memory. */
    public static List<Spot> spots(WorldView w, Config c, HuntPlanner.Query q, Memory m, FloodSpace.Memory fm, Vec keep) {
        return spots(w, c, q, m, fm, keep, Tune.DEFAULT);
    }

    public static List<Spot> spots(WorldView w, Config c, HuntPlanner.Query q, Memory m, FloodSpace.Memory fm, Vec keep, Tune tune) {
        LinkedHashSet<Vec> cells = new LinkedHashSet<>();
        if (keep != null) add(cells, w, keep);
        List<Forecast> top = q.forecasts().stream().limit(TOP).toList();
        if (!top.isEmpty()) openings(w, fm, top.get(0)).forEach(o -> add(cells, w, o));
        for (int a = 0; a < ANGLES; a++) add(cells, w, around(q.from(), 6, a)); // the near ring before the forecast rings: MAX_SPOTS never cuts the cover at hand
        for (double r : new double[] {3, 7}) for (int a = 0; a < ANGLES; a++) for (Forecast f : top) add(cells, w, around(f.pos(), r, a));
        for (int a = 0; a < ANGLES; a++) add(cells, w, around(q.from(), 14, a));
        Vec prey = q.sit().prey();
        if ((q.sit().above() || q.sit().ambush() || q.sit().follow()) && prey != null) {
            // ground under a player who is high up, around the place they vanished into, or a ring out from a player out of reach
            Vec base = q.sit().above() ? new Vec(prey.x(), q.from().y(), prey.z()) : prey;
            double r = tune.get(q.sit().above() ? "shadowDist" : q.sit().ambush() ? "ambushDist" : "followDist");
            LinkedHashSet<Vec> first = new LinkedHashSet<>();
            if (keep != null) add(first, w, keep);
            for (int a = 0; a < ANGLES; a++) add(first, w, around(base, r, a));
            first.addAll(cells);
            cells.clear();
            cells.addAll(first);
        }
        if (q.sit().pursue() && prey != null) add(cells, w, prey); // underground: the place the player was last seen
        cells.removeAll(q.banned());
        List<Spot> out = new ArrayList<>(List.of(spot(w, c, q.from(), q)));
        for (Vec p : cells) if (out.size() < MAX_SPOTS) out.add(spot(w, c, p, q));
        out.replaceAll(s -> marked(s, m, q));
        return out;
    }

    /**
     * Memory: a spot near where the creature was noticed is not hidden; a due look-back adds exposure to any unhidden spot;
     * a spot on the clearly best approach side of the last sighting gets slightly less exposure.
     */
    static Spot marked(Spot s, Memory m, HuntPlanner.Query q) {
        boolean risky = m.risky(s.pos()), due = m.checkDue();
        boolean favoured = q.eye() != null && q.look() != null && m.favoured(q.eye(), q.look(), s.pos());
        if (!risky && !(due && !s.concealed()) && !favoured) return s;
        boolean hidden = s.concealed() && !risky;
        double add = (risky ? Memory.EXPOSURE : 0) + (due && !hidden ? Memory.EXPOSURE : 0) - (favoured ? Memory.FAVOUR : 0);
        return new Spot(s.pos(), hidden, Math.max(0, Math.min(1, s.exposure() + add)), s.sight(), s.fresh());
    }

    static Vec around(Vec c, double r, int a) {
        double t = a * 2 * Math.PI / ANGLES + r;
        return new Vec(c.x() + Math.cos(t) * r, c.y(), c.z() + Math.sin(t) * r);
    }

    /** Snaps to a standing cell a few blocks up or down; anything else is dropped. */
    static void add(Set<Vec> cells, WorldView w, Vec p) {
        for (int dy : new int[] {0, 1, -1, 2, -2, 3, -3})
            if (Nav.walkable(w, p.bx(), p.by() + dy, p.bz(), Mode.WALK.cells())) { cells.add(Vec.cell(p.bx(), p.by() + dy, p.bz())); return; }
    }

    static Spot spot(WorldView w, Config c, Vec p, HuntPlanner.Query q) {
        boolean fresh = q.visited().stream().noneMatch(v -> v.dist(p) < 10);
        if (q.eye() == null) return new Spot(p, false, 0, false, fresh);
        boolean clear = w.clear(q.eye(), p.add(0, 1.6, 0));
        double facing = (q.look().norm().dot(p.sub(q.eye()).norm()) + 1) / 2, near = Math.max(0, 1 - q.eye().dist(p) / c.sightRange);
        return new Spot(p, !clear, Math.min(1, clear ? near * (.3 + .7 * facing) : .05 * near), clear, fresh);
    }

    /** True when any part of a body standing at p can be seen from eye: feet, middle, head and both sides of the hitbox. */
    public static boolean seen(WorldView w, Vec eye, Vec p) {
        double dx = p.x() - eye.x(), dz = p.z() - eye.z(), len = Math.hypot(dx, dz);
        double sx = len < 1e-6 ? .3 : -dz / len * .3, sz = len < 1e-6 ? 0 : dx / len * .3; // half the 0.6 hitbox, across the line of sight
        Vec[] parts = {p.add(0, .1, 0), p.add(0, .9, 0), p.add(0, 1.6, 0), p.add(sx, .9, sz), p.add(-sx, .9, -sz)};
        for (Vec v : parts) if (w.clear(eye, v)) return true;
        return false;
    }

    static Vec along(Vec a, Vec b, double t) { return new Vec(a.x() + (b.x() - a.x()) * t, a.y() + (b.y() - a.y()) * t, a.z() + (b.z() - a.z()) * t); }

    /** The flood scan's view of the world, as the mod gives it to FloodSpace. */
    public static FloodSpace.World flood(WorldView w) {
        return new FloodSpace.World() {
            public boolean loaded(int x, int z) { return w.loaded(x, z); }
            public long coverRevision() { return w.coverRevision(); }
            public int sky(int x, int y, int z) { return w.sky(x, y, z); }
            public boolean solid(int x, int y, int z) { return w.solid(x, y, z); }
            public boolean liquid(int x, int y, int z) { return w.liquid(x, y, z); }
            public boolean climbable(int x, int y, int z) { return w.climbable(x, y, z); }
            public int door(int x, int y, int z) { return w.door(x, y, z); }
            public boolean glass(int x, int y, int z) { return w.glass(x, y, z); }
            public double breakSeconds(int x, int y, int z) { return w.breakSeconds(x, y, z); }
        };
    }

    /** Last openings per brain flood memory: reused while the forecast stays in the same coarse region, the world revision is unchanged and under CACHE_TICKS have passed. */
    private record Cached(int rx, int ry, int rz, long rev, long tick, List<Vec> out) {}
    private static final Map<FloodSpace.Memory, Cached> CACHE = Collections.synchronizedMap(new WeakHashMap<>());
    static final int CACHE_TICKS = 100;

    static List<Vec> openings(WorldView w, FloodSpace.Memory fm, Forecast at) {
        int rx = (int) Math.floor(at.pos().x()) >> 3, ry = (int) Math.floor(at.pos().y()) >> 2, rz = (int) Math.floor(at.pos().z()) >> 3; long rev = w.coverRevision();
        Cached c = CACHE.get(fm);
        if (c != null && c.rx() == rx && c.ry() == ry && c.rz() == rz && c.rev() == rev && at.tick() - c.tick() >= 0 && at.tick() - c.tick() < CACHE_TICKS) return c.out();
        var scan = FloodSpace.observe(fm, flood(w), new FloodSpace.Vec(at.pos().x(), at.pos().y(), at.pos().z()), at.tick(), List.of(), 0);
        List<Vec> out = scan.openings().stream().limit(OPENINGS).map(o -> new Vec(o.pos().x(), o.pos().y(), o.pos().z())).toList();
        CACHE.put(fm, new Cached(rx, ry, rz, rev, at.tick(), out));
        return out;
    }
}
