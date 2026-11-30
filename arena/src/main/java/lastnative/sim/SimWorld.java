package lastnative.sim;

import com.google.gson.JsonElement;
import lastnative.core.Config;
import lastnative.core.Api.*;
import java.util.*;

/** Sparse bounded voxel world. Ground is implicit: y<=0 is floor material, so feet stand at y=1. Outside bounds is solid. */
public class SimWorld implements WorldView {
    /** Material properties come from scenarios.json. Break times use the combat hardness settings. */
    public enum Mat { AIR, DIRT, STONE, WOOD, GLASS, IRON, OBSIDIAN, UNBREAKABLE, WOOL, LEAVES;
        public boolean solid() { return this != AIR; } // const: air is the only non-solid
    }
    /** Interior box x0,y0,z0,x1,y1,z1 inclusive. */
    public record Box(int x0, int y0, int z0, int x1, int y1, int z1) {
        public boolean has(Vec p) { return p.x() >= x0 && p.x() < x1 + 1 && p.y() >= y0 - 1e-2 && p.y() < y1 + 1 && p.z() >= z0 && p.z() < z1 + 1; }
        public Vec center() { return new Vec((x0 + x1 + 1) / 2.0, y0, (z0 + z1 + 1) / 2.0); } // const: centre of a cell range
    }
    public record Shelter(Box inside, int[] door, Vec bed, Vec chest, Vec entrance) {}
    public record Trap(Box inside, List<int[]> closers, Vec bait) {}

    public final int sx, sy, sz;
    public Mat floor; public int baseLight, darkLight; public double ambient = 0;
    public final Map<Long, Mat> m = new HashMap<>();
    public final List<Thing> things = new ArrayList<>();
    public final List<Landmark> landmarks = new ArrayList<>();
    private final List<Object[]> dark = new ArrayList<>();
    public int unbreakableCount;
    private long coverRevision;
    private int unloadedChunkX = Integer.MIN_VALUE;

    public final SimCfg k; final double[] sec = new double[Mat.values().length], absorb = new double[sec.length], loud = new double[sec.length]; final boolean[] opaque = new boolean[sec.length];
    public SimWorld(SimCfg k, Config c, int sx, int sy, int sz) {
        this.k = k; this.sx = sx; this.sy = sy; this.sz = sz;
        for (Mat m : Mat.values()) {
            String p = "materials." + m.name();
            JsonElement hardness = k.get(p + ".hardness");
            if (!m.solid()) sec[m.ordinal()] = 0;
            else if (hardness.isJsonNull()) sec[m.ordinal()] = -1;
            else {
                double h = hardness.getAsDouble();
                double factor = k.get(p + ".requiresTool").getAsBoolean() ? c.toolBreakFactor : c.handBreakFactor;
                sec[m.ordinal()] = h >= c.strongHardness ? c.strongBreakSeconds : Math.max(c.minBreakSeconds, h * factor);
            }
            absorb[m.ordinal()] = k.num(p + ".absorb"); loud[m.ordinal()] = k.num(p + ".loud"); opaque[m.ordinal()] = k.get(p + ".opaque").getAsBoolean();
        }
        floor = Mat.valueOf(k.str("world.floor")); baseLight = k.integer("world.baseLight"); darkLight = k.integer("world.darkLight");
    }
    public static long key(int x, int y, int z) { // const: 3 x 20-bit packed coordinates with +4096 offset
        return ((long) (x + 4096) << 40) | ((long) (y + 4096) << 20) | (z + 4096); }
    boolean in(int x, int y, int z) { return loaded(x, z) && y < sy && y > -2; }
    public Mat mat(int x, int y, int z) {
        if (!in(x, y, z)) return Mat.UNBREAKABLE;
        Mat k = m.get(key(x, y, z));
        return k != null ? k : y <= 0 ? floor : Mat.AIR;
    }
    public void set(int x, int y, int z, Mat t) {
        if (!in(x, y, z)) return;
        Mat previous = mat(x, y, z);
        if (previous != t) {
            if (t == Mat.UNBREAKABLE) unbreakableCount++;
            coverRevision++;
        }
        m.put(key(x, y, z), t);
    }
    public void fill(int x0, int y0, int z0, int x1, int y1, int z1, Mat t) {
        for (int x = Math.min(x0, x1); x <= Math.max(x0, x1); x++) for (int y = Math.min(y0, y1); y <= Math.max(y0, y1); y++) for (int z = Math.min(z0, z1); z <= Math.max(z0, z1); z++) set(x, y, z, t);
    }
    public void darken(Box b) { dark.add(new Object[]{b, darkLight}); }
    public int countUnbreakable() { int n = 0; for (var e : m.entrySet()) if (e.getValue() == Mat.UNBREAKABLE) n++; return n; }

    void unloadChunkStripe(int chunkX) { unloadedChunkX = chunkX; coverRevision++; }
    @Override public long coverRevision() { return coverRevision; }
    @Override public boolean loaded(int x, int z) { return x >= 0 && z >= 0 && x < sx && z < sz && (x >> 4) != unloadedChunkX; }
    @Override public boolean solid(int x, int y, int z) { return mat(x, y, z).solid(); }
    @Override public boolean opaque(int x, int y, int z) { return opaque[mat(x, y, z).ordinal()]; }
    @Override public double breakSeconds(int x, int y, int z) { return sec[mat(x, y, z).ordinal()]; }
    @Override public int light(int x, int y, int z) {
        for (Object[] d : dark) if (((Box) d[0]).has(new Vec(x + .5, y, z + .5))) return (int) d[1];
        return baseLight;
    }
    @Override public boolean liquid(int x, int y, int z) { return false; }
    @Override public boolean hazard(int x, int y, int z) { return false; }
    @Override public double absorb(int x, int y, int z) { return absorb[mat(x, y, z).ordinal()]; }
    @Override public double loudness(int x, int y, int z) { return loud[mat(x, y - 1, z).ordinal()]; }
    @Override public double ambient(Vec p) { return ambient; }

    /** Feet level a walker standing near (x,z) can reach from height fromY, or NaN. */
    public double ground(double x, double z, double fromY) {
        int bx = (int) Math.floor(x), bz = (int) Math.floor(z), drop = k.integer("geometry.groundSearch");
        for (int y = (int) Math.floor(fromY); y > fromY - drop; y--)
            if (solid(bx, y - 1, bz) && !solid(bx, y, bz) && !solid(bx, y + 1, bz)) return y; // const: walker is 2 cells tall
        return Double.NaN;
    }
    public double surface(double x, double z) { for (int y = sy - 2; y > 0; y--) if (solid((int) x, y - 1, (int) z) && !solid((int) x, y, (int) z)) return y; return 1; }

    // ---- builders (shape numbers from scenarios.json geometry.*) ----
    public void hills(Random r, double amp, double scale) {
        double[] t = k.nums("geometry.hillTerms"), f = k.nums("geometry.hillFreq"); double[] ph = new double[f.length + 1];
        for (int i = 0; i < ph.length; i++) ph[i] = r.nextDouble() * 2 * Math.PI;
        for (int x = 0; x < sx; x++) for (int z = 0; z < sz; z++) {
            double h = amp * (t[0] + t[1] * Math.sin(x * scale * f[0] + ph[0]) * Math.cos(z * scale * f[1] + ph[1]) + t[2] * Math.sin((x + z) * scale * f[2] + ph[2]) + t[3] * Math.sin(x * scale * f[3] + ph[3]) * Math.sin(z * scale * f[4] + ph[4]));
            for (int y = 1; y <= (int) Math.round(h); y++) set(x, y, z, y > h - 1 && h > amp * k.num("geometry.hillRockFrac") ? Mat.STONE : Mat.DIRT);
        }
    }
    public void ruins(Random r, int walls, int minX, int minZ, int maxX, int maxZ) {
        double[] len = k.range("geometry.ruinLen"), hgt = k.range("geometry.ruinHeight");
        for (int i = 0; i < walls; i++) {
            int x = minX + r.nextInt(Math.max(1, maxX - minX)), z = minZ + r.nextInt(Math.max(1, maxZ - minZ)), l = (int) Math.round(len[0] + r.nextDouble() * (len[1] - len[0])), h = (int) Math.round(hgt[0] + r.nextDouble() * (hgt[1] - hgt[0])); boolean ax = r.nextBoolean();
            for (int q = 0; q < l; q++) { int hh = r.nextDouble() < k.num("geometry.ruinGapChance") ? 0 : Math.max(1, h - (r.nextDouble() < k.num("geometry.ruinDipChance") ? 1 : 0)); for (int y = 1; y <= hh; y++) set(ax ? x + q : x, y, ax ? z : z + q, Mat.STONE); }
        }
    }
    /** House with a door on the south (z0) side, bed and chest inside. Interior w*d, height h. */
    public Shelter shelter(int x0, int z0, int w, int d, int h, Mat wall, boolean closedDoor) {
        int dh = k.integer("geometry.doorHeight");
        fill(x0, 1, z0, x0 + w + 1, h, z0 + d + 1, wall);
        fill(x0 + 1, 1, z0 + 1, x0 + w, h - 1, z0 + d, Mat.AIR);
        int dx = x0 + 1 + w / 2; // const: door in the middle of the south wall
        fill(dx, 1, z0, dx, dh, z0, closedDoor ? Mat.WOOD : Mat.AIR);
        Box in = new Box(x0 + 1, 1, z0 + 1, x0 + w, h - 1, z0 + d);
        Vec bed = Vec.cell(x0 + 1, 1, z0 + d), chest = Vec.cell(x0 + w, 1, z0 + d), ent = Vec.cell(dx, 1, z0 - 1);
        things.add(new Thing(ThingKind.BED, bed, "bed")); things.add(new Thing(ThingKind.CONTAINER, chest, "chest")); things.add(new Thing(ThingKind.DOOR, Vec.cell(dx, 1, z0), "door"));
        landmarks.add(new Landmark("shelter", in.center(), Math.max(w, d), List.of(ent)));
        return new Shelter(in, new int[]{dx, 1, z0}, bed, chest, ent);
    }
    /** Chamber (geometry.chamber inner size) open on the z0 side. closable: returns the blocks the owner places to seal it. */
    public Trap boxTrap(int x0, int z0, Mat wall, boolean closable) {
        int n = k.integer("geometry.chamber"), dh = k.integer("geometry.doorHeight"), m = n / 2 + 1;
        fill(x0, 1, z0, x0 + n + 1, n + 1, z0 + n + 1, wall);
        fill(x0 + 1, 1, z0 + 1, x0 + n, n, z0 + n, Mat.AIR);
        fill(x0 + m, 1, z0, x0 + m, dh, z0, Mat.AIR);
        Vec bait = Vec.cell(x0 + m, 1, z0 + n);
        things.add(new Thing(ThingKind.CONTAINER, bait, "chest"));
        landmarks.add(new Landmark("chamber", Vec.cell(x0 + m, 1, z0 + m), n, List.of(Vec.cell(x0 + m, 1, z0 - 1))));
        List<int[]> cl = new ArrayList<>(); if (closable) for (int y = 1; y <= dh; y++) cl.add(new int[]{x0 + m, y, z0});
        return new Trap(new Box(x0 + 1, 1, z0 + 1, x0 + n, n, z0 + n), cl, bait);
    }
    /** Sealed chamber; hole: 0 none, 1 single plug block at plug height, 2 crawl-high gap. */
    public Box cell(int x0, int z0, Mat wall, int hole) {
        int n = k.integer("geometry.chamber"), m = n / 2 + 1, gap = k.integer("geometry.crawlGap");
        fill(x0, 1, z0, x0 + n + 1, n + 1, z0 + n + 1, wall);
        fill(x0 + 1, 1, z0 + 1, x0 + n, n, z0 + n, Mat.AIR);
        if (hole == 1 || hole == 2) fill(x0 + m, 1, z0, x0 + m, gap, z0, Mat.AIR);
        if (hole == 1) set(x0 + m, k.integer("geometry.plugHeight"), z0, Mat.WOOD);
        return new Box(x0 + 1, 1, z0 + 1, x0 + n, n, z0 + n);
    }
    /** Wall across x0..x1 at z, height wh, with an opening gapH high at gx. */
    public void gapWall(int x0, int x1, int z, int wh, int gx, int gapH, Mat t) { fill(x0, 1, z, x1, wh, z, t); fill(gx, 1, z, gx, gapH, z, Mat.AIR); }
    public void wall(int x0, int x1, int z, int h, Mat t) { fill(x0, 1, z, x1, h, z, t); }
    public void climbWall(int x0, int x1, int z, int h, Mat t) { fill(x0, 1, z, x1, h, z + 1, t); } // const: wall 2 thick

    /** Forest: walk-blocking trunks with a sight-blocking leaf canopy above and a few leaf clumps at body height. */
    public void forest(Random r, int trunkCount, int trunkH, int clearX, int clearZ, int clearR) {
        for (int i = 0; i < trunkCount; i++) {
            int x = 2 + r.nextInt(Math.max(1, sx - 4)), z = 2 + r.nextInt(Math.max(1, sz - 4));
            if (Math.hypot(x - clearX, z - clearZ) < clearR) continue;
            int h = trunkH - 1 + r.nextInt(3);
            fill(x, 1, z, x, h, z, Mat.WOOD);
            for (int dx = -2; dx <= 2; dx++) for (int dz = -2; dz <= 2; dz++) for (int dy = h - 1; dy <= h + 1; dy++)
                if (Math.abs(dx) + Math.abs(dz) + Math.abs(dy - h) <= 3 && !(dx == 0 && dz == 0 && dy < h) && !solid(x + dx, dy, z + dz)) set(x + dx, dy, z + dz, Mat.LEAVES);
        }
    }
    /** Cave: solid rock volume with random-walk tunnels at floor level, a raised upper level joined by ramps, and chambers. */
    public void cave(Random r, int top, int tunnels, int clearX, int clearZ) {
        fill(0, 1, 0, sx - 1, top, sz - 1, Mat.STONE);
        // lower level y=1..3 chambers + tunnels, upper level floor at y=5 (feet y=6)
        for (int t = 0; t < tunnels; t++) {
            int x = clearX, z = clearZ, y = 1; int ax = r.nextBoolean() ? 1 : 0;
            for (int s = 0; s < 70; s++) {
                carve(x, y, z, 4);
                if (r.nextInt(6) == 0) ax ^= 1;
                int d = r.nextBoolean() ? 1 : -1; if (ax == 1) x += d; else z += d;
                x = Math.max(3, Math.min(sx - 4, x)); z = Math.max(3, Math.min(sz - 4, z));
                if (r.nextInt(25) == 0) { int to = y == 1 ? 5 : 1; for (int q = 0; q < 4; q++) { y += to > y ? 1 : -1; carve(x, y, z, 4); if (ax == 1) x += d; else z += d; } }
            }
        }
        for (int c = 0; c < 4; c++) { int x = 8 + r.nextInt(Math.max(1, sx - 16)), z = 8 + r.nextInt(Math.max(1, sz - 16)); for (int dx = -3; dx <= 3; dx++) for (int dz = -3; dz <= 3; dz++) carve(x + dx, 1, z + dz, 4); }
        for (int dx = -3; dx <= 3; dx++) for (int dz = -3; dz <= 3; dz++) carve(clearX + dx, 1, clearZ + dz, 4);
    }
    private void carve(int x, int y, int z, int h) { if (x > 0 && z > 0 && x < sx - 1 && z < sz - 1) fill(x, y, z, x, y + h - 1, z, Mat.AIR); }
}
