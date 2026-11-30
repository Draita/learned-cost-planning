package lastnative.arena;

import java.util.*;
import java.util.stream.IntStream;
import lastnative.core.Api.Vec;

/** Dense seeded voxel world size x size x H: 5 biomes, trees, Alpha/Beta style round caves. Index (z*size+x)*H+y. */
public final class BigTerrain {
    public static final int H = 96, SEA = 40;
    public static final byte AIR = 0, STONE = 1, LOG = 2, LEAVES = 3, WATER = 5, DIRT = 9, GRASS = 10, SAND = 11;
    public enum Biome { PLAINS, FOREST, HILLS, DESERT, SWAMP }

    public final int size;
    public final long seed;
    public final byte[] v;
    final byte[] height, biome;      // per column: top solid ground y, biome ordinal
    final short[] caveCol;           // carved voxels per column
    final BitSet trunks;             // columns with a tree trunk
    final int[] chunkTrees;
    final float[] chunkCost;
    public final int chunks;
    public long caveVoxels;
    public double genSeconds;

    public BigTerrain(int size, long seed) {
        long t0 = System.nanoTime();
        this.size = size; this.seed = seed; chunks = size / 16;
        v = new byte[size * size * H];
        height = new byte[size * size]; biome = new byte[size * size]; caveCol = new short[size * size];
        trunks = new BitSet(size * size); chunkTrees = new int[chunks * chunks]; chunkCost = new float[chunks * chunks];
        shape(); trees(); caves(); costs();
        genSeconds = (System.nanoTime() - t0) / 1e9;
    }

    // ---- noise ----
    static double hash(long s, int x, int z) {
        long h = s ^ (x * 0x9E3779B97F4A7C15L) ^ (z * 0xC2B2AE3D27D4EB4FL);
        h ^= h >>> 32; h *= 0xD6E8FEB86659FD93L; h ^= h >>> 32; h *= 0xD6E8FEB86659FD93L; h ^= h >>> 32;
        return (h & 0xFFFFFF) / (double) 0x1000000;
    }
    static double noise(long s, double x, double z) {
        int xi = (int) Math.floor(x), zi = (int) Math.floor(z);
        double fx = x - xi, fz = z - zi; fx = fx * fx * (3 - 2 * fx); fz = fz * fz * (3 - 2 * fz);
        double a = hash(s, xi, zi), b = hash(s, xi + 1, zi), c = hash(s, xi, zi + 1), d = hash(s, xi + 1, zi + 1);
        return (a + (b - a) * fx) * (1 - fz) + (c + (d - c) * fx) * fz;
    }
    static double fbm(long s, double x, double z, int oct) {
        double sum = 0, amp = 1, norm = 0, f = 1;
        for (int i = 0; i < oct; i++) { sum += amp * noise(s + i * 131, x * f, z * f); norm += amp; amp *= .5; f *= 2; }
        return sum / norm;
    }
    static double smooth(double a, double b, double x) { double t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); }

    Biome classify(int x, int z) {
        double t = fbm(seed + 1, x / 700.0, z / 700.0, 3), m = fbm(seed + 2, x / 600.0, z / 600.0, 3), h = fbm(seed + 3, x / 500.0, z / 500.0, 3);
        if (h > .56) return Biome.HILLS;
        if (t > .55 && m < .5) return Biome.DESERT;
        if (m > .56) return t > .5 ? Biome.SWAMP : Biome.FOREST;
        if (m > .47) return Biome.FOREST;
        return Biome.PLAINS;
    }
    static final double[] BASE = {SEA + 5, SEA + 7, SEA + 22, SEA + 6, SEA + .5}, AMP = {6, 8, 24, 7, 2.5};

    // ---- shape ----
    private void shape() {
        int g = size / 16 + 2;
        double[] base = new double[g * g], amp = new double[g * g];
        IntStream.range(0, g).parallel().forEach(j -> { for (int i = 0; i < g; i++) {
            var b = classify(Math.min(size - 1, i * 16), Math.min(size - 1, j * 16)).ordinal(); base[j * g + i] = BASE[b]; amp[j * g + i] = AMP[b]; } });
        for (int pass = 0; pass < 3; pass++) { blur(base, g); blur(amp, g); }
        IntStream.range(0, size).parallel().forEach(z -> {
            for (int x = 0; x < size; x++) {
                int ci = x / 16, cj = z / 16; double fx = (x % 16) / 16.0, fz = (z % 16) / 16.0;
                double b = bil(base, g, ci, cj, fx, fz), a = bil(amp, g, ci, cj, fx, fz);
                double cont = fbm(seed + 5, x / 900.0, z / 900.0, 3);
                if (cont < .42) b += (cont - .42) * 90;
                double n = (fbm(seed + 4, x / 90.0, z / 90.0, 4) - .5) * 2.2;
                int h = (int) Math.round(b + a * n);
                h = Math.max(4, Math.min(H - 18, h));
                var bio = classify(x, z);
                biome[z * size + x] = (byte) bio.ordinal();
                height[z * size + x] = (byte) h;
                int o = (z * size + x) * H;
                boolean under = h < SEA;
                byte top = under || h <= SEA + 1 ? (bio == Biome.SWAMP && !under ? DIRT : SAND) : bio == Biome.DESERT ? SAND : GRASS;
                if (under && bio == Biome.SWAMP) top = DIRT;
                for (int y = 0; y <= h; y++) v[o + y] = y == 0 ? STONE : y < h - 3 ? STONE : y == h ? top : (top == SAND ? SAND : DIRT);
                if (top == SAND) for (int y = Math.max(1, h - 3); y < h; y++) v[o + y] = SAND;
                for (int y = h + 1; y <= SEA; y++) v[o + y] = WATER;
            }
        });
    }
    static void blur(double[] a, int g) {
        double[] c = a.clone();
        for (int j = 1; j < g - 1; j++) for (int i = 1; i < g - 1; i++) {
            double s = 0; for (int dj = -1; dj <= 1; dj++) for (int di = -1; di <= 1; di++) s += c[(j + dj) * g + i + di];
            a[j * g + i] = s / 9;
        }
    }
    static double bil(double[] a, int g, int i, int j, double fx, double fz) {
        double p = a[j * g + i], q = a[j * g + i + 1], r = a[(j + 1) * g + i], s = a[(j + 1) * g + i + 1];
        return (p + (q - p) * fx) * (1 - fz) + (r + (s - r) * fx) * fz;
    }

    // ---- trees ----
    private void trees() {
        double[] dens = {.03, .45, .02, 0, .15};
        for (int cz = 0; cz < size / 4; cz++) for (int cx = 0; cx < size / 4; cx++) {
            double r1 = hash(seed + 77, cx, cz);
            int x = cx * 4 + (int) (hash(seed + 78, cx, cz) * 4), z = cz * 4 + (int) (hash(seed + 79, cx, cz) * 4);
            if (x < 3 || z < 3 || x >= size - 3 || z >= size - 3) continue;
            int bi = biome[z * size + x], h = height[z * size + x];
            if (r1 >= dens[bi] || h <= SEA + 1) continue;
            int o = (z * size + x) * H; if (v[o + h] != GRASS && v[o + h] != DIRT) continue;
            int trunk = 4 + (int) (hash(seed + 80, cx, cz) * 3); // 4..6
            int top = h + trunk;
            for (int y = h + 1; y <= top; y++) v[o + y] = LOG;
            for (int dy = -1; dy <= 2; dy++) {
                int rad = dy >= 1 ? 1 : 2, y = top + dy;
                for (int dx = -rad; dx <= rad; dx++) for (int dz = -rad; dz <= rad; dz++) {
                    if (dx * dx + dz * dz > rad * rad + 1 || (dx == 0 && dz == 0 && dy <= 0)) continue;
                    int q = ((z + dz) * size + x + dx) * H + y;
                    if (v[q] == AIR) v[q] = LEAVES;
                }
            }
            trunks.set(z * size + x); chunkTrees[(z / 16) * chunks + x / 16]++;
        }
    }

    // ---- caves (Alpha/Beta MapGenCaves) ----
    private void caves() {
        for (int cz = 0; cz < chunks; cz++) for (int cx = 0; cx < chunks; cx++) {
            Random r = new Random(seed ^ (cx * 341873128712L + cz * 132897987541L));
            int n = r.nextInt(r.nextInt(r.nextInt(15) + 1) + 1);
            if (r.nextInt(7) != 0) n = 0;
            for (int s = 0; s < n; s++) {
                double x = cx * 16 + r.nextInt(16), y = r.nextInt(r.nextInt(H - 8) + 8), z = cz * 16 + r.nextInt(16);
                int k = 1;
                if (r.nextInt(4) == 0) { tunnel(r, x, y, z, 1 + r.nextFloat() * 6, 0, 0, -1, -1, .5); k += r.nextInt(4); }
                for (int i = 0; i < k; i++) {
                    float yaw = r.nextFloat() * (float) Math.PI * 2, pitch = (r.nextFloat() - .5f) * 2 / 8;
                    float rad = r.nextFloat() * 2 + r.nextFloat();
                    if (r.nextInt(10) == 0) rad *= r.nextFloat() * r.nextFloat() * 3 + 1;
                    tunnel(r, x, y, z, rad, yaw, pitch, 0, 0, 1);
                }
            }
        }
    }
    private void tunnel(Random r, double x, double y, double z, float radius, float yaw, float pitch, int step, int len, double yScale) {
        float yc = 0, pc = 0;
        if (len <= 0) len = 112 - r.nextInt(28);
        boolean room = false;
        if (step == -1) { step = len / 2; room = true; }
        int branch = r.nextInt(len / 2) + len / 4;
        boolean steep = r.nextInt(6) == 0;
        for (; step < len; step++) {
            double w = 1.5 + Math.sin(step * Math.PI / len) * radius, h = w * yScale;
            float cp = (float) Math.cos(pitch), sp = (float) Math.sin(pitch);
            x += Math.cos(yaw) * cp; y += sp; z += Math.sin(yaw) * cp;
            pitch *= steep ? .92f : .7f; pitch += pc * .1f; yaw += yc * .1f;
            pc *= .9f; yc *= .75f;
            pc += (r.nextFloat() - r.nextFloat()) * r.nextFloat() * 2; yc += (r.nextFloat() - r.nextFloat()) * r.nextFloat() * 4;
            if (!room && step == branch && radius > 1 && len > 0) {
                tunnel(r, x, y, z, r.nextFloat() * .5f + .5f, yaw - (float) Math.PI / 2, pitch / 3, step, len, 1);
                tunnel(r, x, y, z, r.nextFloat() * .5f + .5f, yaw + (float) Math.PI / 2, pitch / 3, step, len, 1);
                return;
            }
            if (!room && r.nextInt(4) == 0) continue;
            carve(x, y, z, w, h);
        }
    }
    private void carve(double x, double y, double z, double w, double h) {
        int x0 = Math.max(0, (int) Math.floor(x - w) - 1), x1 = Math.min(size - 1, (int) Math.floor(x + w) + 1);
        int z0 = Math.max(0, (int) Math.floor(z - w) - 1), z1 = Math.min(size - 1, (int) Math.floor(z + w) + 1);
        int y0 = Math.max(1, (int) Math.floor(y - h) - 1), y1 = Math.min(H - 2, (int) Math.floor(y + h) + 1);
        if (x0 > x1 || z0 > z1 || y0 > y1) return;
        for (int zz = z0; zz <= z1; zz++) for (int xx = x0; xx <= x1; xx++) {
            int o = (zz * size + xx) * H;
            for (int yy = y0; yy <= Math.min(H - 1, y1 + 1); yy++) if (v[o + yy] == WATER) return;
        }
        for (int zz = z0; zz <= z1; zz++) {
            double dz = (zz + .5 - z) / w;
            for (int xx = x0; xx <= x1; xx++) {
                double dx = (xx + .5 - x) / w; if (dx * dx + dz * dz >= 1) continue;
                int o = (zz * size + xx) * H;
                for (int yy = y1; yy >= y0; yy--) {
                    double dy = (yy + .5 - y) / h;
                    if (dy > -.7 && dx * dx + dy * dy + dz * dz < 1) {
                        byte b = v[o + yy];
                        if (b == STONE || b == DIRT || b == GRASS || b == SAND) { v[o + yy] = AIR; caveVoxels++; caveCol[zz * size + xx]++; }
                    }
                }
            }
        }
    }

    // ---- movement cost per 16x16 column ----
    private void costs() {
        for (int cz = 0; cz < chunks; cz++) for (int cx = 0; cx < chunks; cx++) {
            int water = 0, min = 999, max = -1;
            for (int z = cz * 16; z < cz * 16 + 16; z++) for (int x = cx * 16; x < cx * 16 + 16; x++) {
                int h = height[z * size + x]; if (h < SEA) water++;
                min = Math.min(min, h); max = Math.max(max, h);
            }
            float c;
            if (water > 128) c = -1;
            else c = (float) Math.min(4, 1 + (max - min) / 4.0 * .5 + Math.min(2, chunkTrees[cz * chunks + cx] / 8.0) * .5);
            chunkCost[cz * chunks + cx] = c;
        }
    }
    public float cost(int cx, int cz) { return chunkCost[cz * chunks + cx]; }

    // ---- accessors ----
    public int idx(int x, int y, int z) { return (z * size + x) * H + y; }
    public byte at(int x, int y, int z) {
        if (x < 0 || z < 0 || x >= size || z >= size || y >= H) return AIR;
        if (y < 0) return STONE;
        return v[idx(x, y, z)];
    }
    public int surfaceY(int x, int z) { return height[Math.max(0, Math.min(size - 1, z)) * size + Math.max(0, Math.min(size - 1, x))]; }
    public Biome biome(int x, int z) { return Biome.values()[biome[Math.max(0, Math.min(size - 1, z)) * size + Math.max(0, Math.min(size - 1, x))]]; }
    public static boolean opaque(byte id) { return id == STONE || id == DIRT || id == GRASS || id == SAND || id == LOG || id == LEAVES; }
    public boolean isWater(int x, int z) { return surfaceY(x, z) < SEA; }

    /** Sampled ray (0.4 block steps): false when an opaque block lies between the points. */
    public boolean losClear(Vec a, Vec b) {
        double dx = b.x() - a.x(), dy = b.y() - a.y(), dz = b.z() - a.z(), len = Math.sqrt(dx * dx + dy * dy + dz * dz);
        int n = (int) Math.ceil(len / .4);
        for (int i = 1; i < n; i++) {
            double f = i / (double) n;
            if (opaque(at((int) Math.floor(a.x() + dx * f), (int) Math.floor(a.y() + dy * f), (int) Math.floor(a.z() + dz * f)))) return false;
        }
        return true;
    }
}
