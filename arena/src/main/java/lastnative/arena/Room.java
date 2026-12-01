package lastnative.arena;

import lastnative.core.Api.Vec;
import lastnative.core.Api.WorldView;
import java.util.*;

/**
 * Voxel world as a real WorldView (Nav, LOS, light, acoustics) plus a 3D A* over standable cells (climb <= 1, ladders, drops <= 3).
 * Feet at FLOOR on flat ground (top solid block y = FLOOR - 1). Terrain: flat | forest | hills | mixed | biomes (plains/forest/hills/desert/swamp + old-style caves).
 * Open sky; the boundary ring is full height.
 */
final class Room implements WorldView {
    static final int FLOOR = 64, HEIGHT = 4, Y0 = FLOOR - 16, H = 44; // 16 blocks of rock under the floor for caves
    static final byte AIR = 0, STONE = 1, LOG = 2, LEAVES = 3, GLASS = 4, WATER = 5, LADDER = 6, DOOR = 7, TORCH = 8;
    /** Tools (ArenaConfig.tools): lava, fire (hazard), fence / wall (1.5 high), open door, fence gate (closed / open), trapdoor (closed / open). */
    static final byte LAVA = 9, FIRE = 10, FENCE = 11, DOOR_O = 12, GATE = 13, GATE_O = 14, TRAP = 15, TRAP_O = 16;
    /** Tool structure bits for the constructor. */
    static final int F_LAVA = 1, F_STRUCT = 2;
    /** Door-like cells (door halves, gates, trapdoors) in the order generated or placed; entries whose block is no longer door-like are skipped. */
    final List<int[]> doors = new ArrayList<>();
    int lavaCells, huts, fenceLines, doorCells;
    /** True while the raider plans a route: closed doors, gates and trapdoors count as open (it opens them on the way). */
    boolean pass;
    final int x0, z0, w, d;
    private final byte[] m;
    /** Terrain ground (feet) height and top roof block per column. */
    final int[] gh, roof;
    /** Biome per column (biomes terrain), as BigTerrain.Biome. */
    static final int PLAINS = 0, FOREST = 1, HILLS = 2, DESERT = 3, SWAMP = 4;
    static final double[] B_AMP = {1.5, 2.5, 4, 2.5, 1.2}, B_TREE = {.08, 1, .25, 0, .4};
    final byte[] biome;
    final Vec centre, exit;
    private final boolean[] dark;
    private final List<int[]> torches = new ArrayList<>();
    /** nests[0] = centre; others on a circle of nestSpacing (v2 neighbouring territories). */
    final Vec[] nests;
    static Vec[] NESTS; // BigWorld hook: when set, replaces the generated nests (same length)
    private int[] stamp, par; private float[] gs; private int gen;

    Room(int w, int d, int pillars, Random rng) { this(w, d, pillars, rng, 0, 0, 1, 0, "flat"); }
    Room(int w, int d, int pillars, Random rng, int walls, double darkFrac, int n, double spacing) { this(w, d, pillars, rng, walls, darkFrac, n, spacing, "flat"); }

    /** `walls` random wall segments with a gap, `darkFrac` of the floor in dark blobs (light 4), `n` nests kept clear of both; `terrain` flat | forest | hills | mixed. */
    Room(int w, int d, int pillars, Random rng, int walls, double darkFrac, int n, double spacing, String terrain) { this(w, d, pillars, rng, walls, darkFrac, n, spacing, terrain, 0, 0, 0, 0); }

    /** feat = F_* bits; lavaN / hutN / fenceN = counts (0 = by area). Everything extra is generated after the old terrain from its own Random, so feat = 0 changes nothing. */
    Room(int w, int d, int pillars, Random rng, int walls, double darkFrac, int n, double spacing, String terrain, int feat, int lavaN, int hutN, int fenceN) {
        this.w = w; this.d = d;
        x0 = 256 - w / 2; z0 = 256 - d / 2; // region (0,0) centre = Territory objective target = room centre
        centre = new Vec(x0 + w / 2 + .5, FLOOR, z0 + d / 2 + .5);
        nests = new Vec[n];
        for (int i = 0; i < n; i++) nests[i] = i == 0 ? centre : centre.add(Math.cos(2 * Math.PI * (i - 1) / Math.max(1, n - 1)) * spacing, 0, Math.sin(2 * Math.PI * (i - 1) / Math.max(1, n - 1)) * spacing);
        if (NESTS != null) for (int i = 0; i < n; i++) nests[i] = NESTS[i]; // BigWorld: one nest per grid cell
        boolean bio = terrain.equals("biomes"), hills = terrain.equals("hills") || terrain.equals("mixed"), trees = bio || terrain.equals("forest") || terrain.equals("mixed");
        gh = new int[w * d];
        Arrays.fill(gh, FLOOR);
        boolean[] pond = new boolean[w * d];
        if (hills) {
            double p1 = rng.nextDouble() * 6.28, p2 = rng.nextDouble() * 6.28, p3 = rng.nextDouble() * 6.28, p4 = rng.nextDouble() * 6.28;
            for (int x = 0; x < w; x++) for (int z = 0; z < d; z++) {
                double s = .55 * Math.sin(x * .045 + p1) * Math.cos(z * .05 + p2) + .3 * Math.sin((x + z) * .09 + p3) + .15 * Math.sin((x - z) * .17 + p4);
                double t = 1; // flat near nests
                for (Vec nn : nests) t = Math.min(t, Math.max(0, Math.min(1, (Math.hypot(x + .5 - (nn.x() - x0), z + .5 - (nn.z() - z0)) - 7) / 9)));
                gh[x * d + z] = FLOOR + (int) Math.round((Math.max(-5, Math.min(8, Math.round(7 * s + 1)))) * t);
            }
            relax();
        }
        biome = new byte[w * d];
        if (bio) { // biome noise scaled to the map (a small room still shows a few), local relief per biome, hills ramp up from their border
            long s = rng.nextLong(); double sc = Math.max(24, Math.min(500, Math.max(w, d) / 3.0));
            for (int x = 0; x < w; x++) for (int z = 0; z < d; z++) {
                int c = x * d + z, ax = x + x0, az = z + z0;
                double t = BigTerrain.fbm(s + 1, ax / sc, az / sc, 3), mo = BigTerrain.fbm(s + 2, ax / sc, az / sc, 3), hh = BigTerrain.fbm(s + 3, ax / sc, az / sc, 3);
                int b = hh > .6 ? HILLS : t > .55 && mo < .5 ? DESERT : mo > .56 ? (t > .5 ? SWAMP : FOREST) : mo > .47 ? FOREST : PLAINS;
                biome[c] = (byte) b;
                double rel = Math.max(-1, Math.min(1, (BigTerrain.fbm(s + 4, ax / 22.0, az / 22.0, 3) - .5) * 4)), f = 1;
                for (Vec nn : nests) f = Math.min(f, Math.max(0, Math.min(1, (Math.hypot(x + .5 - (nn.x() - x0), z + .5 - (nn.z() - z0)) - 7) / 9)));
                double up = 12 * BigTerrain.smooth(.55, .72, hh) + (b == SWAMP ? -1.5 : 1) + B_AMP[b] * rel;
                gh[c] = FLOOR + (int) Math.round(Math.max(-4, Math.min(14, up)) * f);
            }
            relax();
            pits(new Random(rng.nextLong()));
            for (int c = 0; c < w * d; c++) pond[c] = gh[c] < FLOOR; // low ground floods to the floor level
        }
        if (terrain.equals("mixed")) { // pond: 2 deep, flush with the surrounding level
            for (int tries = 0; tries < 30; tries++) {
                int r = 4 + rng.nextInt(3), px = r + 3 + rng.nextInt(Math.max(1, w - 2 * r - 6)), pz = r + 3 + rng.nextInt(Math.max(1, d - 2 * r - 6));
                if (nearNest(px, pz, 10 + r)) continue;
                for (int x = 0; x < w; x++) for (int z = 0; z < d; z++) if (Math.hypot(x - px, z - pz) < r) { gh[x * d + z] = FLOOR - 2; pond[x * d + z] = true; }
                relax();
                break;
            }
        }
        boolean[] solid = new boolean[w * d];
        for (int i = 0; i < pillars; i++) { // 2x2 cover pillars, kept off the centre and the walls
            int px = 3 + rng.nextInt(w - 7), pz = 3 + rng.nextInt(d - 7);
            if (Math.abs(px - w / 2) < 4 && Math.abs(pz - d / 2) < 4) continue;
            for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) solid[(px + a) * d + pz + b] = !pond[(px + a) * d + pz + b];
        }
        for (int i = 0; i < walls; i++) { // thin wall segments (length 6..18, 3-block gap), off the nests
            boolean h = rng.nextBoolean();
            int len = 6 + rng.nextInt(13), px = 3 + rng.nextInt(Math.max(1, w - 6 - (h ? len : 0))), pz = 3 + rng.nextInt(Math.max(1, d - 6 - (h ? 0 : len))), gap = rng.nextInt(len - 3);
            for (int k = 0; k < len; k++) {
                int x = h ? px + k : px, z = h ? pz : pz + k;
                if (k >= gap && k < gap + 3 || nearNest(x, z, 7) || pond[x * d + z]) continue;
                solid[x * d + z] = true;
            }
        }
        dark = new boolean[w * d];
        for (int placed = 0, tries = 0; darkFrac > 0 && placed < darkFrac * w * d && tries++ < 400;) { // dark blobs, not on nests
            double r = 5 + rng.nextInt(8); int bx = rng.nextInt(w), bz = rng.nextInt(d);
            if (nearNest(bx, bz, 12)) continue;
            for (int x = 0; x < w; x++) for (int z = 0; z < d; z++) if (!dark[x * d + z] && Math.hypot(x - bx, z - bz) < r && !nearNest(x, z, 8)) { dark[x * d + z] = true; placed++; }
        }
        m = new byte[w * d * H];
        for (int x = 0; x < w; x++) for (int z = 0; z < d; z++) {
            int c = x * d + z, b = c * H;
            boolean ring = x == 0 || z == 0 || x == w - 1 || z == d - 1;
            for (int y = Y0; y < Y0 + H; y++) if (ring || y < gh[c] || solid[c] && y < gh[c] + HEIGHT) m[b + y - Y0] = STONE;
            if (pond[c]) for (int y = gh[c]; y < FLOOR; y++) m[b + y - Y0] = WATER;
        }
        Random poolRng = null;
        if (bio) { caves(new Random(rng.nextLong())); poolRng = new Random(rng.nextLong()); }
        if (terrain.equals("mixed")) { // ladder wall: 8 long, 6 high, ladder up its face
            for (int tries = 0; tries < 30; tries++) {
                int px = 6 + rng.nextInt(Math.max(1, w - 20)), pz = 6 + rng.nextInt(Math.max(1, d - 14));
                if (nearNest(px + 4, pz, 12) || nearNest(px + 4, pz - 1, 12)) continue;
                int lx = px + 3, g0 = gh[lx * d + pz - 1];
                boolean ok = true;
                for (int k = 0; k < 8; k++) ok &= !pond[(px + k) * d + pz] && !pond[(px + k) * d + pz - 1] && !solid[(px + k) * d + pz];
                if (!ok) continue;
                for (int k = 0; k < 8; k++) for (int y = gh[(px + k) * d + pz]; y < g0 + 6; y++) set(px + k + x0, y, pz + z0, STONE);
                for (int y = g0; y < g0 + 6; y++) set(lx + x0, y, pz - 1 + z0, LADDER);
                break;
            }
        }
        if (trees) {
            int count = w * d / (bio ? 35 : terrain.equals("forest") ? 70 : 110);
            for (int i = 0, tries = 0; i < count && tries++ < count * 4;) {
                int tx = 4 + rng.nextInt(Math.max(1, w - 8)), tz = 4 + rng.nextInt(Math.max(1, d - 8)), c = tx * d + tz, ht = 4 + rng.nextInt(3);
                if (bio && rng.nextDouble() >= B_TREE[biome[c]]) continue;
                if (nearNest(tx, tz, 7) || pond[c] || solid[c] || at(tx + x0, gh[c], tz + z0) != AIR || at(tx + x0, gh[c] - 1, tz + z0) != STONE) continue;
                i++;
                for (int y = 0; y < ht; y++) set(tx + x0, gh[c] + y, tz + z0, LOG);
                for (int dy = -2; dy <= 1; dy++) {
                    int r = dy < 0 ? 2 : 1;
                    for (int a = -r; a <= r; a++) for (int b = -r; b <= r; b++) {
                        if (a == 0 && b == 0 && dy < 1) continue; // trunk
                        if (Math.abs(a) == r && Math.abs(b) == r && (r == 2 || dy == 1)) continue; // trim corners
                        int x = tx + a + x0, z = tz + b + z0, y = gh[c] + ht + dy;
                        if (at(x, y, z) == AIR && !pond[(tx + a) * d + tz + b]) set(x, y, z, LEAVES); // no canopy over water: it would roof the way out of a pit
                    }
                }
            }
        }
        if (bio) cavePools(poolRng); // after trees: their trunks and leaves can close a cave mouth, and every pool must swim out
        if (feat != 0) addTools(new Random(rng.nextLong() ^ 0x70015L), feat, lavaN, hutN, fenceN);
        roof = new int[w * d];
        for (int c = 0; c < w * d; c++) {
            roof[c] = Y0 - 1;
            for (int y = Y0 + H - 1; y >= Y0; y--) { byte t = m[c * H + y - Y0]; if (t == STONE || t == LOG || t == DOOR) { roof[c] = y; break; } }
        }
        exit = clampIn(new Vec(x0 + w / 2 + .5, FLOOR, z0 + d - 1.5)); // south end, past the nest from the player spawn: reaching it = escaped
    }

    /** Water pockets on the surface (biomes): ponds (wade, 1-2 deep, bowl) and pits (3-5 deep, vertical walls); banks within 2 cells are flat at the water surface (FLOOR), so every edge is a climb-out. */
    int ponds, deepPits, cavePools;
    private void pits(Random r) {
        int area = w * d, shallow = Math.max(1, area / 2500), deep = Math.max(1, area / 6000);
        boolean[] taken = new boolean[area];
        for (int k = 0; k < shallow + deep; k++) {
            boolean dp = k >= shallow;
            for (int tries = 0; tries < 40; tries++) {
                int rad = dp ? 2 + r.nextInt(3) : 2 + r.nextInt(4), dep = dp ? 3 + r.nextInt(3) : 1 + r.nextInt(2), m = rad + 5;
                if (w < 2 * m + 2 || d < 2 * m + 2) continue;
                int px = m + r.nextInt(w - 2 * m), pz = m + r.nextInt(d - 2 * m);
                if (nearNest(px, pz, rad + 9)) continue;
                boolean ok = true;
                for (int x = px - rad - 3; x <= px + rad + 3 && ok; x++) for (int z = pz - rad - 3; z <= pz + rad + 3 && ok; z++) {
                    int c = x * d + z; double dd = Math.hypot(x - px, z - pz);
                    if (dd < rad + 3.5) ok = !taken[c] && gh[c] <= FLOOR + 1 && gh[c] >= FLOOR - 2;
                }
                if (!ok) continue;
                for (int x = px - rad - 3; x <= px + rad + 3; x++) for (int z = pz - rad - 3; z <= pz + rad + 3; z++) {
                    int c = x * d + z; double dd = Math.hypot(x - px, z - pz);
                    if (dd < rad) gh[c] = FLOOR - (dp ? dep : Math.max(1, (int) Math.round(dep * (1 - dd * dd / (rad * rad)))));
                    else if (dd < rad + 2) gh[c] = Math.min(gh[c], FLOOR);
                    if (dd < rad + 2) taken[c] = true;
                }
                if (dp) deepPits++; else ponds++;
                break;
            }
        }
    }

    /** Underground pools (biomes): flood a cave-floor basin (floors within -1..+e of the seed) up to the seed's level (+0/1); never near nests or other water. */
    private void cavePools(Random r) {
        int want = Math.max(1, w * d / 4000);
        for (int tries = 0, placed = 0; placed < want && tries < want * 60; tries++) {
            int sx = 4 + r.nextInt(Math.max(1, w - 8)), sz = 4 + r.nextInt(Math.max(1, d - 8)), sy = Integer.MIN_VALUE;
            if (nearNest(sx, sz, 14)) continue;
            for (int y = FLOOR - 3; y > Y0 + 2; y--) if (floorAt(sx, sz, y) && gh[sx * d + sz] > y + 3) { sy = y; break; }
            if (sy == Integer.MIN_VALUE || path(new Vec(sx + x0 + .5, sy, sz + z0 + .5), centre).isEmpty()) continue; // only caves with a way out to the surface
            int lvl = sy + r.nextInt(2), rad = 2 + r.nextInt(3);
            boolean ok = true;
            for (int x = sx - rad - 1; x <= sx + rad + 1 && ok; x++) for (int z = sz - rad - 1; z <= sz + rad + 1 && ok; z++) for (int y = sy - 2; y <= lvl + 1 && ok; y++) {
                if (x < 1 || z < 1 || x >= w - 1 || z >= d - 1 || nearNest(x, z, 12)) { ok = false; break; }
                if (m[(x * d + z) * H + y - Y0] == WATER) ok = false;
            }
            if (!ok) continue;
            ArrayDeque<int[]> q = new ArrayDeque<>(); boolean[] seen = new boolean[w * d]; int filled = 0; List<int[]> cols = new ArrayList<>();
            q.add(new int[] {sx, sz}); seen[sx * d + sz] = true;
            while (!q.isEmpty()) {
                int[] p = q.poll(); int fy = Integer.MIN_VALUE;
                for (int y = sy; y >= sy - 1; y--) if (floorAt(p[0], p[1], y)) { fy = y; break; }
                if (fy == Integer.MIN_VALUE && floorAt(p[0], p[1], sy + 1) && lvl > sy) fy = sy + 1;
                if (fy == Integer.MIN_VALUE || m[(p[0] * d + p[1]) * H + lvl + 1 - Y0] != AIR) continue;
                for (int y = fy; y <= lvl; y++) m[(p[0] * d + p[1]) * H + y - Y0] = WATER;
                cols.add(new int[] {p[0], p[1], fy, lvl});
                filled++;
                for (int[] dd : new int[][] {{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) {
                    int nx = p[0] + dd[0], nz = p[1] + dd[1];
                    if (nx < 1 || nz < 1 || nx >= w - 1 || nz >= d - 1 || seen[nx * d + nz] || Math.hypot(nx - sx, nz - sz) > rad) continue;
                    seen[nx * d + nz] = true; q.add(new int[] {nx, nz});
                }
            }
            boolean trap = false; // every flooded floor must swim out to the surface, else the pool is undone
            for (int[] c : cols) if (!trap && path(new Vec(c[0] + x0 + .5, c[2], c[1] + z0 + .5), centre).isEmpty()) trap = true;
            if (trap) { for (int[] c : cols) for (int y = c[2]; y <= c[3]; y++) m[(c[0] * d + c[1]) * H + y - Y0] = AIR; continue; }
            if (filled > 0) { placed++; cavePools++; }
        }
    }

    /** Cave floor cell at local (x,z), feet y: air with headroom over stone. */
    private boolean floorAt(int x, int z, int y) { int b = (x * d + z) * H - Y0; return m[b + y] == AIR && m[b + y + 1] == AIR && m[b + y - 1] == STONE; }

    // ---- old-style caves (Alpha/Beta MapGenCaves, as BigTerrain): worms of ellipsoids, rooms, branches; only rock, clear of water, nests and the ring ----
    private void caves(Random r) {
        boolean any = false;
        for (int cx = 0; cx < (w + 15) / 16; cx++) for (int cz = 0; cz < (d + 15) / 16; cz++) {
            int n = r.nextInt(r.nextInt(r.nextInt(15) + 1) + 1);
            if (r.nextInt(5) != 0) n = 0;
            if (n == 0 && cx == (w + 15) / 32 && cz == (d + 15) / 32 && !any) n = 1; // a small room still gets one system
            any |= n > 0;
            for (int s = 0; s < n; s++) {
                double x = x0 + cx * 16 + r.nextInt(16), y = Y0 + 3 + r.nextInt(FLOOR - Y0), z = z0 + cz * 16 + r.nextInt(16);
                int k = 1;
                if (r.nextInt(4) == 0) { tunnel(r, x, y, z, 1 + r.nextFloat() * 6, 0, 0, -1, -1, .5); k += r.nextInt(4); }
                for (int i = 0; i < k; i++) {
                    float rad = r.nextFloat() * 2 + r.nextFloat();
                    if (r.nextInt(10) == 0) rad *= r.nextFloat() * r.nextFloat() * 3 + 1;
                    tunnel(r, x, y, z, rad, r.nextFloat() * (float) Math.PI * 2, (r.nextFloat() - .5f) / 4, 0, 0, 1);
                }
            }
        }
        for (int x = 1; x < w - 1; x++) for (int z = 1; z < d - 1; z++) { // an opened surface drops the column's ground
            int c = x * d + z, y = gh[c];
            while (y > Y0 + 1 && !sol(m[c * H + y - 1 - Y0])) y--;
            gh[c] = y;
        }
    }

    private void tunnel(Random r, double x, double y, double z, float radius, float yaw, float pitch, int step, int len, double yScale) {
        float yc = 0, pc = 0;
        if (len <= 0) len = 112 - r.nextInt(28);
        boolean room = step == -1;
        if (room) step = len / 2;
        int branch = r.nextInt(len / 2) + len / 4;
        boolean steep = r.nextInt(6) == 0;
        for (; step < len; step++) {
            double cw = 1.5 + Math.sin(step * Math.PI / len) * radius;
            float cp = (float) Math.cos(pitch);
            x += Math.cos(yaw) * cp; y += Math.sin(pitch); z += Math.sin(yaw) * cp;
            pitch *= steep ? .92f : .7f; pitch += pc * .1f; yaw += yc * .1f; pc *= .9f; yc *= .75f;
            pc += (r.nextFloat() - r.nextFloat()) * r.nextFloat() * 2; yc += (r.nextFloat() - r.nextFloat()) * r.nextFloat() * 4;
            if (!room && step == branch && radius > 1) {
                tunnel(r, x, y, z, r.nextFloat() * .5f + .5f, yaw - (float) Math.PI / 2, pitch / 3, step, len, 1);
                tunnel(r, x, y, z, r.nextFloat() * .5f + .5f, yaw + (float) Math.PI / 2, pitch / 3, step, len, 1);
                return;
            }
            if (room || r.nextInt(4) != 0) carve(x, y, z, cw, cw * yScale);
        }
    }

    private void carve(double x, double y, double z, double cw, double ch) {
        int ax = Math.max(1, (int) Math.floor(x - cw) - x0 - 1), bx = Math.min(w - 2, (int) Math.floor(x + cw) - x0 + 1);
        int az = Math.max(1, (int) Math.floor(z - cw) - z0 - 1), bz = Math.min(d - 2, (int) Math.floor(z + cw) - z0 + 1);
        int ay = Math.max(Y0 + 1, (int) Math.floor(y - ch) - 1), by = Math.min(Y0 + H - 2, (int) Math.floor(y + ch) + 1);
        if (ax > bx || az > bz || ay > by || nearNest((int) x - x0, (int) z - z0, 9 + cw)) return;
        for (int i = ax; i <= bx; i++) for (int k = az; k <= bz; k++) for (int yy = ay; yy <= by + 1; yy++) if (m[(i * d + k) * H + yy - Y0] == WATER) return;
        for (int i = ax; i <= bx; i++) for (int k = az; k <= bz; k++) {
            double dx = (i + x0 + .5 - x) / cw, dz = (k + z0 + .5 - z) / cw;
            if (dx * dx + dz * dz >= 1) continue;
            for (int yy = ay; yy <= by; yy++) {
                double dy = (yy + .5 - y) / ch;
                int o = (i * d + k) * H + yy - Y0;
                if (dy > -.7 && dx * dx + dy * dy + dz * dz < 1 && m[o] == STONE) m[o] = AIR;
            }
        }
    }

    /** Lipschitz-1 ground: no step above one block between 4-neighbours. */
    private void relax() {
        for (boolean ch = true; ch;) {
            ch = false;
            for (int x = 0; x < w; x++) for (int z = 0; z < d; z++) {
                int c = x * d + z, lim = gh[c];
                if (x > 0) lim = Math.min(lim, gh[c - d] + 1);
                if (x < w - 1) lim = Math.min(lim, gh[c + d] + 1);
                if (z > 0) lim = Math.min(lim, gh[c - 1] + 1);
                if (z < d - 1) lim = Math.min(lim, gh[c + 1] + 1);
                if (lim < gh[c]) { gh[c] = lim; ch = true; }
            }
        }
    }

    // ---- tools: lava, huts / ruins with doors, fence lines (ArenaConfig.tools) ----
    /** Free flat ground at (x, z): the standing cell is air over stone, the column is at height g. */
    private boolean flatAir(int x, int z, int g) {
        int i = x - x0, k = z - z0;
        if (i < 2 || k < 2 || i >= w - 2 || k >= d - 2 || gh[i * d + k] != g) return false;
        return at(x, g, z) == AIR && at(x, g - 1, z) == STONE && at(x, g + 1, z) == AIR && at(x, g + 2, z) == AIR;
    }

    private void door(int x, int y, int z, byte t) { set(x, y, z, t); doors.add(new int[] {x, y, z}); doorCells++; }

    private void addTools(Random r, int feat, int lavaN, int hutN, int fenceN) {
        int area = w * d;
        if ((feat & F_LAVA) != 0) { // surface pools (flat bowls 2 deep, 3x3 to 5x5) away from the nests and the exit, and cave pools on cave floors
            int n = lavaN > 0 ? lavaN : Math.max(3, area / 900);
            for (int k = 0, tries = 0; k < n && tries++ < n * 40;) {
                int cx = 5 + r.nextInt(Math.max(1, w - 10)), cz = 5 + r.nextInt(Math.max(1, d - 10)), g = gh[cx * d + cz], rad = 1 + r.nextInt(2);
                if (nearNest(cx, cz, 16 + rad) || Math.hypot(cx - w / 2.0, cz - (d - 2)) < 9 + rad) continue;
                boolean ok = true;
                for (int a = -rad - 1; a <= rad + 1 && ok; a++) for (int b = -rad - 1; b <= rad + 1 && ok; b++) ok = flatAir(cx + a + x0, cz + b + z0, g);
                if (!ok) continue;
                for (int a = -rad; a <= rad; a++) for (int b = -rad; b <= rad; b++) {
                    if (a * a + b * b > rad * rad + 1) continue;
                    set(cx + a + x0, g - 1, cz + b + z0, LAVA); set(cx + a + x0, g - 2, cz + b + z0, LAVA); lavaCells += 2;
                }
                k++;
            }
            int cave = Math.max(2, area / 1200);
            for (int k = 0, tries = 0; k < cave && tries++ < 400;) {
                int cx = 3 + r.nextInt(Math.max(1, w - 6)), cz = 3 + r.nextInt(Math.max(1, d - 6)), g = gh[cx * d + cz];
                int y = Y0 + 3 + r.nextInt(Math.max(1, g - Y0 - 8));
                int x = cx + x0, z = cz + z0;
                if (nearNest(cx, cz, 10) || at(x, y, z) != AIR || at(x, y - 1, z) != STONE || at(x, y + 1, z) != AIR) continue;
                int made = 0;
                for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) if (at(x + a, y, z + b) == AIR && at(x + a, y - 1, z + b) == STONE && at(x + a, y - 2, z + b) == STONE && r.nextInt(3) > 0) { set(x + a, y - 1, z + b, LAVA); made++; }
                lavaCells += made;
                if (made > 0) k++;
            }
        }
        if ((feat & F_STRUCT) != 0) {
            int nh = hutN > 0 ? hutN : Math.max(2, area / 800), nf = fenceN > 0 ? fenceN : Math.max(2, area / 700);
            for (int k = 0, tries = 0; k < nh && tries++ < nh * 400;) { // a 5x5 hut (log walls, stone roof, door south or east, trapdoor window opposite); half are ruins (gaps, no roof)
                int hx = 4 + r.nextInt(Math.max(1, w - 9)), hz = 4 + r.nextInt(Math.max(1, d - 9)), g = gh[hx * d + hz];
                if (nearNest(hx + 2, hz + 2, 13)) continue;
                boolean ok = true;
                for (int a = 0; a <= 4 && ok; a++) for (int b = 0; b <= 4 && ok; b++) ok = flatAir(hx + a + x0, hz + b + z0, g);
                if (!ok) continue;
                boolean ruin = r.nextBoolean(), east = r.nextBoolean();
                for (int a = 0; a < 5; a++) for (int b = 0; b < 5; b++) {
                    boolean wall = a == 0 || b == 0 || a == 4 || b == 4;
                    int x = hx + a + x0, z = hz + b + z0;
                    if (wall) for (int y = 0; y < 3; y++) if (!ruin || r.nextInt(10) > 2 + (3 - y)) set(x, g + y, z, LOG);
                    if (!ruin) set(x, g + 3, z, STONE);
                }
                int dx = east ? hx + 4 : hx + 2, dz = east ? hz + 2 : hz + 4, wx = east ? hx : hx + 2, wz = east ? hz + 2 : hz;
                if (!ruin || r.nextBoolean()) { door(dx + x0, g, dz + z0, DOOR); door(dx + x0, g + 1, dz + z0, DOOR); }
                else { set(dx + x0, g, dz + z0, AIR); set(dx + x0, g + 1, dz + z0, AIR); }
                if (!ruin || r.nextBoolean()) door(wx + x0, g + 1, wz + z0, TRAP);
                huts++; k++;
            }
            for (int k = 0, tries = 0; k < nf && tries++ < nf * 40;) { // fence line 5-9 long with a gate in the middle (closed)
                int len = 5 + r.nextInt(5), fx = 4 + r.nextInt(Math.max(1, w - 9 - len)), fz = 4 + r.nextInt(Math.max(1, d - 9 - len)), g = gh[fx * d + fz];
                boolean alongX = r.nextBoolean();
                if (nearNest(fx, fz, 9)) continue;
                boolean ok = true;
                for (int i = 0; i < len && ok; i++) ok = flatAir(fx + (alongX ? i : 0) + x0, fz + (alongX ? 0 : i) + z0, g);
                if (!ok) continue;
                for (int i = 0; i < len; i++) {
                    int x = fx + (alongX ? i : 0) + x0, z = fz + (alongX ? 0 : i) + z0;
                    if (i == len / 2) door(x, g, z, GATE); else set(x, g, z, FENCE);
                }
                fenceLines++; k++;
            }
        }
    }

    private boolean nearNest(int x, int z, double r) { for (Vec n : nests) if (Math.hypot(x + .5 - (n.x() - x0), z + .5 - (n.z() - z0)) < r) return true; return false; }

    // ---- voxel access ----
    byte at(int x, int y, int z) {
        int i = x - x0, k = z - z0;
        if (i < 0 || k < 0 || i >= w || k >= d || y < Y0) return STONE;
        return y >= Y0 + H ? AIR : m[(i * d + k) * H + y - Y0];
    }
    void set(int x, int y, int z, byte t) { int i = x - x0, k = z - z0; if (i >= 0 && k >= 0 && i < w && k < d && y >= Y0 && y < Y0 + H) m[(i * d + k) * H + y - Y0] = t; }
    void torch(int x, int y, int z) { set(x, y, z, TORCH); torches.add(new int[] {x, y, z}); }
    private boolean sol(byte t) { return t == STONE || t == LOG || t == LEAVES || t == GLASS || !pass && (t == DOOR || t == GATE || t == TRAP) || t == FENCE; }
    /** Blocks 1.5 high: a body jumping 1.25 cannot clear them (Phys). */
    static boolean tall(byte t) { return t == FENCE || t == GATE; }
    static boolean doorLike(byte t) { return t == DOOR || t == DOOR_O || t == GATE || t == GATE_O || t == TRAP || t == TRAP_O; }
    static boolean closedDoor(byte t) { return t == DOOR || t == GATE || t == TRAP; }
    static byte toggled(byte t) {
        return switch (t) { case DOOR -> DOOR_O; case DOOR_O -> DOOR; case GATE -> GATE_O; case GATE_O -> GATE; case TRAP -> TRAP_O; case TRAP_O -> TRAP; default -> t; };
    }
    /** Fence-like at (x, y, z): the cell is 1.5 high. */
    boolean tall(int x, int y, int z) { return tall(at(x, y, z)); }
    /** Route planning for the raider: doors, gates and trapdoors are passable (it opens them). */
    List<Vec> pathThrough(Vec a, Vec b) { boolean was = pass; pass = true; try { return path(a, b); } finally { pass = was; } }
    /** Ground (feet) height of the terrain column under p. */
    int gy(Vec p) { return gh[Math.max(0, Math.min(w - 1, p.bx() - x0)) * d + Math.max(0, Math.min(d - 1, p.bz() - z0))]; }

    boolean isDark(Vec p) { return light(p.bx(), p.by(), p.bz()) < 8; }
    /** A standing body (2 cells tall) fits at p's cell. */
    boolean free(Vec p) { return !solid(p.bx(), p.by(), p.bz()) && !solid(p.bx(), p.by() + 1, p.bz()); }

    @Override public boolean solid(int x, int y, int z) { return sol(at(x, y, z)); }
    @Override public boolean opaque(int x, int y, int z) { byte t = at(x, y, z); return t == STONE || t == LOG || t == LEAVES || t == DOOR; } // fences / gates / trapdoors do not block sight; a closed door does (the mod: canOcclude)
    @Override public boolean leaves(int x, int y, int z) { return at(x, y, z) == LEAVES; }
    @Override public boolean glass(int x, int y, int z) { return at(x, y, z) == GLASS; }
    @Override public boolean liquid(int x, int y, int z) { byte t = at(x, y, z); return t == WATER || t == LAVA; }
    @Override public boolean climbable(int x, int y, int z) { return at(x, y, z) == LADDER; }
    @Override public int door(int x, int y, int z) { // McWorld.doorState: 1 closed manual, 3 open; a fence gate is no DoorBlock / TrapDoorBlock = 0; iron = 2 (not generated)
        byte t = at(x, y, z);
        return t == DOOR || t == TRAP ? 1 : t == DOOR_O || t == TRAP_O ? 3 : 0;
    }
    /** Bare-hand seconds like vanilla (stone ~7.5, wood 3): the Echo break verb divides by combat.echoBreakRate. The bottom layer and the outer wall stay. */
    @Override public double breakSeconds(int x, int y, int z) {
        byte t = at(x, y, z);
        if (!sol(t)) return 0;
        if (y <= Y0 || x <= x0 || z <= z0 || x >= x0 + w - 1 || z >= z0 + d - 1) return -1;
        return switch (t) { case STONE -> 7.5; case LOG, DOOR, FENCE, GATE, TRAP -> 3; case LEAVES -> .3; case GLASS -> .45; case LADDER -> .6; default -> -1; };
    }
    /** Like the game's raw brightness: sky light 15 under open sky (a dark blob caps it at 4), under a roof it falls one a block from the nearest column open at that height; torches give 14 less the walk. */
    @Override public int light(int x, int y, int z) {
        int i = x - x0, k = z - z0, l = 0;
        if (i >= 0 && k >= 0 && i < w && k < d) {
            if (y > roof[i * d + k]) l = dark[i * d + k] ? 4 : 15;
            else for (int r = 1; r < 15 && l == 0; r++) { // ring scan: the nearest open column at this height
                for (int dx = -r; dx <= r && l == 0; dx++) for (int dz = -r; dz <= r; dz += Math.abs(dx) == r ? 1 : 2 * r) {
                    int ci = i + dx, ck = k + dz;
                    if (ci >= 0 && ck >= 0 && ci < w && ck < d && y > roof[ci * d + ck]) { l = Math.max(0, (dark[ci * d + ck] ? 4 : 15) - Math.max(Math.abs(dx), Math.abs(dz))); break; }
                }
            }
        }
        for (int[] t : torches) l = Math.max(l, 14 - Math.abs(t[0] - x) - Math.abs(t[1] - y) - Math.abs(t[2] - z));
        return l;
    }
    @Override public boolean hazard(int x, int y, int z) { byte t = at(x, y, z); return t == LAVA || t == FIRE; }
    @Override public double absorb(int x, int y, int z) {
        return switch (at(x, y, z)) { case STONE -> .5; case LOG -> .4; case DOOR, FENCE, GATE, TRAP -> .3; case LEAVES -> .15; case GLASS -> .05; default -> 0; };
    }
    /** Footstep loudness of the block at the cell by the same categories as the game (acoustics.json loudBy: SOFT .3, LOOSE .5, HARD 1.2, WOOD .9, OTHER 1): wood for logs, doors, fences, gates, trapdoors and ladders, loose for leaves, else ordinary. */
    @Override public double loudness(int x, int y, int z) {
        return switch (at(x, y, z)) { case LOG, DOOR, DOOR_O, FENCE, GATE, GATE_O, TRAP, TRAP_O, LADDER -> .9; case LEAVES -> .5; default -> 1; };
    }
    @Override public double ambient(Vec p) { return 0; }
    @Override public int sky(int x, int y, int z) {
        int i = x - x0, k = z - z0;
        return i < 0 || k < 0 || i >= w || k >= d || y <= roof[i * d + k] ? COVER : DIRECT;
    }

    /** Eye-ish (feet + .5) line of sight on the grid. */
    boolean clearFlat(Vec a, Vec b) { return clear(a.add(0, .5, 0), b.add(0, .5, 0)); }

    // ---- standing and paths ----
    private boolean st(int x, int y, int z) {
        byte a = at(x, y, z), b = at(x, y - 1, z);
        return !sol(a) && a != LAVA && a != FIRE && b != LAVA && !solid(x, y + 1, z) && ((sol(b) && !tall(b)) || a == LADDER || a == WATER || b == WATER || b == LADDER);
    }
    private boolean dry(int x, int z) { int g = gh[(x - x0) * d + z - z0]; return st(x, g, z) && at(x, g, z) != WATER; }

    Vec clampIn(Vec p) {
        double x = Math.max(x0 + 1.5, Math.min(x0 + w - 1.5, p.x())), z = Math.max(z0 + 1.5, Math.min(z0 + d - 1.5, p.z()));
        int cx = (int) Math.floor(x), cz = (int) Math.floor(z);
        return dry(cx, cz) ? new Vec(x, gh[(cx - x0) * d + cz - z0], z) : nearestFree(cx, cz);
    }

    private Vec nearestFree(int cx, int cz) {
        for (int r = 1; r < Math.max(w, d); r++) for (int a = -r; a <= r; a++) for (int b = -r; b <= r; b++) {
            int x = cx + a, z = cz + b;
            if (x > x0 && z > z0 && x < x0 + w - 1 && z < z0 + d - 1 && dry(x, z)) return new Vec(x + .5, gh[(x - x0) * d + z - z0], z + .5);
        }
        return centre;
    }

    /** y of the standable cell at (x,z) nearest below/above `y` (<=3 down, 1 up), else Integer.MIN_VALUE. */
    private int snap(int x, int z, int y) {
        if (st(x, y, z)) return y;
        for (int k = 1; k <= 3; k++) if (st(x, y - k, z)) return y - k;
        return st(x, y + 1, z) ? y + 1 : Integer.MIN_VALUE;
    }

    /** Centre line and both shoulders walkable from a to b (cell steps of at most one up/down, dry). */
    private boolean walk(Vec a, int ay, Vec b, int by) {
        double dx = b.x() - a.x(), dz = b.z() - a.z(), dist = Math.hypot(dx, dz);
        if (dist < 1e-6) return ay == by;
        int n = (int) Math.ceil(dist / .4), y = ay, lx = a.bx(), lz = a.bz();
        double ux = dx / dist, uz = dz / dist;
        for (int i = 1; i <= n; i++) {
            double px = a.x() + dx * i / n, pz = a.z() + dz * i / n;
            int cx = (int) Math.floor(px), cz = (int) Math.floor(pz);
            if (cx != lx || cz != lz) {
                if (st(cx, y, cz)) {}
                else if (st(cx, y + 1, cz) && !solid(lx, y + 2, lz)) y++;
                else if (st(cx, y - 1, cz)) y--;
                else return false;
                if (at(cx, y, cz) == WATER || at(cx, y, cz) == LADDER) return false;
                lx = cx; lz = cz;
            }
            for (int s = -1; s <= 1; s += 2) {
                int sx = (int) Math.floor(px - s * .35 * uz), sz = (int) Math.floor(pz + s * .35 * ux);
                if (solid(sx, y, sz) || solid(sx, y + 1, sz)) return false;
            }
        }
        return y == by;
    }

    /** A water cell costs this many dry ones: swimming moves at half the wish speed with no sprint (Phys), plus bobbing and bank hops, measured
     *  1.4 against 4.3 blocks/s; the old +1.5 sent routes across lakes that took three times as long. */
    static final double SWIM = 3;

    /** No water at or under the feet along the line a..b: the straight cut and the path pull may only skip the search on dry land (the line test
     *  walk() lets water through, so a straight swim across a lake never paid its cost). */
    private boolean dry(Vec a, Vec b) {
        double dx = b.x() - a.x(), dz = b.z() - a.z(); int n = (int) Math.ceil(Math.hypot(dx, dz) * 2);
        for (int i = 0; i <= n; i++) {
            double t = n == 0 ? 0 : i / (double) n; int x = (int) Math.floor(a.x() + dx * t), z = (int) Math.floor(a.z() + dz * t), y = (int) Math.floor(a.y() + (b.y() - a.y()) * t);
            if (at(x, y, z) == WATER || at(x, y - 1, z) == WATER) return false;
        }
        return true;
    }

    /** Waypoints (feet) from a to b: straight when walkable, else 3D A*. Empty = no way. */
    List<Vec> path(Vec a, Vec b) {
        b = clampIn(b);
        int sx = a.bx() - x0, sz = a.bz() - z0;
        if (sx < 0 || sz < 0 || sx >= w || sz >= d) return List.of(b);
        int sy = snap(a.bx(), a.bz(), a.by()), gy = snap(b.bx(), b.bz(), b.by()), gx = b.bx() - x0, gz = b.bz() - z0;
        if (sy == Integer.MIN_VALUE || gy == Integer.MIN_VALUE) return List.of();
        Vec goalAt = new Vec(b.x(), gy, b.z());
        if (walk(new Vec(a.x(), sy, a.z()), sy, goalAt, gy) && dry(new Vec(a.x(), sy, a.z()), goalAt)) return List.of(goalAt);
        if (stamp == null) { stamp = new int[w * d * H]; par = new int[w * d * H]; gs = new float[w * d * H]; }
        gen++;
        int s = (sx * d + sz) * H + sy - Y0, goal = (gx * d + gz) * H + gy - Y0, expanded = 0;
        PriorityQueue<double[]> open = new PriorityQueue<>(Comparator.comparingDouble(o -> o[0]));
        stamp[s] = gen; gs[s] = 0; par[s] = -1;
        open.add(new double[] {0, s});
        while (!open.isEmpty() && expanded++ < 40000) {
            double[] top = open.poll();
            int c = (int) top[1];
            if (c == goal) break;
            float cg = gs[c];
            if (top[0] - Math.hypot(c / H / d - gx, c / H % d - gz) > cg + 1e-3) continue; // stale entry
            int cy = c % H + Y0, cx = c / H / d, cz = c / H % d, ax = cx + x0, az = cz + z0;
            boolean here = at(ax, cy, az) == WATER;
            for (int dx = -1; dx <= 1; dx++) for (int dz = -1; dz <= 1; dz++) {
                if (dx == 0 && dz == 0) continue;
                int nx = cx + dx, nz = cz + dz;
                if (nx < 1 || nz < 1 || nx >= w - 1 || nz >= d - 1) continue;
                int bx = nx + x0, bz = nz + z0, ny;
                boolean diag = dx != 0 && dz != 0;
                if (diag && (solid(bx, cy, az) || solid(bx, cy + 1, az) || solid(ax, cy, bz) || solid(ax, cy + 1, bz))) continue;
                double extra = 0;
                if (solid(bx, cy, bz)) { // step up one
                    if (diag || !st(bx, cy + 1, bz) || solid(ax, cy + 2, az)) continue;
                    ny = cy + 1; extra = .5;
                } else {
                    if (solid(bx, cy + 1, bz)) continue;
                    ny = Integer.MIN_VALUE;
                    for (int y = cy; y >= cy - 3; y--) { if (solid(bx, y, bz)) break; if (st(bx, y, bz)) { ny = y; break; } }
                    if (ny == Integer.MIN_VALUE || diag && ny != cy) continue;
                    extra = (cy - ny) * .3;
                }
                boolean wetStep = at(bx, ny, bz) == WATER || here;
                relaxTo(open, c, (nx * d + nz) * H + ny - Y0, cg + (diag ? 1.4142 : 1) * (wetStep ? SWIM : 1) + extra, nx, nz, gx, gz);
            }
            if (here) { // swim: up (to the surface cell, from where a bank <= 1 up is a step) and down, 2 per cell
                if (cy + 1 < Y0 + H && st(ax, cy + 1, az)) relaxTo(open, c, c + 1, cg + 2, cx, cz, gx, gz);
                if (cy > Y0 && at(ax, cy - 1, az) == WATER) relaxTo(open, c, c - 1, cg + 1, cx, cz, gx, gz);
            }
            if (at(ax, cy, az) == LADDER && st(ax, cy + 1, az)) relaxTo(open, c, c + 1, cg + 1.5, cx, cz, gx, gz); // ladder up / down
            if (at(ax, cy - 1, az) == LADDER && cy > Y0) relaxTo(open, c, c - 1, cg + 1.5, cx, cz, gx, gz);
        }
        if (stamp[goal] != gen) return List.of();
        LinkedList<Vec> out = new LinkedList<>();
        for (int c = goal; c != s && c >= 0; c = par[c]) out.addFirst(new Vec(x0 + c / H / d + .5, c % H + Y0, z0 + c / H % d + .5));
        List<Vec> pulled = new ArrayList<>();
        Vec cur = new Vec(a.x(), sy, a.z());
        for (int i = 0; i < out.size(); i++) {
            if (i + 1 < out.size() && walk(cur, (int) cur.y(), out.get(i + 1), (int) out.get(i + 1).y()) && dry(cur, out.get(i + 1))) continue;
            pulled.add(out.get(i)); cur = out.get(i);
        }
        return pulled;
    }

    private void relaxTo(PriorityQueue<double[]> open, int from, int k, double ng, int nx, int nz, int gx, int gz) {
        if (stamp[k] == gen && gs[k] <= ng) return;
        stamp[k] = gen; gs[k] = (float) ng; par[k] = from;
        open.add(new double[] {ng + Math.hypot(nx - gx, nz - gz), k});
    }

    /** One step of at most `step` blocks along waypoints (flat); consumed waypoints are removed. */
    static Vec advance(Vec pos, Deque<Vec> way, double step) {
        while (step > 1e-6 && !way.isEmpty()) {
            Vec t = way.peekFirst();
            double dd = Math.hypot(t.x() - pos.x(), t.z() - pos.z());
            if (dd <= step) { pos = new Vec(t.x(), t.y(), t.z()); step -= dd; way.pollFirst(); }
            else { pos = pos.add((t.x() - pos.x()) / dd * step, 0, (t.z() - pos.z()) / dd * step); step = 0; }
        }
        return pos;
    }
}
