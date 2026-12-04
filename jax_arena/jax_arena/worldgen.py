"""Host-side numpy world generation (spec 4.2): port of arena Room's constructor (terrains, ponds, trees, pillars, walls, dark blobs, biome caves,
ArenaConfig tools: lava, huts, fence lines, ladder wall) plus the spawn/layout (Arena.place/newPlayers) and the player base/fort hut (PlayerBase.Base).
Statistically like Java, not RNG-identical. Local indices: blocks[x - x0, z - z0, y - Y0]."""
import math, random
from collections import deque
import numpy as np
import jax, jax.numpy as jnp
from . import consts as C
from .consts import AIR, STONE, LOG, LEAVES, WATER, LADDER, DOOR, LAVA, FENCE, GATE, TRAP, BRICK, OBSIDIAN, FLOOR, Y0, H
from .state import World

B_AMP = [1.5, 2.5, 4, 2.5, 1.2]; B_TREE = [.08, 1, .25, 0, .4]
PLAINS, FOREST, HILLS, DESERT, SWAMP = range(5)
SOL = C.SOLID

def relax(gh):
    """Lipschitz-1 ground (no step above one between 4-neighbours); Jacobi fixpoint = Java's in-place sweep result."""
    while True:
        lim = gh.copy()
        lim[1:] = np.minimum(lim[1:], gh[:-1] + 1); lim[:-1] = np.minimum(lim[:-1], gh[1:] + 1)
        lim[:, 1:] = np.minimum(lim[:, 1:], gh[:, :-1] + 1); lim[:, :-1] = np.minimum(lim[:, :-1], gh[:, 1:] + 1)
        if (lim == gh).all(): return gh
        gh = lim

def fbm(tab, seed, x, y, octv=3):
    """Value noise fbm in [0,1] (stand-in for BigTerrain.fbm)."""
    tot, amp, f, norm = 0.0, 1.0, 1.0, 0.0
    for o in range(octv):
        xs, ys = x * f + seed * 17.3 + o * 31.7, y * f + seed * 5.1 + o * 13.9
        x0, y0 = np.floor(xs).astype(np.int64), np.floor(ys).astype(np.int64)
        fx, fy = xs - x0, ys - y0
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        v = lambda a, b: tab[(a * 7 + o) & 255, (b * 13 + o * 3) & 255]
        tot += amp * (v(x0, y0) * (1 - fx) * (1 - fy) + v(x0 + 1, y0) * fx * (1 - fy) + v(x0, y0 + 1) * (1 - fx) * fy + v(x0 + 1, y0 + 1) * fx * fy)
        norm += amp; amp *= .5; f *= 2
    return tot / norm

def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

class Gen:
    def __init__(s, seed, cfg, fort=False, small=False):
        s.seed, s.fort, s.small = seed, fort and not small, small; s.cfg = cfg; s.W, s.D, s.x0, s.z0 = cfg.W, cfg.D, cfg.x0, cfg.z0
        s.rng = np.random.default_rng(seed)
        w, d = s.W, s.D
        s.nx, s.nz = w / 2 + .5, d / 2 + .5          # nest 0 = centre in local coordinates (x0 + w/2 + .5)
        s.X, s.Z = np.meshgrid(np.arange(w) + .5, np.arange(d) + .5, indexing="ij")
        s.dn = np.hypot(s.X - s.nx, s.Z - s.nz)      # distance of each column centre to the nest
        s.gh = np.full((w, d), FLOOR, np.int32); s.pond = np.zeros((w, d), bool); s.biome = np.zeros((w, d), np.int8)
        s.torches = []

    def near(s, x, z, r): return math.hypot(x + .5 - s.nx, z + .5 - s.nz) < r
    def flat_f(s): return np.clip((s.dn - 7) / 9, 0, 1)
    def ri(s, n): return int(s.rng.integers(0, max(1, n)))
    def at(s, i, y, k):
        if i < 0 or k < 0 or i >= s.W or k >= s.D or y < Y0: return STONE
        return AIR if y >= Y0 + H else s.m[i, k, y - Y0]
    def set(s, i, y, k, t):
        if 0 <= i < s.W and 0 <= k < s.D and Y0 <= y < Y0 + H: s.m[i, k, y - Y0] = t

    # ---- terrain ----
    def hills(s):
        p = s.rng.random(4) * 6.28; x, z = np.meshgrid(np.arange(s.W), np.arange(s.D), indexing="ij")
        sv = .55 * np.sin(x * .045 + p[0]) * np.cos(z * .05 + p[1]) + .3 * np.sin((x + z) * .09 + p[2]) + .15 * np.sin((x - z) * .17 + p[3])
        h = np.clip(np.floor(7 * sv + 1 + .5), -5, 8)
        s.gh = (FLOOR + np.floor(h * s.flat_f() + .5)).astype(np.int32); s.gh = relax(s.gh)

    def biomes(s):
        w, d = s.W, s.D; sd = int(s.rng.integers(0, 1000)); tab = s.rng.random((256, 256))
        sc = max(24, min(500, max(w, d) / 3.0)); ax, az = s.X - .5 + s.x0, s.Z - .5 + s.z0
        t, mo, hh = (fbm(tab, sd + i, ax / sc, az / sc) for i in (1, 2, 3))
        b = np.where(hh > .6, HILLS, np.where((t > .55) & (mo < .5), DESERT, np.where(mo > .56, np.where(t > .5, SWAMP, FOREST), np.where(mo > .47, FOREST, PLAINS))))
        s.biome = b.astype(np.int8)
        rel = np.clip((fbm(tab, sd + 4, ax / 22.0, az / 22.0) - .5) * 6, -1, 1)
        up = 12 * smooth(.55, .72, hh) + np.where(b == SWAMP, -1.5, 1) + np.array(B_AMP)[b] * rel
        s.gh = (FLOOR + np.floor(np.clip(up, -4, 14) * s.flat_f() + .5)).astype(np.int32); s.gh = relax(s.gh); s.pits()
        s.pond = s.gh < FLOOR

    def pits(s):
        w, d, gh = s.W, s.D, s.gh; area = w * d
        sh, dp_n = max(1, area // 2500), max(1, area // 6000); taken = np.zeros((w, d), bool)
        for k in range(sh + dp_n):
            dp = k >= sh
            for _ in range(40):
                rad = 2 + s.ri(3 if dp else 4)
                dep = 3 + s.ri(3) if dp else 1 + s.ri(2); mg = rad + 5
                if w < 2 * mg + 2 or d < 2 * mg + 2: continue
                px, pz = mg + s.ri(w - 2 * mg), mg + s.ri(d - 2 * mg)
                if s.near(px, pz, rad + 9): continue
                a, b = px - rad - 3, px + rad + 4; c, e = pz - rad - 3, pz + rad + 4
                xx, zz = np.meshgrid(np.arange(a, b), np.arange(c, e), indexing="ij"); dd = np.hypot(xx - px, zz - pz)
                reg = (slice(a, b), slice(c, e)); zone = dd < rad + 3.5
                if (taken[reg][zone] | (gh[reg][zone] > FLOOR + 1) | (gh[reg][zone] < FLOOR - 2)).any(): continue
                depth = FLOOR - (dep if dp else np.maximum(1, np.floor(dep * (1 - dd * dd / (rad * rad)) + .5)))
                g = gh[reg]; g = np.where(dd < rad, depth, np.where(dd < rad + 2, np.minimum(g, FLOOR), g)); gh[reg] = g
                taken[reg] |= dd < rad + 2
                break

    # ---- caves (Alpha/Beta worm tunnels) ----
    def caves(s, r):
        w, d = s.W, s.D; any_ = False
        for cx in range((w + 15) // 16):
            for cz in range((d + 15) // 16):
                n = r.randrange(r.randrange(r.randrange(15) + 1) + 1)
                if r.randrange(5) != 0: n = 0
                if n == 0 and cx == (w + 15) // 32 and cz == (d + 15) // 32 and not any_: n = 1
                any_ |= n > 0
                for _ in range(n):
                    x, y, z = s.x0 + cx * 16 + r.randrange(16), Y0 + 3 + r.randrange(FLOOR - Y0), s.z0 + cz * 16 + r.randrange(16)
                    k = 1
                    if r.randrange(4) == 0: s.tunnel(r, x, y, z, 1 + r.random() * 6, 0, 0, -1, -1, .5); k += r.randrange(4)
                    for _ in range(k):
                        rad = r.random() * 2 + r.random()
                        if r.randrange(10) == 0: rad *= r.random() * r.random() * 3 + 1
                        s.tunnel(r, x, y, z, rad, r.random() * math.pi * 2, (r.random() - .5) / 4, 0, 0, 1)
        g = s.gh
        for _ in range(H):  # an opened surface drops the column's ground
            m = (g > Y0 + 1) & ~SOL[np.take_along_axis(s.m, np.clip(g - 1 - Y0, 0, H - 1)[..., None], 2)[..., 0]]
            m[0] = m[-1] = False; m[:, 0] = m[:, -1] = False
            if not m.any(): break
            g -= m

    def tunnel(s, r, x, y, z, radius, yaw, pitch, step, ln, ys):
        yc = pc = 0.0
        if ln <= 0: ln = 112 - r.randrange(28)
        room = step == -1
        if room: step = ln // 2
        branch = r.randrange(ln // 2) + ln // 4; steep = r.randrange(6) == 0
        while step < ln:
            cw = 1.5 + math.sin(step * math.pi / ln) * radius; cp = math.cos(pitch)
            x += math.cos(yaw) * cp; y += math.sin(pitch); z += math.sin(yaw) * cp
            pitch *= .92 if steep else .7; pitch += pc * .1; yaw += yc * .1; pc *= .9; yc *= .75
            pc += (r.random() - r.random()) * r.random() * 2; yc += (r.random() - r.random()) * r.random() * 4
            if not room and step == branch and radius > 1:
                s.tunnel(r, x, y, z, r.random() * .5 + .5, yaw - math.pi / 2, pitch / 3, step, ln, 1)
                s.tunnel(r, x, y, z, r.random() * .5 + .5, yaw + math.pi / 2, pitch / 3, step, ln, 1)
                return
            if room or r.randrange(4) != 0: s.carve(x, y, z, cw, cw * ys)
            step += 1

    def carve(s, x, y, z, cw, ch):
        w, d = s.W, s.D
        ax, bx = max(1, math.floor(x - cw) - s.x0 - 1), min(w - 2, math.floor(x + cw) - s.x0 + 1)
        az, bz = max(1, math.floor(z - cw) - s.z0 - 1), min(d - 2, math.floor(z + cw) - s.z0 + 1)
        ay, by = max(Y0 + 1, math.floor(y - ch) - 1), min(Y0 + H - 2, math.floor(y + ch) + 1)
        if ax > bx or az > bz or ay > by or s.near(int(x) - s.x0 - .5 + 0, int(z) - s.z0 - .5, 9 + cw): return
        sub = s.m[ax:bx + 1, az:bz + 1, ay - Y0:by + 2 - Y0]
        if (sub == WATER).any(): return
        ii, kk, yy = np.meshgrid(np.arange(ax, bx + 1), np.arange(az, bz + 1), np.arange(ay, by + 1), indexing="ij")
        dx, dz, dy = (ii + s.x0 + .5 - x) / cw, (kk + s.z0 + .5 - z) / cw, (yy + .5 - y) / ch
        cut = (dx * dx + dz * dz < 1) & (dy > -.7) & (dx * dx + dy * dy + dz * dz < 1)
        t = s.m[ax:bx + 1, az:bz + 1, ay - Y0:by + 1 - Y0]; t[cut & (t == STONE)] = AIR

    def cave_pools(s, r):
        """Underground pools: flood a cave-floor basin (simplified: no A* way-out check)."""
        w, d, m = s.W, s.D, s.m; want = max(1, w * d // 4000)
        fl = lambda x, z, y: m[x, z, y - Y0] == AIR and m[x, z, y + 1 - Y0] == AIR and m[x, z, y - 1 - Y0] == STONE
        placed = 0
        for _ in range(want * 60):
            if placed >= want: break
            sx, sz, sy = 4 + r.randrange(max(1, w - 8)), 4 + r.randrange(max(1, d - 8)), None
            if s.near(sx, sz, 14): continue
            for y in range(FLOOR - 3, Y0 + 2, -1):
                if fl(sx, sz, y) and s.gh[sx, sz] > y + 3: sy = y; break
            if sy is None: continue
            lvl, rad = sy + r.randrange(2), 2 + r.randrange(3)
            if sx - rad - 1 < 1 or sz - rad - 1 < 1 or sx + rad + 1 >= w - 1 or sz + rad + 1 >= d - 1: continue
            if any(s.near(x, z, 12) for x in range(sx - rad - 1, sx + rad + 2) for z in range(sz - rad - 1, sz + rad + 2)): continue
            if (m[sx - rad - 1:sx + rad + 2, sz - rad - 1:sz + rad + 2, sy - 2 - Y0:lvl + 2 - Y0] == WATER).any(): continue
            q, seen, n = deque([(sx, sz)]), {(sx, sz)}, 0
            while q:
                x, z = q.popleft(); fy = None
                for y in (sy, sy - 1):
                    if fl(x, z, y): fy = y; break
                if fy is None and fl(x, z, sy + 1) and lvl > sy: fy = sy + 1
                if fy is None or m[x, z, lvl + 1 - Y0] != AIR: continue
                m[x, z, fy - Y0:lvl + 1 - Y0] = WATER; n += 1
                for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, nz = x + a, z + b
                    if nx < 1 or nz < 1 or nx >= w - 1 or nz >= d - 1 or (nx, nz) in seen or math.hypot(nx - sx, nz - sz) > rad: continue
                    seen.add((nx, nz)); q.append((nx, nz))
            if n: placed += 1

    # ---- main ----
    def build(s):
        cfg, w, d, rng = s.cfg, s.W, s.D, s.rng; terrain = cfg.terrain
        if cfg.flat: terrain = "flat"        # curriculum stage 1: level ground at FLOOR, 4-high pillars / walls / huts / lava only, no water, trees, caves, hills
        bio, hills = terrain == "biomes", terrain in ("hills", "mixed"); trees = bio or terrain in ("forest", "mixed")
        if hills: s.hills()
        if bio: s.biomes()
        if terrain == "mixed":  # pond 2 deep flush with the surroundings
            for _ in range(30):
                r = 4 + s.ri(3); px, pz = r + 3 + s.ri(w - 2 * r - 6), r + 3 + s.ri(d - 2 * r - 6)
                if s.near(px, pz, 10 + r): continue
                xx, zz = np.meshgrid(np.arange(w), np.arange(d), indexing="ij"); mk = np.hypot(xx - px, zz - pz) < r
                s.gh[mk] = FLOOR - 2; s.pond |= mk; s.gh = relax(s.gh); break
        gh, pond = s.gh, s.pond  # (gh rebinds in relax: refetch below)
        solid = np.zeros((w, d), bool)
        for _ in range(cfg.pillars):  # 2x2 cover pillars, off the centre
            px, pz = 3 + s.ri(w - 7), 3 + s.ri(d - 7)
            if abs(px - w // 2) < 4 and abs(pz - d // 2) < 4: continue
            solid[px:px + 2, pz:pz + 2] = ~s.pond[px:px + 2, pz:pz + 2]
        for _ in range(cfg.walls):  # thin wall segments (6..18 long, 3 gap)
            hz = bool(rng.integers(2)); ln = 6 + s.ri(13)
            px, pz = 3 + s.ri(w - 6 - (ln if hz else 0)), 3 + s.ri(d - 6 - (0 if hz else ln)); gap = s.ri(ln - 3)
            for k in range(ln):
                x, z = (px + k, pz) if hz else (px, pz + k)
                if gap <= k < gap + 3 or s.near(x, z, 7) or s.pond[x, z]: continue
                solid[x, z] = True
        s.dark = np.zeros((w, d), bool)
        if cfg.dark > 0:
            placed, tries = 0, 0
            xx, zz = np.meshgrid(np.arange(w), np.arange(d), indexing="ij")
            while placed < cfg.dark * w * d and tries < 400:
                tries += 1; r = 5 + s.ri(8); bx, bz = s.ri(w), s.ri(d)
                if s.near(bx, bz, 12): continue
                mk = ~s.dark & (np.hypot(xx - bx, zz - bz) < r) & (s.dn >= 8 + 0.0)
                s.dark |= mk; placed += int(mk.sum())
        gh = s.gh
        s.m = np.zeros((w, d, H), np.uint8); y = np.arange(Y0, Y0 + H)[None, None, :]
        ring = np.zeros((w, d), bool); ring[0] = ring[-1] = True; ring[:, 0] = ring[:, -1] = True
        g3 = gh[..., None]
        s.m[(ring[..., None] | (y < g3) | (solid[..., None] & (y < g3 + 4)))] = STONE
        wet = s.pond[..., None] & (y >= g3) & (y < FLOOR); s.m[wet] = WATER
        poolr = None
        if bio:
            s.caves(random.Random(int(rng.integers(1 << 62)))); poolr = random.Random(int(rng.integers(1 << 62)))
        gh = s.gh
        if terrain == "mixed":  # ladder wall: 8 long, 6 high
            for _ in range(30):
                px, pz = 6 + s.ri(w - 20), 6 + s.ri(d - 14)
                if s.near(px + 4, pz, 12) or s.near(px + 4, pz - 1, 12): continue
                lx, g0 = px + 3, gh[px + 3, pz - 1]
                if any(s.pond[px + k, pz] or s.pond[px + k, pz - 1] or solid[px + k, pz] for k in range(8)): continue
                for k in range(8):
                    for yy in range(gh[px + k, pz], g0 + 6): s.set(px + k, yy, pz, STONE)
                for yy in range(g0, g0 + 6): s.set(lx, yy, pz - 1, LADDER)
                break
        if trees:
            count = w * d // (35 if bio else 70 if terrain == "forest" else 110); i = tries = 0
            while i < count and tries < count * 4:
                tries += 1; tx, tz = 4 + s.ri(w - 8), 4 + s.ri(d - 8); ht = 4 + s.ri(3); g = int(gh[tx, tz])
                if bio and rng.random() >= B_TREE[s.biome[tx, tz]]: continue
                if s.near(tx, tz, 7) or s.pond[tx, tz] or solid[tx, tz] or s.at(tx, g, tz) != AIR or s.at(tx, g - 1, tz) != STONE: continue
                i += 1
                for yy in range(ht): s.set(tx, g + yy, tz, LOG)
                for dy in range(-2, 2):
                    r = 2 if dy < 0 else 1
                    for a in range(-r, r + 1):
                        for b in range(-r, r + 1):
                            if a == 0 and b == 0 and dy < 1: continue
                            if abs(a) == r and abs(b) == r and (r == 2 or dy == 1): continue
                            x, z, yy = tx + a, tz + b, g + ht + dy
                            if s.at(x, yy, z) == AIR and not s.pond[tx + a, tz + b]: s.set(x, yy, z, LEAVES)
        if bio: s.cave_pools(poolr)
        if cfg.tools: s.tools(random.Random(int(rng.integers(1 << 62))), True, True)
        s.tfort = None
        if s.fort and cfg.tfort_share > 0:   # T-fortress (tfort.py): own rng stream, so the other draws of this map are unchanged
            from . import tfort; s.tfort = tfort.apply(s, s.seed, np.random.default_rng(s.seed + 7))
        s.sexit = None
        if s.small: s.tfort, s.sexit = s.small_arena(np.random.default_rng(s.seed + 11))   # small fenced arena (own rng stream): spawn rides on World.tfort
        top = np.isin(s.m, (STONE, LOG, DOOR))[..., ::-1]; has = top.any(2)
        s.roof = np.where(has, Y0 + H - 1 - top.argmax(2), Y0 - 1).astype(np.int32)
        s.exit = s.sexit if s.sexit is not None else s.clamp_in(w / 2 + .5, d - 1.5)

    def small_arena(s, rng):
        """Wall a small_size^2 region round the nest in with 2-thick full-height OBSIDIAN (breakable only in STRONG_SECONDS = 240 s, no climbing out), then pick the
        player spawn (dist min(spawn_dist, .31 small_size) from the nest) and the exit (inner edge, far side like the full map's) among interior cells reachable
        from the nest on foot (standable columns, steps <= 1). -> (spawn f32[3], exit f32[3]) in local coordinates."""
        S = min(int(s.cfg.small_size), s.W, s.D); lx, lz = s.W // 2 - S // 2, s.D // 2 - S // 2; hx, hz = lx + S, lz + S
        ring = np.ones((s.W, s.D), bool); ring[lx + 2:hx - 2, lz + 2:hz - 2] = False
        box = np.zeros((s.W, s.D), bool); box[lx:hx, lz:hz] = True; s.m[ring & box] = OBSIDIAN
        s.pond[ring & box] = False
        inner = lambda i, k: lx + 2 <= i < hx - 2 and lz + 2 <= k < hz - 2
        c = s.clamp_in(s.nx, s.nz); st = (int(c[0]), int(c[2])); seen = {st}; q = deque([st])
        while q:
            i, k = q.popleft()
            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (i + a, k + b)
                if n in seen or not inner(*n) or not s.dry(*n) or abs(int(s.gh[n]) - int(s.gh[i, k])) > 1: continue
                seen.add(n); q.append(n)
        cells = np.array(sorted(seen)); ctr = cells + .5
        dd = np.hypot(ctr[:, 0] - s.nx, ctr[:, 1] - s.nz); want = min(s.cfg.spawn_dist, .31 * S)
        ok = np.flatnonzero(np.abs(dd - want) < 1.5)
        j = ok[rng.integers(len(ok))] if len(ok) else int(np.argmin(np.abs(dd - want)))
        sp = np.array([cells[j][0] + .5, s.gh[tuple(cells[j])], cells[j][1] + .5], np.float32)
        e = int(np.argmin(np.hypot(ctr[:, 0] - s.nx, ctr[:, 1] - (hz - 3.5))))
        ex = np.array([cells[e][0] + .5, s.gh[tuple(cells[e])], cells[e][1] + .5], np.float32)
        return sp, ex

    # ---- tools ----
    def flat_air(s, i, k, g):
        if i < 2 or k < 2 or i >= s.W - 2 or k >= s.D - 2 or s.gh[i, k] != g: return False
        return s.at(i, g, k) == AIR and s.at(i, g - 1, k) == STONE and s.at(i, g + 1, k) == AIR and s.at(i, g + 2, k) == AIR

    def tools(s, r, lava, struct, lavaN=0, hutN=0, fenceN=0):
        w, d, area = s.W, s.D, s.W * s.D
        if lava:
            n, k, tries = lavaN or max(3, area // 900), 0, 0
            while k < n and tries < n * 40:
                tries += 1; cx, cz = 5 + r.randrange(max(1, w - 10)), 5 + r.randrange(max(1, d - 10)); g, rad = int(s.gh[cx, cz]), 1 + r.randrange(2)
                if s.near(cx, cz, 16 + rad) or math.hypot(cx - w / 2.0, cz - (d - 2)) < 9 + rad: continue
                if not all(s.flat_air(cx + a, cz + b, g) for a in range(-rad - 1, rad + 2) for b in range(-rad - 1, rad + 2)): continue
                for a in range(-rad, rad + 1):
                    for b in range(-rad, rad + 1):
                        if a * a + b * b > rad * rad + 1: continue
                        s.set(cx + a, g - 1, cz + b, LAVA); s.set(cx + a, g - 2, cz + b, LAVA)
                k += 1
            cave, k, tries = 0 if s.cfg.flat else max(2, area // 1200), 0, 0
            while k < cave and tries < 400:
                tries += 1; cx, cz = 3 + r.randrange(max(1, w - 6)), 3 + r.randrange(max(1, d - 6)); g = int(s.gh[cx, cz])
                y = Y0 + 3 + r.randrange(max(1, g - Y0 - 8))
                if s.near(cx, cz, 10) or s.at(cx, y, cz) != AIR or s.at(cx, y - 1, cz) != STONE or s.at(cx, y + 1, cz) != AIR: continue
                made = 0
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        if s.at(cx + a, y, cz + b) == AIR and s.at(cx + a, y - 1, cz + b) == STONE and s.at(cx + a, y - 2, cz + b) == STONE and r.randrange(3) > 0:
                            s.set(cx + a, y - 1, cz + b, LAVA); made += 1
                if made: k += 1
        if struct:
            nh, nf = hutN or max(2, area // 800), fenceN or max(2, area // 700)
            k = tries = 0
            while k < nh and tries < nh * 400:
                tries += 1; hx, hz = 4 + r.randrange(max(1, w - 9)), 4 + r.randrange(max(1, d - 9)); g = int(s.gh[hx, hz])
                if s.near(hx + 2, hz + 2, 13): continue
                if not all(s.flat_air(hx + a, hz + b, g) for a in range(5) for b in range(5)): continue
                ruin, east = r.random() < .5, r.random() < .5
                for a in range(5):
                    for b in range(5):
                        wall = a in (0, 4) or b in (0, 4)
                        if wall:
                            for y in range(3):
                                if not ruin or r.randrange(10) > 2 + (3 - y): s.set(hx + a, g + y, hz + b, LOG)
                        if not ruin: s.set(hx + a, g + 3, hz + b, STONE)
                dx, dz = (hx + 4, hz + 2) if east else (hx + 2, hz + 4); wx, wz = (hx, hz + 2) if east else (hx + 2, hz)
                if not ruin or r.random() < .5: s.set(dx, g, dz, DOOR); s.set(dx, g + 1, dz, DOOR)
                else: s.set(dx, g, dz, AIR); s.set(dx, g + 1, dz, AIR)
                if not ruin or r.random() < .5: s.set(wx, g + 1, wz, TRAP)
                k += 1
            k = tries = 0
            while k < nf and tries < nf * 40:
                tries += 1; ln = 5 + r.randrange(5); fx, fz = 4 + r.randrange(max(1, w - 9 - ln)), 4 + r.randrange(max(1, d - 9 - ln)); g = int(s.gh[fx, fz])
                ax = r.random() < .5
                if s.near(fx, fz, 9): continue
                if not all(s.flat_air(fx + (i if ax else 0), fz + (0 if ax else i), g) for i in range(ln)): continue
                for i in range(ln): s.set(fx + (i if ax else 0), g, fz + (0 if ax else i), GATE if i == ln // 2 else FENCE)
                k += 1

    # ---- standing / exit ----
    def st(s, i, y, k):
        a, b = s.at(i, y, k), s.at(i, y - 1, k)
        return (not SOL[a]) and a not in (LAVA, C.FIRE) and b != LAVA and not SOL[s.at(i, y + 1, k)] and \
            ((SOL[b] and not C.TALL[b]) or a == LADDER or a == WATER or b == WATER or b == LADDER)
    def dry(s, i, k):
        g = int(s.gh[i, k]); return s.st(i, g, k) and s.at(i, g, k) != WATER
    def clamp_in(s, x, z):
        x, z = max(1.5, min(s.W - 1.5, x)), max(1.5, min(s.D - 1.5, z)); cx, cz = int(x), int(z)
        if s.dry(cx, cz): return np.array([x, s.gh[cx, cz], z], np.float32)
        for r in range(1, max(s.W, s.D)):
            for a in range(-r, r + 1):
                for b in range(-r, r + 1):
                    i, k = cx + a, cz + b
                    if 0 < i < s.W - 1 and 0 < k < s.D - 1 and s.dry(i, k): return np.array([i + .5, s.gh[i, k], k + .5], np.float32)
        return np.array([s.nx, FLOOR, s.nz], np.float32)

def make_world(seed, cfg, fort=False, small=False):
    """One map as numpy arrays with the World field names (break/change state zeroed). fort: build the T-fortress (needs cfg.tfort_share > 0).
    small: wall a cfg.small_size^2 arena round the nest in (needs cfg.small_share > 0; wins over fort)."""
    g = Gen(seed, cfg, fort, small); g.build()
    torch = np.zeros((C.NTORCH, 3), np.int32); t = np.array(g.torches, np.int32).reshape(-1, 3)[:C.NTORCH]; torch[:len(t)] = t
    return dict(blocks=g.m, roof=g.roof, gh=g.gh.astype(np.int32), dark=g.dark, torch=torch, torch_n=np.int32(len(t)),
                nest=np.array([cfg.x0 + cfg.W // 2 + .5, FLOOR, cfg.z0 + cfg.D // 2 + .5], np.float32),
                exit=np.array([g.exit[0] + cfg.x0, g.exit[1], g.exit[2] + cfg.z0], np.float32),
                **(dict(tfort=(g.tfort + np.array([cfg.x0, 0, cfg.z0], np.float32)) if g.tfort is not None else np.full(3, np.nan, np.float32)) if cfg.tfort_share > 0 or cfg.small_share > 0 else {}),
                brk_cell=np.zeros((C.NBRK, 3), np.int32), brk_prog=np.zeros(C.NBRK, np.float32), brk_on=np.zeros(C.NBRK, bool),
                chg_cell=np.zeros((C.NCHG, 3), np.int32), chg_old=np.zeros(C.NCHG, np.uint8), chg_n=np.int32(0))

def to_world(w):
    """make_world dict -> one World (map 0, base = its blocks)."""
    return World.build(**{k: jnp.asarray(v) for k, v in w.items()})

def make_bank(seed, n, cfg):
    """n maps: a World whose leaves carry a leading map axis M = n (map = arange(n), empty overlays) and whose `base` u8[M, W, D, H] is the shared terrain.
    Pick worlds with take(bank, idx): the base stays unbatched (vmap in_axes None), the per-map side arrays (bit planes, roof, gh, ...) are indexed by map."""
    from . import world as WLD
    # tfort_share: a stratified fraction of the maps carries the T-fortress (map i if floor((i + 1) share) > floor(i share): share 1 = all, .25 = every 4th)
    # small_share: same stratification; a map selected for both is small (the T-fortress is skipped)
    strat = lambda sh, i: int((i + 1) * sh) > int(i * sh)
    ws = [make_world(seed * 100003 + i, cfg, strat(cfg.tfort_share, i), strat(cfg.small_share, i)) for i in range(n)]
    f = {k: jnp.asarray(np.stack([w[k] for w in ws])) for k in World._fields if k in ws[0] and k != "blocks"}
    base = jnp.asarray(np.stack([w["blocks"] for w in ws]))
    pk = lambda tab: jnp.stack([WLD.pack(w["blocks"], tab) for w in ws])
    return World(base=base, map=jnp.arange(n, dtype=jnp.int32), solid=pk(WLD.TAB_SOLID), opq=pk(WLD.TAB_OPAQUE),
                 ovl=jnp.full((n, C.NOV), -1, jnp.int32), ovl_n=jnp.zeros(n, jnp.int32), **f)

def take(bank, idx):
    """Worlds idx (int array [B]) of a make_bank bank: every leaf indexed by map except the shared base."""
    idx = jnp.asarray(idx, jnp.int32)
    return World(**{k: getattr(bank, k) if k == "base" or getattr(bank, k) is None else getattr(bank, k)[idx] for k in World._fields})

# ---- spawn (Arena.place / newPlayers) and base/fort hut (PlayerBase.Base) ----
class _V:  # numpy world view with Gen-like standing queries in world coordinates
    def __init__(s, w, cfg):
        s.w, s.cfg = w, cfg; s.W, s.D = cfg.W, cfg.D; s.gh = w["gh"]; s.nx, s.nz = cfg.W / 2 + .5, cfg.D / 2 + .5
    def at(s, i, y, k):
        if i < 0 or k < 0 or i >= s.W or k >= s.D or y < Y0: return STONE
        return AIR if y >= Y0 + H else s.w["blocks"][i, k, y - Y0]
    st, dry, clamp_in = Gen.st, Gen.dry, Gen.clamp_in

def _reach(v):
    """Columns connected to the nest on foot (4-neighbour, up <= 1, down <= 3): stands in for room.path()."""
    gh = v.gh; ci, ck = int(v.nx), int(v.nz); ok = np.zeros((v.W, v.D), bool)
    if not v.st(ci, int(gh[ci, ck]), ck): return ok
    q = deque([(ci, ck)]); ok[ci, ck] = True
    while q:
        i, k = q.popleft(); y = int(gh[i, k])
        for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n, m = i + a, k + b
            if 0 < n < v.W - 1 and 0 < m < v.D - 1 and not ok[n, m] and -1 <= gh[n, m] - y <= 3 + 0 and v.st(n, int(gh[n, m]), m): ok[n, m] = True; q.append((n, m))
    return ok

def spawn(world_np, cfg, rng, layout="mixed", ok=None):
    """(echo_pos f32[E,3], player_pos f32[3]) in world coordinates. Echoes by layout ring | groups | scatter (mixed = one of them);
    the player spawn_dist from the nest at a random angle (smart raider). Positions are standable, free-headroom cells connected to the nest."""
    v = _V(world_np, cfg); ok = _reach(v) if ok is None else ok; E = cfg.echoes
    def cell(x, z):
        p = v.clamp_in(x, z); return np.array([math.floor(p[0]) + .5, p[1], math.floor(p[2]) + .5], np.float32)
    def good(p):
        i, k, y = int(p[0]), int(p[2]), int(p[1]); return ok[i, k] and not any(SOL[v.at(i, y + c, k)] for c in range(2))
    nest = np.array([v.nx, FLOOR, v.nz])
    kind = layout if layout != "mixed" else ["ring", "groups", "scatter"][int(rng.integers(3))]
    pos = []
    if kind == "ring":
        for i in range(E):
            a = 2 * math.pi * i / E; p = cell(v.nx + math.cos(a) * 3, v.nz + math.sin(a) * 3); pos.append(p if good(p) else cell(v.nx, v.nz))
    else:
        k = 2 + int(rng.integers(2)) if kind == "groups" else E; cen = []
        for tries in range(400):
            if len(cen) >= k: break
            p = cell(rng.random() * v.W, rng.random() * v.D); sep = 24 * (1 - tries / 400)
            if all(math.hypot(p[0] - o[0], p[2] - o[2]) >= sep for o in cen) and good(p): cen.append(p)
        if not cen: cen.append(cell(v.nx, v.nz))
        for i in range(E):
            at = cen[i % len(cen)]; j = cell(at[0] + rng.random() * 6 - 3, at[2] + rng.random() * 6 - 3) if kind == "groups" else at
            pos.append(j if good(j) else at)
    ang = rng.random() * 2 * math.pi
    pp = cell(v.nx + math.cos(ang) * cfg.spawn_dist, v.nz + math.sin(ang) * cfg.spawn_dist)
    for _ in range(20):
        if good(pp): break
        ang = rng.random() * 2 * math.pi; pp = cell(v.nx + math.cos(ang) * cfg.spawn_dist, v.nz + math.sin(ang) * cfg.spawn_dist)
    off = np.array([cfg.x0, 0, cfg.z0], np.float32)
    return np.stack(pos).astype(np.float32) + off, pp.astype(np.float32) + off

def base_cells(cx, cz, gy, block=None):
    """PlayerBase.Base(cx, cz, gy, block): 5x5 hut, interior 3x3x2, roof, door south. block None/stone/obsidian/mixed/sealed. Cells (x,y,z,type) in world coords."""
    sealed, mixed = block == "sealed", block == "mixed"
    wall = STONE if mixed or block in (None, "stone") else OBSIDIAN if sealed or block == "obsidian" else {"brick": BRICK}[block]
    strong = OBSIDIAN if mixed else wall; out = []
    for dx in range(-2, 3):
        for dz in range(-2, 3):
            w_ = abs(dx) == 2 or abs(dz) == 2; out.append((cx + dx, gy + 2, cz + dz, strong))
            if w_:
                for y in range(2): out.append((cx + dx, gy + y, cz + dz, (OBSIDIAN if sealed else DOOR) if dx == 0 and dz == 2 else strong if dz == -2 else wall))
    return out, (OBSIDIAN if sealed else STONE)

def add_base(world_np, cfg, cx, cz, block=None):
    """Build a player base/fort in place (PlayerBase.Base.apply). cx, cz world cells. Returns the bed cell (spawn inside)."""
    m = world_np["blocks"]; gy = int(world_np["gh"][cx - cfg.x0, cz - cfg.z0]); cells, floor = base_cells(cx, cz, gy, block)
    def put(x, y, z, t):
        i, k = x - cfg.x0, z - cfg.z0
        if 0 <= i < cfg.W and 0 <= k < cfg.D and Y0 <= y < Y0 + H: m[i, k, y - Y0] = t
    for dx in range(-2, 3):
        for dz in range(-2, 3):
            x, z = cx + dx, cz + dz
            if abs(dx) < 2 and abs(dz) < 2: put(x, gy - 1, z, floor); put(x, gy, z, AIR); put(x, gy + 1, z, AIR)
            else:
                y = gy - 1
                while y > gy - 6 and not SOL[m[x - cfg.x0, z - cfg.z0, y - Y0]]: put(x, y, z, STONE); y -= 1
    for x, y, z, t in cells: put(x, y, z, t)
    return np.array([cx - .5, gy, cz - .5], np.float32)
