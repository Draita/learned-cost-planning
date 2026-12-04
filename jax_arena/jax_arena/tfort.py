"""T-fortress anti-cheese map feature (Cfg.tfort_share). Shared spec with Java arena/TFort.java: `layout(seed)` is a pure integer function (SplitMix64) and both
sides must return the identical block list (tests/test_tfort.py + arena TFortTest read the same golden tests/data/tfort_golden.json).

Local frame (u, v): bar u in [0, L1) x v in [0, 7), stem u in [su, su + 5) x v in [7, 7 + L2), su = (L1 - 5) / 2. Footprint F = bar + stem; interior I = F eroded by one
(4-neighbours), boundary B = F - I = the 1-thick wall ring (4 high). Then, in write order (later wins):
  moat   lava 2 deep (y -1, -2) in the Chebyshev ring of width m (1..3) round F, air at y 0..1; partially open (30 %): no moat on the top side (v < 0) or the stem end
  floor  F: y -1 stone; interior y 0..3 air
  walls  B, y 0..3, stone / obsidian in runs (flip chance 1/4 per cell, sorted order)
  doors  1..3 of 6 faces: 1 wide x 2 high DOOR, with a stone causeway (y -1, -2) across the moat so the fort stays reachable and the player can still leave
  slits  2..5 wall cells with y 2 air (arrow slits)
  towers 1..2 at the bar ends: 3x3 solid with a ladder column (height 6..9) or a 1x1 pillar
  holes  1..3 floor pits 1x1, 2 deep (a crouching player is below the floor line)
  spawn  loot room: bar end A, bar end B or the stem end; the player starts there (and must still reach the room exit).
y is relative to the ground feet height gy (floor block = gy - 1). Output cells (x, y, z, type) are relative to the footprint centre (L1 / 2, (7 + L2) / 2) rotated by
r * 90 degrees; sorted. The caller flattens the pad (ground at gy, air above) first."""
from . import consts as C
from .consts import AIR, STONE, OBSIDIAN, LAVA, DOOR, LADDER

M64 = (1 << 64) - 1

class Rng:
    """SplitMix64; nextInt(n) = (next() >>> 33) % n. Identical in TFort.java."""
    def __init__(s, seed): s.s = seed & M64
    def next(s):
        s.s = (s.s + 0x9E3779B97F4A7C15) & M64; z = s.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64; z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)
    def int(s, n): return (s.next() >> 33) % n

def layout(seed):
    """-> dict(cells=[(x, y, z, type)] sorted, spawn=(x, z), radius=int half-extent incl. moat, params=dict)."""
    r = Rng(seed * 0x2545F4914F6CDD1D + 12345); rot = r.int(4); L1 = 17 + 2 * r.int(3); L2 = 9 + r.int(5); m = 1 + r.int(3)
    partial = r.int(10) < 3; flank = r.int(2); L = 7 + L2; su = (L1 - 5) // 2
    F = {(u, v) for u in range(L1) for v in range(7)} | {(u, v) for u in range(su, su + 5) for v in range(7, L)}
    I = {(u, v) for (u, v) in F if all(n in F for n in ((u + 1, v), (u - 1, v), (u, v + 1), (u, v - 1)))}
    B = sorted(F - I); Is = sorted(I)
    W = {}
    for u in range(-m, L1 + m):
        for v in range(-m, L + m):
            if (u, v) in F or all((u + a, v + b) not in F for a in range(-m, m + 1) for b in range(-m, m + 1)): continue
            if partial and (v < 0 if flank == 0 else v >= L): continue
            for y in (-1, -2): W[(u, y, v)] = LAVA
            for y in (0, 1): W[(u, y, v)] = AIR
    for (u, v) in F:
        W[(u, -1, v)] = STONE
        if (u, v) in I:
            for y in range(4): W[(u, y, v)] = AIR
    mat = OBSIDIAN if r.int(2) else STONE
    for (u, v) in B:
        if r.int(4) == 0: mat = STONE if mat == OBSIDIAN else OBSIDIAN
        for y in range(4): W[(u, y, v)] = mat
    faces = [(L1 // 2, 0, 0, -1), (0, 5, -1, 0), (L1 - 1, 5, 1, 0), (L1 // 2, L - 1, 0, 1), (su, 7 + L2 // 2, -1, 0), (su + 4, 7 + L2 // 2, 1, 0)]
    nd = 1 + r.int(3)
    for i in range(nd):
        j = i + r.int(6 - i); faces[i], faces[j] = faces[j], faces[i]
    doors = faces[:nd]; dcell = {(u, v) for u, v, _, _ in doors}; inner = {(u - du, v - dv) for u, v, du, dv in doors}
    for (u, v, du, dv) in doors:
        W[(u, 0, v)] = DOOR; W[(u, 1, v)] = DOOR
        for k in range(1, m + 1):
            for y in (-1, -2): W[(u + du * k, y, v + dv * k)] = STONE
            for y in (0, 1): W[(u + du * k, y, v + dv * k)] = AIR
    cand = [c for c in B if c not in dcell]
    for _ in range(2 + r.int(4)):
        u, v = cand[r.int(len(cand))]; W[(u, 2, v)] = AIR
    nt = 1 + r.int(2); ends = [r.int(2)] if nt == 1 else [0, 1]; blocked = set(); spawn_arm = None
    for e in ends:
        kind = r.int(2); h = 6 + r.int(4); tm = OBSIDIAN if r.int(2) else STONE; u0 = 1 if e == 0 else L1 - 4
        if kind == 0:
            for u in range(u0, u0 + 3):
                for v in range(1, 4):
                    blocked.add((u, v))
                    for y in range(h): W[(u, y, v)] = tm
            blocked.add((u0 + 1, 4))
            for y in range(h): W[(u0 + 1, y, 4)] = LADDER
        else:
            u = u0 + 1; blocked.add((u, 2))
            for y in range(h): W[(u, y, 2)] = tm
    arm = r.int(3); sp = [(5, 3), (L1 - 6, 3), (L1 // 2, L - 3)][arm]
    near = {(sp[0] + a, sp[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)}
    hc = [c for c in Is if c not in blocked and c not in near and c not in inner]
    for _ in range(1 + r.int(3)):
        u, v = hc[r.int(len(hc))]
        for y in (-1, -2): W[(u, y, v)] = AIR
    cu, cv = L1 // 2, L // 2
    rt = [lambda a, b: (a, b), lambda a, b: (-b, a), lambda a, b: (-a, -b), lambda a, b: (b, -a)][rot]
    cells, rad = [], 0
    for (u, y, v), t in W.items():
        x, z = rt(u - cu, v - cv); cells.append((x, y, z, int(t))); rad = max(rad, abs(x), abs(z))
    sx, sz = rt(sp[0] - cu, sp[1] - cv)
    return dict(cells=sorted(cells), spawn=(sx, sz), radius=rad + 1, params=dict(rot=rot, L1=L1, L2=L2, moat=m, partial=partial, doors=nd, arm=arm))

def site(rng, gh, nest, dist, radius):
    """Pad centre (i, k) in local grid indices: an angle (rng) round the nest at `dist`, retried over 24 angles, with the pad inside the map margin and >= 20 from the nest."""
    import math
    W, D = gh.shape; a0 = rng.random() * 2 * math.pi
    for t in range(24):
        a = a0 + t * 2 * math.pi / 24 + (t // 8) * .13
        for d in (dist, dist * .8, dist * 1.15):
            i, k = int(nest[0] + math.cos(a) * d), int(nest[1] + math.sin(a) * d)
            if radius + 4 <= i < W - radius - 4 and radius + 4 <= k < D - radius - 4 and math.hypot(i - nest[0], k - nest[1]) >= 20: return i, k
    return None

def apply(g, seed, rng):
    """Build the fortress into Gen `g` (worldgen.Gen: g.m [W, D, H], g.gh, g.pond, g.dark local arrays), before the roof is computed.
    -> spawn feet position (local grid coordinates, f32[3]) or None when no site fits."""
    import numpy as np
    lay = layout(seed); R = lay["radius"] + 2; s = site(rng, g.gh, (g.nx, g.nz), g.cfg.spawn_dist, R)
    if s is None: return None
    ci, ck = s; gy = int(g.gh[ci, ck]); H0 = C.H
    sl = (slice(ci - R, ci + R + 1), slice(ck - R, ck + R + 1))
    blk = g.m[sl]; blk[:, :, :max(0, gy - C.Y0)] = STONE; blk[:, :, max(0, gy - C.Y0):min(H0, gy - C.Y0 + 14)] = AIR
    g.gh[sl] = gy; g.pond[sl] = False; g.dark[sl] = False
    for x, y, z, t in lay["cells"]:
        yy = gy + y - C.Y0
        if 0 <= yy < H0: g.m[ci + x, ck + z, yy] = t
    sx, sz = lay["spawn"]
    return np.array([ci + sx + .5, gy, ck + sz + .5], np.float32)
