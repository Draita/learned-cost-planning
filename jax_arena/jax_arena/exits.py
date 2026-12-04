"""Player-room exits (Cfg.exits): the openings of the player's FloodSpace scan = HuntPlanner.exits (DirectorHunt.exits(liveView)).
Java FloodSpace.scan: Dijkstra from the player's cell over walk 1 / jump 1.5 / crawl 3 / swim 2 / fall 1 + .25 k (k <= 8) / climb 1.5 moves, radius 32; every move from a
COVER cell (y <= Room.roof of its column) onto a DIRECT cell lands in `exposed` instead of being expanded; exposed cells are grouped (4 directions x dy -1..1) and each group's
cheapest cell is an opening (odds 0.5 = the predictor's p(60) timing prior). exits() is empty unless the scan is enclosed, i.e. the player's own cell is COVER.
ROOFLESS: a player under open sky (start DIRECT) whose head-height wall rays (16 rays, step .5, 32 blocks, >= 10 hit) leave 1-2 gaps is a "ROOFLESS" room: exits = the gap midpoints (feet level),
the flood openings are discarded (FloodSpace.scan roofless / gaps()). With 0 or >= 3 gaps (or < 10 hits) kind is OPEN -> empty.
Not ported: blockedOpening (glass / doors with open air behind), `known` (remembered openings that are shut now), the 16384-cell budget, the 100-tick scan cache,
unexplored cells at the grid edge. Window: columns +-32 around the player, levels [sy - BELOW, sy - BELOW + LY) (clamped into the grid).
Ties for a group's cheapest cell break to the lowest window index (Java: first in hash order); the 8 cheapest groups are kept.
exits_at(w, cfg, pos) -> f32[NE, 4] (x, y, z, odds; NaN rows unused). kernels="warp" runs the flood as ONE kernel per world (warp_exits.py), else the jax fallback below."""
import jax, jax.numpy as jnp
from . import consts as C, world as Wd

R = 32; NA = 2 * R + 1; LY = 16; BELOW = 6; NE = 8; MAXIT = 160; ODDS = 0.5
INF = jnp.inf
MOVES4 = ((1, 0), (-1, 0), (0, 1), (0, -1))

def window(w, cfg, pos):
    """-> (types u8[NA, NA, LY], roof i32[NA, NA], (i0, k0, yo) i32 window origin in grid cells, (a, b, l) start cell in window coordinates)."""
    c = jnp.floor(pos + jnp.asarray([0, 1e-3, 0], pos.dtype)).astype(jnp.int32)   # feet exactly on a block top must not floor below it (f32 drift)
    ix, kz, iy = c[0] - jnp.int32(cfg.x0), c[2] - jnp.int32(cfg.z0), c[1] - jnp.int32(C.Y0)
    i0 = jnp.clip(ix - R, 0, cfg.W - NA).astype(jnp.int32); k0 = jnp.clip(kz - R, 0, cfg.D - NA).astype(jnp.int32); yo = jnp.clip(iy - BELOW, 0, C.H - LY).astype(jnp.int32)
    t = Wd.window(w, cfg, i0, k0, NA, NA)
    t = jax.lax.dynamic_slice(t, (jnp.int32(0), jnp.int32(0), yo), (NA, NA, LY))
    roof = jax.lax.dynamic_slice(w.roof, (i0, k0), (NA, NA))
    return t, roof, (i0, k0, yo), (ix - i0, kz - k0, iy - yo)

def _sh(x, dx, dz, dl, fill):
    """y[a, b, l] = x[a + dx, b + dz, l + dl], `fill` outside."""
    p = max(abs(dx), abs(dz), abs(dl))
    if p == 0: return x
    xp = jnp.pad(x, ((p, p), (p, p), (p, p)), constant_values=fill)
    return xp[p + dx:p + dx + x.shape[0], p + dz:p + dz + x.shape[1], p + dl:p + dl + x.shape[2]]

def moves(t):
    """List of (dx, dz, dl, cost f32[NA, NA, LY] with inf = invalid) in the SOURCE frame."""
    S = jnp.asarray(C.SOLID)[t]; Lq = jnp.asarray(C.LIQUID)[t]; Lad = t == C.LADDER
    Wl = S & (t != C.DOOR_O) & (t != C.TRAP_O)
    inf = jnp.float32(jnp.inf); out = []
    for dx, dz in MOVES4:
        Sd = lambda dl: _sh(S, dx, dz, dl, True); Wdl = lambda dl: _sh(Wl, dx, dz, dl, True); Ld = lambda dl: _sh(Lq, dx, dz, dl, False)
        jump = ~Wdl(1) & Sd(0) & ~_sh(S, 0, 0, 2, False)
        out.append((dx, dz, 1, jnp.where(jump, 1.5, inf)))
        floor = Sd(-1); water = Ld(0) | Ld(-1)
        walk = ~Wdl(0) & (floor | water)
        out.append((dx, dz, 0, jnp.where(walk, jnp.where(~floor, 2.0, jnp.where(Wdl(1), 3.0, 1.0)), inf)))
        air = ~Sd(0) & ~Sd(1) & ~water
        for k in range(1, 9):
            air = air & ~Sd(-k)
            out.append((dx, dz, -k, jnp.where(air & Sd(-k - 1), 1.0 + .25 * k, inf)))
    for dl in (1, -1):
        up = _sh(Lad, 0, 0, dl, False)
        ok = (up | Lad) & ~_sh(S, 0, 0, dl, True) & (True if dl < 0 else ~_sh(S, 0, 0, 2, False))
        out.append((0, 0, dl, jnp.where(ok, 1.5, inf)))
    return out

def flood(t, roof, org, start):
    """-> (cost f32[NA, NA, LY]: Dijkstra cost on expanded COVER cells, exposure cost on exposed DIRECT cells; cov bool). Pure jax fallback (Bellman rounds to a fixpoint)."""
    i0, k0, yo = org; sa, sb, sl = start
    ms = moves(t)
    ly = jnp.arange(LY, dtype=jnp.int32)
    cov = (C.Y0 + yo + ly)[None, None, :] <= roof[:, :, None]
    ar = jnp.arange(NA, dtype=jnp.int32)
    rad = ((ar[:, None, None] - sa) ** 2 + (ar[None, :, None] - sb) ** 2 + (ly[None, None, :] - sl) ** 2) <= R * R
    D0 = jnp.full((NA, NA, LY), INF, jnp.float32).at[sa, sb, sl].set(0.0)
    def pull(D):
        best = jnp.full(D.shape, INF, jnp.float32)
        for dx, dz, dl, c in ms: best = jnp.minimum(best, _sh(D + c, -dx, -dz, -dl, INF))
        return best
    def body(c):
        D, _, n = c
        Dn = jnp.minimum(D, jnp.where(cov & rad, pull(D), INF))
        return Dn, jnp.any(Dn < D), n + 1
    D, _, _ = jax.lax.while_loop(lambda c: c[1] & (c[2] < MAXIT), body, (D0, jnp.bool_(True), jnp.int32(0)))
    return jnp.where(cov, D, pull(D)), cov

def groups(cost, cov):
    """Exposed cells (DIRECT, finite cost) -> f32[NE, 4] window cells (a, b, l, cost) of each group's cheapest cell, the NE cheapest groups, NaN rows unused."""
    ex = ~cov & jnp.isfinite(cost); N = NA * NA * LY
    idx = jnp.arange(N, dtype=jnp.int32).reshape(NA, NA, LY)
    lab0 = jnp.where(ex, idx, N)
    def step(c):
        lab, _, n = c
        nl = lab
        for dx, dz in MOVES4:
            for dl in (-1, 0, 1): nl = jnp.minimum(nl, _sh(lab, dx, dz, dl, N))
        nl = jnp.where(ex, nl, N)
        return nl, jnp.any(nl != lab), n + 1
    lab, _, _ = jax.lax.while_loop(lambda c: c[1] & (c[2] < MAXIT), step, (lab0, jnp.bool_(True), jnp.int32(0)))
    lf, cf = lab.ravel(), jnp.where(ex, cost, INF).ravel()
    gmin = jax.ops.segment_min(cf, lf, num_segments=N + 1)
    is_min = ex.ravel() & (cf == gmin[lf])
    rep = jax.ops.segment_min(jnp.where(is_min, jnp.arange(N, dtype=jnp.int32), N), lf, num_segments=N + 1)
    score = jnp.where(is_min & (jnp.arange(N) == rep[lf]), cf, INF)
    v, ii = jax.lax.top_k(-score, NE)
    a, b, l = ii // (NA * LY), (ii // LY) % NA, ii % LY
    fin = jnp.isfinite(v)
    return jnp.stack([a, b, l, -v], -1).astype(jnp.float32), fin

def to_world(cells, fin, cfg, org):
    i0, k0, yo = org
    f = jnp.float32
    x = cfg.x0 + i0 + cells[:, 0] + .5; y = C.Y0 + yo + cells[:, 2]; z = cfg.z0 + k0 + cells[:, 1] + .5
    e = jnp.stack([x, y, z, jnp.full(NE, ODDS, f)], -1).astype(f)
    return jnp.where(fin[:, None], e, jnp.nan)

def covered(w, cfg, pos):
    """bool[]: the player's feet cell is COVER (y <= roof of its column), as exits_at / FloodSpace see the start."""
    c = jnp.floor(pos + jnp.asarray([0, 1e-3, 0], pos.dtype)).astype(jnp.int32)
    i, k = jnp.clip(c[0] - jnp.int32(cfg.x0), 0, cfg.W - 1), jnp.clip(c[2] - jnp.int32(cfg.z0), 0, cfg.D - 1)
    return c[1] <= w.roof[i, k]

def exits_at(w, cfg, pos):
    """f32[NE, 4] exits of the flood scan from `pos` (the player's feet); flood openings when the player's cell is COVER; ROOFLESS gaps when under open sky in a walled-in spot; else all NaN (kind OPEN)."""
    t, roof, org, start = window(w, cfg, pos)
    if cfg.kernels in ("warp", "fused"):
        from . import warp_exits
        cells, fin = warp_exits.groups(t, roof, org, start)
    else:
        cost, cov = flood(t, roof, org, start)
        cells, fin = groups(cost, cov)
    inside = (C.Y0 + org[2] + start[2]) <= roof[start[0], start[1]]
    fl = to_world(cells, fin & inside, cfg, org)
    gp, _, rl = gaps(t, start, cfg, org)
    return jnp.where(inside, fl, jnp.where(rl, gp, jnp.nan))


def _ray_tables():
    import numpy as np
    a = 2 * np.pi * np.arange(RAYS)[:, None] / RAYS; tt = .5 * (np.arange(1, 2 * R + 1))[None, :]
    rx, rz = .5 + np.cos(a) * tt, .5 + np.sin(a) * tt          # hit point relative to the start cell corner (Java: sx + .5 + dx * t)
    fx, fz = np.floor(rx), np.floor(rz)
    return fx.astype(np.int32), fz.astype(np.int32), (rx - fx).astype(np.float32), (rz - fz).astype(np.float32)
RAYS = 16
_RT = _ray_tables()

def gaps(t, start, cfg, org):
    """FloodSpace.gaps for the ROOFLESS kind -> (f32[NE, 4] world exits, bool[NE] valid, bool roofless). Rays at the start's head level (feet cell + 1); out of the grid = stone (Room.at)."""
    fx, fz, qx, qz = (jnp.asarray(v) for v in _RT)
    sa, sb, sl = start; i0, k0, yo = org
    a, b = sa + fx, sb + fz; l = sl + 1
    inside = (a >= 0) & (a < NA) & (b >= 0) & (b < NA) & (l < LY)
    S = jnp.asarray(C.SOLID)[t][jnp.clip(a, 0, NA - 1), jnp.clip(b, 0, NA - 1), jnp.minimum(l, LY - 1)]
    S = S | ~inside
    hit = S.any(1); j = jnp.argmax(S, 1)                     # first solid sample per ray
    cnt = hit.sum()
    ar = jnp.arange(RAYS)
    left = (ar - 1) % RAYS
    nxt = (ar[:, None] + ar[None, :]) % RAYS
    right = nxt[ar, jnp.argmax(hit[nxt], 1)]
    start_gap = ~hit & hit[left]
    ja, jb = j[left], j[right]
    def mid(f, q):
        fa, fb = f[left, ja], f[right, jb]; return (fa + fb + jnp.floor(q[left, ja] + q[right, jb]).astype(jnp.int32)) // 2
    mx, mz = mid(fx, qx), mid(fz, qz)
    n = start_gap.sum()
    roofless = (cnt >= RAYS * 5 // 8) & (n >= 1) & (n <= 2)
    order = jnp.argsort(~start_gap, stable=True)[:NE]       # gaps in ray order first
    ok = start_gap[order] & roofless
    f = jnp.float32
    x = cfg.x0 + i0 + sa + mx[order] + .5; z = cfg.z0 + k0 + sb + mz[order] + .5; y = jnp.full(NE, C.Y0, jnp.int32) + yo + sl
    e = jnp.stack([x.astype(f), y.astype(f), z.astype(f), jnp.full(NE, ODDS, f)], -1)
    return jnp.where(ok[:, None], e, jnp.nan), ok, roofless
