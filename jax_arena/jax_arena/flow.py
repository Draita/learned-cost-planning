"""Flow field (spec 4.4): one weighted seconds-to-player distance field per world, shared by every Echo (replaces Room.path A* and Nav.digRoute/buildRoute).

Walk layer (2.5D): one node per (x, z) column at feet height floor[x, z]. floor = the highest standable cell (Room.st with closed doors/gates
passable like Room.pass, not on leaf canopies); a column with none (fence, lava, solid) falls back to top solid + 1 (lava/fire columns are
forbidden). If the goal stands under cover (its column has a higher standable cell), every column instead uses the standable cell nearest the
goal height (caves, huts). Only one layer per column is modelled: an Echo on another layer steers from its real cell against the field of its neighbours.
Edge p -> q (8 neighbours, seconds, t = 1/speed_walk per cell, water x3, diagonals x1.4142 only on level ground with free corners as Room.path):
  walk  level/drop: t (+.3 t per block dropped, any height), step up 1: 1.5 t (head room above p needed), else
  dig   (not diagonal) blocked step (cells at q at feet and head height of p; head cell above p for a step up): t + sum break_seconds / echo_break_rate, inf if unbreakable,
  build (echo_blocks > 0, up >= 2): t + .5 t + (up - 1) * place_seconds.
The cheapest wins. Every step also pays Nav's confinement cost (core Nav.Ctx.conf: s = solid orthogonal neighbours at head height of the destination, conf = s*s/16; per step
confinementCost 5.0 * confinementStepScale 0.3 * wc * conf * dist, wc = 1 - urgentConfinementRelief .7 * urgency 1 on a hunt path; Nav cost units are wt-weighted seconds, wt = timeWeightUrgent 2 -> /wt seconds).
Cost control (the field dominated the env step): the solve runs on a WIN x WIN window around the goal (floors, edge costs, scans; the player's surroundings are where paths matter),
for at most `iters` Bellman rounds (error vs converged < 2% on average, see tests); each round is 8 directional min-plus scans (associative_scan: whole straight/diagonal runs per scan).
Outside the window the field continues as the window's nearest edge value + octile seconds (steer then heads for the window), and floors fall back to the terrain height `gh`."""
import numpy as np
import jax, jax.numpy as jnp
from . import consts as C, world as WD
from .state import Flow
from . import calib as _CAL

_SP, _TALL = jnp.asarray(C.SOLID_PASS), jnp.asarray(C.TALL)
DIRS = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)], np.int32)
_BIGY = 1 << 20
WIN, ITERS = 80, 8                 # solve window (columns) and Bellman round cap
CONF = 5.0 * 0.3 * (1 - 0.7) / 2.0                           # Nav confinement: cost*stepScale*wc/wt, seconds per block per unit conf
PAIRS = ((0, 1), (2, 3), (4, 7), (5, 6))                     # opposite direction pairs of DIRS

DSTEP, DUNR = 128.0, 65535       # Flow.dist u16 fixed point: units per second (max 65534/128 = 512 s, saturating, monotone), 65535 = unreachable

def pack_dist(d):
    """f32 seconds (inf unreachable) -> u16 units (round to nearest, error <= 1/(2*DSTEP) s, monotone)."""
    u = jnp.round(jnp.minimum(jnp.where(jnp.isfinite(d), d, 0.0) * DSTEP, 65534.0)).astype(jnp.uint16)
    return jnp.where(jnp.isfinite(d), u, jnp.uint16(DUNR))
def unpack_dist(x):
    """u16 units -> f32 seconds (inf unreachable); float arrays pass through (hand-built test Flows)."""
    if x.dtype != jnp.uint16: return x.astype(jnp.float32)
    return jnp.where(x == DUNR, jnp.inf, x.astype(jnp.float32) / DSTEP)
def pack_floor(y): return (y - C.Y0).astype(jnp.uint8)
def unpack_floor(x): return x.astype(jnp.int32) + C.Y0 if x.dtype == jnp.uint8 else x.astype(jnp.int32)

from typing import NamedTuple
class Win(NamedTuple):
    """field()'s type view: the solve window (+1 border) as one dense u8 volume, so edge costs read it instead of probing the overlay per cell."""
    w: object; vol: jnp.ndarray; i0: jnp.ndarray; k0: jnp.ndarray

def _win(w, cfg, i0, k0, nw, nd):
    nw2, nd2 = min(nw + 2, cfg.W), min(nd + 2, cfg.D)
    oi, ok = jnp.clip(i0 - 1, 0, cfg.W - nw2), jnp.clip(k0 - 1, 0, cfg.D - nd2)
    return Win(w, WD.window(w, cfg, oi, ok, nw2, nd2), oi, ok)

def _at(w, cfg, x, y, z):
    """WD.at, or the window volume for a Win (cells outside it are only read for masked, out-of-window edges)."""
    if not isinstance(w, Win): return WD.at(w, cfg, x, y, z)
    gi, gk, yy = x - cfg.x0, z - cfg.z0, y - C.Y0
    inb = (gi >= 0) & (gk >= 0) & (gi < cfg.W) & (gk < cfg.D) & (yy >= 0)
    nw2, nd2 = w.vol.shape[:2]
    v = w.vol[jnp.clip(gi - w.i0, 0, nw2 - 1), jnp.clip(gk - w.k0, 0, nd2 - 1), jnp.clip(yy, 0, C.H - 1)]
    return jnp.where(inb, jnp.where(yy >= C.H, C.AIR, v), C.STONE).astype(jnp.uint8)

def _sp(w, cfg, x, y, z): return _SP[_at(w, cfg, x, y, z)]
def _bs(w, cfg, x, y, z):
    """Seconds to clear a (pass-)solid cell, inf if unbreakable, 0 if free (WD.break_seconds on the view)."""
    t = _at(w, cfg, x, y, z)
    edge = (y <= C.Y0) | (x <= cfg.x0) | (z <= cfg.z0) | (x >= cfg.x0 + cfg.W - 1) | (z >= cfg.z0 + cfg.D - 1)
    b = jnp.where(~WD._T["SOLID"][t], 0.0, jnp.where(edge, -1.0, WD._T["BREAK_SECONDS"][t]))
    return jnp.where(_SP[t], jnp.where(b < 0, jnp.inf, b), 0.0)
def _water(w, cfg, x, y, z): return (_at(w, cfg, x, y, z) == C.WATER) | (_at(w, cfg, x, y - 1, z) == C.WATER)
def _haz(w, cfg, x, y, z):
    a = _at(w, cfg, x, y, z)
    return (a == C.LAVA) | (a == C.FIRE) | (_at(w, cfg, x, y - 1, z) == C.LAVA)
def _stand(w, cfg, x, y, z):
    """Room.st with doors/gates passable."""
    a, b = _at(w, cfg, x, y, z), _at(w, cfg, x, y - 1, z)
    return ~_SP[a] & ~_haz(w, cfg, x, y, z) & ~_sp(w, cfg, x, y + 1, z) & ((_SP[b] & ~_TALL[b]) | (a == C.LADDER) | (a == C.WATER) | (b == C.WATER) | (b == C.LADDER))

def _conf(w, cfg, x, y, z):
    """Nav.Ctx.conf: squared fraction of the 4 orthogonal neighbours solid at head height (y + 1)."""
    w = w.w if isinstance(w, Win) else w
    s = sum(WD.solid(w, cfg, x + dx, y + 1, z + dz).astype(jnp.float32) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)))
    return s * s / 16.0

def _edge(w, cfg, ax, az, fp, bx, bz, fq, conf=None, confine=1.0):
    """Step from column a (feet fp) to neighbour column b (feet fq), arrays broadcast. -> (seconds, kind 0 walk/1 dig/2 build, first cell to work on (x, y, z)).
    conf = _conf of the destination cell (None: computed here); confine scales the confinement cost (0 = off)."""
    S = lambda x, y, z: _sp(w, cfg, x, y, z)
    diag, u, tw = (ax != bx) & (az != bz), fq - fp, 1.0 / cfg.speed_walk
    fb = ~_stand(w, cfg, bx, fq, bz)                       # fallback column (fence, solid top): never a plain step up
    upn = (u == 1) & ~fb                                   # plain step up one
    c0x, c0y, c0z = jnp.where(upn, ax, bx), jnp.where(upn, fp + 2, fp), jnp.where(upn, az, bz)
    s0, s1 = S(c0x, c0y, c0z), S(bx, fp + 1, bz) & ~upn    # blockers: head room over a (step up) else feet/head cell of b
    bsum = _bs(w, cfg, c0x, c0y, c0z) + jnp.where(upn, 0.0, _bs(w, cfg, bx, fp + 1, bz))
    free = ~(s0 | s1)
    corner = ~(S(bx, fp, az) | S(bx, fp + 1, az) | S(ax, fp, bz) | S(ax, fp + 1, bz))
    wet = _water(w, cfg, bx, fq, bz) | _water(w, cfg, ax, fp, az)
    hd = jnp.where(diag, 1.4142, 1.0) * jnp.where(wet, 3.0, 1.0) * tw
    walk_ok = jnp.where(diag, (u == 0) & corner & free, free & ((u <= 0) | upn))
    mf = cfg.max_fall or (_CAL.MAX_FALL if cfg.exec_cal else 0)           # Java EchoCostProfile.maxFall (costs feed the warp fill too)
    if mf: walk_ok = walk_ok & (u >= -mf)
    walk = jnp.where(walk_ok, hd + tw * (.3 * jnp.maximum(-u, 0) + .5 * upn), jnp.inf)
    cost, kind = walk, jnp.zeros(walk.shape, jnp.int32)
    if cfg.echo_break_rate > 0 and not cfg.flat:      # flat curriculum: no dig edges (nor build: echo_blocks gate)
        dig = jnp.where(~diag & ~free & jnp.isfinite(bsum), hd + bsum / cfg.echo_break_rate, jnp.inf)
        kind, cost = jnp.where(dig < cost, 1, kind), jnp.minimum(cost, dig)
    if cfg.echo_blocks > 0 and not cfg.flat:
        build = jnp.where(~diag & (u >= 2), hd + .5 * tw + (u - 1) * cfg.place_seconds, jnp.inf)
        kind, cost = jnp.where(build < cost, 2, kind), jnp.minimum(cost, build)
    cost = jnp.where(_haz(w, cfg, bx, fq, bz), jnp.inf, cost)
    if confine:
        cf = _conf(w, cfg, bx, fq, bz) if conf is None else conf
        cost = cost + confine * CONF * cf * jnp.where(diag, 1.4142, 1.0)
    # first cell to work on: break = head room cell (step up) / feet cell / head cell; build = a pillar block under the feet
    feet = S(bx, fp, bz)
    cx = jnp.where(kind == 2, ax, jnp.where(upn, ax, bx)); cz = jnp.where(kind == 2, az, jnp.where(upn, az, bz))
    cy = jnp.where(kind == 2, fp, jnp.where(upn, fp + 2, jnp.where(feet, fp, fp + 1)))
    return cost, kind.astype(jnp.int32), (cx, cy, cz)

def _comb(L, R): return R[0] + L[0], jnp.minimum(R[1], R[0] + L[1])    # d_i = min(b_i, a_i + d_prev), composed
def _skew(Wd, Dd):
    K = Wd + Dd - 1
    i = np.broadcast_to(np.arange(Wd)[None, :], (K, Wd)); j = i + np.arange(K)[:, None] - (Wd - 1)
    return jnp.asarray(i), jnp.asarray(np.clip(j, 0, Dd - 1)), jnp.asarray((j >= 0) & (j < Dd))

def _line(d, c, s):
    """d[p] = min(d[p], c[p] + d[p + s]) iterated along the whole line p, p+s, p+2s... (c = cost p -> p+s, inf off the grid)."""
    return _apply(d, _prep(c, s), s)

def _flips(s): return tuple(a for a in (0, 1) if s[a] > 0)   # flip so that p + s becomes the earlier element of a forward scan

def _prep(c, s):
    """Loop-invariant part of _line for direction s: the costs flipped (and skewed onto diagonals)."""
    fl = _flips(s)
    if fl: c = jnp.flip(c, fl)
    if s[0] != 0 and s[1] != 0:
        ii, jj, ok = _skew(*c.shape)
        c = jnp.where(ok, c[ii, jj], jnp.inf)
    return c

def _apply(d, a, s):
    fl = _flips(s)
    if fl: d = jnp.flip(d, fl)
    if s[0] != 0 and s[1] != 0:
        Wd, Dd = d.shape; ii, jj, ok = _skew(Wd, Dd)
        b = jnp.where(ok, d[ii, jj], jnp.inf)
        b = jax.lax.associative_scan(_comb, (a, b), axis=1)[1]
        d = b[jnp.arange(Dd)[None, :] - jnp.arange(Wd)[:, None] + Wd - 1, jnp.arange(Wd)[:, None]]
    else:
        d = jax.lax.associative_scan(_comb, (a, d), axis=0 if s[0] != 0 else 1)[1]
    return jnp.flip(d, fl) if fl else d

def _apply2(d, a2, s0, s1):
    """Two opposite directions in ONE batched scan (half the kernels of two _apply calls); returns min of both results."""
    ds = []
    for s in (s0, s1):
        fl = _flips(s); x = jnp.flip(d, fl) if fl else d
        if s[0] != 0 and s[1] != 0:
            ii, jj, ok = _skew(*x.shape); x = jnp.where(ok, x[ii, jj], jnp.inf)
        ds.append(x)
    dd = jnp.stack(ds)
    diag = s0[0] != 0 and s0[1] != 0
    axis = 2 if diag else (1 if s0[0] != 0 else 2)
    b = jax.lax.associative_scan(_comb, (a2, dd), axis=axis)[1]
    out = d
    for n, s in enumerate((s0, s1)):
        x = b[n]
        if diag:
            Wd, Dd = d.shape; x = x[jnp.arange(Dd)[None, :] - jnp.arange(Wd)[:, None] + Wd - 1, jnp.arange(Wd)[:, None]]
        fl = _flips(s); out = jnp.minimum(out, jnp.flip(x, fl) if fl else x)
    return out

def _in(b, table):
    """table[b] for a bool table, as an OR of compares (no int32 index copy of the whole volume)."""
    t = np.asarray(table).astype(bool); r = jnp.zeros(b.shape, bool)
    for i in np.nonzero(t)[0]: r = r | (b == int(i))
    return r

def _volume(b):
    """Standable cells (Room.st, doors passable) of a block volume u8[n, m, H] not resting on leaves, and the pass-solid volume."""
    sp = _in(b, C.SOLID_PASS)
    one = jnp.ones_like(b[:, :, :1], bool)
    bel, bsp = jnp.concatenate([jnp.full_like(b[:, :, :1], C.STONE), b[:, :, :-1]], 2), jnp.concatenate([one, sp[:, :, :-1]], 2)
    asp = jnp.concatenate([sp[:, :, 1:], ~one], 2)
    st = ~sp & (b != C.LAVA) & (b != C.FIRE) & (bel != C.LAVA) & ~asp & ((bsp & ~_in(bel, C.TALL)) | (b == C.LADDER) | (b == C.WATER) | (bel == C.WATER) | (bel == C.LADDER))
    return st & (bel != C.LEAVES), sp

def _gcol(cfg, goal):
    return (jnp.clip(jnp.floor(goal[0]).astype(jnp.int32) - cfg.x0, 0, cfg.W - 1), jnp.clip(jnp.floor(goal[2]).astype(jnp.int32) - cfg.z0, 0, cfg.D - 1))

def _window(cfg, goal, nw, nd):
    """(goal column, window origin) of the nw x nd window around the goal, kept inside the grid."""
    gi, gk = _gcol(cfg, goal)
    return gi, gk, jnp.clip(gi - nw // 2, 0, cfg.W - nw), jnp.clip(gk - nd // 2, 0, cfg.D - nd)

def floors(w, cfg, goal, win=None):
    """i32[nw, nd] feet height of the walk layer (see module doc) over the window (whole grid by default)."""
    nw, nd = (cfg.W, cfg.D) if win is None else win
    gi, gk, i0, k0 = _window(cfg, goal, nw, nd)
    cand, sp = _volume(WD.window(w, cfg, i0, k0, nw, nd)); ys = C.Y0 + jnp.arange(C.H)
    gi, gk = gi - i0, gk - k0
    gy, col = jnp.floor(goal[1]).astype(jnp.int32), cand[gi, gk]
    gf = ys[jnp.argmax(jnp.where(col, -jnp.abs(ys - gy), -_BIGY))]
    top = ys[C.H - 1 - jnp.argmax(col[::-1])]
    ref = jnp.where(col.any() & (gf < top - 1), gy, _BIGY)       # goal under cover: nearest to its height, else the surface
    rc = jnp.clip(ref, C.Y0 - 1, C.Y0 + C.H)                      # same argmax as the raw ref (ys lie inside), but |ys - rc| fits int8
    # nearest standable y to rc (lowest on ties, as argmax): int8 max-reduce, then a u8 min-reduce over the matching indices (no s32 [nw, nd, H] iota)
    sc = jnp.where(cand, -jnp.abs(ys - rc).astype(jnp.int8), jnp.int8(-100)); m = sc.max(2)
    iy = jnp.arange(C.H, dtype=jnp.uint8)
    fy = C.Y0 + jnp.where(sc == m[:, :, None], iy, jnp.uint8(255)).min(2).astype(jnp.int32)
    fb = C.Y0 + jnp.where(sp, iy + jnp.uint8(1), jnp.uint8(0)).max(2).astype(jnp.int32)   # top solid + 1 (Y0 if none)
    fl = jnp.where(m > -100, fy, fb).astype(jnp.int32)
    return fl.at[gi, gk].set(jnp.where(col.any(), gf, fl[gi, gk]).astype(jnp.int32))

def _grid(i0, k0, nw, nd):
    PI, PK = jnp.meshgrid(jnp.arange(nw) + i0, jnp.arange(nd) + k0, indexing="ij")           # global columns of the window
    qi, qk = PI[None] + DIRS[:, 0, None, None], PK[None] + DIRS[:, 1, None, None]      # [8, nw, nd]: all directions in one graph
    inb = (qi >= i0) & (qk >= k0) & (qi < i0 + nw) & (qk < k0 + nd)
    qli, qlk = jnp.clip(qi - i0, 0, nw - 1), jnp.clip(qk - k0, 0, nd - 1)
    return PI, PK, qi, qk, inb, qli, qlk

def _costs_jax(w, cfg, goal, nw, nd, i0, k0, confine):
    """(floors, edge costs [8, nw, nd] with inf off the window, (qli, qlk)) of the default JAX path (no crowd term)."""
    fl = floors(w, cfg, goal, (nw, nd))
    PI, PK, qi, qk, inb, qli, qlk = _grid(i0, k0, nw, nd)
    cf = _conf(w, cfg, PI + cfg.x0, fl, PK + cfg.z0) if confine else None
    c, _, _ = _edge(_win(w, cfg, i0, k0, nw, nd), cfg, PI[None] + cfg.x0, PK[None] + cfg.z0, fl[None], qi + cfg.x0, qk + cfg.z0, fl[qli, qlk], None if cf is None else cf[qli, qlk], confine)
    return fl, jnp.where(inb, c, jnp.inf), (qli, qlk)

def field(w, cfg, goal, iters=ITERS, win=WIN, confine=1.0, crowd=None):
    """Flow for one world: goal f32[3] world position of the player. `tick` is left 0 (the env stamps the clock).
    iters = Bellman round cap, win = solve window in columns (>= the grid: exact), confine scales Nav's confinement cost."""
    goal = jnp.asarray(goal)
    nw, nd = min(win, cfg.W), min(win, cfg.D)
    gi, gk, i0, k0 = _window(cfg, goal, nw, nd)
    if cfg.kernels in ("warp", "fused"):
        from . import warp_flow
        fl, costs = warp_flow.build(w, cfg, goal, nw, nd, gi, gk, i0, k0, confine)       # floors + edge costs in two Warp launches (== _costs_jax)
        qli, qlk = _grid(i0, k0, nw, nd)[5:]
    else:
        fl, costs, (qli, qlk) = _costs_jax(w, cfg, goal, nw, nd, i0, k0, confine)
    if cfg.crowd and crowd is not None: from . import crowd as CR; costs = costs + CR.edge_cost(cfg, i0, k0, nw, nd, crowd, qli, qlk)   # crowd.py: mates' columns cost extra (jax and warp fill)
    d0 = jnp.full((nw, nd), jnp.inf, costs.dtype).at[gi - i0, gk - k0].set(0.0)

    pre = [jnp.stack([_prep(costs[i], DIRS[i]), _prep(costs[j], DIRS[j])]) for i, j in PAIRS]    # loop-invariant, hoisted out of the sweeps
    def rnd(d):
        for (i, j), a2 in zip(PAIRS, pre): d = _apply2(d, a2, DIRS[i], DIRS[j])
        return d
    def body(c):
        n, d, _ = c; nd_ = rnd(d)
        return n + 1, nd_, jnp.any(nd_ < d - 1e-4)
    if cfg.kernels in ("warp", "fused"):
        from . import warp_kernels
        d = warp_kernels.fill(costs, d0, iters)
    else:
        _, d, _ = jax.lax.while_loop(lambda c: (c[0] < iters) & c[2], body, (jnp.int32(0), d0, jnp.array(True)))
    cc = None
    if cfg.crowd: from . import crowd as CR; cc = CR.snapshot(cfg, crowd)
    if (nw, nd) == (cfg.W, cfg.D): return Flow(dist=pack_dist(d), floor=pack_floor(fl), tick=jnp.int32(0), ccell=cc)
    # outside the window: nearest window cell's value + octile seconds to it (steer heads for the window); floors: terrain height
    I, K = jnp.meshgrid(jnp.arange(cfg.W), jnp.arange(cfg.D), indexing="ij")
    ci, ck = jnp.clip(I - i0, 0, nw - 1), jnp.clip(K - k0, 0, nd - 1)
    ex, ez = jnp.abs(I - i0 - ci).astype(jnp.float32), jnp.abs(K - k0 - ck).astype(jnp.float32)
    full = d[ci, ck] + (jnp.maximum(ex, ez) + .4142 * jnp.minimum(ex, ez)) / cfg.speed_walk
    ffl = jax.lax.dynamic_update_slice(jnp.clip(w.gh, C.Y0, C.Y0 + C.H - 2).astype(jnp.int32), fl, (i0, k0))
    return Flow(dist=pack_dist(full), floor=pack_floor(ffl), tick=jnp.int32(0), ccell=cc)

def steer(flow, w, cfg, pos, confine=1.0, me=None):
    """-> (dir f32[3] unit horizontal (0 at the goal / unreachable), next_cell i32[3], need i32: 0 walk, 1 break next_cell, 2 build (place at next_cell)).
    Edge costs are re-evaluated from the Echo's real feet cell to its 8 neighbours; the direction is a soft-min blend of the cheapest walk steps."""
    cell = WD.bcell(pos); ax, fp, az = cell[0], cell[1], cell[2]
    i, k = jnp.clip(ax - cfg.x0, 0, cfg.W - 1), jnp.clip(az - cfg.z0, 0, cfg.D - 1)
    D8 = jnp.asarray(DIRS); qi, qk = ax - cfg.x0 + D8[:, 0], az - cfg.z0 + D8[:, 1]
    inb = (qi >= 0) & (qk >= 0) & (qi < cfg.W) & (qk < cfg.D)
    qic, qkc = jnp.clip(qi, 0, cfg.W - 1), jnp.clip(qk, 0, cfg.D - 1)
    fq, dq = unpack_floor(flow.floor[qic, qkc]), jnp.where(inb, unpack_dist(flow.dist[qic, qkc]), jnp.inf)
    bx, bz = ax + D8[:, 0], az + D8[:, 1]
    if cfg.kernels in ("warp", "fused"):
        from . import warp_flow
        cost, kind, cx, cy, cz = warp_flow.steer_edges(w, cfg, cell, fq, confine)           # one Warp launch for all Echoes x worlds (== _edge below)
    else:
        cost, kind, (cx, cy, cz) = _edge(w, cfg, ax, az, fp, bx, bz, fq, None, confine)
    t = jnp.where(inb, cost, jnp.inf) + dq
    if cfg.crowd and me is not None and flow.ccell is not None: from . import crowd as CR; t = t + CR.steer_adj(flow, cfg, me, qic, qkc, inb, D8)   # mates-only crowd (crowd.py)
    j = jnp.argmin(t); tmin = t[j]
    u = D8 / jnp.linalg.norm(D8.astype(jnp.float32), axis=1, keepdims=True)
    wt = jnp.where((kind == 0) & jnp.isfinite(t), jnp.exp(-(t - tmin) * cfg.speed_walk / .25), 0.0)
    v = (wt[:, None] * u).sum(0); n = jnp.linalg.norm(v)
    v = jnp.where((kind[j] == 0) & (n > 1e-6), v / jnp.maximum(n, 1e-9), u[j])
    go = jnp.isfinite(tmin) & (unpack_dist(flow.dist[i, k]) > 1e-6)
    walk_cell = jnp.stack([bx[j], fq[j], bz[j]]); work_cell = jnp.stack([cx[j], cy[j], cz[j]])
    nxt = jnp.where(kind[j] == 0, walk_cell, work_cell)
    return (jnp.where(go, jnp.stack([v[0], 0.0 * v[0], v[1]]), 0.0).astype(pos.dtype), jnp.where(go, nxt, cell).astype(jnp.int32), jnp.where(go, kind[j], 0).astype(jnp.int32))
