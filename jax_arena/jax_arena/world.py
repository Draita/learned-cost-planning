"""World queries (frozen interface, docs spec section 4.1). Exact ports of arena Room.java + core Api.WorldView.trace + HuntPlanner.floorAt.
Every function works on ONE world and scalar (or broadcastable) coordinates; vmap for batches. Ints are world cells, floats world positions.
dtype-agnostic: parity tests run with jax_enable_x64, training in float32."""
import numpy as np
import jax, jax.numpy as jnp
from . import consts as C

_T = {n: jnp.asarray(getattr(C, n)) for n in ["SOLID", "SOLID_PASS", "OPAQUE", "LIQUID", "HAZARD", "TALL", "DOORLIKE", "BREAK_SECONDS", "LOUDNESS", "ABSORB"]}

TAB_SOLID, TAB_OPAQUE = C.SOLID, C.OPAQUE
NOV_SH = C.NOV.bit_length() - 1          # overlay hash table: NOV slots, 4-slot probe window
_PROBE = jnp.arange(4)

def pack(b, table):
    """u8[W, D, H] block types -> u32[W, D, NW] bit plane: bit y of word y // 32 = table[type]."""
    bits = jnp.asarray(table)[jnp.asarray(b)].astype(jnp.uint32)
    W_, D_ = bits.shape[:2]
    bits = jnp.pad(bits, ((0, 0), (0, 0), (0, C.NW * 32 - C.H))).reshape(W_, D_, C.NW, 32)
    return (bits << jnp.arange(32, dtype=jnp.uint32)).sum(-1, dtype=jnp.uint32)

def lin_idx(cfg, ic, kc, yc):
    """Linear id of a grid cell (local indices): the overlay key."""
    return (ic * cfg.D + kc) * C.H + yc

def ovl_slots(lin):
    """[..., 4] overlay slots a cell may live in (multiplicative hash, then a 4-slot window)."""
    h = (jnp.asarray(lin).astype(jnp.uint32) * jnp.uint32(2654435761)) >> jnp.uint32(32 - NOV_SH)
    return (h.astype(jnp.int32)[..., None] + _PROBE) & (C.NOV - 1)

def type_at(w, cfg, ic, kc, yc):
    """Block type of in-grid local cells (clipped indices): the overlay entry (last write) else the shared base terrain."""
    lin = lin_idx(cfg, ic, kc, yc)
    e = w.ovl[ovl_slots(lin)]
    hit = (e >= 0) & ((e >> 8) == lin[..., None])
    ov = jnp.where(hit, e & 255, 0).sum(-1)
    return jnp.where(hit.any(-1), ov, w.base[w.map, ic, kc, yc]).astype(jnp.uint8)

def at(w, cfg, x, y, z):
    """Room.at: block id. Outside the x/z box or below Y0 -> STONE, at/above Y0+H -> AIR."""
    i, k, yy = x - cfg.x0, z - cfg.z0, y - C.Y0
    inb = (i >= 0) & (k >= 0) & (i < cfg.W) & (k < cfg.D) & (yy >= 0)
    v = type_at(w, cfg, jnp.clip(i, 0, cfg.W - 1), jnp.clip(k, 0, cfg.D - 1), jnp.clip(yy, 0, C.H - 1))
    return jnp.where(inb, jnp.where(yy >= C.H, C.AIR, v), C.STONE).astype(jnp.uint8)

def _bit(plane, w, cfg, x, y, z):
    """Plane bit of the cell (outside the box / below Y0: set = STONE; above the room: clear = AIR)."""
    i, k, yy = x - cfg.x0, z - cfg.z0, y - C.Y0
    inb = (i >= 0) & (k >= 0) & (i < cfg.W) & (k < cfg.D) & (yy >= 0)
    yc = jnp.clip(yy, 0, C.H - 1)
    v = (plane[jnp.clip(i, 0, cfg.W - 1), jnp.clip(k, 0, cfg.D - 1), yc >> 5] >> (yc & 31).astype(jnp.uint32)) & 1
    return jnp.where(inb, jnp.where(yy >= C.H, False, v.astype(bool)), True)

def solid(w, cfg, x, y, z): return _bit(w.solid, w, cfg, x, y, z)
def opaque(w, cfg, x, y, z): return _bit(w.opq, w, cfg, x, y, z)

def solid_col(w, ix, iz):
    """bool[..., H]: C.SOLID of whole columns at local indices (ix, iz), from the bit plane."""
    words = w.solid[ix, iz]; y = jnp.arange(C.H)
    return ((words[..., y >> 5] >> (y & 31).astype(jnp.uint32)) & 1).astype(bool)

def window(w, cfg, i0, k0, nw, nd):
    """u8[nw, nd, H] block types of the local columns [i0, i0 + nw) x [k0, k0 + nd) (start clamped into the grid like dynamic_slice):
    the base slice with the overlay entries scattered in."""
    i0, k0 = (jnp.clip(jnp.asarray(v, jnp.int32), 0, m - n) for v, m, n in ((i0, cfg.W, nw), (k0, cfg.D, nd)))
    b = jax.lax.dynamic_slice(w.base, (w.map, i0, k0, jnp.int32(0)), (1, nw, nd, C.H))[0]
    e = w.ovl; lin = e >> 8
    y = lin % C.H; r = lin // C.H; k = r % cfg.D - k0; i = r // cfg.D - i0
    ok = (e >= 0) & (i >= 0) & (i < nw) & (k >= 0) & (k < nd)
    return b.at[jnp.where(ok, i, nw), k, y].set((e & 255).astype(jnp.uint8), mode="drop")

def dense(w, cfg):
    """u8[W, D, H] full block grid (base + overlay). Tests / debugging: materialises a whole world."""
    return window(w, cfg, 0, 0, cfg.W, cfg.D)

def _tab(name):
    return lambda w, cfg, x, y, z: _T[name][at(w, cfg, x, y, z)]

liquid, hazard, tall, loudness, absorb = (_tab(n) for n in ["LIQUID", "HAZARD", "TALL", "LOUDNESS", "ABSORB"])
solid_pass = _tab("SOLID_PASS")

def break_seconds(w, cfg, x, y, z):
    """Room.breakSeconds: 0 for non-solid, -1 for the bottom layer / outer wall / unbreakable, else bare-hand seconds."""
    t = at(w, cfg, x, y, z)
    edge = (y <= C.Y0) | (x <= cfg.x0) | (z <= cfg.z0) | (x >= cfg.x0 + cfg.W - 1) | (z >= cfg.z0 + cfg.D - 1)
    return jnp.where(~_T["SOLID"][t], 0.0, jnp.where(edge, -1.0, _T["BREAK_SECONDS"][t]))

# ---- light: Room.light ring scan in Java's exact order ----
def _ring_offsets():
    out = []
    for r in range(1, 15):
        for dx in range(-r, r + 1):
            step = 1 if abs(dx) == r else 2 * r
            for dz in range(-r, r + 1, step):
                out.append((dx, dz, r))
    return np.array(out, np.int32)
_RING = jnp.asarray(_ring_offsets())   # [N, 3] dx, dz, r in scan order
_RING_NP = _ring_offsets(); RR = 14

def ring_cols(w, cfg, i, k):
    """(dark, roof) of the ring cells around column (i, k) in scan order, via one 29x29 window slice (no per-cell gather; no [.., 840, idx] index temp
    under vmap). Cells outside the grid get roof = int max so `y > roof` is False there."""
    dk = jnp.pad(w.dark, RR, constant_values=False); rf = jnp.pad(w.roof, RR, constant_values=jnp.iinfo(w.roof.dtype).max)
    i0, k0 = jnp.clip(i, 0, cfg.W - 1), jnp.clip(k, 0, cfg.D - 1)    # padded coords: window start = column - RR + RR
    n = 2 * RR + 1
    dk = jax.lax.dynamic_slice(dk, (i0, k0), (n, n)); rf = jax.lax.dynamic_slice(rf, (i0, k0), (n, n))
    ix, kx = RR + _RING_NP[:, 0], RR + _RING_NP[:, 1]
    return dk[ix, kx], rf[ix, kx]

def light(w, cfg, x, y, z):
    """Room.light: sky 15 above the roof (dark blob 4); under a roof the nearest open column at that height (scan order) minus its ring; torches 14 - manhattan."""
    i, k = x - cfg.x0, z - cfg.z0
    inb = (i >= 0) & (k >= 0) & (i < cfg.W) & (k < cfg.D)
    ic, kc = jnp.clip(i, 0, cfg.W - 1), jnp.clip(k, 0, cfg.D - 1)
    base = jnp.where(w.dark[ic, kc], 4, 15)
    rd, rr = ring_cols(w, cfg, i, k)
    ok = y > rr
    first = jnp.argmax(ok)
    ring = jnp.where(ok[first], jnp.maximum(0, jnp.where(rd[first], 4, 15) - _RING[first, 2]), 0)
    l = jnp.where(inb, jnp.where(y > w.roof[ic, kc], base, ring), 0)
    tl = 14 - jnp.abs(w.torch[:, 0] - x) - jnp.abs(w.torch[:, 1] - y) - jnp.abs(w.torch[:, 2] - z)
    tl = jnp.where(jnp.arange(C.NTORCH) < w.torch_n, tl, -99)
    return jnp.maximum(l, jnp.max(tl))

# ---- standing / floors ----
def standable(w, cfg, x, y, z):
    """Room.st: a body can stand with feet in (x, y, z)."""
    a, b = at(w, cfg, x, y, z), at(w, cfg, x, y - 1, z)
    sa, sb = _T["SOLID"][a], _T["SOLID"][b]
    return (~sa) & (a != C.LAVA) & (a != C.FIRE) & (b != C.LAVA) & (~solid(w, cfg, x, y + 1, z)) & \
        ((sb & ~_T["TALL"][b]) | (a == C.LADDER) | (a == C.WATER) | (b == C.WATER) | (b == C.LADDER))

def walkable(w, cfg, x, y, z, cells=3):
    """Nav.walkable(cells): solid below and `cells` free cells from the feet up (Mode.WALK.cells() = 3)."""
    ok = solid(w, cfg, x, y - 1, z)
    for c in range(cells): ok = ok & ~solid(w, cfg, x, y + c, z)
    return ok

ESC_R = 8
def floor_at(w, cfg, x, y, z):
    """HuntPlanner.floorAt: y+3 for a wall (solid at y+2), else the first free-over-solid feet height scanning down from y+2 to y-ESC_R+1, else y-ESC_R."""
    ys = y + 2 - jnp.arange(ESC_R + 2)                      # y+2 .. y-ESC_R+1
    hit = ~solid(w, cfg, x, ys, z) & solid(w, cfg, x, ys - 1, z)
    f = jnp.where(hit.any(), ys[jnp.argmax(hit)], y - ESC_R)
    return jnp.where(solid(w, cfg, x, y + 2, z), y + 3, f)

# ---- line of sight: Api.WorldView.trace (3D DDA over opaque cells) ----
def clear(w, cfg, a, b):
    """WorldView.clear(a, b): True when no opaque cell lies strictly between a's cell and b's cell (the end cell itself never blocks)."""
    if cfg.omniscient: return jnp.bool_(True)         # curriculum stage 1: every ray is clear (no DDA)
    if cfg.kernels in ("warp", "fused"):
        from . import warp_kernels
        return warp_kernels.clear(w, cfg, a, b)
    a = jnp.asarray(a); b = jnp.asarray(b)
    cell = jnp.floor(a).astype(jnp.int32); end = jnp.floor(b).astype(jnp.int32)
    d = b - a
    s = jnp.where(d > 0, 1, -1).astype(jnp.int32)
    inf = jnp.inf
    ad = jnp.abs(d)
    safe = jnp.where(ad == 0, 1.0, ad)
    t = jnp.where(ad == 0, inf, jnp.where(d > 0, cell + 1 - a, a - cell) / safe)
    dd = jnp.where(ad == 0, inf, 1 / safe)
    nstep = cfg.W + cfg.D + C.H + 8

    def body(_, c):
        cell, t, res = c                     # res: 0 running, 1 clear, -1 blocked
        run = (res == 0) & (jnp.min(t) <= 1)
        ax = jnp.where((t[0] <= t[1]) & (t[0] <= t[2]), 0, jnp.where(t[1] <= t[2], 1, 2))
        oh = jnp.arange(3) == ax
        ncell = jnp.where(run & oh, cell + s, cell)
        nt = jnp.where(run & oh, t + dd, t)
        reached = jnp.all(ncell == end)
        blk = opaque(w, cfg, ncell[0], ncell[1], ncell[2])
        nres = jnp.where(run, jnp.where(reached, 1, jnp.where(blk, -1, 0)), res)
        return ncell, nt, nres

    # while_loop: stops when the ray resolves (under vmap: when every lane has), instead of always nstep iterations
    _, _, _, res = jax.lax.while_loop(lambda c: (c[0] < nstep) & (c[3] == 0) & (jnp.min(c[2]) <= 1), lambda c: (c[0] + 1,) + body(c[0], c[1:]),
                                      (jnp.int32(0), cell, t, jnp.int32(0)))
    return res >= 0

def along(a, b, t):
    """Spatial.along: a + (b - a) t."""
    return a + (b - a) * t

def dist(a, b):
    return jnp.sqrt(jnp.sum((a - b) ** 2, axis=-1))

def bcell(p):
    """Vec.bx/by/bz: floor to int cells."""
    return jnp.floor(p).astype(jnp.int32)
