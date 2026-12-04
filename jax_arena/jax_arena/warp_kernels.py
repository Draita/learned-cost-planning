"""Optional NVIDIA Warp GPU kernels (Cfg.kernels == "warp"): (a) line of sight, an exact port of world.clear's DDA over the bit-packed opaque
plane; (b) the flow-field Bellman fill (flow.field's 8-direction min-plus rounds), one thread per scan line instead of associative_scan.
Both are wrapped with jax.custom_batching so a vmap over worlds / rays lands in ONE batched launch (no plane broadcast per ray), and work under jit.
Warp is imported lazily: the default ("jax") path never touches this module."""
import functools
import numpy as np
import jax, jax.numpy as jnp
from jax.custom_batching import custom_vmap
import warp as wp
from .warp_glue import jax_kernel     # CUDA custom call on GPU, pure_callback on CPU (warp 1.6.x interop works on jax 0.4.30)
from . import consts as C

wp.config.quiet = True
wp.init()
if wp.get_cuda_device_count() == 0 and __import__("os").environ.get("JAX_PLATFORMS", "") != "cpu": raise RuntimeError("Warp has no CUDA device: kernels=warp would silently run on CPU (set JAX_PLATFORMS=cpu for CPU tests)")

DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
PAIRS = ((0, 1), (2, 3), (4, 7), (5, 6))
_WT = {np.dtype(np.float32): wp.float32, np.dtype(np.float64): wp.float64}

def _wt(dtype):
    return _WT[np.dtype(dtype)]

# ------------------------------------------------------------------ line of sight
@functools.lru_cache(maxsize=None)
def _los_kernel(T, W, D, H, NW, x0, z0, Y0, nstep):
    @wp.func
    def opq_at(opq: wp.array4d(dtype=wp.uint32), wb: int, x: int, y: int, z: int):
        i = x - x0
        k = z - z0
        yy = y - Y0
        if i < 0 or k < 0 or i >= W or k >= D or yy < 0:
            return True
        if yy >= H:
            return False
        word = opq[wb, i, k, yy >> 5]
        return ((word >> wp.uint32(yy & 31)) & wp.uint32(1)) != wp.uint32(0)

    @wp.kernel
    def los(opq: wp.array4d(dtype=wp.uint32), qa: wp.array3d(dtype=T), qb: wp.array3d(dtype=T), out: wp.array2d(dtype=wp.int32)):
        b, q = wp.tid()
        wb = b * opq.shape[0] // qa.shape[0]     # plane batch Bs: 1 (shared), B (per query row) or n * Bs after folded vmaps
        ax = qa[b, q, 0]
        ay = qa[b, q, 1]
        az = qa[b, q, 2]
        bx = qb[b, q, 0]
        by = qb[b, q, 1]
        bz = qb[b, q, 2]
        cx = int(wp.floor(ax))
        cy = int(wp.floor(ay))
        cz = int(wp.floor(az))
        ex = int(wp.floor(bx))
        ey = int(wp.floor(by))
        ez = int(wp.floor(bz))
        one = T(1.0)
        inf = T(wp.inf)
        dx = bx - ax
        dy = by - ay
        dz = bz - az
        sx = int(-1)
        if dx > T(0.0):
            sx = int(1)
        sy = int(-1)
        if dy > T(0.0):
            sy = int(1)
        sz = int(-1)
        if dz > T(0.0):
            sz = int(1)
        adx = wp.abs(dx)
        ady = wp.abs(dy)
        adz = wp.abs(dz)
        fx = adx
        if adx == T(0.0):
            fx = one
        fy = ady
        if ady == T(0.0):
            fy = one
        fz = adz
        if adz == T(0.0):
            fz = one
        t0 = T(wp.inf)
        d0 = T(wp.inf)
        if adx != T(0.0):
            d0 = one / fx
            if dx > T(0.0):
                t0 = (T(cx) + one - ax) / fx
            else:
                t0 = (ax - T(cx)) / fx
        t1 = T(wp.inf)
        d1 = T(wp.inf)
        if ady != T(0.0):
            d1 = one / fy
            if dy > T(0.0):
                t1 = (T(cy) + one - ay) / fy
            else:
                t1 = (ay - T(cy)) / fy
        t2 = T(wp.inf)
        d2 = T(wp.inf)
        if adz != T(0.0):
            d2 = one / fz
            if dz > T(0.0):
                t2 = (T(cz) + one - az) / fz
            else:
                t2 = (az - T(cz)) / fz
        res = int(0)
        it = int(0)
        while it < nstep and res == 0 and wp.min(t0, wp.min(t1, t2)) <= one:
            if t0 <= t1 and t0 <= t2:
                cx += sx
                t0 += d0
            elif t1 <= t2:
                cy += sy
                t1 += d1
            else:
                cz += sz
                t2 += d2
            if cx == ex and cy == ey and cz == ez:
                res = 1
            elif opq_at(opq, wb, cx, cy, cz):
                res = -1
            it += 1
        out[b, q] = 1
        if res < 0:
            out[b, q] = 0
    return los

@functools.lru_cache(maxsize=None)
def _los_fns(W, D, H, NW, x0, z0, Y0):
    nstep = W + D + H + 8

    @custom_vmap
    def raw(opq, qa, qb):
        """opq u32[Bs, W, D, NW] (Bs 1 = shared), qa/qb [B, Q, 3] -> bool[B, Q]. Outer vmaps fold into the leading dims (the Warp primitive's own batcher would not)."""
        k = _los_kernel(_wt(qa.dtype), W, D, H, NW, x0, z0, Y0, nstep)
        B, Q = qa.shape[:2]
        return jax_kernel(k, launch_dims=(B, Q))(opq, qa, qb)[0] != 0

    @raw.def_vmap
    def raw_rule(n, ib, opq, qa, qb):
        fold = lambda x, bt: (x if bt else jnp.broadcast_to(x, (n,) + x.shape)).reshape((-1,) + x.shape[(2 if bt else 1):])
        if ib[0]: o = fold(opq, True)
        elif opq.shape[0] == 1: o = opq
        else: o = fold(opq, False)
        out = raw(o, fold(qa, ib[1]), fold(qb, ib[2]))
        return out.reshape((n, -1) + out.shape[1:]), True

    @custom_vmap
    def many(opq, qa, qb):
        return raw(opq[None], qa[None], qb[None])[0]

    @many.def_vmap
    def many_rule(n, ib, opq, qa, qb):
        bc = lambda x, b: x if b else jnp.broadcast_to(x, (n,) + x.shape)
        return raw(opq if ib[0] else opq[None], bc(qa, ib[1]), bc(qb, ib[2])), True

    @custom_vmap
    def one(opq, a, b):
        return many(opq, a[None], b[None])[0]

    @one.def_vmap
    def one_rule(n, ib, opq, a, b):
        bc = lambda x, bt: x if bt else jnp.broadcast_to(x, (n,) + x.shape)
        a, b = bc(a, ib[1]), bc(b, ib[2])
        if ib[0]: return raw(opq, a[:, None], b[:, None])[:, 0], True     # per-ray world planes
        return many(opq, a, b), True                                       # shared plane: one launch for the whole ray batch

    return many, one

def clear(w, cfg, a, b):
    """world.clear via the Warp kernel (single ray; vmap batches into one launch)."""
    from . import world as Wd
    if cfg.omniscient: return jnp.bool_(True)
    a = jnp.asarray(a); b = jnp.asarray(b)
    if a.dtype != b.dtype: b = b.astype(a.dtype)
    a = a.astype(jnp.float32) if a.dtype not in (jnp.float32, jnp.float64) else a
    b = b.astype(a.dtype)
    return _los_fns(cfg.W, cfg.D, C.H, C.NW, cfg.x0, cfg.z0, C.Y0)[1](w.opq, a, b)

def clear_many(w, cfg, qa, qb):
    """bool[Q] for rays qa[Q,3] -> qb[Q,3] on one world."""
    if cfg.omniscient: return jnp.ones(qa.shape[:1], bool)
    return _los_fns(cfg.W, cfg.D, C.H, C.NW, cfg.x0, cfg.z0, C.Y0)[0](w.opq, qa, qb.astype(qa.dtype))

# ------------------------------------------------------------------ flow-field fill
@functools.lru_cache(maxsize=None)
def _fill_kernel(T, nw, nd, ia, ib):
    sx, sz = DIRS[ia]
    @wp.kernel
    def scan(din: wp.array3d(dtype=T), cost: wp.array4d(dtype=T), dout: wp.array3d(dtype=T)):
        """One thread = one line of the grid along (sx, sz). A: d[p] = min(d[p], cA[p] + d[p + s]) from the far end; B: opposite direction; out = min(A, B)."""
        b, ti, tk = wp.tid()
        ln = ti * nd + tk
        nlines = int(nw + nd - 1)
        if sx != 0 and sz == 0:
            nlines = nd
        if sx == 0:
            nlines = nw
        if ln >= nlines:
            return
        i0 = int(0)
        k0 = int(0)
        if sx != 0 and sz == 0:                  # lines along i at row k = ln
            k0 = ln
            if sx < 0:
                i0 = nw - 1
        elif sx == 0:                            # lines along k at column i = ln
            i0 = ln
            if sz < 0:
                k0 = nd - 1
        else:
            i0 = int(0)
            if sx < 0:
                i0 = nw - 1
            k0 = int(0)
            if sz < 0:
                k0 = nd - 1
            if ln < nd:
                k0 = k0 + sz * ln
            else:
                i0 = i0 + sx * (ln - nd + 1)
        # start cell is the first cell along +s; count the line
        n = int(0)
        i = int(i0)
        k = int(k0)
        while i >= 0 and i < nw and k >= 0 and k < nd:
            n += 1
            i += sx
            k += sz
        inf = T(wp.inf)
        # pass A: from the last cell back to the first, next = p + s
        nxt = T(wp.inf)
        i = int(i0 + sx * (n - 1))
        k = int(k0 + sz * (n - 1))
        for m in range(n):
            v = wp.min(din[b, i, k], cost[b, ia, i, k] + nxt)
            dout[b, i, k] = v
            nxt = v
            i -= sx
            k -= sz
        # pass B: first to last, prev = p - s, reads the ORIGINAL d (din) like the scans of one pair
        prv = T(wp.inf)
        i = int(i0)
        k = int(k0)
        for m in range(n):
            v = wp.min(din[b, i, k], cost[b, ib, i, k] + prv)
            dout[b, i, k] = wp.min(dout[b, i, k], v)
            prv = v
            i += sx
            k += sz
    return scan

@functools.lru_cache(maxsize=None)
def _fill_fn(iters):
    @custom_vmap
    def raw(costs, d0):
        """costs [B, 8, nw, nd], d0 [B, nw, nd] -> d [B, nw, nd] after `iters` rounds (4 launches each)."""
        B, nw, nd = d0.shape
        T = _wt(d0.dtype)
        jks = [jax_kernel(_fill_kernel(T, nw, nd, a, b), launch_dims=(B, nw, nd)) for a, b in PAIRS]    # thread (b, i, k): line i * nd + k (most idle)
        d = d0; act = jnp.ones((B,), bool)
        for _ in range(iters):
            dn = d
            for jk in jks:
                dn = jk(dn, costs)[0]
            d, prev = jnp.where(act[:, None, None], dn, d), d      # a world whose last round changed nothing > 1e-4 is frozen (flow.field's while_loop keeps that round's result, runs no more)
            act = act & jnp.any(dn < prev - 1e-4, (1, 2))
        return d

    @raw.def_vmap
    def raw_rule(n, ib, costs, d0):
        fold = lambda x, bt: (x if bt else jnp.broadcast_to(x, (n,) + x.shape)).reshape((-1,) + x.shape[(2 if bt else 1):])
        out = raw(fold(costs, ib[0]), fold(d0, ib[1]))
        return out.reshape((n, -1) + out.shape[1:]), True

    @custom_vmap
    def fill(costs, d0):
        return raw(costs[None], d0[None])[0]

    @fill.def_vmap
    def rule(n, ib, costs, d0):
        bc = lambda x, bt: x if bt else jnp.broadcast_to(x, (n,) + x.shape)
        return raw(bc(costs, ib[0]), bc(d0, ib[1])), True
    return fill

def fill(costs, d0, iters):
    """Bellman rounds of flow.field on the window (per-world early exit as flow.field's while_loop: a world is frozen after the first round that improves nothing by > 1e-4): costs[8, nw, nd] (edge p -> p + DIRS[a], inf off-grid), d0[nw, nd] (0 at the goal, inf else)."""
    return _fill_fn(int(iters))(costs, d0)

# ------------------------------------------------------------------ crowd separation (Cfg.crowd, crowd.py)
@functools.lru_cache(maxsize=None)
def _sep_kernel(T, E, r):
    @wp.kernel
    def sep(pos: wp.array3d(dtype=T), alive: wp.array2d(dtype=wp.int32), ox: wp.array2d(dtype=T), oz: wp.array2d(dtype=T)):
        """One thread per (world, Echo): push away from alive mates closer than r, sum (1 - d/r) * unit(away) (crowd.sep_jax)."""
        b, i = wp.tid()
        sx = T(0.0)
        sz = T(0.0)
        if alive[b, i] != 0:
            for j in range(E):
                if j != i and alive[b, j] != 0:
                    dx = pos[b, i, 0] - pos[b, j, 0]
                    dz = pos[b, i, 2] - pos[b, j, 2]
                    d = wp.sqrt(dx * dx + dz * dz)
                    if d < T(r):
                        w = (T(1.0) - d / T(r)) / wp.max(d, T(1e-3))
                        sx += w * dx
                        sz += w * dz
        ox[b, i] = sx
        oz[b, i] = sz
    return sep

def sep_numpy(pos, alive, r, device="cpu"):
    """Standalone launch (no JAX): pos [B, E, 3], alive [B, E] -> [B, E, 2]; used by the CPU parity test."""
    pos = np.ascontiguousarray(pos); B, E = pos.shape[:2]
    ox = wp.zeros((B, E), dtype=_wt(pos.dtype), device=device); oz = wp.zeros((B, E), dtype=_wt(pos.dtype), device=device)
    wp.launch(_sep_kernel(_wt(pos.dtype), E, float(r)), dim=(B, E),
              inputs=[wp.array(pos, dtype=_wt(pos.dtype), device=device), wp.array(np.ascontiguousarray(alive, dtype=np.int32), dtype=wp.int32, device=device), ox, oz], device=device)
    return np.stack([ox.numpy(), oz.numpy()], -1)

@functools.lru_cache(maxsize=None)
def _sep_fn(r):
    @custom_vmap
    def raw(pos, alive):
        """pos [B, E, 3], alive i32[B, E] -> [B, E, 2]."""
        B, E = alive.shape
        return jnp.stack(jax_kernel(_sep_kernel(_wt(pos.dtype), E, r), launch_dims=(B, E))(pos, alive), -1)    # two [B, E] outputs: jax_kernel output shape is launch_dims only

    @raw.def_vmap
    def raw_rule(n, ib, pos, alive):
        fold = lambda x, bt: (x if bt else jnp.broadcast_to(x, (n,) + x.shape)).reshape((-1,) + x.shape[(2 if bt else 1):])
        out = raw(fold(pos, ib[0]), fold(alive, ib[1]))
        return out.reshape((n, -1) + out.shape[1:]), True

    @custom_vmap
    def one(pos, alive):
        return raw(pos[None], alive[None])[0]

    @one.def_vmap
    def one_rule(n, ib, pos, alive):
        bc = lambda x, bt: x if bt else jnp.broadcast_to(x, (n,) + x.shape)
        return raw(bc(pos, ib[0]), bc(alive, ib[1])), True
    return one

def sep(pos, alive, r):
    """crowd.separation via Warp: pos f32/f64[E, 3], alive bool[E] -> [E, 2] (vmap over worlds = one launch)."""
    if pos.dtype not in (jnp.float32, jnp.float64): pos = pos.astype(jnp.float32)
    return _sep_fn(float(r))(pos, alive.astype(jnp.int32))
