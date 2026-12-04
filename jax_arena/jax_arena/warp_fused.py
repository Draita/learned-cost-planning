"""Fused NVIDIA Warp kernels for the hot part of cands.candidates (Cfg.kernels == "fused"; implies the Warp LOS / flow / exits / crowd kernels too).
Two launches per decision, because the per-slot target tp depends on the top-K spot ranking, which depends on the exposure table:
  expo: one thread per (row, target q < MS + 4): xtab[q] = (# of 3 world.clear rays from the eye to the 3 points on the way to P[q]) / 3  (NaN without an eye)
  ll:   one thread per (row, slot q < MC): route_loud (Java loops n = ceil(dist) samples, JAX's NLOUD = 256 cap kept) and spot_light (840-cell ring scan + torches)
A row is one (world, Echo); per-world arrays (map, ovl, opq, roof, dark, torch) carry a plane batch Bs (1, or B after folded vmaps) and the shared base terrain is never
broadcast (row -> world: wb = b * Bs // B), like warp_kernels. vmaps over Echoes and worlds fold into ONE launch via custom_vmap.
Standalone (no GPU, no jax tracing): expo_np / ll_np on numpy arrays with device="cpu" (tests/test_warp_fused.py). Lazy import: only loaded for kernels == "fused"."""
import functools
import numpy as np
import jax, jax.numpy as jnp
from jax.custom_batching import custom_vmap
import warp as wp
from .warp_glue import jax_kernel     # CUDA custom call on GPU, pure_callback on CPU (warp 1.6.x interop works on jax 0.4.30)
from . import consts as C, world as Wd

wp.config.quiet = True
wp.init()
if wp.get_cuda_device_count() == 0 and __import__("os").environ.get("JAX_PLATFORMS", "") != "cpu": raise RuntimeError("Warp has no CUDA device: kernels=warp would silently run on CPU (set JAX_PLATFORMS=cpu for CPU tests)")

NLOUD = 256
NQ = C.MC
assert C.MS + 4 == C.MC == NQ
_WT = {np.dtype(np.float32): wp.float32, np.dtype(np.float64): wp.float64}
_wt = lambda dt: _WT[np.dtype(dt)]

def geo(cfg):
    """Static geometry key of the kernel factory (H changes with Cfg.flat / JAX_ARENA_H)."""
    return (cfg.W, cfg.D, C.H, C.NW, cfg.x0, cfg.z0, C.Y0, C.NOV, C.NTORCH, bool(cfg.omniscient))

@functools.lru_cache(maxsize=None)
def _kernels(T, G):
    W, D, H, NWD, x0, z0, Y0, NOV, NT, omni = G
    NOV_SH = NOV.bit_length() - 1
    nstep = W + D + H + 8
    stone, air = int(C.STONE), int(C.AIR)
    nring = int(Wd._RING_NP.shape[0])
    hmul = wp.constant(wp.uint32(2654435761))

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

    @wp.func
    def clear(opq: wp.array4d(dtype=wp.uint32), wb: int, ax: T, ay: T, az: T, bx: T, by: T, bz: T):
        """world.clear / warp_kernels._los_kernel DDA: 1 when no opaque cell lies strictly between the two cells."""
        cx = int(wp.floor(ax))
        cy = int(wp.floor(ay))
        cz = int(wp.floor(az))
        ex = int(wp.floor(bx))
        ey = int(wp.floor(by))
        ez = int(wp.floor(bz))
        one = T(1.0)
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
        r = int(1)
        if res < 0:
            r = int(0)
        return r

    @wp.kernel
    def expo(opq: wp.array4d(dtype=wp.uint32), here: wp.array2d(dtype=T), eye: wp.array2d(dtype=T), P: wp.array3d(dtype=T), out: wp.array2d(dtype=T)):
        b, q = wp.tid()
        wb = b * opq.shape[0] // here.shape[0]
        ex = eye[b, 0]
        if not wp.isfinite(ex):
            out[b, q] = T(wp.nan)
            return
        n = int(0)
        if omni:
            n = 3
        else:
            ey = eye[b, 1]
            ez = eye[b, 2]
            for j in range(3):
                c = T(0.25) * T(j + 1)
                hx = here[b, 0]
                hy = here[b, 1]
                hz = here[b, 2]
                px = hx + (P[b, q, 0] - hx) * c + T(0.0)
                py = hy + (P[b, q, 1] - hy) * c + T(1.6)
                pz = hz + (P[b, q, 2] - hz) * c + T(0.0)
                n += clear(opq, wb, ex, ey, ez, px, py, pz)
        out[b, q] = T(n) / T(3.0)

    @wp.func
    def at(base: wp.array4d(dtype=wp.uint8), ovl: wp.array2d(dtype=wp.int32), mp: int, wb: int, x: int, y: int, z: int):
        """world.at: block id (box / below Y0 -> STONE, above -> AIR, else overlay hash (4 probes), else shared base)."""
        i = x - x0
        k = z - z0
        yy = y - Y0
        if i < 0 or k < 0 or i >= W or k >= D or yy < 0:
            return stone
        if yy >= H:
            return air
        lin = (i * D + k) * H + yy
        h = int((wp.uint32(lin) * hmul) >> wp.uint32(32 - NOV_SH))
        v = int(-1)
        for p in range(4):
            e = ovl[wb, (h + p) & (NOV - 1)]
            if v < 0 and e >= 0 and (e >> 8) == lin:
                v = e & 255
        if v < 0:
            v = int(base[mp, i, k, yy])
        return v

    @wp.kernel
    def ll(base: wp.array4d(dtype=wp.uint8), mp: wp.array1d(dtype=wp.int32), ovl: wp.array2d(dtype=wp.int32), roof: wp.array3d(dtype=wp.int32),
           dark: wp.array3d(dtype=wp.int32), torch: wp.array3d(dtype=wp.int32), tn: wp.array1d(dtype=wp.int32), ltab: wp.array1d(dtype=T),
           ring: wp.array2d(dtype=wp.int32), here: wp.array2d(dtype=T), tp: wp.array3d(dtype=T), loud: wp.array2d(dtype=T), light: wp.array2d(dtype=T)):
        b, q = wp.tid()
        wb = b * mp.shape[0] // here.shape[0]
        m = mp[wb]
        hx = here[b, 0]
        hy = here[b, 1]
        hz = here[b, 2]
        px = tp[b, q, 0]
        py = tp[b, q, 1]
        pz = tp[b, q, 2]
        dx = px - hx
        dy = py - hy
        dz = pz - hz
        dist = wp.sqrt(dx * dx + dy * dy + dz * dz)
        if not wp.isfinite(dist) or not wp.isfinite(px) or not wp.isfinite(py) or not wp.isfinite(pz):
            loud[b, q] = T(wp.nan)
            light[b, q] = T(wp.nan)
            return
        # route_loud: n = max(1, ceil(dist)) samples, JAX sums the first NLOUD of them and still divides by n
        n = wp.max(T(1.0), wp.ceil(dist))
        cnt = int(NLOUD)
        if n < T(NLOUD):
            cnt = int(n)
        s = T(0.0)
        for i in range(1, cnt + 1):
            r = T(i) / n
            vx = hx + dx * r
            vy = hy + dy * r
            vz = hz + dz * r
            s += ltab[at(base, ovl, m, wb, int(wp.floor(vx)), int(wp.floor(vy)) - 1, int(wp.floor(vz)))]
        loud[b, q] = s / n
        # spot_light: cands._light at bcell(tp)
        x = int(wp.floor(px))
        y = int(wp.floor(py))
        z = int(wp.floor(pz))
        i0 = x - x0
        k0 = z - z0
        l = int(0)
        if i0 >= 0 and k0 >= 0 and i0 < W and k0 < D:
            dk0 = 15
            if dark[wb, i0, k0] != 0:
                dk0 = 4
            if y > roof[wb, i0, k0]:
                l = dk0
            else:
                ri = int(0)
                while ri < nring:
                    ci = i0 + ring[ri, 0]
                    ck = k0 + ring[ri, 1]
                    if ci >= 0 and ck >= 0 and ci < W and ck < D:
                        val = 15 - ring[ri, 2]
                        if dark[wb, ci, ck] != 0:
                            val = 4 - ring[ri, 2]
                        if y > roof[wb, ci, ck] and val > 0:
                            l = val
                            ri = nring
                    ri += 1
        nt = tn[wb]
        for t in range(NT):
            if t < nt:
                tl = 14 - wp.abs(torch[wb, t, 0] - x) - wp.abs(torch[wb, t, 1] - y) - wp.abs(torch[wb, t, 2] - z)
                l = wp.max(l, tl)
        light[b, q] = T(l) / T(15.0)

    return expo, ll

# ------------------------------------------------------------------ standalone numpy runners (device="cpu" tests, no GPU / no jax tracing)
def _arr(x, dt, device):
    return wp.array(np.ascontiguousarray(x), dtype=dt, device=device)

def expo_np(G, opq, here, eye, P, device="cpu"):
    """opq u32[Bs, W, D, NW]; here/eye [B, 3]; P [B, 32, 3] -> xtab [B, 32]."""
    T = _wt(here.dtype); B = here.shape[0]
    out = wp.zeros((B, NQ), dtype=T, device=device)
    wp.launch(_kernels(T, G)[0], dim=(B, NQ), inputs=[_arr(opq, wp.uint32, device), _arr(here, T, device), _arr(eye, T, device), _arr(P, T, device), out], device=device)
    wp.synchronize_device(device)
    return out.numpy()

def ll_np(G, base, mp, ovl, roof, dark, torch, tn, here, tp, device="cpu"):
    """base u8[M, W, D, H] (shared); per-world mp i32[Bs], ovl i32[Bs, NOV], roof i32[Bs, W, D], dark [Bs, W, D], torch i32[Bs, NT, 3], tn i32[Bs]; here [B, 3]; tp [B, 32, 3]
    -> (loud [B, 32], light [B, 32])."""
    T = _wt(here.dtype); B = here.shape[0]
    lt = np.asarray(C.LOUDNESS, here.dtype); lt = np.pad(lt, (0, max(0, 256 - len(lt))))
    mk = lambda: wp.zeros((B, NQ), dtype=T, device=device)
    loud, light = mk(), mk()
    i32 = lambda x: _arr(np.asarray(x, np.int32), wp.int32, device)
    wp.launch(_kernels(T, G)[1], dim=(B, NQ), inputs=[_arr(base, wp.uint8, device), i32(mp), i32(ovl), i32(roof), i32(dark), i32(torch), i32(tn), _arr(lt, T, device),
                                                   i32(Wd._RING_NP), _arr(here, T, device), _arr(tp, T, device), loud, light], device=device)
    wp.synchronize_device(device)
    return loud.numpy(), light.numpy()

# ------------------------------------------------------------------ JAX wrappers: ONE launch under any nesting of vmaps
def _batched(call, ns, nw, nr):
    """call(shared[ns], world[nw] (leading plane batch Bs), rows[nr] (leading B)) -> tuple of [B, ...] outputs.
    Returns f(*shared, *world, *rows) for ONE row / ONE world whose outer vmaps (over Echoes, then worlds) fold into the launch."""
    def split(a): return a[:ns], a[ns:ns + nw], a[ns + nw:]

    @custom_vmap
    def raw(*a):
        s, w, r = split(a)
        return tuple(call(s, w, r))

    @raw.def_vmap
    def raw_rule(n, ib, *a):
        if any(ib[:ns]): raise NotImplementedError("shared arrays (base) must not be vmapped")
        s, w, r = split(a); iw, ir = ib[ns:ns + nw], ib[ns + nw:]
        fold = lambda x, bt: (x if bt else jnp.broadcast_to(x, (n,) + x.shape)).reshape((-1,) + x.shape[(2 if bt else 1):])
        if any(iw) or w[0].shape[0] != 1: w = [fold(x, bt) for x, bt in zip(w, iw)]     # per-world planes follow the folded rows
        r = [fold(x, bt) for x, bt in zip(r, ir)]
        out = raw(*s, *w, *r)
        return tuple(o.reshape((n, -1) + o.shape[1:]) for o in out), (True,) * len(out)

    @custom_vmap
    def one(*a):
        s, w, r = split(a)
        return tuple(o[0] for o in raw(*s, *[x[None] for x in w], *[x[None] for x in r]))

    @one.def_vmap
    def one_rule(n, ib, *a):
        if any(ib[:ns]): raise NotImplementedError("shared arrays (base) must not be vmapped")
        s, w, r = split(a); iw, ir = ib[ns:ns + nw], ib[ns + nw:]
        bc = lambda x, bt: x if bt else jnp.broadcast_to(x, (n,) + x.shape)
        r = [bc(x, bt) for x, bt in zip(r, ir)]
        w = [bc(x, bt) for x, bt in zip(w, iw)] if any(iw) else [x[None] for x in w]       # world batched: one plane per row; else one shared plane
        out = raw(*s, *w, *r)
        return tuple(out), (True,) * len(out)
    return one

def _f(x):
    return x if x.dtype in (jnp.float32, jnp.float64) else x.astype(jnp.float32)

@functools.lru_cache(maxsize=None)
def _fns(G):
    def call_expo(s, w, r):
        here, eye, P = r; T = _wt(here.dtype); B = here.shape[0]
        return jax_kernel(_kernels(T, G)[0], launch_dims=(B, NQ))(w[0], here, eye, P)

    def call_ll(s, w, r):
        here, tp = r; T = _wt(here.dtype); B = here.shape[0]
        lt = jnp.asarray(C.LOUDNESS, here.dtype); lt = jnp.pad(lt, (0, max(0, 256 - lt.shape[0])))
        return jax_kernel(_kernels(T, G)[1], launch_dims=(B, NQ))(s[0], *w, lt, Wd._RING.astype(jnp.int32), here, tp)
    return _batched(call_expo, 0, 1, 3), _batched(call_ll, 1, 6, 2)

def xtab(w, cfg, here, eye, P):
    """cands exposure table f[32]: P [MS + 4, 3] targets (spots, prey, wait, breach, climb) -> clear-ray fraction, NaN without an eye."""
    here = _f(jnp.asarray(here)); d = here.dtype
    return _fns(geo(cfg))[0](w.opq, here, eye.astype(d), P.astype(d))[0]

def loud_light(w, cfg, here, tp):
    """(route_loud f[32], spot_light f[32]) for the 32 slot targets tp [MC, 3]."""
    here = _f(jnp.asarray(here)); d = here.dtype
    return _fns(geo(cfg))[1](w.base, w.map.astype(jnp.int32), w.ovl, w.roof.astype(jnp.int32), w.dark.astype(jnp.int32), w.torch, w.torch_n.astype(jnp.int32),
                             here, tp.astype(d))
