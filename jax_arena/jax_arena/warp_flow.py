"""Warp port of the flow-field COST BUILD (Cfg.kernels in ("warp", "fused")): everything flow.field computes before the Bellman fill.
  floors kernel: one thread per window column -> fl i32[nw, nd] (flow.floors: standable cell nearest `ref`, else top solid + 1, goal column override). `ref` (goal under cover?)
                 needs the goal column first, so it is computed in JAX on a 1 x 1 window (cheap) and passed in with the goal column's override floor.
  steer kernel:  one thread per (call, direction): flow._edge from the Echo's feet cell -> (cost, kind, work cell) x 8 (flow.steer, no window; see steer_edges)
  edges kernel:  one thread per (direction, column) -> costs f32[8, nw, nd] (flow._edge + Nav confinement; out-of-window neighbours = inf), reading fl of both ends.
World lookups are in-kernel (overlay hash, 4 probes, else the shared base; solid bit plane for the confinement), like warp_fused. Batched like warp_fused._batched:
vmaps over worlds fold into ONE launch per kernel. Standalone CPU runners (build_np) serve tests/test_warp_flow.py (jax_kernel is CUDA-only).
Crowd edge cost is NOT included (flow.field adds it afterwards in JAX). Lazy import: only loaded for kernels in ("warp", "fused")."""
import functools
import numpy as np
import jax, jax.numpy as jnp
import warp as wp
from .warp_glue import jax_kernel     # CUDA custom call on GPU, pure_callback on CPU (warp 1.6.x interop works on jax 0.4.30)
from . import consts as C, world as WD, flow as F, calib as CAL
from .warp_fused import _batched, _wt, _arr

wp.config.quiet = True
wp.init()

NT = 256
def _tables(T):
    """flags i32[256] (bit 0 SOLID_PASS, 1 TALL, 2 SOLID), bsec T[256] (C.BREAK_SECONDS, -1 default)."""
    fl = np.zeros(NT, np.int32); bs = np.full(NT, -1.0)
    n = len(C.SOLID)
    fl[:n] = C.SOLID_PASS.astype(np.int32) | (C.TALL.astype(np.int32) << 1) | (C.SOLID.astype(np.int32) << 2)
    bs[:n] = C.BREAK_SECONDS
    return fl, bs.astype(np.dtype(T))

def geo(cfg, nw, nd, confine):
    """Static kernel-factory key."""
    mf = int(cfg.max_fall or (CAL.MAX_FALL if cfg.exec_cal else 0))
    return (cfg.W, cfg.D, C.H, C.NW, cfg.x0, cfg.z0, C.Y0, C.NOV, nw, nd, float(cfg.speed_walk), float(cfg.echo_break_rate), int(cfg.echo_blocks), float(cfg.place_seconds),
            bool(cfg.flat), mf, float(confine))

@functools.lru_cache(maxsize=None)
def _kernels(T, G):
    W, D, H, NWD, x0, z0, Y0, NOV, nw, nd, speed_walk, brk, nblocks, place, flat, mf, confine = G
    NOV_SH = NOV.bit_length() - 1
    hmul = wp.constant(wp.uint32(2654435761))
    stone, air, lava, fire, ladder, water, leaves = (int(getattr(C, n)) for n in ("STONE", "AIR", "LAVA", "FIRE", "LADDER", "WATER", "LEAVES"))
    DIG = 1 if (brk > 0 and not flat) else 0
    BUILD = 1 if (nblocks > 0 and not flat) else 0
    MFL = mf if mf else (1 << 20)
    TWV = 1.0 / speed_walk                       # python double like flow._edge, converted to T where the JAX path converts it
    HALF_TW = .5 * TWV
    CFV = float(confine) * F.CONF
    CONFN = 1 if confine else 0

    @wp.func
    def cell(base: wp.array4d(dtype=wp.uint8), ovl: wp.array2d(dtype=wp.int32), mp: int, wb: int, i: int, k: int, yy: int):
        """type_at for in-grid local indices: overlay entry (4 probes) else the shared base."""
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

    @wp.func
    def at(base: wp.array4d(dtype=wp.uint8), ovl: wp.array2d(dtype=wp.int32), mp: int, wb: int, x: int, y: int, z: int):
        """world.at: block id (box / below Y0 -> STONE, above -> AIR)."""
        i = x - x0
        k = z - z0
        yy = y - Y0
        if i < 0 or k < 0 or i >= W or k >= D or yy < 0:
            return stone
        if yy >= H:
            return air
        return cell(base, ovl, mp, wb, i, k, yy)

    @wp.func
    def sol_at(sol: wp.array4d(dtype=wp.uint32), wb: int, x: int, y: int, z: int):
        """world.solid (bit plane): outside the box / below Y0 set, above the room clear."""
        i = x - x0
        k = z - z0
        yy = y - Y0
        if i < 0 or k < 0 or i >= W or k >= D or yy < 0:
            return True
        if yy >= H:
            return False
        return ((sol[wb, i, k, yy >> 5] >> wp.uint32(yy & 31)) & wp.uint32(1)) != wp.uint32(0)

    @wp.func
    def sp(base: wp.array4d(dtype=wp.uint8), ovl: wp.array2d(dtype=wp.int32), mp: int, wb: int, flags: wp.array1d(dtype=wp.int32), x: int, y: int, z: int):
        return (flags[at(base, ovl, mp, wb, x, y, z)] & 1) != 0

    @wp.func
    def haz(base: wp.array4d(dtype=wp.uint8), ovl: wp.array2d(dtype=wp.int32), mp: int, wb: int, x: int, y: int, z: int):
        a = at(base, ovl, mp, wb, x, y, z)
        return a == lava or a == fire or at(base, ovl, mp, wb, x, y - 1, z) == lava

    @wp.func
    def wet(base: wp.array4d(dtype=wp.uint8), ovl: wp.array2d(dtype=wp.int32), mp: int, wb: int, x: int, y: int, z: int):
        return at(base, ovl, mp, wb, x, y, z) == water or at(base, ovl, mp, wb, x, y - 1, z) == water

    @wp.func
    def stand(base: wp.array4d(dtype=wp.uint8), ovl: wp.array2d(dtype=wp.int32), mp: int, wb: int, flags: wp.array1d(dtype=wp.int32), x: int, y: int, z: int):
        """flow._stand: Room.st with doors / gates passable."""
        a = at(base, ovl, mp, wb, x, y, z)
        b = at(base, ovl, mp, wb, x, y - 1, z)
        if (flags[a] & 1) != 0 or haz(base, ovl, mp, wb, x, y, z) or sp(base, ovl, mp, wb, flags, x, y + 1, z):
            return False
        return ((flags[b] & 1) != 0 and (flags[b] & 2) == 0) or a == ladder or a == water or b == water or b == ladder

    @wp.func
    def bs(base: wp.array4d(dtype=wp.uint8), ovl: wp.array2d(dtype=wp.int32), mp: int, wb: int, flags: wp.array1d(dtype=wp.int32), bsec: wp.array1d(dtype=T), x: int, y: int, z: int):
        """flow._bs: seconds to clear a pass-solid cell, inf unbreakable, 0 free."""
        t = at(base, ovl, mp, wb, x, y, z)
        if (flags[t] & 1) == 0:
            return T(0.0)
        b = T(0.0)
        if (flags[t] & 4) != 0:
            if y <= Y0 or x <= x0 or z <= z0 or x >= x0 + W - 1 or z >= z0 + D - 1:
                b = T(-1.0)
            else:
                b = bsec[t]
        if b < T(0.0):
            return T(wp.inf)
        return b

    @wp.kernel
    def floors(base: wp.array4d(dtype=wp.uint8), mp: wp.array1d(dtype=wp.int32), ovl: wp.array2d(dtype=wp.int32), flags: wp.array1d(dtype=wp.int32),
               par: wp.array2d(dtype=wp.int32), out: wp.array3d(dtype=wp.int32)):
        """par[b] = (i0, k0, ref, goal i, goal k (window-local), goal-column floor, goal column has a standable cell, 0)."""
        b, i, k = wp.tid()
        wb = b * mp.shape[0] // out.shape[0]
        m = mp[wb]
        ci = par[b, 0] + i
        ck = par[b, 1] + k
        rc = wp.min(wp.max(par[b, 2], Y0 - 1), Y0 + H)
        bestd = int(1000)
        besty = int(0)
        top = int(0)
        bel = stone
        cur = cell(base, ovl, m, wb, ci, ck, 0)
        for y in range(H):
            nxt = air
            if y + 1 < H:
                nxt = cell(base, ovl, m, wb, ci, ck, y + 1)
            curp = (flags[cur] & 1) != 0
            if curp:
                top = y + 1
            ok = (not curp) and cur != lava and cur != fire and bel != lava and (flags[nxt] & 1) == 0 and bel != leaves
            if ok:
                ok = (((flags[bel] & 1) != 0 and (flags[bel] & 2) == 0) or cur == ladder or cur == water or bel == water or bel == ladder)
            if ok:
                dd = wp.abs(Y0 + y - rc)
                if dd < bestd:
                    bestd = dd
                    besty = y
            bel = cur
            cur = nxt
        f = Y0 + top
        if bestd < 1000:
            f = Y0 + besty
        if i == par[b, 3] and k == par[b, 4] and par[b, 6] != 0:
            f = par[b, 5]
        out[b, i, k] = f

    @wp.func
    def edge(base: wp.array4d(dtype=wp.uint8), ovl: wp.array2d(dtype=wp.int32), mp: int, wb: int, sol: wp.array4d(dtype=wp.uint32), flags: wp.array1d(dtype=wp.int32),
             bsec: wp.array1d(dtype=T), ax: int, az: int, bx: int, bz: int, fp: int, fq: int):
        """flow._edge (+ Nav confinement of the destination): step a (feet fp) -> neighbour b (feet fq), global x / z. -> (seconds, kind 0 walk / 1 dig / 2 build, work cell x, y, z)."""
        dx = bx - ax
        dz = bz - az
        diag = dx != 0 and dz != 0
        u = fq - fp
        upn = u == 1 and stand(base, ovl, mp, wb, flags, bx, fq, bz)       # plain step up one (not a fallback column)
        c0x = bx
        c0y = fp
        c0z = bz
        if upn:
            c0x = ax
            c0y = fp + 2
            c0z = az
        s0 = sp(base, ovl, mp, wb, flags, c0x, c0y, c0z)
        s1 = False
        if not upn:
            s1 = sp(base, ovl, mp, wb, flags, bx, fp + 1, bz)
        free = not (s0 or s1)
        corner = not (sp(base, ovl, mp, wb, flags, bx, fp, az) or sp(base, ovl, mp, wb, flags, bx, fp + 1, az) or sp(base, ovl, mp, wb, flags, ax, fp, bz) or sp(base, ovl, mp, wb, flags, ax, fp + 1, bz))
        isw = wet(base, ovl, mp, wb, bx, fq, bz) or wet(base, ovl, mp, wb, ax, fp, az)
        tw = T(TWV)
        dg = T(1.0)
        if diag:
            dg = T(1.4142)
        wf = T(1.0)
        if isw:
            wf = T(3.0)
        hd = dg * wf * tw
        walk_ok = False
        if diag:
            walk_ok = u == 0 and corner and free
        else:
            walk_ok = free and (u <= 0 or upn)
        if u < -MFL:
            walk_ok = False
        cost = T(wp.inf)
        kind = int(0)
        if walk_ok:
            up = T(0.0)
            if upn:
                up = T(1.0)
            cost = hd + tw * (T(0.3) * T(wp.max(-u, 0)) + T(0.5) * up)
        if DIG == 1 and (not diag) and (not free):
            bsum = bs(base, ovl, mp, wb, flags, bsec, c0x, c0y, c0z)
            if not upn:
                bsum = bsum + bs(base, ovl, mp, wb, flags, bsec, bx, fp + 1, bz)
            if wp.isfinite(bsum):
                dig = hd + bsum / T(brk)
                if dig < cost:
                    kind = 1
                    cost = dig
        if BUILD == 1 and (not diag) and u >= 2:
            bld = hd + T(HALF_TW) + T(u - 1) * T(place)
            if bld < cost:
                kind = 2
                cost = bld
        if haz(base, ovl, mp, wb, bx, fq, bz):
            cost = T(wp.inf)
        if CONFN == 1:
            s = int(0)
            if sol_at(sol, wb, bx + 1, fq + 1, bz):
                s += 1
            if sol_at(sol, wb, bx - 1, fq + 1, bz):
                s += 1
            if sol_at(sol, wb, bx, fq + 1, bz + 1):
                s += 1
            if sol_at(sol, wb, bx, fq + 1, bz - 1):
                s += 1
            cf = T(s) * T(s) / T(16.0)
            cost = cost + (T(CFV) * cf) * dg
        feet = sp(base, ovl, mp, wb, flags, bx, fp, bz)
        cx = bx
        cz = bz
        cy = fp + 1
        if upn:
            cx = ax
            cz = az
            cy = fp + 2
        elif feet:
            cy = fp
        if kind == 2:
            cx = ax
            cz = az
            cy = fp
        return cost, kind, cx, cy, cz

    @wp.kernel
    def edges(base: wp.array4d(dtype=wp.uint8), mp: wp.array1d(dtype=wp.int32), ovl: wp.array2d(dtype=wp.int32), sol: wp.array4d(dtype=wp.uint32),
              flags: wp.array1d(dtype=wp.int32), bsec: wp.array1d(dtype=T), fl: wp.array3d(dtype=wp.int32), par: wp.array2d(dtype=wp.int32), out: wp.array4d(dtype=T)):
        """flow._edge of the step column (i, k) -> column (i, k) + DIRS[d], seconds; inf off the window."""
        b, d, i, k = wp.tid()
        wb = b * mp.shape[0] // fl.shape[0]
        m = mp[wb]
        dx = int(0)
        dz = int(0)
        if d == 0:
            dx = 1
        elif d == 1:
            dx = -1
        elif d == 2:
            dz = 1
        elif d == 3:
            dz = -1
        elif d == 4:
            dx = 1
            dz = 1
        elif d == 5:
            dx = 1
            dz = -1
        elif d == 6:
            dx = -1
            dz = 1
        else:
            dx = -1
            dz = -1
        qi = i + dx
        qk = k + dz
        if qi < 0 or qk < 0 or qi >= nw or qk >= nd:
            out[b, d, i, k] = T(wp.inf)
            return
        ax = par[b, 0] + i + x0
        az = par[b, 1] + k + z0
        c, kd, cx, cy, cz = edge(base, ovl, m, wb, sol, flags, bsec, ax, az, ax + dx, az + dz, fl[b, i, k], fl[b, qi, qk])
        out[b, d, i, k] = c

    @wp.kernel
    def steer(base: wp.array4d(dtype=wp.uint8), mp: wp.array1d(dtype=wp.int32), ovl: wp.array2d(dtype=wp.int32), sol: wp.array4d(dtype=wp.uint32),
              flags: wp.array1d(dtype=wp.int32), bsec: wp.array1d(dtype=T), cell3: wp.array2d(dtype=wp.int32), fq: wp.array2d(dtype=wp.int32),
              ocost: wp.array2d(dtype=T), okind: wp.array2d(dtype=wp.int32), ocx: wp.array2d(dtype=wp.int32), ocy: wp.array2d(dtype=wp.int32), ocz: wp.array2d(dtype=wp.int32)):
        """flow.steer's _edge: thread (call b, direction d) from the Echo's feet cell cell3[b] = (x, y, z) to neighbour d with floor fq[b, d] (conf recomputed, as steer passes None)."""
        b, d = wp.tid()
        wb = b * mp.shape[0] // cell3.shape[0]
        m = mp[wb]
        dx = int(0)
        dz = int(0)
        if d == 0:
            dx = 1
        elif d == 1:
            dx = -1
        elif d == 2:
            dz = 1
        elif d == 3:
            dz = -1
        elif d == 4:
            dx = 1
            dz = 1
        elif d == 5:
            dx = 1
            dz = -1
        elif d == 6:
            dx = -1
            dz = 1
        else:
            dx = -1
            dz = -1
        ax = cell3[b, 0]
        az = cell3[b, 2]
        c, kd, cx, cy, cz = edge(base, ovl, m, wb, sol, flags, bsec, ax, az, ax + dx, az + dz, cell3[b, 1], fq[b, d])
        ocost[b, d] = c
        okind[b, d] = kd
        ocx[b, d] = cx
        ocy[b, d] = cy
        ocz[b, d] = cz

    return floors, edges, steer


# ------------------------------------------------------------------ goal column (JAX, one column)
def _params(w, cfg, goal, nw, nd, gi, gk, i0, k0):
    """i32[8]: i0, k0, ref, goal i / k (window-local), goal-column floor, has-standable, 0. Same math as flow.floors on the goal column."""
    cand, _ = F._volume(WD.window(w, cfg, gi, gk, 1, 1)); col = cand[0, 0]
    ys = C.Y0 + jnp.arange(C.H)
    gy = jnp.floor(goal[1]).astype(jnp.int32)
    gf = ys[jnp.argmax(jnp.where(col, -jnp.abs(ys - gy), -F._BIGY))]
    top = ys[C.H - 1 - jnp.argmax(col[::-1])]
    ref = jnp.where(col.any() & (gf < top - 1), gy, F._BIGY)
    return jnp.stack([i0, k0, ref, gi - i0, gk - k0, gf, col.any().astype(jnp.int32), jnp.int32(0)]).astype(jnp.int32)

# ------------------------------------------------------------------ JAX wrappers (one launch under any vmap nesting)
@functools.lru_cache(maxsize=None)
def _fns(T, G):
    kf, ke, _ = _kernels(T, G); nw, nd = G[8], G[9]
    def call_floors(s, w, r):
        par = r[0]; B = par.shape[0]
        return jax_kernel(kf, launch_dims=(B, nw, nd))(s[0], w[0], w[1], s[1], par)
    def call_edges(s, w, r):
        fl, par = r; B = par.shape[0]
        return jax_kernel(ke, launch_dims=(B, 8, nw, nd))(s[0], w[0], w[1], w[2], s[1], s[2], fl, par)
    return _batched(call_floors, 2, 2, 1), _batched(call_edges, 3, 3, 2)

def build(w, cfg, goal, nw, nd, gi, gk, i0, k0, confine):
    """(fl i32[nw, nd], costs[8, nw, nd]) == flow.floors + flow's edge costs (inf off the window, no crowd term), for ONE world (vmap folds into one launch)."""
    T = jnp.asarray(1.0).dtype; Tn = _wt(T)
    flags, bsec = (jnp.asarray(a) for a in _tables(T))
    par = _params(w, cfg, goal, nw, nd, gi, gk, i0, k0)
    ffl, fed = _fns(Tn, geo(cfg, nw, nd, confine))
    mp = w.map.astype(jnp.int32)
    fl = ffl(w.base, flags, mp, w.ovl, par)[0]
    costs = fed(w.base, flags, bsec, mp, w.ovl, w.solid, fl, par)[0]
    return fl, costs

# ------------------------------------------------------------------ standalone CPU runner (tests)
def build_np(w, cfg, goal, nw, nd, gi, gk, i0, k0, confine, dtype=np.float64, device="cpu"):
    """Same as build() on numpy through wp.launch(device="cpu") for ONE world: -> (fl i32[nw, nd], costs[8, nw, nd])."""
    T = _wt(dtype)
    G = geo(cfg, nw, nd, confine); kf, ke, _ = _kernels(T, G)
    flags, bsec = _tables(dtype)
    par = np.asarray(_params(w, cfg, goal, nw, nd, gi, gk, i0, k0), np.int32)[None]
    i32 = lambda x: _arr(np.asarray(x, np.int32), wp.int32, device)
    base, mp, ovl, sol = _arr(np.asarray(w.base), wp.uint8, device), i32(np.asarray(w.map)[None]), i32(np.asarray(w.ovl)[None]), _arr(np.asarray(w.solid)[None], wp.uint32, device)
    fl = wp.zeros((1, nw, nd), dtype=wp.int32, device=device)
    wp.launch(kf, dim=(1, nw, nd), inputs=[base, mp, ovl, i32(flags), i32(par), fl], device=device)
    out = wp.zeros((1, 8, nw, nd), dtype=T, device=device)
    wp.launch(ke, dim=(1, 8, nw, nd), inputs=[base, mp, ovl, sol, i32(flags), _arr(bsec, T, device), fl, i32(par), out], device=device)
    wp.synchronize_device(device)
    return fl.numpy()[0], out.numpy()[0]


# ------------------------------------------------------------------ flow.steer edges
@functools.lru_cache(maxsize=None)
def _steer_fn(T, G):
    ks = _kernels(T, G)[2]
    def call(s, w, r):
        cell3, fq = r; B = cell3.shape[0]
        return jax_kernel(ks, launch_dims=(B, 8))(s[0], w[0], w[1], w[2], s[1], s[2], cell3, fq)
    return _batched(call, 3, 3, 2)

def steer_edges(w, cfg, cell, fq, confine):
    """flow.steer's `_edge(w, cfg, ax, az, fp, bx, bz, fq, None, confine)` for ONE Echo (cell i32[3] = feet cell, fq i32[8] neighbour floors): -> (cost[8], kind[8], cx[8], cy[8], cz[8]).
    Vmaps over Echoes / worlds fold into one launch."""
    T = jnp.asarray(1.0).dtype; Tn = _wt(T)
    flags, bsec = (jnp.asarray(a) for a in _tables(T))
    G = geo(cfg, 0, 0, confine)
    return tuple(o for o in _steer_fn(Tn, G)(w.base, flags, bsec, w.map.astype(jnp.int32), w.ovl, w.solid, cell.astype(jnp.int32), fq.astype(jnp.int32)))

def steer_edges_np(w, cfg, cell, fq, confine, dtype=np.float64, device="cpu"):
    """CPU runner: cell i32[n, 3], fq i32[n, 8] (n Echoes, ONE world) -> (cost[n, 8], kind, cx, cy, cz)."""
    T = _wt(dtype); ks = _kernels(T, geo(cfg, 0, 0, confine))[2]
    flags, bsec = _tables(dtype); n = len(cell)
    i32 = lambda x: _arr(np.asarray(x, np.int32), wp.int32, device)
    base, mp, ovl, sol = _arr(np.asarray(w.base), wp.uint8, device), i32(np.asarray(w.map)[None]), i32(np.asarray(w.ovl)[None]), _arr(np.asarray(w.solid)[None], wp.uint32, device)
    oc = wp.zeros((n, 8), dtype=T, device=device); outs = [wp.zeros((n, 8), dtype=wp.int32, device=device) for _ in range(4)]
    wp.launch(ks, dim=(n, 8), inputs=[base, mp, ovl, sol, i32(flags), _arr(bsec, T, device), i32(cell), i32(fq), oc, *outs], device=device)
    wp.synchronize_device(device)
    return (oc.numpy(), *(o.numpy() for o in outs))
