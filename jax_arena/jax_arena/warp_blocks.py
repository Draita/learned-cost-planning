"""Warp kernel for the per-tick Echo block-work loop (Cfg.kernels in ("warp", "fused")): echo_exec.tick's `blk` fori_loop over E Echoes
(blocks.work + _gate + blocks.place + _gate) as ONE launch, one thread per world, Echoes strictly in order.
The kernel never copies the world. It reads base / overlay / bit planes / break slots, keeps the writes it makes as small pending lists (in its output rows, used as scratch):
  overlay slots  (slot, key << 8 | block), deduped per slot         -> reads of later Echoes see them (world.type_at order: pending slot value, else ovl, else base)
  plane words    (flat word index, solid word, opq word), per word   -> final values only, so the JAX scatter has no duplicate indices
  change-log     (cell, old block) appended in order                 -> written at chg_n + k
and the full (small) brk_* arrays. `apply` then scatters them into the world with a handful of .at[].set(mode="drop").
world._set's overlay insert is replicated exactly (4-slot probe window from the multiplicative hash, first match else first empty, a full window drops the type
entry only, planes stay authoritative) - no rehash exists, so no full-overlay fallback is needed. Outputs are [B, 64] rows because jax_kernel gives every output
the launch shape (B, 64); only thread (b, 0) works.
Standalone: blk_np on device="cpu" (tests/test_warp_blocks.py). Lazy import: only loaded for kernels in (warp, fused)."""
import functools
import numpy as np
import jax, jax.numpy as jnp
import warp as wp
from .warp_glue import jax_kernel     # CUDA custom call on GPU, pure_callback on CPU (warp 1.6.x interop works on jax 0.4.30)
from . import consts as C, world as Wd
from .warp_fused import _batched, _wt

wp.config.quiet = True
wp.init()
if wp.get_cuda_device_count() == 0 and __import__("os").environ.get("JAX_PLATFORMS", "") != "cpu": raise RuntimeError("Warp has no CUDA device: kernels=warp would silently run on CPU (set JAX_PLATFORMS=cpu for CPU tests)")

NO = 64                      # output row width (>= 3 * NBRK, 3 * K, 2 * E + ...)
K = 2 * C.E                  # max writes per tick (work + place per Echo)
M_OVLN, M_CHGN, M_WD, M_NSL, M_NW, M_NLOG = 0, 1, 8, 20, 21, 22      # o_misc: counters / wdone[E] at M_WD
assert 3 * C.NBRK <= NO and 3 * K <= NO and C.E <= 12

def geo(cfg):
    return (cfg.W, cfg.D, C.H, C.NW, cfg.x0, cfg.z0, C.Y0, C.NOV, C.NBRK, C.NCHG, C.E)

@functools.lru_cache(maxsize=None)
def _kernel(P, T, G):
    """P = dtype of brk_prog, T = dtype of the break-seconds table (the done test compares in T, like JAX's promotion)."""
    W, D, H, NWD, x0, z0, Y0, NOV, NBRK, NCHG, E = G
    NOV_SH = NOV.bit_length() - 1
    air, stone, water = int(C.AIR), int(C.STONE), int(C.WATER)
    hmul = wp.constant(wp.uint32(2654435761))

    @wp.func
    def ovl_get(ovl: wp.array2d(dtype=wp.int32), o_slot: wp.array2d(dtype=wp.int32), o_val: wp.array2d(dtype=wp.int32), o_misc: wp.array2d(dtype=wp.int32), b: int, wb: int, s: int):
        """Overlay slot value: the pending write if any, else the world's."""
        v = int(ovl[wb, s])
        n = o_misc[b, M_NSL]
        for q in range(n):
            if o_slot[b, q] == s:
                v = o_val[b, q]
        return v

    @wp.func
    def type_loc(base: wp.array4d(dtype=wp.uint8), ovl: wp.array2d(dtype=wp.int32), o_slot: wp.array2d(dtype=wp.int32), o_val: wp.array2d(dtype=wp.int32),
                 o_misc: wp.array2d(dtype=wp.int32), m: int, b: int, wb: int, i: int, k: int, yy: int):
        """world.type_at for an in-grid local cell."""
        lin = (i * D + k) * H + yy
        h = int((wp.uint32(lin) * hmul) >> wp.uint32(32 - NOV_SH))
        v = int(-1)
        for p in range(4):
            e = ovl_get(ovl, o_slot, o_val, o_misc, b, wb, (h + p) & (NOV - 1))
            if v < 0 and e >= 0 and (e >> 8) == lin:
                v = e & 255
        if v < 0:
            v = int(base[m, i, k, yy])
        return v

    @wp.func
    def at_w(base: wp.array4d(dtype=wp.uint8), ovl: wp.array2d(dtype=wp.int32), o_slot: wp.array2d(dtype=wp.int32), o_val: wp.array2d(dtype=wp.int32),
             o_misc: wp.array2d(dtype=wp.int32), m: int, b: int, wb: int, x: int, y: int, z: int):
        """world.at: box / below Y0 -> STONE, above -> AIR."""
        i = x - x0
        k = z - z0
        yy = y - Y0
        if i < 0 or k < 0 or i >= W or k >= D or yy < 0:
            return stone
        if yy >= H:
            return air
        return type_loc(base, ovl, o_slot, o_val, o_misc, m, b, wb, i, k, yy)

    @wp.func
    def write_cell(solid: wp.array4d(dtype=wp.uint32), opq: wp.array4d(dtype=wp.uint32), ovl: wp.array2d(dtype=wp.int32), tsol: wp.array1d(dtype=wp.int32),
                   topq: wp.array1d(dtype=wp.int32), o_slot: wp.array2d(dtype=wp.int32), o_val: wp.array2d(dtype=wp.int32), o_widx: wp.array2d(dtype=wp.int32),
                   o_wsol: wp.array2d(dtype=wp.uint32), o_wopq: wp.array2d(dtype=wp.uint32), o_misc: wp.array2d(dtype=wp.int32), b: int, wb: int, i: int, k: int, yy: int, block: int):
        """blocks.write: bit planes exact (final word value kept per word), overlay entry upserted (full probe window drops the entry only)."""
        word = yy >> 5
        sh = wp.uint32(yy & 31)
        widx = (i * D + k) * NWD + word
        nw = o_misc[b, M_NW]
        f = int(-1)
        for q in range(nw):
            if o_widx[b, q] == widx:
                f = q
        if f < 0:
            f = nw
            o_widx[b, f] = widx
            o_wsol[b, f] = solid[wb, i, k, word]
            o_wopq[b, f] = opq[wb, i, k, word]
            o_misc[b, M_NW] = nw + 1
        bit = wp.uint32(1) << sh
        keep = bit ^ wp.uint32(0xFFFFFFFF)
        o_wsol[b, f] = (o_wsol[b, f] & keep) | (wp.uint32(tsol[block]) << sh)
        o_wopq[b, f] = (o_wopq[b, f] & keep) | (wp.uint32(topq[block]) << sh)
        lin = (i * D + k) * H + yy
        h = int((wp.uint32(lin) * hmul) >> wp.uint32(32 - NOV_SH))
        has = int(-1)
        emp = int(-1)
        for p in range(4):
            s = (h + p) & (NOV - 1)
            e = ovl_get(ovl, o_slot, o_val, o_misc, b, wb, s)
            if has < 0 and e >= 0 and (e >> 8) == lin:
                has = s
            if emp < 0 and e < 0:
                emp = s
        tgt = int(emp)
        if has >= 0:
            tgt = has
        if tgt >= 0:
            nsl = o_misc[b, M_NSL]
            g = int(-1)
            for q in range(nsl):
                if o_slot[b, q] == tgt:
                    g = q
            if g < 0:
                g = nsl
                o_slot[b, g] = tgt
                o_misc[b, M_NSL] = nsl + 1
            o_val[b, g] = (lin << 8) | block
            if has < 0:
                o_misc[b, M_OVLN] = o_misc[b, M_OVLN] + 1

    @wp.func
    def set_cell(base: wp.array4d(dtype=wp.uint8), solid: wp.array4d(dtype=wp.uint32), opq: wp.array4d(dtype=wp.uint32), ovl: wp.array2d(dtype=wp.int32),
                 tsol: wp.array1d(dtype=wp.int32), topq: wp.array1d(dtype=wp.int32), o_slot: wp.array2d(dtype=wp.int32), o_val: wp.array2d(dtype=wp.int32),
                 o_widx: wp.array2d(dtype=wp.int32), o_wsol: wp.array2d(dtype=wp.uint32), o_wopq: wp.array2d(dtype=wp.uint32), o_cc: wp.array2d(dtype=wp.int32),
                 o_cold: wp.array2d(dtype=wp.int32), o_misc: wp.array2d(dtype=wp.int32), m: int, b: int, wb: int, cx: int, cy: int, cz: int, block: int):
        """blocks._set (log = True): out-of-grid ignored; old block into the change log while it has room; then write."""
        i = cx - x0
        k = cz - z0
        yy = cy - Y0
        if i < 0 or k < 0 or i >= W or k >= D or yy < 0 or yy >= H:
            return
        old = type_loc(base, ovl, o_slot, o_val, o_misc, m, b, wb, i, k, yy)
        n = o_misc[b, M_CHGN]
        if n < NCHG:
            q = o_misc[b, M_NLOG]
            o_cc[b, q * 3] = cx
            o_cc[b, q * 3 + 1] = cy
            o_cc[b, q * 3 + 2] = cz
            o_cold[b, q] = old
            o_misc[b, M_NLOG] = q + 1
            o_misc[b, M_CHGN] = n + 1
        write_cell(solid, opq, ovl, tsol, topq, o_slot, o_val, o_widx, o_wsol, o_wopq, o_misc, b, wb, i, k, yy, block)

    @wp.kernel
    def blk(base: wp.array4d(dtype=wp.uint8), tsol: wp.array1d(dtype=wp.int32), topq: wp.array1d(dtype=wp.int32), tbs: wp.array1d(dtype=T), tthr: wp.array1d(dtype=T),
            sec: wp.array1d(dtype=P), mp: wp.array1d(dtype=wp.int32), solid: wp.array4d(dtype=wp.uint32), opq: wp.array4d(dtype=wp.uint32),
            ovl: wp.array2d(dtype=wp.int32), ovl_n: wp.array1d(dtype=wp.int32), brk_cell: wp.array3d(dtype=wp.int32), brk_prog: wp.array2d(dtype=P),
            brk_on: wp.array2d(dtype=wp.int32), chg_n: wp.array1d(dtype=wp.int32), wcell: wp.array3d(dtype=wp.int32), dwork: wp.array2d(dtype=wp.int32),
            pcell: wp.array3d(dtype=wp.int32), dpl: wp.array2d(dtype=wp.int32),
            o_slot: wp.array2d(dtype=wp.int32), o_val: wp.array2d(dtype=wp.int32), o_widx: wp.array2d(dtype=wp.int32), o_wsol: wp.array2d(dtype=wp.uint32),
            o_wopq: wp.array2d(dtype=wp.uint32), o_cc: wp.array2d(dtype=wp.int32), o_cold: wp.array2d(dtype=wp.int32), o_misc: wp.array2d(dtype=wp.int32),
            o_bcell: wp.array2d(dtype=wp.int32), o_bprog: wp.array2d(dtype=P), o_bon: wp.array2d(dtype=wp.int32)):
        b, jj = wp.tid()
        if jj != 0:
            return
        wb = b * mp.shape[0] // wcell.shape[0]
        m = mp[wb]
        for q in range(NO):
            o_slot[b, q] = NOV
            o_val[b, q] = 0
            o_widx[b, q] = W * D * NWD
            o_wsol[b, q] = wp.uint32(0)
            o_wopq[b, q] = wp.uint32(0)
            o_cc[b, q] = 0
            o_cold[b, q] = 0
            o_misc[b, q] = 0
            o_bcell[b, q] = 0
            o_bprog[b, q] = P(0.0)
            o_bon[b, q] = 0
        for s in range(NBRK):
            o_bcell[b, s * 3] = brk_cell[wb, s, 0]
            o_bcell[b, s * 3 + 1] = brk_cell[wb, s, 1]
            o_bcell[b, s * 3 + 2] = brk_cell[wb, s, 2]
            o_bprog[b, s] = brk_prog[wb, s]
            o_bon[b, s] = brk_on[wb, s]
        o_misc[b, M_OVLN] = ovl_n[wb]
        o_misc[b, M_CHGN] = chg_n[wb]
        ne = wcell.shape[1]
        for e in range(ne):
            if dwork[b, e] != 0:
                cx = wcell[b, e, 0]
                cy = wcell[b, e, 1]
                cz = wcell[b, e, 2]
                t = at_w(base, ovl, o_slot, o_val, o_misc, m, b, wb, cx, cy, cz)
                # Room.breakSeconds: kind 0 = bs == 0 (non-solid), 1 = breakable, -1 = unbreakable (edge / bedrock)
                kind = int(0)
                if tsol[t] != 0:
                    tb = tbs[t]
                    if cy <= Y0 or cx <= x0 or cz <= z0 or cx >= x0 + W - 1 or cz >= z0 + D - 1:
                        kind = -1
                    elif tb > T(0.0):
                        kind = 1
                    elif tb < T(0.0):
                        kind = -1
                # slot: own, else first free, else least progressed
                has = int(-1)
                fr = int(-1)
                am = int(0)
                for s in range(NBRK):
                    if o_bon[b, s] != 0 and o_bcell[b, s * 3] == cx and o_bcell[b, s * 3 + 1] == cy and o_bcell[b, s * 3 + 2] == cz and has < 0:
                        has = s
                    if o_bon[b, s] == 0 and fr < 0:
                        fr = s
                    if o_bprog[b, s] < o_bprog[b, am]:
                        am = s
                sl = int(am)
                if fr >= 0:
                    sl = fr
                if has >= 0:
                    sl = has
                p0 = P(0.0)
                if has >= 0:
                    p0 = o_bprog[b, sl]
                p = p0 + sec[0]
                done = int(0)
                if kind == 1:
                    if T(p) >= tthr[t]:
                        done = 1
                keep = int(0)
                if kind == 1 and done == 0:
                    keep = 1
                if kind == 1:
                    o_bcell[b, sl * 3] = cx
                    o_bcell[b, sl * 3 + 1] = cy
                    o_bcell[b, sl * 3 + 2] = cz
                    o_bon[b, sl] = keep
                if keep == 1:
                    o_bprog[b, sl] = p
                else:
                    o_bprog[b, sl] = P(0.0)
                if done == 1:
                    set_cell(base, solid, opq, ovl, tsol, topq, o_slot, o_val, o_widx, o_wsol, o_wopq, o_cc, o_cold, o_misc, m, b, wb, cx, cy, cz, air)
                if done == 1 or kind == 0:
                    o_misc[b, M_WD + e] = 1
            if dpl[b, e] != 0:
                px = pcell[b, e, 0]
                py = pcell[b, e, 1]
                pz = pcell[b, e, 2]
                tp = at_w(base, ovl, o_slot, o_val, o_misc, m, b, wb, px, py, pz)
                if tp == air or tp == water:
                    set_cell(base, solid, opq, ovl, tsol, topq, o_slot, o_val, o_widx, o_wsol, o_wopq, o_cc, o_cold, o_misc, m, b, wb, px, py, pz, stone)
    return blk

# ------------------------------------------------------------------ tables / apply
def _pad(a, dt): a = np.asarray(a, dt); return np.pad(a, (0, 256 - len(a)))

def tables_np(T):
    """(tsol, topq, tbs, tthr) numpy: tthr = bs - 1e-4 evaluated in T (JAX: table dtype - weak python float)."""
    tb = np.asarray(C.BREAK_SECONDS, T); thr = tb - T(1e-4) if T == np.float32 else tb - 1e-4
    return _pad(C.SOLID, np.int32), _pad(C.OPAQUE, np.int32), _pad(tb, T), _pad(thr, T)

def blk_np(G, base, mp, solid, opq, ovl, ovl_n, brk_cell, brk_prog, brk_on, chg_n, wcell, do_work, pcell, do_pl, seconds, T=None, device="cpu"):
    """Standalone CPU runner. world arrays carry the plane batch Bs (mp i32[Bs], solid / opq u32[Bs, W, D, NW], ovl i32[Bs, NOV], ovl_n / chg_n i32[Bs], brk_* [Bs, NBRK, ...]);
    rows [B, E, ...]. Returns the 11 raw output arrays [B, 64] (see apply)."""
    P = np.asarray(brk_prog).dtype; T = np.dtype(np.float64 if jax.config.jax_enable_x64 else np.float32) if T is None else np.dtype(T)
    ts = tables_np(T.type); B = wcell.shape[0]
    arr = lambda x, dt: wp.array(np.ascontiguousarray(x), dtype=dt, device=device)
    i32 = lambda x: arr(np.asarray(x, np.int32), wp.int32)
    outs = [wp.zeros((B, NO), dtype=dt, device=device) for dt in (wp.int32, wp.int32, wp.int32, wp.uint32, wp.uint32, wp.int32, wp.int32, wp.int32, wp.int32, _wt(P), wp.int32)]
    ins = [arr(base, wp.uint8), i32(ts[0]), i32(ts[1]), arr(ts[2], _wt(T)), arr(ts[3], _wt(T)), arr(np.asarray([seconds], P), _wt(P)), i32(mp), arr(solid, wp.uint32), arr(opq, wp.uint32),
           i32(ovl), i32(ovl_n), i32(brk_cell), arr(brk_prog, _wt(P)), i32(np.asarray(brk_on, np.int32)), i32(chg_n), i32(wcell), i32(np.asarray(do_work, np.int32)), i32(pcell),
           i32(np.asarray(do_pl, np.int32))]
    wp.launch(_kernel(_wt(P), _wt(T), G), dim=(B, NO), inputs=ins + outs, device=device)
    wp.synchronize_device(device)
    return tuple(o.numpy() for o in outs)

def apply(w, cfg, o):
    """Scatter the kernel's raw outputs for ONE world (rows [64]) into world w -> (world, wdone bool[E])."""
    slot, val, widx, wsol, wopq, cc, cold, misc, bcell, bprog, bon = o
    n0, n1 = w.chg_n, misc[M_CHGN]; ci = jnp.where(n0 + jnp.arange(K) < n1, n0 + jnp.arange(K), C.NCHG)
    flat = lambda p, v: p.reshape(-1).at[widx[:K]].set(v[:K], mode="drop").reshape(p.shape)
    w = w._replace(ovl=w.ovl.at[slot[:K]].set(val[:K], mode="drop"), solid=flat(w.solid, wsol), opq=flat(w.opq, wopq), ovl_n=misc[M_OVLN].astype(w.ovl_n.dtype),
                   chg_cell=w.chg_cell.at[ci].set(cc[:3 * K].reshape(K, 3).astype(w.chg_cell.dtype), mode="drop"),
                   chg_old=w.chg_old.at[ci].set(cold[:K].astype(w.chg_old.dtype), mode="drop"), chg_n=n1.astype(w.chg_n.dtype),
                   brk_cell=bcell[:3 * C.NBRK].reshape(C.NBRK, 3).astype(w.brk_cell.dtype), brk_prog=bprog[:C.NBRK].astype(w.brk_prog.dtype), brk_on=bon[:C.NBRK] != 0)
    return w, misc[M_WD:M_WD + C.E] != 0

# ------------------------------------------------------------------ JAX wrapper: one launch under the world vmap
@functools.lru_cache(maxsize=None)
def _fn(G, P, T):
    def call(s, w, r):
        B = r[0].shape[0]
        return jax_kernel(_kernel(_wt(P), _wt(T), G), launch_dims=(B, NO))(*s, *w, *r)
    return _batched(call, 6, 9, 4)

def blk(w, cfg, r, seconds):
    """Drop-in for echo_exec's fori_loop over Echoes: world after every Echo's work + place (in order), wdone bool[E]. r: the planned-Echo dict (wcell, do_work, pcell, do_pl)."""
    P, T = w.brk_prog.dtype, jnp.asarray(C.BREAK_SECONDS).dtype
    tb = jnp.asarray(C.BREAK_SECONDS); pad = lambda a: jnp.pad(a, (0, 256 - a.shape[0]))
    sh = (w.base, pad(jnp.asarray(C.SOLID).astype(jnp.int32)), pad(jnp.asarray(C.OPAQUE).astype(jnp.int32)), pad(tb), pad(tb - 1e-4), jnp.asarray([seconds], P))
    i32 = lambda x: jnp.asarray(x).astype(jnp.int32)
    o = _fn(geo(cfg), P, T)(*sh, i32(w.map), w.solid, w.opq, w.ovl, i32(w.ovl_n), w.brk_cell, w.brk_prog, i32(w.brk_on), i32(w.chg_n),
                            i32(r["wcell"]), i32(r["do_work"]), i32(r["pcell"]), i32(r["do_pl"]))
    return apply(w, cfg, o)
