"""Warp kernel for exits.py (Cfg.exits with Cfg.kernels == "warp"): the whole FloodSpace scan of one world in ONE thread (label-correcting Dijkstra with a ring queue,
then exposed-cell grouping by BFS) instead of the jax fallback's ~160 Bellman rounds x 42 shifted [65, 65, 16] arrays. Same window, same moves, same tie rules as exits.py.
Standalone (no jax): run_np(flags, roof, misc, device) on numpy arrays. Lazy import: only loaded when Cfg.exits and Cfg.kernels == "warp"."""
import functools
import numpy as np
import warp as wp
import jax, jax.numpy as jnp
from jax.custom_batching import custom_vmap
from .warp_glue import jax_kernel     # CUDA custom call on GPU, pure_callback on CPU (warp 1.6.x interop works on jax 0.4.30)
from . import consts as C
from . import exits as E

wp.config.quiet = True
wp.init()
if wp.get_cuda_device_count() == 0 and __import__("os").environ.get("JAX_PLATFORMS", "") != "cpu": raise RuntimeError("Warp has no CUDA device: kernels=warp would silently run on CPU (set JAX_PLATFORMS=cpu for CPU tests)")
NA, LY, NE, R = E.NA, E.LY, E.NE, E.R
N = NA * LY * NA
MAXIT = E.MAXIT
Y0 = C.Y0
# flag bits per window cell: 1 solid, 2 liquid, 4 wall (solid and not an open door), 8 ladder
_FL = np.zeros(C.NBLOCK, np.int32)
_FL |= C.SOLID.astype(np.int32) | (C.LIQUID.astype(np.int32) << 1) | ((C.SOLID & (np.arange(C.NBLOCK) != C.DOOR_O) & (np.arange(C.NBLOCK) != C.TRAP_O)).astype(np.int32) << 2)
_FL[C.LADDER] |= 8

def flags(t):
    return jnp.asarray(_FL)[t]

@functools.lru_cache(maxsize=None)
def _kernel(Y0):
    @wp.func
    def bit(fl: wp.array4d(dtype=wp.int32), bi: int, a: int, b: int, l: int, m: int, fill: int):
        if a < 0 or b < 0 or l < 0 or a >= NA or b >= NA or l >= LY:
            return fill
        return (fl[bi, a, b, l] >> m) & 1

    @wp.func
    def push(bi: int, ta: int, tb: int, tl: int, nd: float, direct_only: int, roof: wp.array3d(dtype=wp.int32), misc: wp.array2d(dtype=wp.int32),
             dist: wp.array2d(dtype=wp.float32), que2: wp.array2d(dtype=wp.int32), inq: wp.array2d(dtype=wp.int32), nn: int) -> int:
        """Relax one move; returns the new next-round frontier size (nn + 1 when the target was queued)."""
        if ta < 0 or tb < 0 or tl < 0 or ta >= NA or tb >= NA or tl >= LY:
            return nn
        i = (ta * NA + tb) * LY + tl
        if Y0 + misc[bi, 2] + tl <= roof[bi, ta, tb]:                     # COVER: expand unless outside the radius
            if direct_only != 0:
                return nn
            da = ta - misc[bi, 3]
            db = tb - misc[bi, 4]
            dl = tl - misc[bi, 5]
            if da * da + db * db + dl * dl > R * R:
                return nn
            if nd < dist[bi, i]:
                dist[bi, i] = nd
                if inq[bi, i] == 0:
                    inq[bi, i] = 1
                    que2[bi, nn] = i
                    return nn + 1
        else:                                                            # DIRECT: exposed (no radius)
            if nd < dist[bi, i]:
                dist[bi, i] = nd
        return nn

    @wp.func
    def expand(bi: int, i: int, d: float, direct_only: int, fl: wp.array4d(dtype=wp.int32), roof: wp.array3d(dtype=wp.int32), misc: wp.array2d(dtype=wp.int32),
               dist: wp.array2d(dtype=wp.float32), que2: wp.array2d(dtype=wp.int32), inq: wp.array2d(dtype=wp.int32), nn0: int) -> int:
        """All moves out of cell i at cost d (the round-start value); returns the new frontier size."""
        nn = nn0
        l = i % LY
        b = (i // LY) % NA
        a = i // (LY * NA)
        for dr in range(4):
            dx = 0
            dz = 0
            if dr == 0:
                dx = 1
            elif dr == 1:
                dx = -1
            elif dr == 2:
                dz = 1
            else:
                dz = -1
            ta = a + dx
            tb = b + dz
            if ta < 0 or tb < 0 or ta >= NA or tb >= NA:
                continue
            # jump
            if bit(fl, bi, ta, tb, l + 1, 2, 1) == 0 and bit(fl, bi, ta, tb, l, 0, 1) == 1 and bit(fl, bi, a, b, l + 2, 0, 0) == 0:
                nn = push(bi, ta, tb, l + 1, d + 1.5, direct_only, roof, misc, dist, que2, inq, nn)
            # walk / swim / crawl
            floor = bit(fl, bi, ta, tb, l - 1, 0, 1)
            water = bit(fl, bi, ta, tb, l, 1, 0) | bit(fl, bi, ta, tb, l - 1, 1, 0)
            if bit(fl, bi, ta, tb, l, 2, 1) == 0 and (floor == 1 or water == 1):
                c = 1.0
                if floor == 0:
                    c = 2.0
                elif bit(fl, bi, ta, tb, l + 1, 2, 1) == 1:
                    c = 3.0
                nn = push(bi, ta, tb, l, d + c, direct_only, roof, misc, dist, que2, inq, nn)
            # fall (at most one landing: the air column below the target)
            if bit(fl, bi, ta, tb, l, 0, 1) == 0 and bit(fl, bi, ta, tb, l + 1, 0, 1) == 0 and water == 0:
                for k in range(1, 9):
                    if bit(fl, bi, ta, tb, l - k, 0, 1) == 1:
                        break
                    if bit(fl, bi, ta, tb, l - k - 1, 0, 1) == 1:
                        nn = push(bi, ta, tb, l - k, d + 1.0 + 0.25 * float(k), direct_only, roof, misc, dist, que2, inq, nn)
                        break
        # climb
        for q in range(2):
            dl = 1
            if q == 1:
                dl = -1
            l2 = l + dl
            if l2 < 0 or l2 >= LY:
                continue
            if (bit(fl, bi, a, b, l2, 3, 0) == 1 or bit(fl, bi, a, b, l, 3, 0) == 1) and bit(fl, bi, a, b, l2, 0, 1) == 0:
                if dl < 0 or bit(fl, bi, a, b, l + 2, 0, 0) == 0:
                    nn = push(bi, a, b, l2, d + 1.5, direct_only, roof, misc, dist, que2, inq, nn)
        return nn

    @wp.func
    def clear_cells(bi: int, cells: wp.array2d(dtype=wp.float32)):
        for j in range(NE):
            cells[bi, j * 4] = 0.0
            cells[bi, j * 4 + 1] = 0.0
            cells[bi, j * 4 + 2] = 0.0
            cells[bi, j * 4 + 3] = wp.inf

    @wp.kernel
    def scan(fl: wp.array4d(dtype=wp.int32), roof: wp.array3d(dtype=wp.int32), misc: wp.array2d(dtype=wp.int32),
             dist: wp.array2d(dtype=wp.float32), que: wp.array2d(dtype=wp.int32), que2: wp.array2d(dtype=wp.int32), inq: wp.array2d(dtype=wp.int32),
             cells: wp.array2d(dtype=wp.float32)):
        """Launched over (B, N) (jax_kernel gives every output the launch shape); only thread (b, 0) works. cells = f32[B, N], the first NE * 4 entries are the (a, b, l, cost) rows
        (the flood also uses it as the round-start snapshot of the costs). que/que2 = current/next frontier of the flood, que doubles as the group stack."""
        bi, ti = wp.tid()
        if ti != 0:
            return
        inf = wp.inf
        for i in range(N):
            dist[bi, i] = inf
            inq[bi, i] = 0
        clear_cells(bi, cells)
        sa = misc[bi, 3]
        sb = misc[bi, 4]
        sl = misc[bi, 5]
        if sa < 0 or sb < 0 or sl < 0 or sa >= NA or sb >= NA or sl >= LY:
            return                                                       # start outside the window grid: the jax scatter drops it, nothing is reached
        s0 = (sa * NA + sb) * LY + sl
        if Y0 + misc[bi, 2] + sl > roof[bi, sa, sb]:
            return                                                       # under open sky: kind OPEN, no exits
        dist[bi, s0] = 0.0
        inq[bi, s0] = 1
        que[bi, 0] = s0
        cnt = int(1)
        rounds = int(0)
        while cnt > 0 and rounds < MAXIT:       # synchronous (Jacobi) Bellman rounds like exits.flood: round n relaxes from the costs of the end of round n - 1; capped at MAXIT rounds
            for k in range(cnt):
                i = que[bi, k]
                cells[bi, i] = dist[bi, i]
                inq[bi, i] = 0
            nn = int(0)
            for k in range(cnt):
                i = que[bi, k]
                nn = expand(bi, i, cells[bi, i], 0, fl, roof, misc, dist, que2, inq, nn)
            for k in range(nn):
                que[bi, k] = que2[bi, k]
            cnt = nn
            rounds += 1
        for k in range(cnt):                    # cap hit with a pending frontier: jax's final pull(D) still exposes from those last costs (direct cells only)
            i = que[bi, k]
            inq[bi, i] = 0
            nn = expand(bi, i, dist[bi, i], 1, fl, roof, misc, dist, que2, inq, int(0))
        clear_cells(bi, cells)
        # ---- group the exposed cells (DIRECT, finite cost); the cheapest cell (lowest index on ties) of each group is an opening; keep the NE cheapest
        for s in range(N):
            if inq[bi, s] != 0 or dist[bi, s] == inf:
                continue
            sl = s % LY
            sb = (s // LY) % NA
            sa = s // (LY * NA)
            if Y0 + misc[bi, 2] + sl <= roof[bi, sa, sb]:
                continue                                                  # a COVER cell, not exposed
            inq[bi, s] = 2
            que[bi, 0] = s
            top = int(1)
            bc = dist[bi, s]
            bs = int(s)
            while top > 0:
                top = top - 1
                i = que[bi, top]
                l = i % LY
                b = (i // LY) % NA
                a = i // (LY * NA)
                for dr in range(4):
                    dx = 0
                    dz = 0
                    if dr == 0:
                        dx = 1
                    elif dr == 1:
                        dx = -1
                    elif dr == 2:
                        dz = 1
                    else:
                        dz = -1
                    for dy in range(-1, 2):
                        ta = a + dx
                        tb = b + dz
                        tl = l + dy
                        if ta < 0 or tb < 0 or tl < 0 or ta >= NA or tb >= NA or tl >= LY:
                            continue
                        n = (ta * NA + tb) * LY + tl
                        if inq[bi, n] != 0 or dist[bi, n] == inf:
                            continue
                        if Y0 + misc[bi, 2] + tl <= roof[bi, ta, tb]:
                            continue
                        inq[bi, n] = 2
                        que[bi, top] = n
                        top = top + 1
                        c = dist[bi, n]
                        if c < bc or (c == bc and n < bs):
                            bc = c
                            bs = n
            # insert (bc, bs) into the sorted top-NE
            pos = int(NE)
            for j in range(NE):
                cj = cells[bi, j * 4 + 3]
                oj = (int(cells[bi, j * 4]) * NA + int(cells[bi, j * 4 + 1])) * LY + int(cells[bi, j * 4 + 2])
                if pos == NE and (bc < cj or (bc == cj and bs < oj)):
                    pos = j
            if pos < NE:
                for j in range(NE - 1, pos, -1):
                    for m in range(4):
                        cells[bi, j * 4 + m] = cells[bi, (j - 1) * 4 + m]
                cells[bi, pos * 4] = float(bs // (LY * NA))
                cells[bi, pos * 4 + 1] = float((bs // LY) % NA)
                cells[bi, pos * 4 + 2] = float(bs % LY)
                cells[bi, pos * 4 + 3] = bc
    return scan

def run_np(fl, roof, misc, device="cpu"):
    """Standalone: fl i32[B, NA, NA, LY] (flags()), roof i32[B, NA, NA], misc i32[B, 6] (i0, k0, yo, sa, sb, sl) -> cells f32[B, NE, 4] (a, b, l, cost; cost inf = unused)."""
    B = fl.shape[0]
    k = _kernel(C.Y0)
    mk = lambda dt: wp.zeros((B, N), dtype=dt, device=device)
    cells = mk(wp.float32)
    args = [wp.array(np.ascontiguousarray(fl, np.int32), dtype=wp.int32, device=device), wp.array(np.ascontiguousarray(roof, np.int32), dtype=wp.int32, device=device),
            wp.array(np.ascontiguousarray(misc, np.int32), dtype=wp.int32, device=device), mk(wp.float32), mk(wp.int32), mk(wp.int32), mk(wp.int32), cells]
    wp.launch(k, dim=(B, N), inputs=args, device=device)
    wp.synchronize_device(device)
    return cells.numpy()[:, :NE * 4].reshape(B, NE, 4)

@functools.lru_cache(maxsize=None)
def _jfn():
    @custom_vmap
    def raw(fl, roof, misc):
        B = fl.shape[0]       # every jax_kernel output has the launch shape (B, N): scratch + cells are [B, N] outputs (CUDA custom call, or warp_glue's pure_callback on CPU)
        outs = jax_kernel(_kernel(C.Y0), launch_dims=(B, N))(fl, roof, misc)
        return outs[-1][:, :NE * 4].reshape(B, NE, 4)

    @raw.def_vmap
    def raw_rule(n, ib, fl, roof, misc):
        fold = lambda x, bt: (x if bt else jnp.broadcast_to(x, (n,) + x.shape)).reshape((-1,) + x.shape[(2 if bt else 1):])
        out = raw(fold(fl, ib[0]), fold(roof, ib[1]), fold(misc, ib[2]))
        return out.reshape((n, -1) + out.shape[1:]), True

    @custom_vmap
    def one(fl, roof, misc):
        return raw(fl[None], roof[None], misc[None])[0]

    @one.def_vmap
    def one_rule(n, ib, fl, roof, misc):
        bc = lambda x, b: x if b else jnp.broadcast_to(x, (n,) + x.shape)
        return raw(bc(fl, ib[0]), bc(roof, ib[1]), bc(misc, ib[2])), True
    return one

def groups(t, roof, org, start):
    """exits.groups equivalent through the kernel: -> (f32[NE, 4] window cells + cost, fin bool[NE]). Under vmap over worlds ONE batched launch."""
    misc = jnp.stack([org[0], org[1], org[2], start[0], start[1], start[2]]).astype(jnp.int32)
    cells = _jfn()(flags(t), roof.astype(jnp.int32), misc)
    return cells, jnp.isfinite(cells[:, 3])
