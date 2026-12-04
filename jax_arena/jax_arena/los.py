"""Loop-free line of sight: exact port of world.clear (Api.WorldView.trace DDA) without the 372-step fori_loop.
Per axis the crossing parameters are t_k = t0 + k*dd. The merged DDA order (ties x, then y, then z) gives every crossing a rank and
the cell after it from searchsorted against the other two (monotone) axis arrays, so no sort / scan is needed. A ray is blocked when an
opaque non-end cell is crossed (t <= 1) at a rank before the first crossing that lands on the end cell."""
import jax, jax.numpy as jnp
from . import consts as C
from .world import opaque

_UNROLL = 8

def default_nmax(cfg):
    return max(cfg.W, cfg.D, C.H) + 8

def clear(w, cfg, a, b, nmax=None):
    """Same semantics as world.clear. nmax: static per-axis crossing bound (default covers the room; use e.g. 96 for queries < ~90 blocks)."""
    if cfg.omniscient: return jnp.bool_(True)         # curriculum stage 1: every ray is clear
    if cfg.kernels in ("warp", "fused"):
        from . import warp_kernels
        return warp_kernels.clear(w, cfg, a, b)
    n = default_nmax(cfg) if nmax is None else int(nmax)
    a = jnp.asarray(a); b = jnp.asarray(b)
    cell = jnp.floor(a).astype(jnp.int32); end = jnp.floor(b).astype(jnp.int32)
    d = b - a
    s = jnp.where(d > 0, 1, -1).astype(jnp.int32)
    ad = jnp.abs(d)
    safe = jnp.where(ad == 0, 1.0, ad)
    t0 = jnp.where(ad == 0, jnp.inf, jnp.where(d > 0, cell + 1 - a, a - cell) / safe)
    dd = jnp.where(ad == 0, jnp.inf, 1 / safe)
    k = jnp.arange(n)
    # Java accumulates t += dd, and the rounding decides exact ties, so replicate it with a (cheap, gather-free) sequential sum.
    T = jax.lax.scan(lambda t, _: (t + dd, t), t0, None, length=n, unroll=_UNROLL)[1].T      # [3, n], monotone, inf for a zero component
    tx, ty, tz = T[0], T[1], T[2]
    ss = lambda arr, v, side: jnp.searchsorted(arr, v, side=side, method='sort').astype(jnp.int32)
    # counts of the other axes' crossings that precede each crossing (ties: x < y < z)
    cnt = jnp.stack([jnp.stack([k + 1, ss(ty, tx, "left"), ss(tz, tx, "left")], -1),
                     jnp.stack([ss(tx, ty, "right"), k + 1, ss(tz, ty, "left")], -1),
                     jnp.stack([ss(tx, tz, "right"), ss(ty, tz, "right"), k + 1], -1)], 0)   # [3 axes, n, 3 xyz] incl. itself
    cells = cell + s * cnt                                        # [3, n, 3]
    valid = T <= 1.0
    eq = jnp.all(cells == end, axis=-1)
    rank = cnt.sum(-1)                                            # 1-based position in the merged order
    blk = opaque(w, cfg, cells[..., 0], cells[..., 1], cells[..., 2]) & valid & ~eq
    first_end = jnp.min(jnp.where(valid & eq, rank, 1 << 30))
    return ~jnp.any(blk & (rank < first_end))
