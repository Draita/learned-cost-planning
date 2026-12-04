"""Crowd cost for the shared flow field (Cfg.crowd; default False = bit-identical). Java A* (Nav.Ctx.dest) charges navigation.crowdCost (1.5, wt-weighted -> /timeWeightUrgent 2
= .75 s) per block to enter a column a packmate stands on (body + 8 neighbours, Nav.crowd) or is about to walk; the flow field is ONE field per world shared by all Echoes, so two parts:
 1. occupancy cost at each flow refresh: every alive Echo's 3x3 columns add CROWD * cfg.crowd_cost * dist seconds to the edges INTO them (flow.field(crowd=(pos, alive)); the extra cost
    sits in the edge costs the fill reads, so the JAX fill and the Warp fill both see it). Routes bend round where the pack stands (refreshed every FLOW_STEPS env steps).
 2. per-tick local separation, steering only: each Echo's flow direction is blended with a push away from mates within cfg.crowd_sep_r blocks (weight cfg.crowd_sep). One Warp kernel
    (warp_kernels.sep, Cfg.kernels="warp") with the pure-JAX fallback `sep_jax`; the steering blend only applies while following the flow (not at the strike)."""
import numpy as np
import jax, jax.numpy as jnp
from . import consts as C

CROWD = 1.5 / 2.0                                  # Nav crowdCost / timeWeightUrgent: seconds per block into a crowd column
_DIST = np.asarray([1., 1., 1., 1., 1.4142, 1.4142, 1.4142, 1.4142])   # flow.DIRS order: orthogonal 1, diagonal 1.4142

def occupancy(cfg, i0, k0, nw, nd, pos, alive):
    """bool[nw, nd]: window columns an alive Echo stands on or beside (Nav.crowd: body + 8 neighbours). pos f32[E, 3], alive bool[E]."""
    ci = jnp.floor(pos[:, 0]).astype(jnp.int32) - cfg.x0 - i0
    ck = jnp.floor(pos[:, 2]).astype(jnp.int32) - cfg.z0 - k0
    occ = jnp.zeros((nw, nd), bool)
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            i, k = ci + dx, ck + dz
            ok = alive & (i >= 0) & (k >= 0) & (i < nw) & (k < nd)
            occ = occ.at[jnp.where(ok, i, nw), jnp.where(ok, k, nd)].set(True, mode="drop")
    return occ

def edge_cost(cfg, i0, k0, nw, nd, crowd, qli, qlk):
    """f32[8, nw, nd] extra seconds on each edge p -> q (q = window cell qli/qlk) when q is a crowd column; crowd = (pos, alive)."""
    occ = occupancy(cfg, i0, k0, nw, nd, *crowd)
    return jnp.where(occ[qli, qlk], CROWD * cfg.crowd_cost * _DIST[:, None, None], 0.0)

def sep_jax(pos, alive, r):
    """Pure-JAX separation: f32[E, 2] horizontal push of each Echo away from alive mates closer than r: sum (1 - d/r) * unit(away). pos f32[E, 3]."""
    d = pos[:, None, [0, 2]] - pos[None, :, [0, 2]]
    dist = jnp.sqrt((d ** 2).sum(-1))
    m = alive[:, None] & alive[None, :] & (dist < r) & ~jnp.eye(pos.shape[0], dtype=bool)
    w = jnp.where(m, (1 - dist / r) / jnp.maximum(dist, 1e-3), 0.0)
    return (w[..., None] * d).sum(1)

def separation(cfg, pos, alive):
    """[E, 2] separation push for every Echo (Warp kernel when cfg.kernels in ("warp", "fused"))."""
    if cfg.kernels in ("warp", "fused"):
        from . import warp_kernels
        return warp_kernels.sep(pos, alive, cfg.crowd_sep_r).astype(pos.dtype)
    return sep_jax(pos, alive, cfg.crowd_sep_r).astype(pos.dtype)

def blend(dirf, sep, k):
    """Flow direction f32[3] + k * push f32[2], renormalised horizontally (unchanged when the sum vanishes)."""
    v = dirf + k * jnp.stack([sep[0], 0.0 * sep[0], sep[1]]).astype(dirf.dtype)
    n = jnp.hypot(v[0], v[2])
    return jnp.where(n > 1e-6, v / jnp.maximum(n, 1e-9), dirf)

# ------------------------------------------------------------------ mates-only steering (the field is shared, so it also holds each Echo's OWN 3x3 cost)
_FAR = -(1 << 20)

def snapshot(cfg, crowd):
    """i32[E, 2] grid column (x - x0, z - z0) of each alive Echo when the field was built (_FAR for dead / no crowd): lets steer know whose 3x3 the field's crowd cost came from."""
    if crowd is None: return jnp.full((C.E, 2), _FAR, jnp.int32)
    pos, alive = crowd
    return jnp.where(alive[:, None], jnp.stack([jnp.floor(pos[:, 0]).astype(jnp.int32) - cfg.x0, jnp.floor(pos[:, 2]).astype(jnp.int32) - cfg.z0], 1), _FAR)

def _cov(cc, i, k): return (jnp.abs(cc[..., 0] - i[..., None]) <= 1) & (jnp.abs(cc[..., 1] - k[..., None]) <= 1)   # bool[..., E]: column (i, k) in each Echo's 3x3

def steer_adj(flow, cfg, me, qic, qkc, inb, D8):
    """f32[8] seconds added to steer's per-neighbour total t = edge + dist[q], so Echo `me` sees mates' crowd only (Java: Nav.crowd(mates) excludes self):
    + CROWD*cost*len when stepping into q lies in a MATE's 3x3 (steer's own edge has no crowd term); - the field's own-3x3 cost on the first 3 greedy downhill steps q -> r1 -> r2 -> r3 (a 3x3 box is at most 3 deep)
    (greedy by dist + walk time + crowd; only where `me` alone covers the column, else a mate pays for it anyway). One Echo alone: exactly 0. Static D8 / traced me."""
    from . import flow as F
    cc, K = flow.ccell, CROWD * cfg.crowd_cost
    ln = jnp.linalg.norm(D8.astype(jnp.float32), axis=1)
    cnt = lambda i, k: _cov(cc, i, k).sum(-1)
    own = lambda i, k: _cov(cc[me][None], i, k)[..., 0]
    d_of = lambda i, k, ok: jnp.where(ok, F.unpack_dist(flow.dist[jnp.clip(i, 0, cfg.W - 1), jnp.clip(k, 0, cfg.D - 1)]), jnp.inf)
    first = K * ln * ((cnt(qic, qkc) - own(qic, qkc)) > 0)
    def hop(i, k):                                    # greedy step from column (i, k): -> (i', k', own crowd seconds to subtract)
        ri, rk = i + D8[:, 0], k + D8[:, 1]; ok = (ri >= 0) & (rk >= 0) & (ri < cfg.W) & (rk < cfg.D)
        sc = d_of(ri, rk, ok) + ln / cfg.speed_walk + K * ln * (cnt(ri, rk) > 0)
        a = jnp.argmin(sc); live = jnp.isfinite(sc[a]) & (d_of(i, k, jnp.array(True)) > 1e-6)
        return ri[a], rk[a], jnp.where(live & own(ri[a], rk[a]) & (cnt(ri[a], rk[a]) == 1), K * ln[a], 0.0)
    def sub(i, k):
        i1, k1, s1 = hop(i, k); i2, k2, s2 = hop(i1, k1); _, _, s3 = hop(i2, k2); return s1 + s2 + s3
    return jnp.where(inb, first - jax.vmap(sub)(qic, qkc), 0.0)
