"""Privileged per-Echo critic block (MappoGlue.priv, width 28): TRUE-state information the actor must never see (critic only).
[0..2] player dx, dy, dz from the Echo (feet to feet), [3] their norm; [4] Echo eye -> player eye line of sight; [5] player inside its base;
[6] base door shut; [7] own hp / e_health; [8..27] the 5 nearest alive packmates by horizontal distance: alive, dx, dz, hp / e_health.
All zeros for a dead player's offset/LOS. The JAX arena has no player base, so [5] and [6] are always 0."""
import jax, jax.numpy as jnp
from . import los
from .perception import ECHO_EYE

CX = 28
NM = 5

def priv(state, cfg):
    """f32[E, 28] for every Echo of ONE world (vmap over worlds outside)."""
    ec, p = state.echoes, state.players
    E = ec.pos.shape[0]; pp = p.pos[0]; alive_p = ~p.dead[0]
    up = jnp.array([0., 1., 0.], ec.pos.dtype)
    peye = pp + jnp.where(p.sneak[0], 1.27, 1.62) * up
    off = (pp[None] - ec.pos) * alive_p
    dist = jnp.linalg.norm(off, axis=-1, keepdims=True)
    vis = jax.vmap(lambda e: los.clear(state.world, cfg, e + ECHO_EYE * up, peye))(ec.pos) & alive_p
    hp = ec.hp / cfg.e_health
    # nearest alive packmates (stable order, ties by index like the Java list)
    d = jnp.hypot(ec.pos[:, None, 0] - ec.pos[None, :, 0], ec.pos[:, None, 2] - ec.pos[None, :, 2])
    ok = ec.alive[None, :] & ~jnp.eye(E, dtype=bool)
    order = jnp.argsort(jnp.where(ok, d, jnp.inf), axis=1)
    sel = order[:, :NM]
    if sel.shape[1] < NM: sel = jnp.concatenate([sel, jnp.zeros((E, NM - sel.shape[1]), sel.dtype)], 1)
    present = (jnp.arange(NM)[None] < ok.sum(1)[:, None]) & (jnp.arange(NM)[None] < E)
    rel = ec.pos[sel] - ec.pos[:, None]
    mates = jnp.stack([present, rel[..., 0] * present, rel[..., 2] * present, hp[sel] * present], -1).reshape(E, 4 * NM)
    cols = jnp.concatenate([off, dist, vis[:, None], jnp.zeros((E, 2), off.dtype), hp[:, None], mates.astype(off.dtype)], -1)
    return cols.astype(jnp.float32)
