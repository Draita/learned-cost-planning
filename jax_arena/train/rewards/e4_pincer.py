"""Eureka R3 e4 pincer, on fit_aligned. Damage dealt in a window where two live Echoes within 6 blocks of the player stand > 90 deg apart around it counts double,
and a kill made while pinched is worth 1.3. Only outcomes are paid (damage, kill): the pincer itself earns nothing unless it lands hits. Terms: damage/kill x flank geometry."""
import jax.numpy as jnp
TIME = 0.
def pinch(st, info):
    d = (st.echoes.pos - st.players.pos[:, :1])[..., [0, 2]]; r = jnp.linalg.norm(d, axis=-1); u = d / jnp.maximum(r, 1e-3)[..., None]
    m = st.echoes.alive & (r < 6.); c = jnp.einsum("bik,bjk->bij", u, u)
    return ((c < 0.) & m[:, :, None] & m[:, None]).any(-1).any(-1)
def reward(st, info, cfg):
    f = jnp.float32; k = info["kill"].astype(f); ed = info["echo_death"].astype(f).sum(-1); p = pinch(st, info).astype(f)
    return .01 * info["dealt_win"] * (1. + p) + k * (1. + .3 * p) - .1 * ed
