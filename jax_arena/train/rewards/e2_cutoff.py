"""Eureka R3 e2 cut off the escape, on fit_aligned. The Java-like player loots then runs for the exit (31% escape in Java): team penalty -.3 when it escapes,
plus .0002 per step while the player has loot and some live Echo stands within 6 blocks of the exit (guarding the way out, max ~.3/round).
Teaches: one Echo holds the exit while others press. Terms: outcome (escape) + position (Echo near exit, player looted)."""
import jax.numpy as jnp
TIME = 0.
def reward(st, info, cfg):
    f = jnp.float32; k = info["kill"].astype(f); ed = info["echo_death"].astype(f).sum(-1)
    esc = (info["done"] & info["escaped"]).astype(f)
    dx = jnp.linalg.norm((st.echoes.pos - st.world.exit[:, None])[..., [0, 2]], axis=-1)
    guard = ((dx < 6.) & st.echoes.alive).any(-1) & info["p_loot_t"]
    return .01 * info["dealt_win"] + k - .1 * ed - .3 * esc + .0002 * guard.astype(f)
