"""Eureka R3 e3 coordinated pressure, on fit_aligned. Damage counts 1 + .5 per extra Echo dealing damage in the same window,
plus .0002 per step when >= 2 live Echoes are within 6 blocks of the player (max ~.3/round). Teaches: engage together, not one by one.
Terms: damage x simultaneous dealers + proximity of 2+."""
import jax.numpy as jnp
TIME = 0.
def reward(st, info, cfg):
    f = jnp.float32; k = info["kill"].astype(f); ed = info["echo_death"].astype(f).sum(-1); nd = info["n_dealers"].astype(f)
    two = ((info["dist"] < 6.) & info["alive"]).sum(-1) >= 2
    return .01 * info["dealt_win"] * (1. + .5 * jnp.maximum(nd - 1., 0.)) + k - .1 * ed + .0002 * two.astype(f)
