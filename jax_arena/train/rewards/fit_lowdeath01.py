"""fit_aligned (kill 1, damage .01, no time cost) with the Echo death cost lowered to -.01 (was -.1). fit_aligned.py stays unchanged so long1 history is comparable."""
import jax.numpy as jnp
TIME = 0.
def reward(st, info, cfg):
    return .01 * info["dealt_win"] + info["kill"].astype(jnp.float32) - .01 * info["echo_death"].astype(jnp.float32).sum(-1)
