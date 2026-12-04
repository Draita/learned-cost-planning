"""Eureka baseline candidate = ppo.team_reward as a --reward file. reward(st, info, cfg) -> f32[B]; optional TIME = per-second time cost used in GAE."""
import jax.numpy as jnp
TIME = .004
def reward(st, info, cfg):
    ed = info["echo_death"].astype(jnp.float32).sum(-1)
    return .05 * info["dealt_win"] + 5. * info["kill"].astype(jnp.float32) - 1. * ed
