"""Reward aligned with the yardstick fitness = 100*kill - 10*echo_deaths per round: 1.0*kill - 0.1*deaths (same 10:1 ratio, scaled /100).
Small damage shaping .01*dealt_win: the player has 20 hp and takes dmg_taken .48 per hit unit, ~42 raw damage per kill, so a full kill's damage is ~.42 of a kill's reward.
TIME = 0 (no time cost). Same interface as baseline.py."""
import jax.numpy as jnp
TIME = 0.
def reward(st, info, cfg):
    ed = info["echo_death"].astype(jnp.float32).sum(-1)
    return .01 * info["dealt_win"] + 1. * info["kill"].astype(jnp.float32) - .1 * ed
