"""Eureka R3 e1 team kill credit, on the fit_aligned baseline (kill 1, death -.1, dealt .01). A kill is worth 1 + .1 per distinct Echo that dealt damage this round:
solo kill 1.1, 4-Echo kill 1.4. Teaches: share the kill, bring packmates in. Terms: outcome + per-round contributor count."""
import jax.numpy as jnp
TIME = 0.
def reward(st, info, cfg):
    f = jnp.float32; k = info["kill"].astype(f); ed = info["echo_death"].astype(f).sum(-1)
    nc = ((st.metrics.dealt_e + info["dealt_e"]) > 0).sum(-1).astype(f)
    return .01 * info["dealt_win"] + k * (1. + .1 * nc) - .1 * ed
