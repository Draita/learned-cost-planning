"""Eureka R4 r4_pressure (TEAM reward, no per-Echo credit; broadcast), on fit_fast (kill x (1+.5 fast bonus), death -.03, escape -.3, damage .003, TIME .0017/s), KL_BC .05 floor 0 (weak anchor to BC). Terms: base + W_DMG x damage x (simultaneous dealers - 1) + W_SIM per step with
>= 2 Echoes dealing damage in the same window (outcome-linked: only paid while hits land). Why: coordinated pressure; hits landing together are worth more than the same hits one by one. KL: tests whether
releasing the anchor lets the pack drift to new tactics. Per-step constants are hz-independent: env.step always covers decide_every (10) game ticks = .5 s, at 10 and 20 Hz alike. SIZES: see SIZES."""
import jax.numpy as jnp
from train.rewards import _credit as K
TIME = K.TIME
W = dict(dmg=.01, sim=.07)
KL_BC = .05
KL_FLOOR = 0.
SIZES = 'term as % of the kill term, BC v2 greedy hz10 288 rounds seed 900000 (kill .188, runs/r4/size_bc*.json): dmg 41.9%, sim 22.8%'
def base(st, info):
    return K.fast_base(st, info)    # fit_fast
def terms(st, info, cfg):
    return dict(base=base(st, info), dmg=W['dmg'] * info['dealt_win'] * jnp.maximum(info['n_dealers'].astype(jnp.float32) - 1., 0.), sim=W['sim'] * (info['n_dealers'] >= 2).astype(jnp.float32))
def reward(st, info, cfg):
    return jnp.broadcast_to(sum(v if v.ndim == 2 else v[:, None] for v in terms(st, info, cfg).values()), st.echoes.alive.shape)
