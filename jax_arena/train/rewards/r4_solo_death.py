"""Eureka R4 r4_solo_death (per-Echo, punishment), on fit_fast (kill x (1+.5 fast bonus), death -.03, escape -.3, damage .003, TIME .0017/s). Terms: base + an extra OWN death penalty -W_SOLO for an Echo that dies with no other live Echo within 8 blocks of the player (a lone
engagement: the observed failure, Echoes come in one at a time). No positive closeness term; the penalty is per Echo on top of the team -.1 death cost. Why: punishing the bad behaviour instead of
hand-rewarding a good one; the pack learns to arrive together because dying alone costs most. Per-step constants are hz-independent: env.step always covers decide_every (10) game ticks = .5 s, at 10 and 20 Hz alike. SIZES: see SIZES."""
import jax.numpy as jnp
from train.rewards import _credit as K
TIME = K.TIME
W = dict(solo=.1)
SIZES = 'term as % of the kill term, BC v2 greedy hz10 288 rounds seed 900000 (kill .188, runs/r4/size_bc*.json): solo -10.3% (deliberately small: lone death total ~ .13, coordinator rule)'
def base(st, info):
    return K.fast_base(st, info)    # fit_fast
def terms(st, info, cfg):
    return dict(base=base(st, info), solo=-W['solo'] * K.solo_death(st, info))
def reward(st, info, cfg):
    return jnp.broadcast_to(sum(v if v.ndim == 2 else v[:, None] for v in terms(st, info, cfg).values()), st.echoes.alive.shape)
