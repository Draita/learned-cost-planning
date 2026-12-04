"""Eureka R4 r4_combo (per-Echo credit), on fit_fast (kill x (1+.5 fast bonus), death -.03, escape -.3, damage .003, TIME .0017/s), KL_BC .05 floor 0. Bundle of the farm-proof per-Echo terms: kill-time assist credit (damage share x contributors) + followup damage bonus (own hits while
a mate hit from > 60 deg away in the last 3 s) + solo-death penalty (dying with no mate within 8 blocks of the player), KL anchor released. Why: the single terms may each be too narrow; one bundle pushes
engagement, split-attention hits and arriving together at once. All terms are outcome-gated (kill, hits, deaths): none pays for position alone. Per-step constants are hz-independent: env.step always covers decide_every (10) game ticks = .5 s, at 10 and 20 Hz alike. SIZES: see SIZES."""
import jax.numpy as jnp
from train.rewards import _credit as K
TIME = K.TIME
import math
NACC = 1
W = dict(assist=.3, follow=.05, solo=.1)
DECAY = math.exp(-.5 / 3.)
KL_BC = .05
KL_FLOOR = 0.
SIZES = 'term as % of the kill term, BC v2 greedy hz10 288 rounds seed 900000 (kill .188, runs/r4/size_bc*.json): assist 24.9%, follow 23.8%, solo -10.3% (deliberately small)'
def update_acc(st, info, cfg):
    return K.recent_damage(st, info, DECAY)[..., None]
def base(st, info):
    return K.fast_base(st, info)    # fit_fast
def terms(st, info, cfg):
    return dict(base=base(st, info), assist=W['assist'] * K.assist_credit(st, info), follow=W['follow'] * K.followup(st, info, DECAY), solo=-W['solo'] * K.solo_death(st, info))
def reward(st, info, cfg):
    return jnp.broadcast_to(sum(v if v.ndim == 2 else v[:, None] for v in terms(st, info, cfg).values()), st.echoes.alive.shape)
