"""Eureka R4 r4_assist (per-Echo credit), on fit_fast (kill x (1+.5 fast bonus), death -.03, escape -.3, damage .003, TIME .0017/s). Terms: base (kill 1, death -.1, damage .01/hp, team-shared) + W x kill x damage share x n_contributors, paid only to Echoes that dealt >= 1 raw
damage this round (an equal split gives each contributor W x kill). Why: a mate that hides while others fight earns nothing; every engaging Echo is paid for its own share of the kill. Paid at the kill
step only (outcome), so it cannot be farmed. Per-step constants are hz-independent: env.step always covers decide_every (10) game ticks = .5 s, at 10 and 20 Hz alike. SIZES: measured on BC v2 by scripts/tactics.py, see SIZES."""
import jax.numpy as jnp
from train.rewards import _credit as K
TIME = K.TIME
W = dict(assist=.5)
SIZES = 'term as % of the kill term, BC v2 greedy hz10 288 rounds seed 900000 (kill .188, runs/r4/size_bc*.json): assist 41.5%'
def base(st, info):
    return K.fast_base(st, info)    # fit_fast
def terms(st, info, cfg):
    return dict(base=base(st, info), assist=W['assist'] * K.assist_credit(st, info))
def reward(st, info, cfg):
    return jnp.broadcast_to(sum(v if v.ndim == 2 else v[:, None] for v in terms(st, info, cfg).values()), st.echoes.alive.shape)
