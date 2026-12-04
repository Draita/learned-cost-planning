"""Eureka R4 r4_flank (per-Echo credit, DEFERRED), on fit_fast (kill x (1+.5 fast bonus), death -.03, escape -.3, damage .003, TIME .0017/s). Count per step each Echo with a flank partner (another Echo within 8 blocks of the player on the opposite side, > 90 deg apart) in windows
where the pack lands damage. Paid on the kill step only: W x kill x min(6 x share, 2). Pincer geometry pays only when the pack kills. Per-step constants are hz-independent: env.step always covers decide_every (10) game ticks = .5 s, at 10 and 20 Hz alike. SIZES: see SIZES."""
import jax.numpy as jnp
from train.rewards import _credit as K
TIME = K.TIME
NACC = 1
W = dict(pay=.5)
SIZES = 'term as % of the kill term, BC v2 greedy hz10 288 rounds seed 900000 (kill .188, runs/r4/size_bc*.json): pay 47.0%'
def update_acc(st, info, cfg):
    return K.acc_add(st, K.flank_landed(st, info))
def base(st, info):
    return K.fast_base(st, info)    # fit_fast
def terms(st, info, cfg):
    return dict(base=base(st, info), pay=W['pay'] * K.deferred_pay(st, update_acc(st, info, cfg), info))
def reward(st, info, cfg):
    return jnp.broadcast_to(sum(v if v.ndim == 2 else v[:, None] for v in terms(st, info, cfg).values()), st.echoes.alive.shape)
