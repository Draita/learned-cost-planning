"""Eureka R4 r4_sight (per-Echo credit, DEFERRED to the kill), on fit_fast (kill x (1+.5 fast bonus), death -.03, escape -.3, damage .003, TIME .0017/s). Count per Echo the steps it held sight of the player while a MATE dealt damage AND it stood within 7 blocks of the player
(a spotter that hangs back earns nothing). Paid only on the kill step: W x kill x min(6 x its share of the pack's sight-holding, 2). Escape/timeout pays 0, so the pack cannot farm the term by keeping
the player alive. Per-step constants are hz-independent: env.step always covers decide_every (10) game ticks = .5 s, at 10 and 20 Hz alike. SIZES: measured on BC v2 by scripts/tactics.py, see SIZES."""
import jax.numpy as jnp
from train.rewards import _credit as K
TIME = K.TIME
NACC = 1
W = dict(pay=.5)
SIZES = 'term as % of the kill term, BC v2 greedy hz10 288 rounds seed 900000 (kill .188, runs/r4/size_bc*.json): pay 48.8%'
def update_acc(st, info, cfg):
    return K.acc_add(st, K.sight_hold(st, info, cfg))
def base(st, info):
    return K.fast_base(st, info)    # fit_fast
def terms(st, info, cfg):
    return dict(base=base(st, info), pay=W['pay'] * K.deferred_pay(st, update_acc(st, info, cfg), info))
def reward(st, info, cfg):
    return jnp.broadcast_to(sum(v if v.ndim == 2 else v[:, None] for v in terms(st, info, cfg).values()), st.echoes.alive.shape)
