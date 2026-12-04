"""Eureka R4 r4_deferred (per-Echo credit, tactic bundle DEFERRED to the kill), on fit_fast (kill x (1+.5 fast bonus), death -.03, escape -.3, damage .003, TIME .0017/s). Per-Echo round accumulators over four channels: sight-holding near the player while a mate hits (spotter within
7 blocks), escape-path blocking (Shapley share, player within 10), flank-with-hit (flank partner while the pack lands damage), own damage. On the kill step only: W x kill x mean over the channels of
min(6 x its share of the pack's events, 2). An escape or timeout pays nothing, so nothing can be farmed by prolonging the round. Distance/position only condition damage credit; no behaviour is scripted. Per-step constants are hz-independent: env.step always covers decide_every (10) game ticks = .5 s, at 10 and 20 Hz alike. SIZES: see SIZES."""
import jax.numpy as jnp
from train.rewards import _credit as K
TIME = K.TIME
NACC = 4
W = dict(pay=.5)
SIZES = 'term as % of the kill term, BC v2 greedy hz10 288 rounds seed 900000 (kill .188, runs/r4/size_bc*.json): pay 36.4%'
def update_acc(st, info, cfg):
    return K.acc_add(st, K.sight_hold(st, info, cfg), K.block_credit(st, info), K.flank_landed(st, info), info['dealt_e'])
def base(st, info):
    return K.fast_base(st, info)    # fit_fast
def terms(st, info, cfg):
    return dict(base=base(st, info), pay=W['pay'] * K.deferred_pay(st, update_acc(st, info, cfg), info))
def reward(st, info, cfg):
    return jnp.broadcast_to(sum(v if v.ndim == 2 else v[:, None] for v in terms(st, info, cfg).values()), st.echoes.alive.shape)
