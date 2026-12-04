"""Eureka R4 r4_cutoff (per-Echo credit, DEFERRED), on fit_fast (kill x (1+.5 fast bonus), death -.03, escape -.3, damage .003, TIME .0017/s). Count per step the Shapley share (1/n blockers) of the escape path being blocked: a live Echo ahead of the looted player on its exit line
or holding the exit, only while the player is within 10 blocks of it (no exit camping with the player far away). Paid on the kill step only (W x kill x min(6 x share, 2)), plus a team penalty -.3 when
the player escapes (the consequence of an open path). Per-step constants are hz-independent: env.step always covers decide_every (10) game ticks = .5 s, at 10 and 20 Hz alike. NOTE (sizing): the kill-paid version measured 0 on BC v2 (a kill never happens after looting), so the term is now a DEFERRED PUNISHMENT: on the escape step each Echo gets -W x (1 - min(E x its share of the round's role events, 1)) (K.escape_blame). SIZES: see SIZES."""
import jax.numpy as jnp
from train.rewards import _credit as K
TIME = K.TIME
NACC = 1
W = dict(esc=.1)
SIZES = 'term as % of the kill term, BC v2 greedy hz10 288 rounds seed 900000 (kill .188, runs/r4/size_bc*.json): esc -30.0%'
def update_acc(st, info, cfg):
    return K.acc_add(st, K.block_credit(st, info))
def base(st, info):
    return K.fast_base(st, info)    # fit_fast
def terms(st, info, cfg):
    return dict(base=base(st, info), esc=-W['esc'] * K.escape_blame(st, update_acc(st, info, cfg), info))
def reward(st, info, cfg):
    return jnp.broadcast_to(sum(v if v.ndim == 2 else v[:, None] for v in terms(st, info, cfg).values()), st.echoes.alive.shape)
