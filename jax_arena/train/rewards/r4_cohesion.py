"""Eureka R4 r4_cohesion (per-Echo credit, DEFERRED, damage-gated), on fit_fast (kill x (1+.5 fast bonus), death -.03, escape -.3, damage .003, TIME .0017/s). Count per step an Echo with a live mate within 2.5-8 blocks, ONLY in windows where the pack deals damage (distance never pays
by itself, it only conditions damage). Paid on the kill step only: W x kill x min(6 x share, 2). The JAX pack sits 10-12 blocks apart (Java 3.6): fighting as a loose group is what is credited. Per-step constants are hz-independent: env.step always covers decide_every (10) game ticks = .5 s, at 10 and 20 Hz alike. SIZES: see SIZES."""
import jax.numpy as jnp
from train.rewards import _credit as K
TIME = K.TIME
NACC = 1
W = dict(pay=.5)
SIZES = 'term as % of the kill term, BC v2 greedy hz10 288 rounds seed 900000 (kill .188, runs/r4/size_bc*.json): pay 45.1%'
def update_acc(st, info, cfg):
    return K.acc_add(st, K.cohesion(st, info))
def base(st, info):
    return K.fast_base(st, info)    # fit_fast
def terms(st, info, cfg):
    return dict(base=base(st, info), pay=W['pay'] * K.deferred_pay(st, update_acc(st, info, cfg), info))
def reward(st, info, cfg):
    return jnp.broadcast_to(sum(v if v.ndim == 2 else v[:, None] for v in terms(st, info, cfg).values()), st.echoes.alive.shape)
