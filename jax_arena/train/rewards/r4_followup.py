"""Eureka R4 r4_followup (per-Echo credit), on fit_fast (kill x (1+.5 fast bonus), death -.03, escape -.3, damage .003, TIME .0017/s). Terms: base + W_FOLLOW x the Echo's OWN damage dealt this step when another Echo dealt damage in the last ~3 s from a bearing > 60 deg away
from its own (the player's attention is split). Per-Echo, paid only on the hitter's own hits (no hit, no pay), outcome-gated so it cannot be farmed without landing damage. Accumulator: decayed own damage
per Echo (tau 3 s). Why: rewards the second attacker that exploits a mate's engagement from another side. Per-step constants are hz-independent: env.step always covers decide_every (10) game ticks = .5 s, at 10 and 20 Hz alike. SIZES: see SIZES."""
import jax.numpy as jnp
from train.rewards import _credit as K
TIME = K.TIME
import math
NACC = 1
W = dict(follow=.1)
DECAY = math.exp(-.5 / 3.)
SIZES = 'term as % of the kill term, BC v2 greedy hz10 288 rounds seed 900000 (kill .188, runs/r4/size_bc*.json): follow 47.7%'
def update_acc(st, info, cfg):
    return K.recent_damage(st, info, DECAY)[..., None]
def base(st, info):
    return K.fast_base(st, info)    # fit_fast
def terms(st, info, cfg):
    return dict(base=base(st, info), follow=W['follow'] * K.followup(st, info, DECAY))
def reward(st, info, cfg):
    return jnp.broadcast_to(sum(v if v.ndim == 2 else v[:, None] for v in terms(st, info, cfg).values()), st.echoes.alive.shape)
