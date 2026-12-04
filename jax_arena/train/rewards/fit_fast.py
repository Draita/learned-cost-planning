"""R4 base reward (the new Eureka baseline, replaces fit_aligned for screening): kill x (1 + .5 x (1 - t/round_ticks)) (fast kills worth up to 1.5), death -.03 per Echo death (was -.1), escape -.3,
damage shaping .003 x dealt (was .01, ~45% of the positive return and paid mostly in no-kill rounds), TIME .0017 per GAME second (trainer applies it per decision window, hz-independent; a full 150 s round ~ .25 kill).
Single source: train/rewards/_credit.py fast_base. fit_aligned.py stays unchanged as the control."""
import jax.numpy as jnp
from train.rewards import _credit as K
TIME = K.TIME
def reward(st, info, cfg):
    return K.fast_base(st, info)

# ---- per-Echo credit variant (train.ppo --credit / --fixes all): same total as the team reward, split per Echo ----
NACC_CREDIT = 1; TEAM_W = .5; SIGHT_GAP = 400
def update_acc_credit(st, info, cfg):
    return K.acc_add(st, K.sandwich(st, info) + K.block_credit(st, info))     # role events (path blocking / sandwich) for the escape blame
def reward_credit(st, info, cfg):
    """[B,E]. Own damage (DMG x dealt_e); kill term: kill x (1 + FAST x speed) x (W + (1-W) x E x damage share) - sums over Echoes to E x the team term when anybody hit, W is the team part
    (cooperation still pays), uniform share when nobody did; own death -DEATH only for the Echo that died (not every mate's); escape: -ESC x (W + (1-W) x blame), blame = 1 - min(E x share of role events, 1)
    (K.escape_blame, nonzero only on the escape step). Dead Echoes (pre-step) get 0: the death step itself still counts (alive before the step)."""
    TEAM_W, FAST, DMG, ESC = (getattr(cfg, f"rw_{n}", d) for n, d in (("team", .5), ("fast", K.FAST), ("dmg", K.DMG), ("esc", K.ESC)))
    al = K.alive_pre(st); E = al.shape[-1]; kv = info["kill"].astype(K.F) * (1. + FAST * jnp.clip(1. - info["round_len"].astype(K.F) / K.ROUND_TICKS, 0., 1.))
    c = st.metrics.dealt_e.astype(K.F) + info["dealt_e"].astype(K.F); tot = c.sum(-1, keepdims=True)
    share = jnp.where(tot > 0, c / jnp.maximum(tot, 1e-6), 1. / E)
    esc = (info["done"] & info["escaped"]).astype(K.F)[:, None]
    blame = K.escape_blame(st, update_acc_credit(st, info, cfg), info)
    own = DMG * info["dealt_e"].astype(K.F) - K.DEATH * info["echo_death"].astype(K.F)
    kill = kv[:, None] * (TEAM_W + (1 - TEAM_W) * E * share)
    sb = getattr(cfg, "sight_bonus", 0.)
    if sb:    # new direct sighting after a long gap (pre-step seen_tick), per Echo: a dense step on the path to a kill
        ec = st.echoes; old = (ec.seen_tick < 0) | (st.clock[..., None] - ec.seen_tick > SIGHT_GAP)
        own = own + sb * (info["seen_e"] & old).astype(K.F)
    if getattr(cfg, "dead_credit", False):    # dead Echoes keep the kill share they earned and the team part of an escape (their return runs to round end, train.ppo)
        return own * al + kill - ESC * esc * TEAM_W - ESC * (1 - TEAM_W) * blame * al
    return (own + kill - ESC * (esc * TEAM_W + (1 - TEAM_W) * blame)) * al
