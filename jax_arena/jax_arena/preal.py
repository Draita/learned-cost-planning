"""Human limits for the LEARNING player (Cfg.player_learn). Mirrors Java RealisticPlayer (configs/arena/realistic_player.json) where the JAX sim can:
  * FOV + line of sight + sight range: the Echo view block of player.obs already has them; the `ev` block (3 nearest Echoes, LOS only) is masked here with the same view cone;
  * reaction delay: an Echo is unseen until `reactionMs` (lognormal, per new stimulus; a stimulus is new after REACQ ticks unseen) after it first entered the view;
    feel range (FEEL blocks) is always aware;
  * aim error: a fight-back swing only lands with the probability a Gaussian aim error (sd = base + k * angular speed) puts the target inside its angular half-width;
    a miss still spends the swing cooldown; the swing needs an aware Echo.
Not modelled (obs has no such inputs): hearing, memory fade, turn-rate cap, click jitter.
The player decides once per env step (decide_every game ticks = Java's 10-tick decision cadence) and holds the action; the held action and the awareness
bookkeeping live in the (otherwise unused) player GRU state Players.h: slots 0-3 stay the _unstick memory.
Obs layout assumed (player.PO): ... | view f32[E,4] | ev f32[NVIS,5] (obs v2 appends route features after)."""
import math
import jax, jax.numpy as jnp
from . import consts as C, player, perception

REACT_MS, REACT_SD, REACQ, FEEL = 250., 60., 20, 1.5                  # realistic_player.json: reactionMs, reactionSdMs, reacquireTicks, feelRange
AIM_BASE, AIM_SPD, AIM_HW = 2.5, .04, .3                              # aimBaseSdDeg, aimSpeedSdPerDegPerSec, aimHalfWidth
O_BODY = 8 + 3 * C.E + 1                                               # held a[4] (body2); O_POOL = 8 + 3E is the pool slot (pool.py)
O_HELD, O_REACT, O_LAST, O_AWARE = 4, 8, 8 + C.E, 8 + 2 * C.E         # Players.h slots: held action[4], react_at+1[E], last_seen+1[E] (round ticks, 0 = none), aware[E]

def _lognorm_ticks(key, shape, mean_ms, sd_ms):
    s2 = math.log(1 + sd_ms ** 2 / mean_ms ** 2); mu = math.log(mean_ms) - s2 / 2
    return jnp.round(jnp.exp(mu + math.sqrt(s2) * jax.random.normal(key, shape)) / 50.)

def percept(s, cfg, key):
    """-> (obs f32[PO] with the human limits applied, State with the awareness slots updated). Call at the start of every env step."""
    p, e = s.players, s.echoes; h = p.h[0]; f = h.dtype; E = C.E
    rl = (s.clock - s.round_start).astype(f)
    view = jnp.nan_to_num(perception.player_view(s, cfg).astype(f)); seen = view[:, 0] > 0
    lr, ra = h[O_LAST:O_LAST + E], h[O_REACT:O_REACT + E]
    new = seen & ((lr == 0) | (rl - (lr - 1) > REACQ))
    ra2 = jnp.where(new, rl + _lognorm_ticks(key, (E,), REACT_MS, REACT_SD).astype(f) + 1, ra); lr2 = jnp.where(seen, rl + 1, lr)
    pos = p.pos[0]; dist = jnp.where(e.alive, jnp.linalg.norm(e.pos - pos, axis=-1), jnp.inf)
    aware = (seen & (rl >= ra2 - 1)) | (e.alive & (dist <= FEEL))
    o = player.obs(s, cfg); nv = player.NVIS
    iv, ie = player.PO - 5 * nv - 4 * E, player.PO - 5 * nv          # obs v2 appends route features AFTER these blocks
    idx = jnp.argsort(dist)[:nv]
    o = o.at[iv:ie].multiply(jnp.repeat(aware.astype(o.dtype), 4)).at[ie:player.PO].multiply(jnp.repeat(aware[idx].astype(o.dtype), 5))
    if cfg.player_body2: ib = player.obs_dim(cfg) - 3 * nv; o = o.at[ib:].multiply(jnp.repeat(aware[idx].astype(o.dtype), 3))   # obs v3: per-Echo telegraph / facing / in_front only for aware Echoes
    h2 = h.at[O_REACT:O_REACT + E].set(ra2).at[O_LAST:O_LAST + E].set(lr2).at[O_AWARE:O_AWARE + E].set(aware.astype(f))
    return o, s._replace(players=p._replace(h=h2[None]))

def hold_h(h, a):
    """Latch action a (i32[4] or i32[5], any leading batch dims on h[..., :] / a[..., :]) into the Players.h slots (the 5th field, body2, lives in O_BODY)."""
    h = h.at[..., O_HELD:O_HELD + 4].set(a[..., :4].astype(h.dtype))
    return h.at[..., O_BODY].set(a[..., 4].astype(h.dtype)) if a.shape[-1] > 4 else h

def hold(s, a):
    """Latch the sampled action i32[4] (i32[5] under body2) for the whole env step."""
    return s._replace(players=s.players._replace(h=hold_h(s.players.h[0], a)[None]))

def held(s, n=4):
    h = s.players.h[0]; a = h[O_HELD:O_HELD + 4].astype(jnp.int32)
    return jnp.concatenate([a, h[O_BODY:O_BODY + 1].astype(jnp.int32)]) if n > 4 else a

def gate(s, cfg, want, i, d, key):
    """Fight-back swing `want` (nearest Echo i at 3D distance d in reach, cooldown up) -> (State, swing bool): needs an aware Echo and a successful aim roll; a miss spends the cooldown."""
    p, e = s.players, s.echoes; h = p.h[0]
    want = want & ((h[O_AWARE + i] > 0) | (d <= FEEL))
    dd = jnp.maximum(d, .3); rel = (e.vel[i] - p.vel[0]).at[1].set(0.); to = (e.pos[i] - p.pos[0]).at[1].set(0.); to = to / jnp.maximum(jnp.linalg.norm(to), 1e-6)
    lat = jnp.linalg.norm(rel - to * jnp.dot(rel, to))                                  # blocks / game tick across the line of sight
    sd = AIM_BASE + AIM_SPD * jnp.degrees(lat / dd) * 20.
    hit = jax.random.uniform(key) < jax.scipy.special.erf(jnp.degrees(jnp.arctan(AIM_HW / dd)) / (sd * math.sqrt(2.)))
    cd = jnp.where(want & ~hit, player.SWING - cfg.dt, p.swing_cd[0])
    return s._replace(players=p._replace(swing_cd=p.swing_cd.at[0].set(cd.astype(p.swing_cd.dtype)))), want & hit
