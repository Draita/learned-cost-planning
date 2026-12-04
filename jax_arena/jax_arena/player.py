"""Player module (spec 4.10): observation, GRU policy, scripted heuristic, tick physics. Single world, jittable, dtype-agnostic.
Action a = i32[4]: move dir (0-7 = compass k*pi/4 as (cos, sin) on (x, z); 8 = stop), gait (0 walk, 1 sneak, 2 sprint),
verb (0 none, 1 attack nearest Echo in reach, 2 place: pillar under self when move dir is 8 else wall toward the nearest Echo, 3 break block ahead, 4 loot),
look (0 = move dir, 1 = nearest Echo). Yaw convention: look = (-sin yaw, 0, cos yaw).

Cfg.player_body2 (default False; off = bit-identical): the Java v2 body (Player.java, PlayerGoap.java). The action gets an OPTIONAL 5th field a[4] (a stays
i32[4] and works unchanged; a length-5 array is only read when the flag is on, and the 4 policy heads / NACT / obs are NOT touched):
  a[4] = 0 none, 1 BLOCK (raise shield), 2 EAT (golden apple), 3 strafe left, 4 strafe right (perpendicular to the nearest Echo).
State: Players.b2 f32[1, 9] = block_t, eat_t, apples, absorb, regen_t, stamina, exhausted, kv_x, kv_z (None when the flag is off).
Java rules (arena/src/main/java/lastnative/arena):
  BLOCK  Player.java:258-259,286 / hurt 343: blocking raised >= 5 ticks soaks ALL damage from the front half (look . dir_to_attacker > .1), no axe
         disable exists in Java; moves at playerSneak speed, turns to the Echo, cannot swing. Blocked hit = no damage and no knockback. (rocks bypass it)
  EAT    PlayerGoap.java:1235-1239 / Player.java:287: 32 ticks standing still, apple -> absorption 8 (soaks first, Player.hurt 348), regeneration II
         for 100 ticks = +1 hp at regenT 75/50/25/0 (Player.java:169). eat restarts if interrupted (Player.java:252). Apple count = Gear.apples (Player.java:55-57).
  STRAFE Player.java:272, PlayerGoap.java:1125: sideways (-to.z, to.x) at playerWalk * .9 facing the Echo.
  KNOCK  Arena.java:672 p.knock(e.pos, .4) per landed (not blocked) strike; Player.java:321 strength * (1 - kbRes); Phys.java:132-138: v = v/2 + dir*s, vy = min(.4, vy/2 + s);
         Phys.java:77 the push relaxes at .454 / tick on the ground, .09 in the air (k), a wall zeroes that axis (Phys.java:117).
  SPRINT Player.java:280-292: stamina 100, -1 per sprinting tick, +.6 otherwise; exhausted at 0 until >= 25 (no sprint while exhausted). Sprint-jump (-1.6) is not modelled.
Cfg.player_iframes (independent of body2): the 10-tick hurt immunity (iframes). Not modelled: Java's armour formula (dmg_taken stays the armour multiplier), shield vs rocks, plain-food heal (eatHeal 6).
Observation: unchanged (PO) unless Cfg.player_body2, which appends body_feats (NB = 9 + 3 NVIS, obs v3: shield / apples / absorb / eat / stamina / knockback, Echo windup / facing / in_front)."""
import math
import jax, jax.numpy as jnp, jax.scipy.special
from . import consts as C, world as W

EPS, PW, PHT, JUMPV, GRAV, DRAG = 1e-6, .3, 1.8, .42, .08, .98     # Phys.player: body .6 x 1.8, jump .42, g .08
SWING, KB, NH = 12, .4, 2                                           # attack cooldown ticks, knockback speed, height-map radius
GAIT = (1., .3, 1.3)                                                # walk, sneak, sprint multiples of cfg.player_speed
PH = 64                                                             # recurrent size (Players.h width)
NVIS = 3
NACT = (9, 3, 5, 2)
NBODY = 5                    # optional 5th policy head under Cfg.player_body2: a[4] (none, block, eat, strafe L, strafe R)
NACT2 = NACT + (NBODY,)
BODY_NONE, BODY_BLOCK, BODY_EAT, BODY_STRAFE_L, BODY_STRAFE_R = 0, 1, 2, 3, 4      # a[4] under Cfg.player_body2
SHIELD_DELAY, EAT_TICKS, APPLE_ABSORB, APPLE_REGEN, KB_HIT = 5, 32, 8., 100, .4    # Player.hurt blockT >= 5, EAT 32 ticks, goap eat absorb 8 / regenT 100, Arena.java:672
STRAFE_SPEED, STAMINA_MAX, STAMINA_REGEN, EXH_OFF = .9, 100., .6, 25.              # PlayerGoap micro walk * .9, Player.stamina
B_BLK, B_EAT, B_APL, B_ABS, B_REG, B_STA, B_EXH, B_KX, B_KZ = range(9)

def _comp(v):
    """Horizontal vector (x, z) -> compass index 0-7."""
    return jnp.mod(jnp.round(jnp.arctan2(v[1], v[0]) / (math.pi / 4)), 8).astype(jnp.int32)

def _cvec(k):
    a = k * (math.pi / 4)
    return jnp.stack([jnp.cos(a), jnp.zeros_like(a), jnp.sin(a)])

def _look(yaw): return jnp.stack([-jnp.sin(yaw), jnp.zeros_like(yaw), jnp.cos(yaw)])
def _yaw(v): return jnp.arctan2(-v[0], v[2])
def _norm(v, n=1e-6): return v / jnp.maximum(jnp.linalg.norm(v), n)
def _sel(c, a, b): return jax.tree_util.tree_map(lambda x, y: jnp.where(c, x, y), a, b)

def _nearest(s):
    """(index, distance, exists) of the nearest alive Echo (feet to feet, 3D)."""
    d = jnp.where(s.echoes.alive, jnp.linalg.norm(s.echoes.pos - s.players.pos[0], axis=-1), jnp.inf)
    i = jnp.argmin(d)
    return i, d[i], jnp.isfinite(d[i])

# ------------------------------------------------------------------ body2 (Cfg.player_body2)
def body_init(cfg):
    f = jnp.zeros(()).dtype
    return jnp.zeros((1, 9), f).at[0, B_APL].set(cfg.player_apples).at[0, B_STA].set(STAMINA_MAX)

def soak(P, cfg, raw):
    """raw damage (before dmg_taken) -> absorption soaks first (Player.hurt 348), the rest hits hp; returns Players."""
    b = P.b2[0]; x = raw * cfg.dmg_taken; sk = jnp.minimum(b[B_ABS], x); hp = P.hp[0] - (x - sk)
    return P._replace(hp=P.hp.at[0].set(hp), dead=P.dead.at[0].set(P.dead[0] | (hp <= 0)), b2=P.b2.at[0, B_ABS].add(-sk))

IMM_TICKS = 10                                                      # Player.java hurt(): hurtUntil = now + 10

def iframes(P, cfg, raw, now):
    """Cfg.player_iframes (Player.java:337-352): blows land one after another; inside the 10-tick window only the excess over the last blow lands
    (applied = max(0, dmg - lastHurt), lastHurt = dmg), outside it the full blow lands and opens a new window. raw f32[n] (pre-armour; armour is a
    constant factor so the comparison is unchanged), now = tick. Returns (Players with imm updated, applied f32[n] raw units)."""
    def one(c, d):
        until, last = c
        inw = now < until
        ap = jnp.where(inw, jnp.maximum(0., d - last), d); hit = ap > 0
        until = jnp.where(hit & ~inw, now + IMM_TICKS, until)
        return (until, jnp.where(hit, d, last)), jnp.where(hit, ap, 0.)
    (u, l), ap = jax.lax.scan(one, (P.imm[0], P.imm[1]), raw)
    return P._replace(imm=jnp.stack([u, l]).astype(P.imm.dtype)), ap

def hurt(P, cfg, dmg, epos, now=None):
    """Echo strikes of this tick (dmg f32[E] raw, epos f32[E, 3]) on the player -> (Players, dmg that landed f32[E]).
    Shield (up >= SHIELD_DELAY ticks, facing it) cancels frontal strikes; landed strikes push (knock) and absorption soaks."""
    b = P.b2[0]; pos = P.pos[0]
    dv = (epos - pos).at[:, 1].set(0.); dn = dv / jnp.maximum(jnp.linalg.norm(dv, axis=-1), 1e-6)[:, None]
    front = (dn @ _look(P.yaw[0])) > .1
    blocked = (dmg > 0) & (b[B_BLK] >= SHIELD_DELAY) & front
    eff = jnp.where(blocked, 0., dmg)
    if cfg.player_iframes: P, eff = iframes(P, cfg, eff, now)
    P = soak(P, cfg, eff.sum())
    sk = KB_HIT * (1 - cfg.player_kb_res); kv = jnp.stack([P.b2[0, B_KX], P.b2[0, B_KZ]]); vy = P.vel[0, 1]
    for e in range(C.E):
        h = eff[e] > 0
        kv = jnp.where(h, kv / 2 - dn[e][::2] * sk, kv); vy = jnp.where(h, jnp.minimum(.4, vy / 2 + sk), vy)
    return P._replace(b2=P.b2.at[0, B_KX].set(kv[0]).at[0, B_KZ].set(kv[1]), vel=P.vel.at[0, 1].set(vy)), eff

# ------------------------------------------------------------------ observation
def _view(s, cfg):
    try:
        from . import perception
        return jnp.nan_to_num(perception.player_view(s, cfg).astype(jnp.float32))
    except ImportError:
        return jnp.zeros((C.E, 4), jnp.float32)

def _heights(w, cfg, pos):
    o = jnp.arange(-NH, NH + 1)
    ix = jnp.clip(jnp.floor(pos[0]).astype(jnp.int32) - cfg.x0 + o[:, None], 0, cfg.W - 1) + 0 * o[None, :]
    iz = jnp.clip(jnp.floor(pos[2]).astype(jnp.int32) - cfg.z0 + o[None, :], 0, cfg.D - 1) + 0 * o[:, None]
    sol = W.solid_col(w, ix, iz)                                     # [5,5,H]
    top = jnp.max(jnp.where(sol, jnp.arange(C.H) + 1, 0), axis=-1) + C.Y0
    return jnp.clip((top - pos[1]) / 4., -2., 2.).reshape(-1)

def obs(state, cfg):
    p, w, e = state.players, state.world, state.echoes
    pos = p.pos[0]; looted = p.loot_t[0] >= cfg.loot_ticks
    rn, rx = (w.nest - pos), (w.exit - pos)
    d = jnp.where(e.alive, jnp.linalg.norm(e.pos - pos, axis=-1), jnp.inf)
    idx = jnp.argsort(d)[:NVIS]
    rel = e.pos[idx] - pos; ok = jnp.isfinite(d[idx])
    vis = ok & (d[idx] <= 32.) & jax.vmap(lambda q: W.clear(w, cfg, pos + jnp.array([0., 1.62, 0.]), q + jnp.array([0., 1.62, 0.])))(e.pos[idx])
    ev = jnp.where(vis[:, None], jnp.concatenate([rel / 16., (e.hp[idx] / cfg.e_health)[:, None], jnp.ones((NVIS, 1))], -1), 0.)
    sc = jnp.array([32., 8., 32.])
    base = jnp.concatenate([rn / sc, rx / sc, jnp.stack([p.hp[0] / cfg.player_health, p.loot_t[0] / cfg.loot_ticks, looted.astype(jnp.float32),
            jnp.minimum(p.blocks[0], 16) / 16., p.swing_cd[0] / SWING, p.vel[0, 0] * 5, p.vel[0, 1] * 5, p.vel[0, 2] * 5,
            jnp.sin(p.yaw[0]), jnp.cos(p.yaw[0]), jnp.linalg.norm(rn[::2]) / 32., jnp.linalg.norm(rx[::2]) / 32., 0.])])
    o = jnp.concatenate([base, _heights(w, cfg, pos), _view(state, cfg).reshape(-1), ev.reshape(-1)]).astype(jnp.float32)
    if cfg.player_nn_v2: o = jnp.concatenate([o, route_feats(state, cfg)])
    if cfg.player_body2: o = jnp.concatenate([o, body_feats(state, cfg)])
    return o

PO = 6 + 13 + (2 * NH + 1) ** 2 + 4 * C.E + 5 * NVIS
NR = 5                      # obs v2 (cfg.player_nn_v2) appends route features: unit dx, dz, dy/4 to the next route point, route length/32 (clip 4), goal = exit flag
PO2 = PO + NR
NB = 9 + 3 * NVIS           # obs v3 (cfg.player_body2) appends body features: 9 own-state scalars + (windup, facing, in_front) per nearest Echo
def obs_dim(cfg): return (PO2 if cfg.player_nn_v2 else PO) + (NB if cfg.player_body2 else 0)

def body_feats(state, cfg):
    """Obs v3 tail f32[NB]: shield_up, block_t/5, apples/2, absorb/8, eat_t/32, stamina/100, exhausted, kv_x, kv_z (knockback push), then per NVIS nearest Echoes (same order as obs `ev`):
    windup/e_windup (strike telegraph), facing = dot(Echo look, dir to player), in_front = dot(player look, dir to Echo) (shield arc > .1 blocks). Missing Echoes = 0."""
    p, e = state.players, state.echoes; b = p.b2[0]; pos = p.pos[0]
    d = jnp.where(e.alive, jnp.linalg.norm(e.pos - pos, axis=-1), jnp.inf); idx = jnp.argsort(d)[:NVIS]; ok = jnp.isfinite(d[idx])
    dv = (e.pos[idx] - pos).at[:, 1].set(0.); dn = dv / jnp.maximum(jnp.linalg.norm(dv, axis=-1), 1e-6)[:, None]
    wu = jnp.clip(e.windup[idx] / jnp.maximum(cfg.e_windup, 1e-6), 0., 1.); fc = -(dn * jax.vmap(_look)(e.yaw[idx])).sum(-1); inf = dn @ _look(p.yaw[0])
    own = jnp.stack([(b[B_BLK] >= SHIELD_DELAY).astype(jnp.float32), jnp.minimum(b[B_BLK] / SHIELD_DELAY, 1.), b[B_APL] / 2., b[B_ABS] / APPLE_ABSORB, b[B_EAT] / EAT_TICKS, b[B_STA] / STAMINA_MAX, b[B_EXH], b[B_KX] * 5, b[B_KZ] * 5])
    return jnp.concatenate([own, jnp.where(ok[:, None], jnp.stack([wu, fc, inf], -1), 0.).reshape(-1)]).astype(jnp.float32)

# ------------------------------------------------------------------ policy (dense -> GRU -> 4 heads)
def init_policy(key, hidden=PH, po=PO, body2=False):
    """body2=True adds the 5th head (NBODY logits); its bias starts at (0, -6, -6, -6, -6): block / eat / strafe are near-never, so the policy starts as the 4-head one."""
    k = jax.random.split(key, 4); H = hidden; na = sum(NACT2 if body2 else NACT)
    g = lambda k, i, o, s=1.: jax.random.normal(k, (i, o)) * s / math.sqrt(i)
    return dict(w0=g(k[0], po, H), b0=jnp.zeros(H), wx=g(k[1], H, 3 * H), wh=g(k[2], H, 3 * H), bg=jnp.zeros(3 * H),
                wo=g(k[3], H, na, .1), bo=jnp.zeros(na).at[sum(NACT):].set(jnp.array([0., -6., -6., -6., -6.]) if body2 else 0.))

def logits(params, o, h):
    """-> (4 logit arrays (9, 3, 5, 2) [+ the 5-way body head when params["wo"] has sum(NACT2) outputs], h')."""
    x = jnp.tanh(o @ params["w0"] + params["b0"]); H = h.shape[-1]
    gx, gh = x @ params["wx"] + params["bg"], h @ params["wh"]
    z = jax.nn.sigmoid(gx[..., :H] + gh[..., :H]); r = jax.nn.sigmoid(gx[..., H:2 * H] + gh[..., H:2 * H])
    n = jnp.tanh(gx[..., 2 * H:] + r * gh[..., 2 * H:])
    h2 = (1 - z) * n + z * h
    l = h2 @ params["wo"] + params["bo"]
    nh = NACT2 if params["wo"].shape[-1] == sum(NACT2) else NACT
    return jnp.split(l, [int(sum(nh[:i + 1])) for i in range(len(nh) - 1)], axis=-1), h2

def widen(params, po, body2=True):
    """Pad a (4-head, PO-input) policy to `po` inputs (zero rows: new features start inert) and, if body2, the 5th head (zero columns, bias (0, -6, -6, -6, -6)): logits of the old heads are unchanged."""
    q = dict(params); w0 = q["w0"]
    if w0.shape[0] < po: q["w0"] = jnp.concatenate([w0, jnp.zeros((po - w0.shape[0], w0.shape[1]), w0.dtype)])
    if body2 and q["wo"].shape[-1] == sum(NACT):
        q["wo"] = jnp.concatenate([q["wo"], jnp.zeros((q["wo"].shape[0], NBODY), q["wo"].dtype)], -1); q["bo"] = jnp.concatenate([q["bo"], jnp.array([0., -6., -6., -6., -6.], q["bo"].dtype)])
    return q

def save_params(params, path):
    import numpy as np
    np.savez(path, **{k: np.asarray(v) for k, v in params.items()})

def load_params(path):
    import numpy as np
    z = np.load(path); return {k: jnp.asarray(z[k], jnp.float32) for k in z.files}

def act(params, o, h, key):
    ls, h2 = logits(params, o, h)
    a = jnp.stack([jax.random.categorical(k, l) for k, l in zip(jax.random.split(key, len(ls)), ls)]).astype(jnp.int32)
    return a, h2

def bc_loss(params, obs_batch, action_batch):
    """Cross-entropy of the 4 heads on (obs [N, PO], actions [N, 4]) from Java player traces; recurrence reset (h = 0) per sample."""
    h = jnp.zeros(obs_batch.shape[:-1] + (params["wh"].shape[0],))
    ls, _ = logits(params, obs_batch, h)
    return sum(-jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(l), action_batch[..., i:i + 1].astype(jnp.int32), -1)) for i, l in enumerate(ls) if i < action_batch.shape[-1])

# ------------------------------------------------------------------ scripted heuristic
def _blocked_ahead(w, cfg, pos, dirv):
    c = jnp.floor(pos + dirv * .8).astype(jnp.int32); y = jnp.floor(pos[1]).astype(jnp.int32)
    # blocked = a block at head height (the body cannot pass and cannot step up under it), or a 2-high wall; a lone 1-high step is climbed by _move
    return W.solid(w, cfg, c[0], y + 1, c[2]) | (W.solid(w, cfg, c[0], y, c[2]) & W.solid(w, cfg, c[0], y + 2, c[2]))

def scripted(state, cfg, key=None):
    p, w, e = state.players, state.world, state.echoes
    pos = p.pos[0]; hp = p.hp[0]; looted = p.loot_t[0] >= cfg.loot_ticks
    goal = jnp.where(looted, w.exit, w.nest); gd = (goal - pos)[::2]; gdist = jnp.linalg.norm(gd)
    i, d, ex = _nearest(state); ev = (e.pos[i] - pos)[::2]
    close = jnp.sum(e.alive & (jnp.linalg.norm(e.pos - pos, axis=-1) < 8.))
    ix = jnp.clip(jnp.floor(pos[0]).astype(jnp.int32) - cfg.x0, 0, cfg.W - 1); iz = jnp.clip(jnp.floor(pos[2]).astype(jnp.int32) - cfg.z0, 0, cfg.D - 1)
    pillar = (close >= 2) & (p.blocks[0] > 0) & (pos[1] - w.gh[ix, iz] < 3)
    reach = ex & (d <= cfg.player_reach)
    healthy = hp > .5 * cfg.player_health
    fight = ex & (d < 5.) & healthy
    flee = ex & (d < 6.) & ~healthy
    atnest = ~looted & (gdist < 2.)
    dg = _comp(gd)
    brk = _blocked_ahead(w, cfg, pos, _cvec(dg))
    walk_gait = jnp.where(looted & ex & (d < 16.), 2, 0)
    a_pillar = jnp.array([8, 0, 2, 0])
    a_fight = jnp.stack([jnp.int32(8), jnp.int32(0), jnp.where(reach & (p.swing_cd[0] == 0), 1, 0), jnp.int32(1)])
    a_flee = jnp.stack([_comp(-ev), jnp.int32(2), jnp.int32(0), jnp.int32(0)])
    a_loot = jnp.array([8, 0, 4, 0])
    a_walk = jnp.stack([dg, walk_gait, jnp.where(brk, 3, 0), jnp.int32(0)])
    a = jnp.where(pillar, a_pillar, jnp.where(fight, a_fight, jnp.where(flee, a_flee, jnp.where(atnest, a_loot, a_walk))))
    return a.astype(jnp.int32)

# ------------------------------------------------------------------ flow-field route (cfg.player_route)
EAT_SAFE = 6.         # body2 rule: eat only with no Echo within this many blocks
FLEE_D = 10.        # BC move that points away from an Echo within this many blocks is kept (flee); else the route move

def _wcfg(cfg): return cfg._replace(echo_break_rate=0., echo_blocks=0)      # walk-only profile: no dig / build edges

def route_fields(w, cfg):
    """Flow with leading axis 2: seconds-to-nest, seconds-to-exit over the whole grid (static per world, built at reset)."""
    from . import flow
    wc = _wcfg(cfg); f = [flow.field(w, wc, g, iters=16, win=max(cfg.W, cfg.D)) for g in (w.nest, w.exit)]
    return jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), *f)

def _route(s, cfg):
    from . import flow
    looted = s.players.loot_t[0] >= cfg.loot_ticks
    fl = jax.tree_util.tree_map(lambda x: x[looted.astype(jnp.int32)], s.pflow)
    pos = s.players.pos[0]; dv, nxt, need = flow.steer(fl, s.world, _wcfg(cfg), pos)
    c = (nxt.astype(pos.dtype) + .5 - pos); go = (jnp.linalg.norm(dv) > 0) & (need == 0)
    return fl, pos, c, go, looted

def route_dir(s, cfg):
    """(unit horizontal direction f32[3] from the feet to the centre of the next route cell (0 at the goal), looted bool[])."""
    _, _, c, go, looted = _route(s, cfg); c = c.at[1].set(0.)
    return jnp.where(go, c / jnp.maximum(jnp.linalg.norm(c), 1e-6), 0.), looted

def route_feats(s, cfg):
    """Obs v2 tail f32[NR]: Java PlayerTrace route features from the flow route (seconds-to-goal * walk speed = route length in blocks)."""
    from . import flow
    fl, pos, c, go, looted = _route(s, cfg); h = c.at[1].set(0.); n = jnp.maximum(jnp.linalg.norm(h), 1e-6)
    i, k = jnp.clip(jnp.floor(pos[0]).astype(jnp.int32) - cfg.x0, 0, cfg.W - 1), jnp.clip(jnp.floor(pos[2]).astype(jnp.int32) - cfg.z0, 0, cfg.D - 1)
    L = jnp.minimum(flow.unpack_dist(fl.dist[i, k]) * cfg.speed_walk / 32., 4.)
    return jnp.stack([jnp.where(go, h[0] / n, 0.), jnp.where(go, h[2] / n, 0.), jnp.where(go, jnp.clip(c[1] / 4., -2., 2.), 0.), L, looted.astype(jnp.float32)]).astype(jnp.float32)

def route_act(s, cfg, a):
    """BC action a -> (route action, wdir f32[3]): move follows the route (continuous direction wdir to the next cell centre) unless BC flees an Echo; stop + loot at the nest. Gait/look/other verbs stay BC."""
    p, w = s.players, s.world; pos = p.pos[0]
    dv, looted = route_dir(s, cfg)
    i, d, ex = _nearest(s); ev = (s.echoes.pos[i] - pos)
    flee = (a[0] < 8) & ex & (d < FLEE_D) & (jnp.dot(_cvec(a[0])[::2], ev[::2]) < 0)
    nd = jnp.linalg.norm((w.nest - pos)[::2]); atnest = ~looted & (nd < 2.5) & (jnp.abs(w.nest[1] - pos[1]) < 3.)
    mv = jnp.where(flee, a[0], jnp.where(jnp.linalg.norm(dv) > 0, _comp(dv[::2]), 8))
    mv = jnp.where(atnest, 8, mv)
    a2 = a.at[0].set(mv).at[2].set(jnp.where(atnest, 4, a[2])).astype(jnp.int32)
    if cfg.route_unstick:       # no route step (INF cell / another layer than the walk field) and not at the goal: the scripted walk-and-break fallback (_unstick's job when player_route is off)
        goal = jnp.where(looted, w.exit, w.nest); gd = (goal - pos)[::2]
        lost = ~flee & ~atnest & (jnp.linalg.norm(dv) == 0) & (jnp.linalg.norm(gd) > 1.5) & ~(p.dead[0] | p.escaped[0])
        dg = _comp(gd); side = (s.clock // 40) % 4 == 3; brk = _blocked_ahead(w, cfg, pos, _cvec(dg)) & ~side
        a2 = jnp.where(lost, a2.at[0].set(jnp.where(side, (dg + 2) % 8, dg)).at[1].set(0).at[2].set(jnp.where(brk, 3, 0)), a2).astype(jnp.int32)
    if cfg.player_body2 and a.shape[0] == 4: return _route_body2(s, cfg, a2, i, d, ex), jnp.where(flee | atnest, 0., dv)     # SCRIPTED reference only; a learned 5-field action keeps its own a[4]
    return a2, jnp.where(flee | atnest, 0., dv)

def _route_body2(s, cfg, a, i, d, ex):
    """SCRIPTED reference / test baseline (the learned player emits a[4] itself). Rule body for the route player (Cfg.player_body2) -> 5-field action: block when an Echo in the frontal arc is in strike range and winding up,
    eat when hp is low (< 50%) and no Echo is within EAT_SAFE, strafe while fighting (Echo in reach + 1 and our swing recharging)."""
    p, e = s.players, s.echoes; pos = p.pos[0]; b = p.b2[0]
    dv = (e.pos - pos).at[:, 1].set(0.); fd = jnp.linalg.norm(dv, axis=-1); dn = dv / jnp.maximum(fd, 1e-6)[:, None]
    threat = e.alive & (e.windup > 0) & (fd <= cfg.e_reach + 1.) & (jnp.abs(e.pos[:, 1] - pos[1]) <= 2.5)
    frontal = threat & ((dn @ _look(p.yaw[0])) > .1)
    nearest_flat = jnp.min(jnp.where(e.alive, fd, jnp.inf))
    block = cfg.player_shield & (frontal.any() | ((b[B_BLK] > 0) & threat.any()))      # keep the shield up until the winding strikes are over
    eat = (b[B_APL] > 0) & ((p.hp[0] < .5 * cfg.player_health) | (b[B_EAT] > 0)) & (nearest_flat > EAT_SAFE) & (p.hp[0] < cfg.player_health - 1)
    strafe_ok = ex & (d <= cfg.player_reach + 1.) & (p.swing_cd[0] > 0)
    side = jnp.where((s.clock // 25) % 2 == 0, BODY_STRAFE_L, BODY_STRAFE_R)
    body = jnp.where(eat, BODY_EAT, jnp.where(block, BODY_BLOCK, jnp.where(strafe_ok, side, BODY_NONE)))
    return jnp.concatenate([a[:4], body[None].astype(jnp.int32)])

# ------------------------------------------------------------------ bow (Cfg.player_bow)
def _phi(x): return .5 * (1 + jax.scipy.special.erf(x / math.sqrt(2.)))

def arrow_hit_p(cfg, d, vperp):
    """Chance that a full-draw arrow hits an Echo (body .5 half-width, 1.9 tall, aimed at +.9) d blocks away: Tools.aim gaussian noise cfg.arrow_noise deg on yaw
    and pitch, lead .8 of the target's sideways move vperp (blocks/tick) over the flight d / arrow_speed ticks (the missed .2 shifts the hit window)."""
    sd = jnp.maximum(d, .5) * math.tan(math.radians(cfg.arrow_noise)); off = .2 * vperp * d / cfg.arrow_speed
    py = _phi((.5 - off) / sd) - _phi((-.5 - off) / sd); pp = _phi(1.0 / sd) - _phi(-.9 / sd)
    return py * pp

def bow_tick(s, cfg, a, key):
    """Java PlayerGoap.shoot + Tools.shoot as one rule: with arrows left and the nearest alive Echo seen (clear eye line) between bow_min_d and bow_max_d,
    the player stands still facing it and draws; at bow_draw ticks the arrow flies (hit chance arrow_hit_p, damage arrow_dmg = full charge, knock .75 from the player).
    Losing the target resets the draw (PlayerGoap: bowT = 0). Arrow flight time and blocking terrain mid-flight are not modelled (eye line checked at release)."""
    p, e, w, m = s.players, s.echoes, s.world, s.metrics
    pos = p.pos[0]; live = ~(p.dead[0] | p.escaped[0]); arrows, drawn = p.bow[0, 0], p.bow[0, 1]
    d = jnp.where(e.alive, jnp.linalg.norm(e.pos - pos, axis=-1), jnp.inf); i = jnp.argmin(d); di = d[i]
    eye = pos + jnp.array([0., 1.62, 0.]); tp = e.pos[i] + jnp.array([0., .9, 0.])
    seen = jnp.isfinite(di) & (di >= cfg.bow_min_d) & (di <= cfg.bow_max_d) & W.clear(w, cfg, eye, tp)
    draw = live & (arrows > 0) & seen
    dn = jnp.where(draw, drawn + cfg.dt, 0.); rel = draw & (dn >= cfg.bow_draw)
    u = _norm((e.pos[i] - pos).at[1].set(0.)); vp = jnp.abs(e.vel[i, 0] * u[2] - e.vel[i, 2] * u[0])
    hitp = arrow_hit_p(cfg, di, vp); hit = rel & (jax.random.uniform(key) < hitp)
    dmg = jnp.where(hit, cfg.arrow_dmg, 0.)
    ehp = e.hp.at[i].add(-dmg); killed = hit & (ehp[i] <= 0) & e.alive[i]
    kb = .25 + .5
    e2 = e._replace(hp=ehp, alive=e.alive & ~(killed & (jnp.arange(C.E) == i)), vel=e.vel.at[i].add(jnp.where(hit, jnp.stack([u[0] * kb, .4 * kb, u[2] * kb]), 0.)))
    ki = killed.astype(jnp.int32)
    m2 = m._replace(taken=m.taken + dmg.astype(m.taken.dtype), kills=m.kills + ki, echo_deaths=m.echo_deaths + ki)
    yaw = jnp.where(draw, _yaw(u), p.yaw[0])
    p2 = p._replace(bow=jnp.stack([arrows - rel.astype(arrows.dtype), jnp.where(rel, 0., dn)])[None].astype(p.bow.dtype), yaw=p.yaw.at[0].set(yaw))
    a2 = jnp.where(draw, a.at[0].set(8).at[2].set(jnp.where(a[2] == 1, 0, a[2])).at[3].set(1), a)     # stand still, no swing, look at the Echo
    return s._replace(echoes=e2, players=p2, metrics=m2), a2

# ------------------------------------------------------------------ physics
def _hit(w, cfg, q):
    xs = jnp.floor(jnp.stack([q[0] - PW + EPS, q[0] + PW - EPS])).astype(jnp.int32)[:, None, None]
    zs = jnp.floor(jnp.stack([q[2] - PW + EPS, q[2] + PW - EPS])).astype(jnp.int32)[None, :, None]
    y1 = jnp.floor(q[1] + EPS).astype(jnp.int32); y2 = jnp.floor(q[1] + PHT - EPS).astype(jnp.int32)
    js = (y1 + jnp.arange(3))[None, None, :]
    return jnp.any(W.solid(w, cfg, xs, js, zs) & (js <= y2))

def _move(w, cfg, pos, wish, ground):
    """Per-axis horizontal move with step-up of one block (only from the ground)."""
    for ax in (0, 2):
        n = pos.at[ax].add(wish[ax]); up = n.at[1].add(1.)
        pos = jnp.where(~_hit(w, cfg, n), n, jnp.where(ground & ~_hit(w, cfg, up) & (wish[ax] != 0), up, pos))
    return pos

def tick(state, cfg, a, key=None, wdir=None):
    from . import blocks
    from .echo_exec import _gate
    p, w, e, m = state.players, state.world, state.echoes, state.metrics
    live = ~(p.dead[0] | p.escaped[0])
    pos, vy, hp = p.pos[0], p.vel[0, 1], p.hp[0]
    k, gait, verb, lk = a[0], a[1], a[2], a[3]
    moving = k < 8
    i, d, ex = _nearest(state)
    # yaw
    ev = (e.pos[i] - pos).at[1].set(0.)
    cv = _cvec(k) if wdir is None else jnp.where(jnp.linalg.norm(wdir) > 0, wdir, _cvec(k))     # wdir: continuous route direction (player_route)
    if cfg.player_body2:        # body2: a[4] overrides (eat: stand still, no swing / place; block: face the Echo, sneak speed, no swing; strafe: perpendicular, facing the Echo)
        b = p.b2[0]; ba = a[4] if a.shape[0] > 4 else jnp.int32(0); en = _norm(ev)
        eating = (ba == BODY_EAT) & (b[B_APL] > 0)
        blocking = (ba == BODY_BLOCK) & cfg.player_shield & ~eating
        strafe = (ba >= BODY_STRAFE_L) & ex
        perp = jnp.stack([-en[2], jnp.zeros_like(en[0]), en[0]]) * jnp.where(ba == BODY_STRAFE_L, 1., -1.)
        cv = jnp.where(strafe, perp, cv); moving = (moving | strafe) & ~eating
        lk = jnp.where(blocking | strafe, 1, lk); verb = jnp.where(eating, 0, jnp.where(blocking & (verb == 1), 0, verb))
        gait = jnp.where((gait == 2) & (b[B_EXH] > 0), 0, gait)
    yaw = jnp.where((lk == 1) & ex, _yaw(ev), jnp.where(moving, _yaw(cv), p.yaw[0]))
    # horizontal wish (blocks/tick), liquid slows
    wet = W.liquid(w, cfg, *jnp.floor(pos).astype(jnp.int32))
    gm = jnp.asarray(GAIT)[jnp.clip(gait, 0, 2)]
    if cfg.player_body2: gm = jnp.where(blocking, GAIT[1], jnp.where(strafe, STRAFE_SPEED, gm))
    wish = jnp.where(moving, cv * cfg.player_speed / C.TPS * gm * jnp.where(wet, .5, 1.), 0.)
    ground = _hit(w, cfg, pos.at[1].add(-.02))
    # pillar: jump from the ground, place under the feet once above the vacated cell
    pil = (verb == 2) & ~moving & (p.blocks[0] > 0)
    vy = jnp.where(pil & ground, JUMPV, vy)
    kv = jnp.stack([p.b2[0, B_KX], jnp.zeros_like(wish[0]), p.b2[0, B_KZ]]) if cfg.player_body2 else None
    for _ in range(cfg.dt):                     # one substep per game tick (wish is blocks / game tick): walls, jump and landing never skip a block
        if cfg.player_body2:                    # knockback push on top of the wish: relaxes by k (Phys.tick), a wall zeroes that axis
            p0 = pos; pos = _move(w, cfg, pos, wish + kv, ground)
            kv = jnp.where(jnp.abs(pos - p0) < jnp.abs(wish + kv) - 1e-6, 0., kv) * (1 - jnp.where(ground, .454, .09))
        else: pos = _move(w, cfg, pos, wish, ground)
        ny = pos[1] + vy; hv = _hit(w, cfg, pos.at[1].set(ny))
        y = jnp.where(hv, jnp.where(vy < 0, jnp.ceil(ny - EPS), pos[1]), ny)
        pos = pos.at[1].set(y); vy = jnp.where(hv, 0., vy)
        ground = _hit(w, cfg, pos.at[1].add(-.02))
        vy = jnp.where(wet, jnp.maximum(vy * .8 - .02, -.1), jnp.clip((vy - GRAV) * DRAG, -.99, 1.))
    c = jnp.floor(pos).astype(jnp.int32)
    # attack
    hit = (verb == 1) & ex & (d <= cfg.player_reach) & (p.swing_cd[0] == 0)
    dmg = jnp.where(hit, cfg.player_damage, 0.)
    kd = _norm(ev)
    ehp = e.hp.at[i].add(-dmg); killed = hit & (ehp[i] <= 0) & e.alive[i]
    e2 = e._replace(hp=ehp, alive=e.alive & ~(killed & (jnp.arange(C.E) == i)),
                    vel=e.vel.at[i].add(jnp.where(hit, jnp.stack([kd[0] * KB, KB, kd[2] * KB]), 0.)))
    ki = killed.astype(jnp.int32)
    m2 = m._replace(taken=m.taken + dmg.astype(m.taken.dtype), kills=m.kills + ki, echo_deaths=m.echo_deaths + ki)   # ttk = time the PLAYER died (env.step); it was also set here when the player killed an Echo, so yardstick kill% (ttk >= 0) counted those rounds as hunter kills
    swung = hit
    cd = jnp.where(swung, SWING - cfg.dt, jnp.maximum(p.swing_cd[0] - cfg.dt, 0))
    # place: pillar cell under the feet (airborne) or wall one block toward the nearest Echo
    pc = jnp.stack([c[0], c[1] - 1, c[2]])
    wc = jnp.floor(pos + kd * 1.0).astype(jnp.int32)
    do_pil = pil & ~ground & ~W.solid(w, cfg, pc[0], pc[1], pc[2])
    do_wall = (verb == 2) & moving & ex & (d <= 8.) & ~W.solid(w, cfg, wc[0], c[1], wc[2])
    if cfg.player_learn or cfg.player_fix:      # learned player / player_fix: never wall into a cell its own body overlaps (Echo exactly above/below -> kd = 0 -> own cell): that walls the player inside solid
        ovl = (wc[0] < pos[0] + PW - EPS) & (wc[0] + 1 > pos[0] - PW + EPS) & (wc[2] < pos[2] + PW - EPS) & (wc[2] + 1 > pos[2] - PW + EPS)
        do_wall = do_wall & ~ovl
    pcell = jnp.where(do_pil, pc, jnp.stack([wc[0], c[1], wc[2]]))
    do_pl = (do_pil | do_wall) & (p.blocks[0] > 0)
    w1 = _gate(do_pl & live, blocks.place(w, cfg, pcell, C.STONE, False), w, pcell, cfg)     # gated per cell: no select over the block grid
    # break ahead: feet cell, else head cell
    bp = pos + _look(yaw) * .8; bc = jnp.floor(bp).astype(jnp.int32)
    bc = jnp.where(W.solid(w, cfg, bc[0], bc[1], bc[2]), bc, bc.at[1].add(1))
    can_br = (verb == 3) & (W.break_seconds(w, cfg, bc[0], bc[1], bc[2]) > 0)
    wb, bdone = blocks.work(w1, cfg, bc, jnp.asarray(cfg.dt / C.TPS), False)
    w2 = _gate(can_br & live, wb, w1, bc, cfg)
    nblk = p.blocks[0] - do_pl.astype(jnp.int32) + (can_br & bdone).astype(jnp.int32)
    noise = jnp.where((do_pl | can_br) & live, state.clock, p.noise_t[0])
    # loot / escape
    nd = jnp.linalg.norm((w.nest - pos)[::2]); near = (nd < 3.) & (jnp.abs(w.nest[1] - pos[1]) < 3.)
    lt = jnp.minimum(p.loot_t[0] + ((verb == 4) & near).astype(jnp.int32) * cfg.dt, cfg.loot_ticks)
    xd = jnp.linalg.norm((w.exit - pos)[::2])
    esc = (lt >= cfg.loot_ticks) & (xd < 2.) & (jnp.abs(w.exit[1] - pos[1]) < 3.)
    m3 = m2._replace(escaped_t=jnp.where(esc & (m2.escaped_t < 0), state.clock - state.round_start, m2.escaped_t))
    extra = {}
    if cfg.player_body2:
        dt_ = cfg.dt; sprinting = moving & (gait == 2); st, exh_, rg, hpn = b[B_STA], b[B_EXH], b[B_REG], hp
        et = jnp.where(eating, b[B_EAT] + dt_, 0.); done = et >= EAT_TICKS
        ap = b[B_APL] - done.astype(b.dtype); ab = jnp.where(done, APPLE_ABSORB, b[B_ABS]); rg = jnp.where(done, float(APPLE_REGEN), rg); et = jnp.where(done, 0., et)
        for _ in range(dt_):                                            # regeneration II: +1 hp each time regenT hits a multiple of 25 (Player.java:169)
            rn = jnp.where(rg > 0, rg - 1, rg); hpn = jnp.where((rg > 0) & (rn % 25 == 0) & (hpn > 0), jnp.minimum(cfg.player_health, hpn + 1), hpn); rg = rn
        st = jnp.clip(jnp.where(sprinting, st - dt_, st + STAMINA_REGEN * dt_), 0., STAMINA_MAX)
        exh_ = jnp.where(st <= 0, 1., jnp.where((exh_ > 0) & (st >= EXH_OFF), 0., exh_))
        extra = dict(hp=p.hp.at[0].set(hpn), b2=jnp.stack([jnp.where(blocking, b[B_BLK] + dt_, 0.), et, ap, ab, rg, st, exh_, kv[0], kv[2]])[None].astype(p.b2.dtype))
        noise = jnp.where(eating & live, state.clock, noise)
    new = p._replace(**extra, pos=p.pos.at[0].set(pos), vel=p.vel.at[0].set(jnp.stack([wish[0], vy, wish[2]])), yaw=p.yaw.at[0].set(yaw),
                     dead=p.dead | (hp <= 0), escaped=p.escaped | esc, loot_t=p.loot_t.at[0].set(lt),
                     sneak=p.sneak.at[0].set(moving & (gait == 1)), sprint=p.sprint.at[0].set(moving & (gait == 2)),
                     moving=p.moving.at[0].set(moving), swung=p.swung.at[0].set(swung), noise_t=p.noise_t.at[0].set(noise),
                     blocks=p.blocks.at[0].set(nblk), swing_cd=p.swing_cd.at[0].set(cd))
    out = _sel(live, (e2, new, m3), (e, p, m))     # the world edits above are already gated by `live`
    return state._replace(world=w2, echoes=out[0], players=out[1], metrics=out[2])
