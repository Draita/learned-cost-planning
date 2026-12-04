"""Cfg.director: the Java Territory pack director (core/.../echo/Territory.java + Arena.territoryStep + EchoBehaviour holds) as vectorised JAX game logic.

Java -> JAX mapping
  Territory.step every 100 ticks (territoryEvery)  -> tick(): the director FIRES when clock - Dir.last >= EVERY (100 game ticks = 10 env steps), end of env.step.
  Source.target (freshest player fact < 1200, hp)    -> observe(): freshest alive Echo seen_tick < CONTACT; Dir.tgt keeps the last one while a hunt runs.
  Source.members (living, hp01)                      -> healthy = alive & hp >= HEALTHY * e_health (Java: a wounded member stays home).
  HuntOrder{strategy gather/flank/press, rally, roles}-> Dir.on / Dir.act / Dir.part / Dir.spot[E,3]: per-Echo job spot (gather = ring round the player on the
                                                         pack side, press = stage 10 short, flank = +-90 degrees, retreat = nest).
  strike=false until the pack goes in                -> holders (Dir.on & ~strike & part & ~rel & alive) walk to their spot and DO NOT ask the policy (env.observe /
                                                        env._choose mask `need`, scripted move/w to Dir.spot). EchoBehaviour HOLDS = {gather, flank, guard, press}.
  re-sent with strike=true after GATHER_MAX (100)    -> scripted policy picks STRIKE once clock - t0 >= GATHER_MAX (exactly one director interval).
  EchoBehaviour.joinHunt (strike release)            -> on STRIKE: Dir.strike = True (holds drop) and, for every participant, hint_pos = target, hint_tick = clock, so the
                                                        Echo is "known" (cfg.contact_gate) and its planner has the director forecast (cfg.hint_mem). Echoes re-decide at once.
  onMe (player within PACK_NEAR 6) / attacked        -> Dir.rel (released holder, until the hunt ends): within ON_ME of the target, or its hp dropped.
  Hunt.expiry HUNT_TTL 3000, fail                    -> hunt ends at 3000 ticks, or deaths*2 >= participants: Dir.rec = clock + RECOVERY (1200), no new hunt meanwhile.
  win (player killed) / round end                    -> hunt cleared; recovery persists across rounds (the clock does).
Deviations (documented, not hidden): no Goap multiset / strikeCost / MoA advice (the scripted teacher plans gather -> strike only, the learned director may use
press/flank/retreat); meeting spot = best valid of the 8 ring candidates (Java scans 12 angles x {18, 26} with concealment); no `found` early strike; no guard role;
no REINFORCE / aggression gate (hunts start whenever a fresh fact, >= 2 healthy members and no recovery).

Omniscient director (user decision): with Cfg.director_omniscient (implied by director="nn") the target is the TRUE player place while alive (no sighting needed) and obs holds
true player rel. position + velocity (O_OMNI..), hp (O_THP is always the true hp). Hunters' own obs are unchanged.

Learned-director interface (director = "nn" later; scripted = BC teacher)
  (a) observe(s, cfg)            -> (obs f32[OD], mask bool[NA], aux)   fixed-size pack/territory features, indices O_*.
  (b) scripted(obs, mask)        -> action i32 in [0, NA): 0 idle, 1 retreat, 2 strike, 3 stage, 4 flank, 5..12 gather at (ring 18/26) x (bearing pack/+90/far/-90).
      NN_POLICY (module hook, None = scripted): fn(obs, mask, key) -> action; one decision per director tick (EVERY ticks).
  (c) apply(...)                 -> Dir + Echo-side effects (job spots, next_decide, strike release hints).
Everything is masked jnp.where over fixed shapes: jit-safe, vmaps over worlds, no cond on traced values."""
from typing import NamedTuple
import jax, jax.numpy as jnp
from . import consts as C, world as W

EVERY, GATHER_MAX, HUNT_TTL, RECOVERY = 100, 100, 3000, 1200      # Territory.GATHER_MAX / HUNT_TTL / RECOVERY, Arena.territoryEvery
CONTACT = 1200
HEALTHY, ON_ME, MIN_PACK = .3, 6., 2
RINGS = (18., 26.); STAGE = 10.
NF, FAIL_TTL, FAIL_NEAR, ANG = 4, 12000, 24., 12      # director_full: remembered defeat sites (AVOID_TTL, Territory.meet radius), meeting-spot angles
NA, NS = 13, 9                  # actions, candidate spots (8 gather + stage)
A_IDLE, A_RETREAT, A_STRIKE, A_STAGE, A_FLANK, A_GATHER = 0, 1, 2, 3, 4, 5      # gather = 5 + ring * 4 + bearing
PREF = (5, 9, 6, 8, 10, 12, 7, 11)                                              # scripted meeting-spot preference (pack side first, ring 18 first)
OD = 46
O_OMNI = 34      # true player (x, z) relative to the pack centroid /64, velocity x, z (blocks/tick*10); zeros unless omniscient
O_GEAR = 38      # omniscient gear block (8): blocks/64, arrows/quiver, golden apples/4, absorb/4, shield up, has bow, armour (1-dmg_taken), sword (player_damage/10); 0 if the JAX state lacks it
(O_ON, O_STRIKE, O_T, O_T100, O_REC, O_RECLEFT, O_HAS, O_AGE, O_ALIVE, O_HEALTHY, O_HP, O_PART, O_DEATHS, O_CEN, O_ESC, O_SPREAD, O_NEAR, O_N18, O_N6,
 O_TNEST, O_THP, O_LAST, O_REL, O_ATSPOT, O_VALID) = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25
NN_POLICY = None

def omni(cfg): return (bool(cfg.director_omniscient) and not cfg.director_full) or cfg.director == "nn"

class Dir(NamedTuple):
    last: jnp.ndarray   # i32[]    tick of the last director fire
    on: jnp.ndarray     # bool[]   a hunt is active
    strike: jnp.ndarray # bool[]   the pack goes in (holds dropped)
    t0: jnp.ndarray     # i32[]    hunt start tick
    act: jnp.ndarray    # i32[]    current command (action index)
    part: jnp.ndarray   # bool[E]  participants
    rel: jnp.ndarray    # bool[E]  holder released early (onMe / attacked)
    spot: jnp.ndarray   # f32[E,3] job spot
    tgt: jnp.ndarray    # f32[3]   hunt target (last fresh fact)
    rec: jnp.ndarray    # i32[]    recovery until
    hp: jnp.ndarray     # f32[E]   hp at the last tick (attacked detection)
    fpos: jnp.ndarray   # f32[NF,3] director_full: defeat sites
    funt: jnp.ndarray   # i32[NF]  defeat site expiry tick (-1 = free)
    fi: jnp.ndarray     # i32[]    next defeat slot
    hits: jnp.ndarray   # i32[]    hits on the player in this hunt (Territory.injured)
    dealt: jnp.ndarray  # f32[]    metrics.dealt at the last tick (hit detection)

def init(cfg):
    E = C.E
    return Dir(jnp.int32(-EVERY), jnp.array(False), jnp.array(False), jnp.int32(0), jnp.int32(0), jnp.zeros(E, bool), jnp.zeros(E, bool),
               jnp.zeros((E, 3), jnp.float32), jnp.zeros(3, jnp.float32), jnp.int32(-1), jnp.full(E, cfg.e_health, jnp.float32),
               jnp.zeros((NF, 3), jnp.float32), jnp.full(NF, -1, jnp.int32), jnp.int32(0), jnp.int32(0), jnp.float32(0))

def hold(s):
    """bool[E]: Echoes on a job (walk to Dir.spot, do not ask the policy)."""
    d = s.dir; h = d.on & ~d.strike & d.part & ~d.rel & s.echoes.alive
    if s.echoes.act_mode is not None: h = h & ~((s.echoes.act_mode == 2) | (s.echoes.act_mode == 3))     # Cfg.activity: a withdrawing / recovering Echo is not on a job (idle() comes first)
    return h

def _feet(w, cfg, x, z):
    i = jnp.clip(jnp.floor(x).astype(jnp.int32) - cfg.x0, 1, cfg.W - 2); k = jnp.clip(jnp.floor(z).astype(jnp.int32) - cfg.z0, 1, cfg.D - 2)
    return jnp.stack([i + cfg.x0 + .5, w.gh[i, k].astype(jnp.float32), k + cfg.z0 + .5])

def _ok(w, cfg, p):
    c = W.bcell(p); return W.standable(w, cfg, c[0], c[1], c[2])

def _unit(v):
    v = v.at[1].set(0.); return v / jnp.maximum(jnp.linalg.norm(v), 1e-6)

def _geom(s, cfg):
    """Fresh target + pack geometry: (has, tp, age, esc, cen, cand f32[NS,3], valid bool[NS])."""
    ec, d, clock = s.echoes, s.dir, s.clock
    ok = ec.alive & (ec.seen_tick >= 0) & (clock - ec.seen_tick < CONTACT) & jnp.isfinite(ec.seen_pos).all(-1)
    i = jnp.argmax(jnp.where(ok, ec.seen_tick, -2 ** 30)); has = ok.any()
    old = jnp.where(jnp.isfinite(d.tgt).all() & d.on, d.tgt, s.world.nest)
    tp = jnp.where(has, ec.seen_pos[i], old); age = jnp.where(has, clock - ec.seen_tick[i], CONTACT)
    if omni(cfg):    # the director cheats: the true player place is always a fresh fact while the player is in play
        live = ~(s.players.dead[0] | s.players.escaped[0]); tp = jnp.where(live, s.players.pos[0], tp); has = has | live; age = jnp.where(live, 0, age)
    n = jnp.maximum(ec.alive.sum(), 1); cen = (ec.pos * ec.alive[:, None]).sum(0) / n
    esc = _unit(tp - cen)
    rot = lambda v: jnp.stack([-v[2], 0., v[0]])
    dirs = jnp.stack([esc, rot(esc), -esc, -rot(esc)])
    pts = [tp - r * dirs[b] for r in RINGS for b in range(4)] + [tp - STAGE * esc]
    cand = jnp.stack([_feet(s.world, cfg, p[0], p[2]) for p in pts])
    valid = jax.vmap(lambda p: _ok(s.world, cfg, p))(cand)
    return has, tp, age, esc, cen, cand, valid

def dist_stage(pos, st): return jnp.linalg.norm((pos - st)[:, ::2], axis=-1)

def meet_spot(s, cfg, tp, healthy, cand):
    """Territory.meet: 12 angles x {18, 26} round the player, cost = mean walk of the healthy pack / 32 + .5 away from home + 1 per defeat site within 24; best valid
    (JAX asks for a standable spot, Java does not). Falls back to the pack-side ring-18 candidate."""
    ec, d = s.echoes, s.dir
    ang = jnp.arange(ANG) * 2 * jnp.pi / ANG
    ring = jnp.array([r for r in RINGS for _ in range(ANG)]); an = jnp.tile(ang, len(RINGS))
    pts = tp + jnp.stack([ring * jnp.cos(an), jnp.zeros_like(ring), ring * jnp.sin(an)], -1)
    pts = jax.vmap(lambda p: _feet(s.world, cfg, p[0], p[2]))(pts)
    ok = jax.vmap(lambda p: _ok(s.world, cfg, p))(pts)
    nh = jnp.maximum(healthy.sum(), 1)
    walk = jax.vmap(lambda p: (jnp.linalg.norm((ec.pos - p)[:, ::2], axis=-1) * healthy).sum() / nh)(pts) / 32.
    home = (jnp.linalg.norm((pts - s.world.nest)[:, ::2], axis=-1) > 48.) * .5
    fl = ((jnp.linalg.norm((pts[:, None] - d.fpos[None])[..., ::2], axis=-1) < FAIL_NEAR) & (d.funt > s.clock)[None]).sum(-1).astype(jnp.float32)
    cost = jnp.where(ok, walk + home + fl, 1e9); i = jnp.argmin(cost)
    return jnp.where(ok.any(), pts[i], cand[0])

def observe(s, cfg):
    """(a) obs f32[OD], mask bool[NA], aux (geometry for apply)."""
    ec, d, clock = s.echoes, s.dir, s.clock
    has, tp, age, esc, cen, cand, valid = _geom(s, cfg)
    healthy = ec.alive & (ec.hp >= HEALTHY * cfg.e_health)
    dh = jnp.linalg.norm((ec.pos - tp)[:, ::2], axis=-1); n = jnp.maximum(ec.alive.sum(), 1)
    spread = (jnp.linalg.norm((ec.pos - cen)[:, ::2], axis=-1) * ec.alive).sum() / n
    recov = d.rec > clock
    deaths = (d.part & ~ec.alive).sum()
    atspot = (d.part & ec.alive & (jnp.linalg.norm((ec.pos - d.spot)[:, ::2], axis=-1) < 4.)).sum()
    f = lambda x: jnp.asarray(x, jnp.float32)
    v = [f(d.on), f(d.strike), f(jnp.clip((clock - d.t0) / HUNT_TTL, 0, 1) * d.on), f(jnp.clip((clock - d.t0) / GATHER_MAX, 0, 3) / 3 * d.on), f(recov),
         f(jnp.clip((d.rec - clock) / RECOVERY, 0, 1)), f(has), f(jnp.clip(age / CONTACT, 0, 1)), f(ec.alive.sum() / C.E), f(healthy.sum() / C.E),
         (ec.hp / cfg.e_health * ec.alive).sum() / n, f(d.part.sum() / C.E), f(deaths / C.E), f(jnp.clip(jnp.linalg.norm((cen - tp)[::2]) / 64, 0, 1.5)),
         esc[0], esc[2], f(jnp.clip(spread / 32, 0, 2)), f(jnp.clip(jnp.where(healthy, dh, 1e3).min() / 64, 0, 2)), f((ec.alive & (dh < 18)).sum() / C.E),
         f((ec.alive & (dh < 6)).sum() / C.E), f(jnp.clip(jnp.linalg.norm((tp - s.world.nest)[::2]) / 64, 0, 2)), f(s.players.hp[0] / cfg.player_health),
         f(d.act / NA), f((d.rel & d.part).sum() / C.E), f(atspot / C.E)]
    ox = jnp.zeros(4, jnp.float32)
    if omni(cfg):
        pp, pv = s.players.pos[0], s.players.vel[0]; ox = jnp.stack([(pp[0] - cen[0]) / 64, (pp[2] - cen[2]) / 64, pv[0] * 10, pv[2] * 10]).astype(jnp.float32)
    gx = jnp.zeros(8, jnp.float32)
    if omni(cfg):
        P = s.players; z = jnp.float32(0); b = P.b2[0] if P.b2 is not None else None
        gx = jnp.stack([P.blocks[0] / 64., P.bow[0, 0] / max(cfg.bow_quiver, 1) if P.bow is not None else z, b[2] / 4. if b is not None else z,   
                        b[3] / 4. if b is not None else z, (b[0] > 0).astype(jnp.float32) if b is not None else z, jnp.float32(P.bow is not None),
                        jnp.float32(1 - cfg.dmg_taken), jnp.float32(cfg.player_damage / 10.)]).astype(jnp.float32)
    o = jnp.concatenate([jnp.stack(v), valid.astype(jnp.float32), ox, gx])
    mask = jnp.concatenate([jnp.array([True, True]), jnp.array([has | d.on]), valid[8:9], valid[1:2] & valid[3:4], valid[:8]])
    return o, mask, (has, tp, esc, cand, healthy)

def scripted(o, mask, cap=GATHER_MAX):
    """(b) The Territory teacher as a function of obs and mask only. No hunt: gather at the best meeting spot (pack side first); hunting: strike after GATHER_MAX,
    keep the order otherwise; recovery / no fact / short-handed: idle (keep striking while a strike runs)."""
    on, strike, t100 = o[O_ON] > .5, o[O_STRIKE] > .5, o[O_T100] * 3
    can = (o[O_REC] < .5) & (o[O_HAS] > .5) & (o[O_HEALTHY] * C.E + .5 >= MIN_PACK)
    new = jnp.int32(A_IDLE)
    for a in reversed(PREF): new = jnp.where(mask[a], a, new)
    last = jnp.round(o[O_LAST] * NA).astype(jnp.int32)
    ready = (o[O_ATSPOT] * 2 >= o[O_PART]) | (o[O_N6] > 0)      # Territory.drive: half in place (IN_PLACE 6) or a member on the player (`found`, ENGAGED 6)
    keep = jnp.where(strike | ready | (t100 >= cap / 100 - 1e-3), A_STRIKE, last)
    return jnp.where(on, keep, jnp.where(can, new, A_IDLE)).astype(jnp.int32)

def tick(s, cfg, kill, done, key=None):
    """(c) End of env.step (before new_round): game-rule hunt ends, attacked / onMe releases, director fire -> (State, info dict). kill/done: this step's flags."""
    d, ec, clock = s.dir, s.echoes, s.clock
    E = C.E; f = jnp.float32
    rel = d.rel | (ec.hp < d.hp)
    deaths = (d.part & ~ec.alive).sum(); npart = jnp.maximum(d.part.sum(), 1)
    ttl = d.on & (clock - d.t0 >= HUNT_TTL)
    hit = s.metrics.dealt > d.dealt
    hits = jnp.where(d.on, d.hits + hit.astype(jnp.int32), 0)
    if cfg.director_full:     # Territory.drive: a timeout is a defeat only when the pack engaged (a hit or a death); else the hunt just ends
        ttl = ttl & ((hits > 0) | (deaths > 0))
        idle_end = d.on & (clock - d.t0 >= HUNT_TTL) & ~ttl
    else: idle_end = jnp.array(False)
    fail = d.on & (ttl | (deaths * 2 >= npart))
    end = fail | idle_end | (d.on & kill) | done
    d = d._replace(on=d.on & ~end, strike=d.strike & ~end, part=d.part & ~end, rel=rel & ~end, rec=jnp.where(fail & ~done, clock + RECOVERY, d.rec), hp=ec.hp,
                   hits=hits * ~end, dealt=s.metrics.dealt)
    if cfg.director_full:     # Territory.result: a defeat remembers its place for AVOID_TTL
        nf = fail & ~done
        d = d._replace(fpos=jnp.where(nf, d.fpos.at[d.fi].set(d.tgt), d.fpos), funt=jnp.where(nf, d.funt.at[d.fi].set(clock + FAIL_TTL), d.funt), fi=jnp.where(nf, (d.fi + 1) % NF, d.fi))
    s = s._replace(dir=d)
    o, mask, (has, tp, esc, cand, healthy) = observe(s, cfg)
    onme = d.on & ~d.strike & (jnp.linalg.norm(ec.pos - d.tgt, axis=-1) < ON_ME)
    d = d._replace(rel=d.rel | onme)
    fire = (clock - d.last >= EVERY) & ~done
    pol = NN_POLICY
    if pol is None and cfg.director == "nn": from . import director_nn; pol = director_nn.default_policy()
    a = scripted(o, mask, cfg.director_gather) if pol is None else pol(o, mask, key)
    a_raw = a      # the policy's own (sampled) action, before the rule overrides below (director PPO stores this one)
    a = jnp.where(mask[jnp.clip(a, 0, NA - 1)], a, A_IDLE)
    a = jnp.where((d.rec > clock) & (a >= A_STRIKE), A_IDLE, a)
    a = jnp.where(~d.on & ~has & (a >= A_STRIKE), A_IDLE, a)
    slot = jnp.arange(E); ang = slot * 2 * jnp.pi / E
    off = 2. * jnp.stack([jnp.cos(ang), jnp.zeros(E), jnp.sin(ang)], -1)
    dist = jnp.linalg.norm((ec.pos - tp)[:, ::2], axis=-1); rank = jnp.argsort(jnp.argsort(jnp.where(healthy, dist, 1e6)))
    gat = cand[jnp.clip(a - A_GATHER, 0, 7)]
    if cfg.director_full: gat = meet_spot(s, cfg, tp, healthy, cand)
    base = jnp.select([a == A_RETREAT, a == A_STAGE, a == A_FLANK],
                      [jnp.broadcast_to(s.world.nest, (E, 3)), jnp.broadcast_to(cand[8], (E, 3)), jnp.where((rank % 2 == 0)[:, None], cand[1], cand[3])],
                      jnp.broadcast_to(gat, (E, 3)))
    if cfg.director_full:     # plan gather+press: the healthy member that fits the stage best (walk / 32 + 1.5 x hurt) waits there, the rest gather
        fit = jnp.where(healthy, dist_stage(ec.pos, cand[8]) / 32 + 1.5 * (1 - ec.hp / cfg.e_health), 1e9)
        press = (jnp.arange(E) == jnp.argmin(fit)) & (a >= A_GATHER) & (healthy.sum() > 1)
        base = jnp.where(press[:, None], cand[8], base)
    spot = base + off
    spot = jax.vmap(lambda p: _feet(s.world, cfg, p[0], p[2]))(spot)
    start = fire & ~d.on & (a >= A_RETREAT)
    job = fire & (a >= A_RETREAT)
    on = jnp.where(fire, a >= A_RETREAT, d.on)
    new_part = jnp.where(start, healthy, d.part) & ec.alive
    strike_now = fire & (a == A_STRIKE)
    regroup = job & ~strike_now
    d2 = Dir(last=jnp.where(fire, clock, d.last), on=on, strike=jnp.where(fire, a == A_STRIKE, d.strike), t0=jnp.where(start, clock, d.t0), act=jnp.where(fire, a, d.act),
             part=jnp.where(fire & (a == A_IDLE), jnp.zeros(E, bool), new_part), rel=jnp.where(start | regroup, jnp.zeros(E, bool), d.rel),
             spot=jnp.where(regroup, spot, d.spot), tgt=jnp.where(job & has, tp, jnp.where(start, tp, d.tgt)), rec=d.rec, hp=d.hp, fpos=d.fpos, funt=d.funt, fi=d.fi, hits=d.hits, dealt=d.dealt)
    chg = (fire & (job | d.on)) & d2.part | (fire & d.on & (a == A_IDLE)) & d.part            # these Echoes re-decide at once (new job / release / stand-down)
    wr = (ec.act_mode == 2) | (ec.act_mode == 3) if ec.act_mode is not None else jnp.zeros(E, bool)      # Cfg.activity: no re-decide / re-hint for Echoes out of the hunt (Java: the hint only matters to hunters)
    chg = chg & ~wr
    ec2 = ec._replace(next_decide=jnp.where(chg & ec.alive, jnp.minimum(ec.next_decide, clock), ec.next_decide))
    if cfg.hint_mem:        # EchoBehaviour.joinHunt: the strike target becomes every participant's hint
        rl = strike_now & (~d.strike if cfg.director_full else True) & d2.part & ec.alive & ~wr      # Territory re-hints nothing once the pack is in
        ec2 = ec2._replace(hint_pos=jnp.where(rl[:, None], d2.tgt, ec.hint_pos), hint_tick=jnp.where(rl, clock, ec.hint_tick))
        if cfg.replan_arrive:    # HuntBrain.hint: clears the plan unless committed (a strike in progress)
            stk = jnp.isin(ec.act_kind, jnp.array([C.K["attack"], C.K["chase"]])) | (ec.windup > 0)
            ec2 = ec2._replace(next_decide=jnp.where(rl & ~stk, jnp.minimum(ec2.next_decide, clock), ec2.next_decide))
    s = s._replace(dir=d2, echoes=ec2)
    info = dict(dir_obs=o, dir_mask=mask, dir_act=a, dir_raw=jnp.asarray(a_raw, jnp.int32), dir_fire=fire, dir_on=d2.on, dir_strike=d2.strike, dir_hold=hold(s))
    return s, info
