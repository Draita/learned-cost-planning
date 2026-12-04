"""Echo memory + exact planner inputs + Territory/Pressure caps (docs/jax-java-gap.md "memory inputs"). Every part is behind its own Cfg flag
(default False = bit-identical): `echo_memory`, `exact_inputs`, `pressure_caps` (and `mem_deaths`, default True: with echo_memory the team death count
is kept; False mimics the freeze yardstick, where Java's MoaCost is not writable and side_deaths stays 0).

State.mem (one per world, persists over auto-reset rounds like the Java Arena's shared MoaCost / per-Echo Memory; per-round fields reset in round_reset):

  Ctx field / what            Java source                                                         JAX here
  side_deaths                 MoaCost.deaths(player, side) = min(2, max(0, deaths - floor(hurt/8)))   Mem.sd (team, an Echo that dies to the player adds one on the side of
                              death(): attackSide (side at the start of its last strike) else side()   its strike start / last sighting; Memory.side: look.dot > .5 front, < -.5 behind);
                              hurt(): team damage to the player; a kill clears deaths + hurt           Mem.hurt (+ damage dealt, cleared on a player kill)
  habit                       HuntPlanner.terrain: one sample / 20 ticks per player (perch >= 2, wet,   Mem.habit[E, 4] sampled at an Echo's decision (need & known) with the same
                              escOpen <= .125) as EWMA .05, hurt *= .99 per sample; hurtBy: += .2(1-h)  terrain (cands.terrain) of the believed prey place; kept over rounds per Echo
  stall                       HuntBrain.stall = now - max(huntStart, lastOwnHit, lastAllyHit), s        = max over the team (every alive Echo hears every hit: landed / allyLanded, rocks too);
                                                                                                        huntStart = first step the Echo knows the prey this round
  may_strike                  HuntBrain strike = provoked || !holdFire; holdFire = !attacked &&         attacked = hit by the player < 300 ticks ago; cleared = near (< 48 of the threat) [and, with
                              (!cleared || hesitate); hesitate = urge < .6 (1 - min(1, with/2)),        pressure_caps, a counted hunter after the warning lead]; urge = bravery (per Echo .15-.5)
                              urge = bravery * min(1.5, aggression) hp + (now - nearSince) / 400       * min(1.5, 1 + 1.43 intrusion) * hp + wait / 400; with = hunting kin within 8 of the threat
  stared                      HuntBrain watchedNow = onScreen (any Exposure.shown sample inside the     the 9 samples (heights .15/.5/.9 of 2.9, columns +-.4), 55 deg cone + clear ray, AND the Echo
                              player's 55 deg cone and clear) && has a Seen this tick                   has a current sighting (was: eye/mid-body angle and one ray)
  pack                        creature.pack(huntingNear(threat, ENGAGE=8) / 2) over REMEMBERED kin      hunting (own clue < CONTACT [and a counted hunter]) mates this Echo knows (mate_known), flat
                                                                                                        dist <= 8 of the threat (was: every alive Echo)
  chase_held                  Claims.holder(prey, "chase") != me; the claim (cost = dist to prey,       Mem.claim_cost/_until set every 20 ticks by a hunting Echo that sees the prey, expiry +200;
                              expiry +200) is sent every SAY=20 ticks by a hunting Echo that sees      an Echo sees the claims of itself + known mates; the cheapest live one holds
  hunt_on / cleared           Pressure.request / mayStrike / zone / cap / quiet / danger / warn / release  `pressure_caps`: the Echo only hunts as a counted hunter: z = (flat(threat, nest) - R) / R (min 0
                                                                                                        when hit < 1200 ticks ago: licence), z > 1 no hunt, border cap max(1, round(per (1-z))) with per =
                                                                                                        2 + round(4 danger) (<= 6), world cap 6, quiet window 2400 after the last hunter left (shrinks with z),
                                                                                                        warning lead 20 ticks. Skipped: recovery grace, opportunity roll, orders / colony licence.
Per-step granularity: events are read once per env step (decide_every game ticks), so hit / claim ticks are accurate to half a step."""
import types
import jax, jax.numpy as jnp
from typing import NamedTuple
from . import consts as C, world as W, cands

CONTACT, NEVER = 1200, -2 ** 30
ATTACKED, NEAR_ASK, WARN_LEAD = 300, 48., 20
ALONE_COST, URGE_TICKS, WITH_R, ENGAGE = .6, 400., 8., 8.
HABIT_RATE, MAX_DEATHS, HURT_PER_DEATH = .05, 2, 8.
LIM_PER, LIM_WORLD, QUIET, DANGER_EXTRA, DANGER_FADE, ARMED = 2, 6, 2400, 4, 2400, .2
CLAIM_EVERY, CLAIM_TTL = 20, 200
BODY_W, ENT_H, SAMPLE_H = .8, 2.9, (.15, .5, .9)
_STRIKE = jnp.array([C.K["attack"], C.K["chase"]])

def on(cfg): return bool(cfg.echo_memory or cfg.exact_inputs or cfg.pressure_caps)

class Mem(NamedTuple):
    sd: jnp.ndarray          # i32[3]   team deaths against the player by side (front, side, behind)
    hurt: jnp.ndarray        # f32[]    team damage dealt to the player since the last kill (MoaCost.hurt)
    habit: jnp.ndarray       # f32[E, 4] perch, wet, shelter, hurt (NaN = never sampled; hurt starts 0)
    habit_t: jnp.ndarray     # i32[E]   tick of the last habit sample
    brave: jnp.ndarray       # f32[E]   EchoBehaviour.bravery .15 + .35 u (fixed per Echo)
    danger: jnp.ndarray      # f32[]    Pressure danger of the player (fades over 2400 ticks)
    danger_t: jnp.ndarray    # i32[]
    # ---- per round (round_reset) ----
    atk_side: jnp.ndarray    # i32[E]   side at the start of the Echo's last strike (-1 none)
    atk_on: jnp.ndarray      # bool[E]  was striking at the last step
    hunt_start: jnp.ndarray  # i32[E]   first tick the Echo knew the prey (NEVER none) = HuntBrain.huntStart
    last_hit: jnp.ndarray    # i32[]    tick the team last hurt the player
    hurt_t: jnp.ndarray      # i32[E]   tick the player last hurt this Echo
    near_since: jnp.ndarray  # i32[E]   EchoBehaviour.nearSince (NEVER none)
    claim_cost: jnp.ndarray  # f32[E]
    claim_until: jnp.ndarray # i32[E]
    hunters: jnp.ndarray     # bool[E]  Pressure.hunters (pressure_caps)
    warned: jnp.ndarray      # i32[]    Pressure warnedAt (-1 none)
    quiet: jnp.ndarray       # i32[]    Pressure quietUntil
    cleared: jnp.ndarray     # bool[E]  EchoBehaviour.cleared

def _round_fields(cfg):
    f = jnp.zeros(()).dtype; E = C.E; i = lambda v: jnp.full((E,), v, jnp.int32)
    return dict(atk_side=i(-1), atk_on=jnp.zeros(E, bool), hunt_start=i(NEVER), last_hit=jnp.int32(NEVER), hurt_t=i(NEVER), near_since=i(NEVER),
                claim_cost=jnp.full(E, jnp.inf, f), claim_until=i(NEVER), hunters=jnp.zeros(E, bool), warned=jnp.int32(-1), quiet=jnp.int32(0), cleared=jnp.zeros(E, bool))

def init(cfg, key):
    f = jnp.zeros(()).dtype; E = C.E
    habit = jnp.full((E, 4), jnp.nan, f).at[:, 3].set(0.)
    brave = .15 + .35 * jax.random.uniform(key, (E,), f)
    return Mem(sd=jnp.zeros(3, jnp.int32), hurt=jnp.zeros((), f), habit=habit, habit_t=jnp.full(E, NEVER, jnp.int32), brave=brave,
               danger=jnp.zeros((), f), danger_t=jnp.int32(NEVER), **_round_fields(cfg))

def round_reset(M, cfg, do):
    """New round where `do`: the per-round fields start over; deaths, hurt, habits, danger, bravery stay (they live as long as the Java learners / Memory)."""
    new = _round_fields(cfg)
    return M._replace(**{k: jnp.where(do, v, getattr(M, k)) for k, v in new.items()})

def _norm(v):
    l = jnp.sqrt(jnp.sum(v * v, -1, keepdims=True))
    return jnp.where(l < 1e-9, 0., v / jnp.where(l < 1e-9, 1., l))

def _side(eye, look, at, ok):
    """Memory.side(eye, look, at): 0 front (look.dot > .5), 2 behind (< -.5), else 1 (also at the eye); no sighting = front (HuntBrain.side())."""
    d = at - eye; ln = jnp.sqrt((d * d).sum(-1))
    c = (_norm(look) * _norm(d)).sum(-1)
    s = jnp.where(ln < 1e-6, 1, jnp.where(c > .5, 0, jnp.where(c < -.5, 2, 1)))
    return jnp.where(ok, s, 0).astype(jnp.int32)

def known_now(st, cfg):
    """bool[E]: the Echo has a recent clue about the player (the _choose rule: own seen_pos, [contact_gate] younger than CONTACT)."""
    ec = st.echoes; k = jnp.isfinite(ec.seen_pos).all(-1) & (ec.seen_tick >= 0)
    if cfg.contact_gate: k = k & (st.clock - jnp.maximum(ec.seen_tick, ec.heard_tick) < CONTACT)
    return k & ec.alive

def _terr(w, cfg, pos, prey):
    nan = jnp.asarray(jnp.nan, pos.dtype)
    ns = types.SimpleNamespace(here=pos, prey=prey, no_route=jnp.full(3, nan), m_n=jnp.int32(0), m_tgt=jnp.full((C.MATES, 3), nan),
                               m_pos=jnp.zeros((C.MATES, 3), pos.dtype), dig_breach=jnp.full(4, nan))
    t = cands.terrain(w, cfg, ns)
    return t.perch, t.wet, t.esc_open

def _flat(a, b): return jnp.sqrt((a[..., 0] - b[..., 0]) ** 2 + (a[..., 2] - b[..., 2]) ** 2)
def _d3(a, b): return jnp.sqrt(((a - b) ** 2).sum(-1))

def _pressure(M, s, cfg, k1, hurt_t, hp):
    """Pressure for the Echoes with a clue: release, request in Echo order, warn, danger. -> (hunters, warned, quiet, danger, danger_t, near)."""
    ec = s.echoes; now = s.clock; E = C.E; f = ec.pos.dtype
    near = k1 & (_d3(ec.seen_pos, ec.pos) < NEAR_ASK)
    H = M.hunters & k1
    left = M.hunters.any() & ~H.any()                                         # the last hunter left: warning reset, quiet window starts
    quiet = jnp.where(left, now + QUIET, M.quiet); warned = jnp.where(left, -1, M.warned)
    fallen = jnp.clip(M.sd - jnp.floor(M.hurt / HURT_PER_DEATH).astype(jnp.int32), 0, MAX_DEATHS).sum()
    dang = M.danger * jnp.maximum(0., 1. - (now - M.danger_t) / DANGER_FADE)
    per = jnp.minimum(LIM_WORLD, LIM_PER + jnp.floor(DANGER_EXTRA * dang + .5)).astype(f)
    z = (_flat(ec.seen_pos, s.world.nest) - cfg.territory) / cfg.territory
    z = jnp.where((now - hurt_t) < CONTACT, jnp.minimum(z, 0.), z)            # licence: provoked = core
    cap = jnp.where(z <= 0, 1e9, jnp.where(z > 1, 0., jnp.maximum(1., jnp.floor(per * (1 - z) + .5))))
    qend = jnp.where(z <= 0, 0, quiet - jnp.floor(QUIET * (1 - jnp.minimum(1., z))).astype(jnp.int32))
    for e in range(E):
        n = H.sum()
        ok = (now >= qend[e]) & ~(z[e] > 1) & (n < cap[e]) & ((z[e] <= 0) | (n < LIM_WORLD))
        H = H.at[e].set(H[e] | (k1[e] & ~H[e] & ok))
    warned = jnp.where((warned < 0) & (H & near).any(), now, warned)
    d = jnp.minimum(1., .15 * fallen + jnp.where(k1, ARMED, 0.) + jnp.where((now - hurt_t) < CONTACT, .4 * (1 - hp / cfg.e_health), 0.))
    dmax = jnp.max(jnp.where(k1, d, 0.))
    up = k1.any() & (dmax >= dang)
    return H, warned.astype(jnp.int32), quiet.astype(jnp.int32), jnp.where(up, jnp.minimum(1., dmax), M.danger).astype(f), jnp.where(up, now, M.danger_t), near

def update(pre, s, cfg, need):
    """After the ticks of one env step (before new_round). pre = the State after _choose (start of the step), s = after the ticks. -> s with mem updated."""
    M = s.mem; ep, ee = pre.echoes, s.echoes; f = ee.pos.dtype; i32 = jnp.int32
    now, t0 = s.clock, pre.clock; mid = (now - cfg.decide_every // 2).astype(i32)
    a0 = ep.alive; k0 = known_now(pre, cfg); k1 = known_now(s, cfg)
    hit = a0 & (ee.hp < ep.hp)                                                 # hurt by the player (his melee / arrows are the only damage)
    died = a0 & ~ee.alive
    dd = s.metrics.dealt - pre.metrics.dealt                                   # damage the pack dealt to the player this step (melee + rocks)
    kill = s.players.dead[0] & ~pre.players.dead[0]
    hurt_t = jnp.where(hit, mid, M.hurt_t); last_hit = jnp.where(dd > 0, mid, M.last_hit).astype(i32)
    hunt_start = jnp.where(k0 & (M.hunt_start <= NEVER), t0, M.hunt_start).astype(i32)
    up = jnp.array([0., 1.62, 0.], f)
    att = a0 & jnp.isin(ep.act_kind, _STRIKE)
    atk_side = jnp.where(att & ~M.atk_on, _side(ep.seen_pos + up, ep.seen_look, ep.pos, k0), M.atk_side)
    mt = dict(hurt_t=hurt_t, last_hit=last_hit, hunt_start=hunt_start, atk_on=att)
    if cfg.echo_memory:
        dside = jnp.where(atk_side >= 0, atk_side, _side(ee.seen_pos + up, ee.seen_look, ee.pos, jnp.isfinite(ee.seen_pos).all(-1)))
        sd = M.sd + (jax.nn.one_hot(dside, 3, dtype=i32) * died[:, None]).sum(0).astype(i32) if cfg.mem_deaths else M.sd
        mt.update(sd=jnp.where(kill, 0, sd).astype(i32), hurt=jnp.where(kill, 0., M.hurt + dd).astype(f))
        due = need & k0 & (t0 - M.habit_t >= 20)
        perch, wet, esc = jax.vmap(lambda p, q: _terr(s.world, cfg, p, q))(ep.pos, jnp.where(k0[:, None], ep.seen_pos, jnp.nan))
        v = jnp.stack([perch >= 2, wet > 0, esc <= .125], -1).astype(f)
        h = M.habit; nh = jnp.where(jnp.isnan(h[:, :3]), v, h[:, :3] + HABIT_RATE * (v - h[:, :3]))
        h = jnp.where(due[:, None], jnp.concatenate([nh, (h[:, 3] * .99)[:, None]], -1), h)
        h = h.at[:, 3].set(jnp.where(hit & ee.alive, h[:, 3] + .2 * (1 - h[:, 3]), h[:, 3]))
        mt.update(habit=h.astype(f), habit_t=jnp.where(due, t0, M.habit_t).astype(i32))
    hp = ee.hp
    if cfg.pressure_caps:
        H, warned, quiet, danger, danger_t, near = _pressure(M._replace(**mt), s, cfg, k1, hurt_t, hp)
        mt.update(hunters=H, warned=warned, quiet=quiet, danger=danger, danger_t=danger_t)
        cleared = H & (warned >= 0) & (now - warned >= WARN_LEAD) & near
        hunting = H
    else:
        near = k1 & (_d3(ee.seen_pos, ee.pos) < NEAR_ASK); cleared = near; hunting = k1
    attacked = (now - hurt_t) < ATTACKED
    cond = hunting & cleared & ~attacked
    mt.update(cleared=cleared, near_since=jnp.where(cond, jnp.where(M.near_since <= NEVER, now, M.near_since), NEVER).astype(i32))
    # chase claims: a hunting Echo that sees the prey re-claims every CLAIM_EVERY ticks (cost = distance), the owner's death releases it
    fire = ((-t0) % CLAIM_EVERY) < cfg.decide_every
    sees = k0 & ep.seen_direct & ((t0 - ep.seen_tick) < cfg.perceive_every) & (M.hunters if cfg.pressure_caps else True)
    cl_on = fire & sees
    mt.update(claim_cost=jnp.where(cl_on, _d3(ep.seen_pos, ep.pos), M.claim_cost).astype(f),
              claim_until=jnp.where(died, NEVER, jnp.where(cl_on, t0 + CLAIM_TTL, M.claim_until)).astype(i32),
              atk_side=jnp.where(died, -1, atk_side).astype(i32))
    return s._replace(mem=M._replace(**mt))

def _stared(w, cfg, pos, pe, plook):
    """Exposure.shown(..., look, cos(screenHalfAngle)) > 0: one of the 3 x 3 body samples is clear of the player's eye and inside his view cone."""
    f = pos.dtype; ray = pos - pe
    side = _norm(jnp.stack([-ray[2], jnp.zeros((), f), ray[0]])) * (BODY_W / 2)
    hs = jnp.array(SAMPLE_H, f) * ENT_H
    ups = jnp.stack([jnp.zeros(3, f), hs, jnp.zeros(3, f)], -1)                 # [3, xyz]
    pts = (pos[None, None] + ups[:, None, :] + side[None, None] * jnp.array([-1., 0., 1.], f)[None, :, None]).reshape(9, 3)
    cone = (_norm(plook) * _norm(pts - pe)).sum(-1) >= jnp.cos(jnp.radians(cfg.screen_half_angle))
    clr = jax.vmap(lambda q: W.clear(w, cfg, pe, q))(pts)
    return (cone & clr).any()

def apply(ctx, st, cfg, e, known, spos, pos, hp, s_now, intrusion, dpm, pe, plook):
    """Ctx with the flagged exact inputs substituted (spots.planner_ctx calls it last; every argument is already computed there)."""
    M = st.mem; E_ = st.echoes; now = st.clock; f = pos.dtype; nan = jnp.asarray(jnp.nan, f); out = {}
    if cfg.echo_memory:
        credit = jnp.floor(M.hurt / HURT_PER_DEATH).astype(jnp.int32)
        out["side_deaths"] = jnp.clip(M.sd - credit, 0, MAX_DEATHS).astype(f)
        out["habit"] = jnp.where(known, M.habit[e], jnp.full(4, jnp.nan, f))
    hunting = known_now(st, cfg) & (M.hunters if cfg.pressure_caps else True)       # bool[E]
    if cfg.pressure_caps: out["hunt_on"] = ctx.hunt_on & M.hunters[e]
    if cfg.exact_inputs:
        oth = E_.alive & (jnp.arange(C.E) != e)
        kin = (oth & hunting & E_.mate_known[e] & (dpm <= ENGAGE)).sum()
        hs = jnp.where(M.hunt_start[e] <= NEVER, now, M.hunt_start[e])
        out["stall"] = (jnp.maximum(0, now - jnp.maximum(hs, M.last_hit)) / 20.).astype(f)
        out["pack"] = jnp.where(known, jnp.minimum(1., kin / 2.), nan).astype(f)
        live = (M.claim_until > now) & E_.alive & ((jnp.arange(C.E) == e) | E_.mate_known[e])
        c = jnp.where(live, M.claim_cost, jnp.inf)
        out["chase_held"] = jnp.where(known & (c.min() < jnp.inf) & (jnp.argmin(c) != e), 1., 0.).astype(f)
        attacked = (now - M.hurt_t[e]) < ATTACKED
        am = jnp.minimum(1.5, 1. + 1.43 * intrusion)
        urge = M.brave[e] * am * (hp / cfg.e_health) + (now - M.near_since[e]) / URGE_TICKS
        hesitate = (M.near_since[e] > NEVER) & (urge < ALONE_COST * (1 - jnp.minimum(1., kin / 2.)))
        out["may_strike"] = known & (attacked | (M.cleared[e] & ~hesitate))
        stared = s_now & _stared(st.world, cfg, pos, pe, plook)
        out["hunt"] = ctx.hunt.at[3].set(stared.astype(f))
    return ctx._replace(**out) if out else ctx
