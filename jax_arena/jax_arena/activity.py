"""Cfg.activity: Java's Echo activity layer (core/.../echo/Activity.java Selector + EchoBehaviour.update/idle) as vectorised JAX game logic.

Java -> JAX mapping (constants copied exactly)
  Activity.Selector.update  -> update(): per Echo every sim tick, same branch order (attacked / striking / EXPLORE->HUNT at once / DWELL 200 / next-state table).
                               hurt = .45 - .30 support, healed = .9 - .35 support (support = min(1, hunting kin within SUPPORT_RANGE 16 / 2)), no BreakOff learner.
  attacked (now - hurt < 300), contact (newest own sight / hear / director hint / hit), known = now - contact < CONTACT 1200 and now - gave_up > CONTACT,
  safe = now - contact > SAFE 200, approved (stays until HUNT ends) from the Opportunity roll (window 200, chance = hunger * confidence + provoked - caution),
  outmatched (>= JUDGE 3 team deaths and fewer kin within HEARING 48 than deaths) vetoes a new approval unless hit in the last CONTACT ticks.
  CHASE_MAX 128 from home (the nest): a non-attacked HUNT Echo gives up -> EXPLORE, known is false for CONTACT ticks.
  idle() heal: out of HUNT, recovering or unhurt for SAFE ticks: + e_health / REGEN (1200) per game tick.
Not ported (documented deviations): Pressure budget (withdrawOrdered stays False; the cap / quiet-window logic lives in Cfg.pressure_caps), BreakOff learner, forced/peaceful,
territory holds (the director's holds already skip policy), aggression drive (provoked uses the .2 base), cutoff / regroup asks.
Gating: only HUNT Echoes are asked the hunter policy (env.observe `need`, so PPO masks withdrawn steps); WITHDRAW runs a scripted 16-block run away from the clue (pulled to the
pack, PACK_PULL .7), RECOVER freezes, EXPLORE patrols (all in env._choose). A mode change ends the running action at once (Java: steps = [], walking = null)."""
import jax, jax.numpy as jnp
from . import consts as C

EXPLORE, HUNT, WITHDRAW, RECOVER = 0, 1, 2, 3
CONTACT, SAFE, REGEN, ATTACKED = 1200, 200, 1200, 300        # EchoBehaviour.CONTACT / SAFE / REGEN, attacked = now - hurt < 300
DWELL, HURT0, HEALED0 = 200, .45, .9                           # Activity.Selector.DWELL, Signals.hurt() / healed() with support
HURT_SUP, HEALED_SUP = .30, .35
SUPPORT_RANGE, HEARING, CHASE_MAX, PACK_PULL = 16., 48., 128., .7
JUDGE, HUNGRY, WINDOW = 3, 6000, 200                           # Activity.JUDGE, EchoBehaviour.HUNGRY, Opportunity window (base 1)
CAUTION, BASE_PROV, HURT_PROV = .1, .2, .3                     # armed player, aggression drive < INTRUDED/2, hit within CONTACT
NEVER = -2 ** 28                                               # Long.MIN_VALUE / 4
_ST = jnp.array([C.K["attack"], C.K["chase"]])

def fields(cfg, E, f):
    """Echoes fields for Cfg.activity (env._fresh): mode, since, hurt, gave_up, last_hunt, roll_until, roll_yes, approved."""
    z = lambda v, d=jnp.int32: jnp.full((E,), v, d)
    return dict(act_mode=z(EXPLORE), act_since=z(NEVER), hurt_tick=z(NEVER), gave_up=z(NEVER), last_hunt=z(0), roll_until=z(-1), roll_yes=z(False, bool), approved=z(False, bool))

def _flat(a, b): return jnp.hypot(a[..., 0] - b[..., 0], a[..., 2] - b[..., 2])

def contact(ec, cfg):
    """i32[E] tick of the newest clue: own sight / hearing, the director hint, a hit (Java `contact`); NEVER when none."""
    c = jnp.where((ec.seen_tick >= 0) & jnp.isfinite(ec.seen_pos).all(-1), ec.seen_tick, NEVER)
    c = jnp.maximum(c, jnp.where((ec.heard_tick >= 0) & jnp.isfinite(ec.heard_pos).all(-1), ec.heard_tick, NEVER))
    if ec.hint_tick is not None: c = jnp.maximum(c, jnp.where(ec.hint_tick >= 0, ec.hint_tick, NEVER))
    return jnp.maximum(c, ec.hurt_tick)

def known(ec, now, cfg):
    return (now - contact(ec, cfg) < CONTACT) & (now - ec.gave_up > CONTACT)

def mode_is(ec, m):
    """bool[E]: Echo is in activity m (all False when the flag is off, Echoes.act_mode is None)."""
    return ec.act_mode == m

def withdrawing(ec):
    """bool[E] WITHDRAW or RECOVER (the director skips these; scripted body control)."""
    return (ec.act_mode == WITHDRAW) | (ec.act_mode == RECOVER)

def update(s, cfg, hp0, key):
    """One tick of the Selector for every Echo (call after perception.sense, before echo_exec.tick). hp0 = Echo hp at the start of the tick (hit detection)."""
    ec, now, E = s.echoes, s.clock, C.E
    alive = ec.alive & (ec.hp > 0); ids = jnp.arange(E)
    hit = alive & (ec.hp < hp0)
    ec = ec._replace(hurt_tick=jnp.where(hit, now, ec.hurt_tick))
    attacked = now - ec.hurt_tick < ATTACKED
    kn = known(ec, now, cfg)
    health = ec.hp / cfg.e_health
    # outmatched: team deaths this round vs kin within earshot (self included)
    d = _flat(ec.pos[:, None], ec.pos[None]); oth = alive[None] & (ids[:, None] != ids[None])
    kin = ((d <= HEARING) & oth).sum(-1)
    fallen = s.metrics.echo_deaths
    outm = (fallen >= JUDGE) & (1 + kin < fallen)
    # opportunity roll (window 200), the chance of Motive.chance with base 1, budget 1
    hunger = jnp.maximum(.5, jnp.clip((now - ec.last_hunt) / float(HUNGRY), 0, 1))
    hurt_rec = now - ec.hurt_tick < CONTACT
    chance = jnp.clip(hunger * health + BASE_PROV + jnp.where(hurt_rec, HURT_PROV, 0.) - CAUTION, 0, 1)
    want = kn & ~ec.approved & ~(outm & ~hurt_rec)
    redraw = want & (now >= ec.roll_until)
    v = jax.random.uniform(key, (E,))
    ryes = jnp.where(redraw, v < chance, ec.roll_yes)
    approved = jnp.where(kn, ec.approved | (want & ryes), False)
    ec = ec._replace(roll_until=jnp.where(redraw, now + WINDOW, ec.roll_until), roll_yes=ryes)
    # support = hunting kin within 16 (counted from the modes at the start of this tick)
    hnt = alive & (ec.act_mode == HUNT)
    support = jnp.minimum(1., (((d <= SUPPORT_RANGE) & hnt[None] & (ids[:, None] != ids[None])).sum(-1)) / 2.)
    hurt_thr, healed_thr = HURT0 - HURT_SUP * support, HEALED0 - HEALED_SUP * support
    safe = now - contact(ec, cfg) > SAFE
    striking = jnp.isin(ec.act_kind, _ST)
    cur = ec.act_mode
    # Selector.update, branch order as Java
    dwelled = now - ec.act_since >= DWELL
    nxt = jnp.where(cur == WITHDRAW, jnp.where(~safe, WITHDRAW, jnp.where(health < healed_thr, RECOVER, EXPLORE)),
          jnp.where((cur == RECOVER) & (health < healed_thr), jnp.where(safe, RECOVER, WITHDRAW),
          jnp.where(health < hurt_thr, WITHDRAW, jnp.where(approved, HUNT, EXPLORE))))
    by_dwell = jnp.where(dwelled, nxt, cur)
    at_once = (cur == EXPLORE) & approved & (health >= hurt_thr)
    mode = jnp.where(attacked, jnp.where(health < hurt_thr, WITHDRAW, HUNT),
           jnp.where(striking & (cur == HUNT), cur, jnp.where(at_once, HUNT, by_dwell)))
    # CHASE_MAX give-up
    far = _flat(ec.pos, s.world.nest[None]) > CHASE_MAX
    give = (mode == HUNT) & ~attacked & far
    mode = jnp.where(give, EXPLORE, mode)
    approved = jnp.where(give, False, approved)
    left = (cur == HUNT) & (mode != HUNT)
    approved = jnp.where(left, False, approved)
    changed = (mode != cur) & alive
    # idle() heal: not hunting, and recovering or unhurt for SAFE ticks
    heal = alive & (mode != HUNT) & ((mode == RECOVER) | (now - ec.hurt_tick >= SAFE)) & (ec.hp < cfg.e_health)
    hp = jnp.where(heal, jnp.minimum(cfg.e_health, ec.hp + cfg.dt * cfg.e_health / REGEN), ec.hp)
    ec = ec._replace(act_mode=mode, act_since=jnp.where(changed, now, ec.act_since), approved=approved, gave_up=jnp.where(give, now, ec.gave_up),
                     last_hunt=jnp.where(left, now, ec.last_hunt), hp=hp,
                     act_kind=jnp.where(changed, -1, ec.act_kind), next_decide=jnp.where(changed, jnp.minimum(ec.next_decide, now), ec.next_decide))
    return s._replace(echoes=ec)

def withdraw_target(s, cfg, e, w_feet):
    """EchoBehaviour.idle WITHDRAW: of 8 headings 16 blocks out, the one farthest from the threat (last clue) and pulled toward the pack (PACK_PULL), an unseen attacker rotates
    the headings with now / 40 and prefers the first. `w_feet(x, z)` snaps to the walk floor."""
    ec, now = s.echoes, s.clock
    pos = ec.pos[e]
    thr = jnp.where(jnp.isfinite(ec.seen_pos[e]).all(), ec.seen_pos[e], ec.heard_pos[e])
    has_t = jnp.isfinite(thr).all()
    oth = ec.alive & (jnp.arange(C.E) != e) & (_flat(ec.pos, pos[None]) <= HEARING)
    pack = (ec.pos * oth[:, None]).sum(0) / jnp.maximum(oth.sum(), 1); has_p = oth.any()
    i = jnp.arange(8)
    a = (i + jnp.where(has_t, 0, now // 40)) * jnp.pi / 4
    v = pos[None] + 16. * jnp.stack([jnp.cos(a), jnp.zeros(8), jnp.sin(a)], -1)
    score = jnp.where(has_t, _flat(v, thr[None]), 0.) - jnp.where(has_p, PACK_PULL * _flat(v, pack[None]), 0.) - jnp.where(~has_t & ~has_p, i, 0)
    to = v[jnp.argmax(score)]
    return w_feet(to[0], to[2])
