"""Echo execution (spec 4.9): approximate body/action execution of the chosen candidate. Pure, jittable, single world, dtype-agnostic.
start() latches the chosen candidate; tick() runs all E bodies one tick (fori over E, sequential so shared-world block work is consistent),
then the rocks. Timings follow Java: strike windup/recovery (Arena/Echo), rock windup + ROCK_FLIGHT + cooldown (HuntBrain), step durations
(HuntBrain: STRIKE 60, OPEN_TIMEOUT 400). Exactness of motion is not a goal; behaviour timing is."""
import importlib
import jax, jax.numpy as jnp
from . import consts as C, world as W, calib as CAL

K = C.K
BIG = 2 ** 30
REPLAN, NEWSIGHT = 40, 100                   # HuntBrain replan interval (ticks) / gap without a sighting that makes the next one "new"
STUCK = 20                                   # Cfg.replan_arrive: ticks of no progress that count as HuntBrain 'failed'
LOST_CHASE = 200                             # HuntBrain.LOST_CHASE
STRIKE_MAX, ROCK_FLIGHT, OPEN_TIMEOUT, MOVE_MAX, HOLD, WATCH = 60, 20, 400, 600, 100, 40   # HuntBrain.STRIKE / ROCK_FLIGHT / OPEN_TIMEOUT; hold caps are ours
SLACK, EYE, CLIMB_V, REACH_BRK, G, DRAG = .5, 1.62, .16, 4.5, .08, .98                  # hitReachSlack, eye height, pillar speed/tick, brain reach+1.5, Phys gravity/drag
_ids = lambda *n: jnp.array([K[x] for x in n])
_WALKX = _ids("toward_mate", "flank")          # Cfg.mate_actions kinds that walk (hold stands still: no gait)
_MV, _ST, _HOLD = _ids("move/q", "move/w", "move/r", "toward_mate", "flank"), _ids("attack", "chase"), _ids("wait", "freeze", "ambush", "shadow", "follow")
_SIGAD, _SIG, _RUN = _ids("signalA", "signalB", "signalC", "signalD"), _ids("signalA", "signalB", "signalC", "signalD", "signalE", "signalF"), _ids("move/r", "feint", "attack", "chase", "break", "climb")
DIAG = None                                  # scripts/rock_diag.py: optional (state, r, ok, metrics, melee_dmg) -> metrics counter hook, python-level (None = no cost)
_late = lambda n: importlib.import_module("." + n, __package__)
_flat = lambda a, b: jnp.hypot(a[0] - b[0], a[2] - b[2])
_cell = lambda p: jnp.floor(p).astype(jnp.int32)

def _solid(w, cfg, p, dy=0):
    c = _cell(p.at[1].add(1e-3))
    return W.solid(w, cfg, c[0], c[1] + dy, c[2])

def _blocked(w, cfg, p):                  # Nav.walkable(3): any of the 3 body cells solid
    return _solid(w, cfg, p, 0) | _solid(w, cfg, p, 1) | _solid(w, cfg, p, 2)

def _ground(w, cfg, p):                   # standing: solid below and feet flush with the cell top
    return _solid(w, cfg, p, -1) & (p[1] - jnp.floor(p[1] + 1e-3) < 2e-3)

def _phys(w, cfg, p, vy, wish, climb):
    """Axis-separate horizontal move (step up 1 when grounded), then gravity / landing. Returns (pos, vy, impact speed)."""
    up = jnp.array([0., 1., 0.], p.dtype)
    for ax in (0, 2):
        n = p.at[ax].add(wish[ax])
        grounded = _ground(w, cfg, p)
        ok = grounded & ~_solid(w, cfg, p, 3) & ~_blocked(w, cfg, n + up)
        p = jnp.where(_blocked(w, cfg, n), jnp.where(ok, n + up, p), n)
    vy1 = jnp.where(climb, CLIMB_V, jnp.where(_ground(w, cfg, p) & (vy <= 0), 0., (vy - G) * DRAG))
    ny = p[1] + jnp.maximum(vy1, -.9)
    g = jnp.floor(ny - 1e-3).astype(jnp.int32); c = _cell(p)
    land = (vy1 < 0) & W.solid(w, cfg, c[0], g, c[2])
    return p.at[1].set(jnp.where(land, g + 1, ny)), jnp.where(land, 0., vy1), jnp.where(land, -vy1, 0.)

def avoid(w, cfg, pos, want, vel, e):
    """Cfg.walk_route: a heading near `want` (unit flat) whose next cell the body can enter (free feet/head/+2, or one step up; floor within 3 below).
    8 headings by 45 degrees; score = cos(to want) + 2 cos(to last move) (the side it slid to stays chosen while the straight way is blocked: no dithering) + .1 for the Echo's own preferred side on a tie. Nothing passable keeps `want`."""
    ang = jnp.arange(8) * (jnp.pi / 4)
    h0 = jnp.arctan2(want[2], want[0]); hs = h0 + jnp.where(jnp.arange(8) > 4, jnp.arange(8) - 8, jnp.arange(8)) * (jnp.pi / 4)
    dx, dz = jnp.cos(hs), jnp.sin(hs)
    c = _cell(pos.at[1].add(1e-3))
    def ok(ax, az):
        x, z = jnp.floor(pos[0] + ax * .75).astype(jnp.int32), jnp.floor(pos[2] + az * .75).astype(jnp.int32)
        S = lambda dy: W.solid(w, cfg, x, c[1] + dy, z)
        flat = ~S(0) & ~S(1) & ~S(2) & (S(-1) | S(-2) | S(-3))
        up = S(0) & ~S(1) & ~S(2) & ~S(3) & ~W.solid(w, cfg, c[0], c[1] + 2, c[2]) & ~W.solid(w, cfg, c[0], c[1] + 3, c[2])
        return flat | up
    free = jax.vmap(ok)(dx, dz)
    vf = jnp.hypot(vel[0], vel[2]); vu = vel * jnp.array([1., 0., 1.]) / jnp.maximum(vf, 1e-6)
    mem = jnp.where(vf > .02, dx * vu[0] + dz * vu[2], 0.)
    side = jnp.sign(jnp.sin(hs - h0) + 1e-3 * (e % 2 * 2 - 1))
    sc = jnp.cos(hs - h0) + 2. * mem + .1 * side * ((e % 2) * 2 - 1)
    j = jnp.argmax(jnp.where(free, sc, -9.))
    best = jnp.stack([dx[j], 0. * dx[j], dz[j]]).astype(pos.dtype)
    return jnp.where(free.any() & ~free[0], best, want)

def _cond(c, f, g, *a): return jax.lax.cond(c, f, g, *a)

_BRK_FIELDS = ("brk_cell", "brk_prog", "brk_on", "chg_cell", "chg_old", "chg_n")

def _gate(do, new, old, cell, cfg):
    """new world if `do` else old, without selecting over the block grids: only the change-log / slot fields, the bit-plane words and the overlay
    probe window of the one touched cell are gated (a write only ever touches those)."""
    i, k, y = cell[0] - cfg.x0, cell[2] - cfg.z0, cell[1] - C.Y0
    ic, kc, yc = jnp.clip(i, 0, cfg.W - 1), jnp.clip(k, 0, cfg.D - 1), jnp.clip(y, 0, C.H - 1)
    sl = W.ovl_slots(W.lin_idx(cfg, ic, kc, yc))
    pl = {f: getattr(new, f).at[ic, kc, yc >> 5].set(jnp.where(do, getattr(new, f)[ic, kc, yc >> 5], getattr(old, f)[ic, kc, yc >> 5])) for f in ("solid", "opq")}
    ov = new.ovl.at[sl].set(jnp.where(do, new.ovl[sl], old.ovl[sl]))
    return new._replace(ovl=ov, ovl_n=jnp.where(do, new.ovl_n, old.ovl_n), **pl, **{f: jnp.where(do, getattr(new, f), getattr(old, f)) for f in _BRK_FIELDS})

def _plan(s, cfg, e, sep=None):
    """Everything an Echo decides this tick from the tick-start world: steering, block-work intents, motion, strike timers, rock aim."""
    Ec, w, P = s.echoes, s.world, s.players
    dt = cfg.dt                                      # game ticks per sim tick (python int; 1 = the 20 Hz path, no scaling)
    pos, hp, kind, t, tgt = Ec.pos[e], Ec.hp[e], Ec.act_kind[e], Ec.act_t[e], Ec.act_tgt[e]
    alive = Ec.alive[e] & (hp > 0)
    active = alive & (kind >= 0)
    pp, pvis = P.pos[0], ~(P.dead[0] | P.escaped[0])
    isin = lambda ids: jnp.isin(kind, ids)
    is_st, is_th, is_br, is_cl = isin(_ST), kind == K["throw"], kind == K["break"], kind == K["climb"]
    cell = _cell(tgt)
    sg, lost = pp, jnp.array(False)
    if cfg.seen_goal:                                # HuntBrain attack/chase: current sighting, else lead() = last + vel * min(age, 30); no clue / LOST_CHASE (200) ticks without one: the step fails
        sp, sv, age = Ec.seen_pos[e], Ec.seen_vel[e], s.clock - Ec.seen_tick[e]
        have = (Ec.seen_tick[e] >= 0) & jnp.isfinite(sp).all()
        cur = have & Ec.seen_direct[e] & (age < cfg.perceive_every)
        lead = sp + jnp.nan_to_num(sv) * jnp.array([1., 0., 1.], pos.dtype) * jnp.minimum(age, 30).astype(pos.dtype)
        sg = jnp.where(have, jnp.where(cur, sp, lead), pos)
        lost = is_st & (~have | (age > LOST_CHASE))
    goal = jnp.where(is_st, sg, jnp.where(is_br, cell + .5, tgt))
    df = _flat(pos, goal)
    sdir, ncell, need = _late("flow").steer(s.flow, w, cfg, pos, **({"me": e} if cfg.crowd else {}))
    sflat = jnp.hypot(sdir[0], sdir[2])
    use_flow = is_st & (df > 4) & jnp.isfinite(sflat) & (sflat > 1e-6)
    if cfg.seen_goal: use_flow = use_flow & (_flat(sg, pp) <= 6.)     # the flow field leads to the TRUE player: only follow it while the believed goal is near the player
    need = jnp.where(use_flow, need, 0)
    straight = (goal - pos) * jnp.array([1., 0., 1.]) / jnp.maximum(df, 1e-6)
    dirf = jnp.where(use_flow, sdir * jnp.array([1., 0., 1.]) / jnp.maximum(sflat, 1e-6), straight)
    if cfg.walk_route: dirf = jnp.where(~use_flow & (is_st | isin(_MV)), avoid(w, cfg, pos, dirf, Ec.vel[e], e), dirf)   # Cfg.walk_route: straight walkers steer round walls
    if sep is not None: dirf = jnp.where(use_flow, _late("crowd").blend(dirf, sep[e], cfg.crowd_sep), dirf)   # Cfg.crowd: local separation from mates
    eye = pos + jnp.array([0., EYE, 0.], pos.dtype)
    br_reach = is_br & (jnp.linalg.norm(eye - (cell + .5)) <= REACH_BRK) & W.solid(w, cfg, cell[0], cell[1], cell[2])
    wcell = jnp.where(is_br, cell, ncell)
    winding = Ec.windup[e] > 0
    do_work = active & ~winding & (br_reach | (need == 1))
    charge = jnp.array(False)
    if cfg.echo_blasts:                              # Cfg.echo_blasts (combat2.py): the break verb plants a charge instead of digging when cheaper (or while its fuse runs)
        cb = _late("combat2"); left = Ec.charges[e]
        charge = active & is_br & br_reach & (((left > 0) & cb.cheaper(w, cfg, pos, pp, cell, left)) | (Ec.fuse_at[e] >= 0))
        do_work = do_work & ~charge
    pl = max(1, round(cfg.place_seconds * C.TPS))
    plp = CAL.PILLAR_TICKS if cfg.exec_cal else pl                  # exec_cal: Java pillar = jump + place, 4.5 ticks per block
    do_place = active & (need == 2) & (t % pl < dt)
    at_base = is_cl & (df < 1.) & (pos[1] < tgt[1] - .5)
    build = at_base & (Ec.carried[e] > 0)
    do_pil = active & build & (t % plp < dt)
    pcell = jnp.where(do_pil, _cell(pos.at[1].add(1e-3)), ncell)         # place and pillar are exclusive (flow kinds vs climb): one place per Echo
    rising = active & at_base & ~build
    wetf = jnp.where(W.at(w, cfg, *_cell(pos.at[1].add(1e-3))) == C.WATER, CAL.WATER_V, 1.) if cfg.exec_cal else 1.   # Phys wet: slower wish
    gait = wetf * jnp.where(kind == 0, cfg.speed_sneak, jnp.where(isin(_WALKX) | (kind == 1), cfg.speed_walk, jnp.where(isin(_RUN), cfg.speed_run, 0.))) / C.TPS
    stop_d = jnp.where(is_st, 2., jnp.where(is_cl, 1., .8))
    halt = jnp.where(is_br, br_reach, df <= stop_d) | winding | (need > 0) | build | rising
    step = jnp.minimum(gait if dt == 1 else gait * dt, jnp.maximum(df - jnp.where(is_st, stop_d, 0.), 0.))   # blocks this sim tick
    wish = dirf * jnp.where(active & ~halt, step, 0.)
    if cfg.echo_kb: wish = wish + jnp.array([Ec.kbv[e][0], 0., Ec.kbv[e][1]], pos.dtype) * dt      # Cfg.echo_kb: the knockback push moves the body even while it stands
    npos, vy, impact = pos, Ec.vel[e][1], 0.
    for i in range(dt):                              # dt physics substeps of wish / dt: gravity, landing and walls resolve per game tick (no tunnelling)
        npos, vy, im = _phys(w, cfg, npos, vy, wish if dt == 1 else wish / dt, rising)
        impact = im if i == 0 else jnp.maximum(impact, im)
    npos = jnp.where(do_pil, npos.at[1].add(1.), npos)
    npos = jnp.where(alive, npos, pos)
    kv2 = _late("combat2").kb_step(cfg, Ec.kbv[e], pos, npos, wish) if cfg.echo_kb else None
    fall = jnp.where(alive, jnp.maximum(impact ** 2 / (2 * G) - 3., 0.), 0.)
    hp2 = hp - fall
    died = alive & (hp2 <= 0)
    face = jnp.where(is_st | is_th, pp - pos, wish)
    yaw = jnp.where(active & (jnp.hypot(face[0], face[2]) > 1e-4), jnp.arctan2(-face[0], face[2]), Ec.yaw[e])
    w0, r0 = Ec.windup[e], Ec.recover[e]
    if cfg.exec_cal:                                 # Java: 3D distance, start at reach * .95, impact at reach + hitReachSlack .8
        d3 = jnp.linalg.norm(npos - pp)
        near, reach_now = pvis & (d3 <= cfg.e_reach * CAL.START_FRAC), pvis & (d3 <= cfg.e_reach + CAL.HIT_SLACK)
        e_wind, e_rec = CAL.WINDUP, CAL.RECOVERY
    else:
        near = pvis & (_flat(npos, pp) <= cfg.e_reach) & (jnp.abs(npos[1] - pp[1]) <= 2.5)
        reach_now = pvis & (_flat(npos, pp) <= cfg.e_reach + SLACK) & (jnp.abs(npos[1] - pp[1]) <= 2.5)
        e_wind, e_rec = cfg.e_windup, cfg.e_recovery
    begin = active & is_st & near & (w0 == 0) & (r0 == 0)
    fire = alive & ((w0 == 1) if dt == 1 else (w0 >= 1) & (w0 <= dt))
    windup = jnp.where(alive, jnp.where(begin, e_wind, jnp.maximum(w0 - dt, 0)), 0)
    recover = jnp.where(alive, jnp.where(fire, e_rec, jnp.maximum(r0 - dt, 0)), 0)
    spawn = active & is_th & pvis & ((t == int(cfg.rock_windup)) if dt == 1 else (t >= int(cfg.rock_windup)) & (t < int(cfg.rock_windup) + dt))
    aim, avel, th_fail, set_cd, th_pend = pp, P.vel[0], jnp.array(False), jnp.array(False), jnp.array(False)
    if cfg.throw_fix:                                # HuntBrain throw step: each tick before the throw needs a current sighting and flat dist <= rockMaxRange + 2, else it ends (no rock)
        sees = Ec.seen_direct[e] & (Ec.seen_tick[e] >= 0) & (s.clock - Ec.seen_tick[e] < cfg.perceive_every) & jnp.isfinite(Ec.seen_pos[e]).all()
        near_ok = _flat(pos, pp) <= cfg.rock_max_range + 2
        th_fail = active & is_th & (t < int(cfg.rock_windup) + dt) & ~(sees & near_ok)
        if cfg.rock_fix: th_pend = th_fail & (t == 0) & ~sees; th_fail = th_fail & ~th_pend     # Java retries a sightless throw every tick: wait for the sighting, windup not begun
        spawn, set_cd = spawn & ~th_fail & ~th_pend, active & is_th & ~th_fail & ~th_pend & (t == 0)   # lastThrow = windup start (first passing tick); thrown at the SEEN position
        aim, avel = Ec.seen_pos[e], Ec.seen_vel[e]
    to = aim + jnp.array([0., 1., 0.], pos.dtype)
    ft = jnp.linalg.norm(to - eye) / cfg.rock_speed
    d = to + avel * jnp.array([1., 0., 1.]) * ft - eye + jnp.array([0., .5 * cfg.rock_gravity * ft * ft, 0.])
    v0 = d / jnp.maximum(jnp.linalg.norm(d), 1e-6) * cfg.rock_speed
    return dict(want=jnp.where(active & ~halt, step, 0.), e=e, pos=pos, npos=npos, vy=vy, hp2=hp2, died=died, alive=alive, active=active, kind=kind, t=t, tgt=tgt, cell=cell, yaw=yaw,
                windup=windup, recover=recover, fire=fire, reach_now=reach_now, spawn=spawn, eye=eye, v0=v0, do_pil=do_pil, do_work=do_work,
                do_pl=do_place | do_pil, wcell=wcell, pcell=pcell, th_fail=th_fail, th_pend=th_pend, set_cd=set_cd, lost=lost, charge=charge, kv=kv2)

def _finish(s, cfg, w, r, wdone, solid_after, seen):
    """Action end (and strike damage) for one Echo once the block work and the strike line of sight are known."""
    Ec, clock = s.echoes, s.clock
    kind, t, tgt, cell, npos, active, fire, e = r["kind"], r["t"], r["tgt"], r["cell"], r["npos"], r["active"], r["fire"], r["e"]
    isin = lambda ids: jnp.isin(kind, ids)
    is_st, is_th, is_br, is_cl, is_fe, is_mv = isin(_ST), kind == K["throw"], kind == K["break"], kind == K["climb"], kind == K["feint"], isin(_MV)
    seen_age_ok = ~jnp.isnan(Ec.seen_pos[e][0]) & (clock - Ec.seen_tick[e] <= 2 * cfg.perceive_every)
    bs = jnp.maximum(W.break_seconds(w, cfg, cell[0], cell[1], cell[2]), 0.)
    done = ((is_mv | is_fe) & ((_flat(npos, tgt) < .8) | (t >= MOVE_MAX))
            | isin(_HOLD) & ((t >= HOLD) | (kind == K["wait"]) & seen_age_ok & (_flat(npos, Ec.seen_pos[e]) <= cfg.strike_range + 2))
            | (kind == K["watch"]) & (t >= WATCH) | isin(_SIG)
            | is_st & (fire | (t >= STRIKE_MAX) | r["lost"])
            | is_th & ((t >= int(cfg.rock_windup) + ROCK_FLIGHT) | r["th_fail"])
            | is_br & (~solid_after | wdone | (t >= jnp.maximum(OPEN_TIMEOUT, 200 + 20 * bs / cfg.echo_break_rate)))
            | is_cl & ((npos[1] >= tgt[1] - .5) | (t >= OPEN_TIMEOUT))) & active
    if cfg.mate_actions:                             # hold ends when a mate is within 6 (or HOLD ticks); toward_mate when within 4 of one
        om = Ec.alive & (jnp.arange(C.E) != e); dm = jnp.where(om, jnp.hypot(Ec.pos[:, 0] - npos[0], Ec.pos[:, 2] - npos[2]), jnp.inf).min()
        done = done | ((kind == K["hold"]) & ((t >= HOLD) | (dm <= 6.)) | (kind == K["toward_mate"]) & (dm <= 4.)) & active
    dmg = jnp.where(fire & r["reach_now"] & seen, cfg.e_damage, 0.)
    return done | r["died"], dmg

def tick(state, cfg, key=None):
    """All Echo bodies one tick, then rocks (Arena.tick steps 5-6). Vectorised over Echoes: motion / strikes use the tick-start world; only the
    block work (shared break slots, change log) runs one Echo after another. The strike line of sight is one batched query."""
    s = state; Ec, P, R, m = s.echoes, s.players, s.rocks, s.metrics; E = C.E; ids = jnp.arange(E)
    sep = _late("crowd").separation(cfg, Ec.pos, Ec.alive & (Ec.hp > 0)) if cfg.crowd else None
    r = jax.vmap(lambda e: _plan(s, cfg, e, sep))(ids)
    bl = _late("blocks"); dt = Ec.pos.dtype
    def blk(e, c):
        w, wd = c
        w2, d1 = bl.work(w, cfg, r["wcell"][e], cfg.echo_break_rate * cfg.dt / C.TPS, True)
        w = _gate(r["do_work"][e], w2, w, r["wcell"][e], cfg)
        w = _gate(r["do_pl"][e], bl.place(w, cfg, r["pcell"][e], C.STONE, True), w, r["pcell"][e], cfg)
        return w, wd.at[e].set(r["do_work"][e] & d1)
    if cfg.kernels in ("warp", "fused"): w, wdone = _late("warp_blocks").blk(s.world, cfg, r, cfg.echo_break_rate * cfg.dt / C.TPS)   # one launch per world (warp_blocks.py)
    else: w, wdone = jax.lax.fori_loop(0, E, blk, (s.world, jnp.zeros(E, bool)))
    solid_after = jax.vmap(lambda c: W.solid(w, cfg, c[0], c[1], c[2]))(r["cell"])
    up = jnp.array([0., EYE, 0.], dt); peye = P.pos[0] + up
    if cfg.echo_blasts: w, cbf, bhurt, bpd, bctr = _late("combat2").fuse_step(s, cfg, r, w)      # Echo.java 374-383: refill, a due fuse goes off, a charging Echo primes one
    seen = jax.vmap(lambda p: W.clear(w, cfg, p + up, peye))(r["npos"])
    ended, dmg = jax.vmap(lambda r, wd, sa, sn: _finish(s, cfg, w, r, wd, sa, sn))(r, wdone, solid_after, seen)
    stuck = None
    if cfg.replan_arrive:                            # Cfg.replan_arrive: HuntBrain failed = a walker that cannot progress (< 20% of its step for STUCK ticks) ends its action, decide now
        wsh = jnp.linalg.norm((r["npos"] - r["pos"]) * jnp.array([1., 0., 1.]), axis=-1); want = r["want"]
        blocked = r["active"] & (want > 1e-4) & (wsh < .2 * want)
        stuck = jnp.where(blocked, Ec.stuck + cfg.dt, 0)
        fail = stuck >= STUCK
        ended, stuck = ended | fail, jnp.where(fail, 0, stuck)
    alive, died, kind = r["alive"], r["died"], r["kind"]
    # rocks: the k-th spawning Echo takes the k-th free slot
    free = R.owner < 0; order = jnp.argsort(~free); rank = jnp.cumsum(r["spawn"]) - 1
    ok = r["spawn"] & (rank < free.sum()); slot = jnp.where(ok, order[jnp.clip(rank, 0, C.NROCK - 1)], C.NROCK)
    st_ = lambda a, v: a.at[slot].set(v, mode="drop")
    R = R._replace(pos=st_(R.pos, r["eye"]), vel=st_(R.vel, r["v0"]), owner=st_(R.owner, ids.astype(R.owner.dtype)), age=st_(R.age, jnp.zeros(E, R.age.dtype)))
    dtot = dmg.sum()
    if cfg.armor_mc: P, dmg = _late("combat2").hit_player(P, cfg, dmg, r["npos"], s.clock); dtot = dmg.sum()      # Cfg.armor_mc: Java armour formula per strike (iframes / shield / absorption on the armoured blow)
    elif cfg.player_body2: P, dmg = _late("player").hurt(P, cfg, dmg, r["npos"], s.clock); dtot = dmg.sum()      # Cfg.player_body2: shield blocks frontal strikes, absorption soaks, knockback (player.hurt)
    else:
        if cfg.player_iframes: P, dmg = _late("player").iframes(P, cfg, dmg, s.clock); dtot = dmg.sum()     # Cfg.player_iframes: 10-tick hurt immunity, only a bigger blow tops up
        P = P._replace(hp=P.hp.at[0].add(-dtot * cfg.dmg_taken), dead=P.dead.at[0].set(P.dead[0] | (P.hp[0] - dtot * cfg.dmg_taken <= 0)))   # dmg_taken: gear armor multiplier (1 = none)
    hp2 = r["hp2"]
    if cfg.echo_blasts:                              # blast on the player (through armour / shield / iframes) and on the other Echoes
        P, _ = _late("combat2").hit_player(P, cfg, jnp.zeros(E, dt).at[0].set(bpd), jnp.broadcast_to(bctr, (E, 3)), s.clock)
        hp2 = hp2 - bhurt; bdead = alive & ~died & (hp2 <= 0); died = died | bdead
    m = m._replace(dealt=m.dealt + dtot, dealt_e=m.dealt_e + dmg, echo_deaths=m.echo_deaths + died.sum().astype(m.echo_deaths.dtype))
    if DIAG is not None: m = DIAG(s, r, ok, m, dmg)
    vel = jnp.where(alive[:, None], (r["npos"] - r["pos"]) / cfg.dt, 0.).at[:, 1].set(r["vy"])   # blocks per game tick
    Ec = Ec._replace(
        pos=r["npos"], vel=vel, yaw=r["yaw"], hp=hp2, alive=alive & ~died,
        act_kind=jnp.where(ended | ~alive, -1, kind), act_t=jnp.where(r["active"] & ~r["th_pend"], r["t"] + cfg.dt, r["t"]), windup=r["windup"], recover=r["recover"],
        rock_cd=jnp.where(r["set_cd"], (cfg.rock_windup + cfg.rock_recovery) / C.TPS, jnp.maximum(Ec.rock_cd - cfg.dt / C.TPS, 0.)), carried=Ec.carried - r["do_pil"].astype(Ec.carried.dtype),
        next_decide=jnp.where(~alive | died, BIG, jnp.where(ended, s.clock, Ec.next_decide)))
    if cfg.replan_arrive: Ec = Ec._replace(stuck=stuck)
    if cfg.echo_kb: Ec = Ec._replace(kbv=r["kv"])
    if cfg.echo_blasts: Ec = Ec._replace(**cbf)
    return _rocks(s._replace(world=w, echoes=Ec, players=P, rocks=R, metrics=m), cfg)

def _rocks(s, cfg):
    """Arena.stepRocks: 4 sub-steps (speed 1.3 / .4), solid or floor ends the rock, player box hit -> rock_damage, then gravity + drag, 100 tick life."""
    R, P, w = s.rocks, s.players, s.world
    pp, livep = P.pos[0], ~(P.dead[0] | P.escaped[0])
    solid = jax.vmap(lambda p: W.solid(w, cfg, *_cell(p)) | (p[1] < C.Y0))
    pos, vel, age, owner, dmg = R.pos, R.vel, R.age, R.owner, 0.
    rdm, c1 = (_late("combat2").armor(cfg, cfg.rock_damage), cfg._replace(dmg_taken=1.)) if cfg.armor_mc else (cfg.rock_damage, cfg)      # Cfg.armor_mc: the Java armour formula on a rock
    nh = jnp.zeros(C.NROCK, jnp.int32)
    for _k in range(cfg.dt):                         # one pass per game tick: a rock never moves more than 1.3 blocks between its 4 solid / player checks
        gone, hit = owner < 0, jnp.zeros(C.NROCK, bool)
        for _ in range(4):
            pos = jnp.where(gone[:, None], pos, pos + vel / 4)
            sh = solid(pos) & ~gone
            ph = (livep & ~gone & ~sh & (jnp.abs(pos[:, 0] - pp[0]) <= .4) & (jnp.abs(pos[:, 2] - pp[2]) <= .4)
                  & (pos[:, 1] >= pp[1] - .05) & (pos[:, 1] <= pp[1] + 1.8))
            hit, gone = hit | ph, gone | sh | ph
        vel = (vel - jnp.array([0., cfg.rock_gravity, 0.], R.vel.dtype)) * .99
        nh = nh + hit; age = age + 1
        gone = gone | (age > 100)
        owner = jnp.where(gone, -1, owner)
        if cfg.player_iframes:                       # rocks that hit this game tick land one after another through the hurt immunity
            P, ap = _late("player").iframes(P, c1, hit * rdm, s.clock + _k); dmg = dmg + ap.sum()
        else: dmg = dmg + hit.sum() * rdm
    if cfg.player_body2: P = _late("player").soak(P, c1, dmg)         # rocks: no shield / knockback, golden-apple absorption soaks
    else: P = P._replace(hp=P.hp.at[0].add(-dmg * c1.dmg_taken), dead=P.dead.at[0].set(P.dead[0] | (P.hp[0] - dmg * c1.dmg_taken <= 0)))
    m = s.metrics._replace(dealt=s.metrics.dealt + (dmg * (cfg.rock_damage / rdm) if cfg.armor_mc else dmg))
    if DIAG is not None and m.acc is not None: m = m._replace(acc=m.acc.at[jnp.clip(R.owner, 0), 7].add(nh.astype(m.acc.dtype) * (R.owner >= 0)))
    return s._replace(rocks=R._replace(pos=pos, vel=vel, age=age, owner=owner), players=P, metrics=m)

def start(state, cfg, e, slot, dec):
    """Latch candidate `slot` of `dec` for Echo e: running action, target, strike_at broadcast, rock cooldown; signals fire at once (perception.signal)."""
    Ec, clock = state.echoes, state.clock
    kind, idx, tgt = dec.kind[slot], dec.idx[slot], dec.tgt[slot]
    is_st = jnp.isin(kind, _ST)
    d = _flat(Ec.pos[e], state.players.pos[0])
    eta = clock + jnp.ceil(d / (cfg.speed_run / C.TPS)).astype(clock.dtype) + (CAL.WINDUP if cfg.exec_cal else cfg.e_windup)
    rock = jnp.where((kind == K["throw"]) & (not cfg.throw_fix), (cfg.rock_windup + cfg.rock_recovery) / C.TPS, Ec.rock_cd[e])
    Ec = Ec._replace(act_kind=Ec.act_kind.at[e].set(kind), act_idx=Ec.act_idx.at[e].set(idx), act_tgt=Ec.act_tgt.at[e].set(tgt), act_t=Ec.act_t.at[e].set(0),
                     strike_at=Ec.strike_at.at[e].set(jnp.where(is_st, eta, -1)), rock_cd=Ec.rock_cd.at[e].set(rock), brk_slot=Ec.brk_slot.at[e].set(-1),
                     next_decide=Ec.next_decide.at[e].set(clock + (jnp.where(is_st, BIG, cfg.replan_every) if cfg.replan else BIG)))
    if cfg.sig_fix: Ec = Ec._replace(last_sig=Ec.last_sig.at[e].set(jnp.where(jnp.isin(kind, _SIGAD), clock, Ec.last_sig[e])))   # replies E/F do not count
    Ec = _cond(jnp.isin(kind, _SIG), lambda: _late("perception").signal(Ec, cfg, e, kind, slot, clock), lambda: Ec)
    return state._replace(echoes=Ec)
