"""Perception, sounds, mates and signals (docs/jax-arena-spec.md 4.5). Ports core Perception.see/received, Arena.tick percept section,
Arena.hearThroughWalls and the HuntBrain intake (sight -> last/seenTick, heard meter -> hearLast, visited stops, heardSignal/heardReply).
Single world, jittable, dtype-agnostic. Perception constants are the Java defaults (perception.json / acoustics.json)."""
import numpy as np
import jax, jax.numpy as jnp
from . import consts as C, world as Wd

# perception.json (perceptionWeights / perceptionAngles / acoustics)
LIGHT_FLOOR, SNEAK_VIS, FEET_PROBE, MIN_CONF, PERIPH_CONF = .35, .7, .3, .12, .55
MISS_BASE, MISS_GAIN, POS_NOISE_BASE, POS_NOISE_DIST, VEL_NOISE = .6, .5, .15, .05, .3
FOV_HALF, CENTRAL_HALF, MAX_LIGHT = 100., 60., 15.
HEAR_THRESHOLD, HEAR_UNC, HEAR_BASE, HEAR_WEAK, HEAR_OCC, HEAR_WEAK_SCALE = .03, 5., .4, .6, .6, 8.
ATTEN, ATTEN_EXP, OCC_GAIN, OCC_SAMPLES = .08, 1.5, 4. * .35, 48     # occlusionGain * occlusion
HEAR_RANGE, HEAR_WALLS, HEAR_QUIET, HEAR_LAST_GAP = 32., 16., 200, 50  # HuntBrain.HEAR_RANGE/HEAR_QUIET, Arena.HEAR_WALLS, HEAR_QUIET / 4
FIDGET_P = 1 - (1 - 1 / 100) ** 5      # Arena.FIDGET: one small sound per 100 ticks, folded over a perceive_every=5 refresh window
ECHO_EYE = 2.9 * .88                   # Api.Body.eye(): Mode.WALK height .88
SIGNAL_MEMORY, REPLY_WINDOW, NEAR_MATES = 6000, 40, 16.
STOP_EVERY = 100                       # HuntBrain visited stops
_WHICH = np.full(C.NK, -1, np.int32)
for _i, _n in enumerate("ABCDEF"): _WHICH[C.K["signal" + _n]] = _i
_WHICH = jnp.asarray(_WHICH)

def _look(yaw): return jnp.stack([-jnp.sin(yaw), jnp.zeros_like(yaw), jnp.cos(yaw)], -1)
def _unit(v): return v / jnp.maximum(jnp.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def _flat(a, b): return jnp.hypot(a[..., 0] - b[..., 0], a[..., 2] - b[..., 2])

def received(w, cfg, src, strength, listener):
    """Acoustics.received without detours and ambient masking: att(d) * exp(-gain * absorb of solid samples between src+1 and the listener)."""
    a = src + jnp.array([0., 1., 0.], src.dtype); d = Wd.dist(a, listener)
    if cfg.omniscient: return jnp.clip(strength / (1 + ATTEN * d ** ATTEN_EXP), 0., 1.)   # curriculum stage 1: no occlusion samples
    n = jnp.maximum(1., jnp.minimum(OCC_SAMPLES, jnp.ceil(d)))
    i = jnp.arange(1, OCC_SAMPLES, dtype=src.dtype)
    cells = Wd.bcell(a + (listener - a) * (i / n)[:, None])
    sol = jax.vmap(lambda c: Wd.solid(w, cfg, c[0], c[1], c[2]))(cells)
    ab = jax.vmap(lambda c: Wd.absorb(w, cfg, c[0], c[1], c[2]))(cells)
    occ = jnp.sum(jnp.where((i < n) & sol, ab, 0.))
    return jnp.clip(strength / (1 + ATTEN * d ** ATTEN_EXP) * jnp.exp(-OCC_GAIN * occ), 0., 1.)

def sense(state, cfg, key, hurt=None):
    """Perception refresh for every Echo ((clock + i) % perceive_every == 0 or hurt[i]), then the brain intake. Call once per tick.
    hurt: optional bool[E] (Echo took damage this tick: alert sight like Java's tools attacker rule). Updates seen_*, heard_*, mate_known,
    visited, and ages heard_sig/reply by one tick (expiring them, reply_ready after REPLY_WINDOW)."""
    w, ec, pl, clock = state.world, state.echoes, state.players, state.clock
    dt = ec.pos.dtype; E = ec.pos.shape[0]; ids = jnp.arange(E)
    hurt = jnp.zeros(E, bool) if hurt is None else hurt
    refresh = ec.alive & (((clock + ids) % cfg.perceive_every < cfg.dt) | hurt)   # < dt: one refresh per perceive_every game ticks on average at any tick rate
    pp, pv, plook = pl.pos[0], pl.vel[0], _look(pl.yaw[0]); pact = ~pl.dead[0] & ~pl.escaped[0]
    sneak, moving, sprint, swung = pl.sneak[0], pl.moving[0], pl.sprint[0], pl.swung[0]
    peye = pp + jnp.where(sneak, 1.27, 1.62) * jnp.array([0., 1., 0.], dt)
    pc = Wd.bcell(pp)
    lightF = 1. if cfg.omniscient else LIGHT_FLOOR + (1 - LIGHT_FLOOR) * Wd.light(w, cfg, pc[0], pc[1], pc[2]) / MAX_LIGHT
    prange = cfg.sight_range * lightF * jnp.where(sneak, SNEAK_VIS, 1.)
    up = jnp.array([0., 1., 0.], dt)
    act = ((clock - pl.noise_t[0]) <= cfg.perceive_every)
    step_s = jnp.where(sprint, .55, .25)

    # every line-of-sight query of the tick in ONE batched clear: per Echo eye->player eye, eye->player feet, player->eye; then the mate pairs
    iu, ju = np.triu_indices(E, 1)
    eyes = ec.pos + ECHO_EYE * up
    bq = lambda p: jnp.broadcast_to(p, (E, 3))
    qa = jnp.concatenate([eyes, eyes, bq(pp), eyes[iu]]); qb = jnp.concatenate([bq(peye), bq(pp + FEET_PROBE * up), eyes, eyes[ju]])
    lo = jax.vmap(lambda a, b: Wd.clear(w, cfg, a, b))(qa, qb)
    los_eye_v, los_feet_v, los_pe_v, see_pairs = lo[:E], lo[E:2 * E], lo[2 * E:3 * E], lo[3 * E:]

    def one(pos, yaw, hurt_e, k, los_eye, los_feet, los_pe):
        u = jax.random.uniform(k, (12,), dtype=dt)
        ee = pos + ECHO_EYE * up; dvec = peye - ee; d = jnp.linalg.norm(dvec); look = _look(yaw)
        cos = jnp.dot(look, dvec / jnp.maximum(d, 1e-9))
        los = los_eye | los_feet
        alert = hurt_e | (los_eye & (d <= cfg.e_reach))
        conf = jnp.clip((1 - d / prange) * jnp.where(cos >= np.cos(np.radians(CENTRAL_HALF)), 1., PERIPH_CONF), MIN_CONF, 1.)
        saw = pact & (d <= prange) & (alert | (cos >= np.cos(np.radians(FOV_HALF)))) & los & (u[0] <= jnp.clip(MISS_BASE + MISS_GAIN * conf, 0., 1.))
        if cfg.omniscient: saw = pact                 # curriculum stage 1: the player is always seen (same seen_* fields, refresh cadence kept)
        sigma = POS_NOISE_BASE + d * POS_NOISE_DIST * (1 - conf)
        spos = pp + jnp.stack([(u[1] - .5) * 2 * sigma, (u[2] - .5) * sigma, (u[3] - .5) * 2 * sigma])
        svel = pv * (1 + (u[4] - .5) * VEL_NOISE * (1 - conf))
        # sounds: STEP (moving, not sneaking) and COMBAT (swung) through Acoustics.received; hearWalls (<= 16, walking or a fresh noise)
        occl = jnp.where(los_pe, 0., 1.)
        def snd(on, strength, ux, uz):
            rec = received(w, cfg, pp, strength, pos)
            weak = 1 - jnp.clip(rec / (HEAR_THRESHOLD * HEAR_WEAK_SCALE), 0., 1.)
            unc = HEAR_UNC * (HEAR_BASE + HEAR_WEAK * weak + HEAR_OCC * occl)
            ctr = pp + jnp.stack([(ux - .5) * 2 * unc, 0 * unc, (uz - .5) * 2 * unc])
            return on & (rec >= HEAR_THRESHOLD) & (Wd.dist(ctr, pos) <= HEAR_RANGE), ctr, unc
        v1, c1, n1 = snd(moving & ~sneak, step_s, u[5], u[6])
        v2, c2, n2 = snd(swung, .6, u[7], u[8])
        dw = Wd.dist(pp, pos); nw = 1 + .15 * dw
        fid = u[11] < FIDGET_P
        v3 = (dw <= HEAR_WALLS) & (act | fid | (moving & ~sneak)); c3 = pp + jnp.stack([(u[9] - .5) * 2 * nw, 0 * nw, (u[10] - .5) * 2 * nw])
        vs, cs, ns = jnp.stack([v1, v2, v3]) & pact, jnp.stack([c1, c2, c3]), jnp.stack([n1, n2, nw])
        wt = jnp.where(vs, 1 / jnp.maximum(.1, ns), 0.)
        hmean = jnp.sum(wt[:, None] * cs, 0) / jnp.maximum(jnp.sum(wt), 1e-9)
        return saw, spos, svel, vs.any(), hmean

    saw, spos, svel, hany, hmean = jax.vmap(one)(ec.pos, ec.yaw, hurt, jax.random.split(key, E), los_eye_v, los_feet_v, los_pe_v)
    saw, hany = saw & refresh, hany & refresh
    # sight: Seen -> last = s, seenTick = now
    seen_pos = jnp.where(saw[:, None], spos, ec.seen_pos); seen_vel = jnp.where(saw[:, None], svel, ec.seen_vel)
    seen_look = jnp.where(saw[:, None], plook, ec.seen_look)
    new_sight = saw & ((ec.seen_tick < 0) | (clock - ec.seen_tick > 100))       # Java newSight: a sighting after > 100 ticks without one
    seen_tick = jnp.where(saw, clock, ec.seen_tick); direct = jnp.where(saw, True, ec.seen_direct)
    # hearing: a running average of the heard centres (Java averages since the last silence; here half old, half new), forgotten after HEAR_QUIET
    old_ok = ~jnp.isnan(ec.heard_pos[:, 0]) & (clock - ec.heard_tick <= HEAR_QUIET)
    heard_pos = jnp.where(hany[:, None], jnp.where(old_ok[:, None], .5 * ec.heard_pos + .5 * hmean, hmean), jnp.where(old_ok[:, None], ec.heard_pos, jnp.nan))
    heard_tick = jnp.where(hany, clock, ec.heard_tick)
    # hearLast: a fresh sound with no sight refreshes the last-known place
    hl = hany & ~saw & ((seen_tick < 0) | (clock - seen_tick > HEAR_LAST_GAP))
    seen_pos = jnp.where(hl[:, None], heard_pos, seen_pos); seen_vel = jnp.where(hl[:, None], 0., seen_vel)
    seen_look = jnp.where(hl[:, None], _unit(heard_pos - ec.pos), seen_look)
    seen_tick = jnp.where(hl, clock, seen_tick); direct = jnp.where(hl, False, direct)
    # mates: alive packmates within signal_range or mutually in sight (approximates Comms listeners + Kin facts)
    dd = Wd.dist(eyes[iu], eyes[ju]); dp = Wd.dist(ec.pos[iu], ec.pos[ju])
    see = see_pairs & (dd <= cfg.sight_range)
    pair = (ec.alive[iu] & ec.alive[ju]) & ((dp <= cfg.signal_range) | see)
    mk = jnp.zeros((E, E), bool).at[iu, ju].set(pair).at[ju, iu].set(pair)
    # visited stops (HuntBrain: body every 100 ticks, newest last)
    stop = ec.alive & (clock % STOP_EVERY < cfg.dt)
    visited = jnp.where(stop[:, None, None], jnp.concatenate([ec.visited[:, 1:], ec.pos[:, None]], 1), ec.visited)
    # signal memory ages
    hs = _age(ec.heard_sig, 3, 1, cfg.dt); rp = _age(ec.reply, 2, 0, cfg.dt)
    ages = jnp.where(jnp.isnan(hs[:, 1::3]), jnp.inf, hs[:, 1::3])
    ready = ec.reply_ready & (jnp.min(ages, 1) <= REPLY_WINDOW / C.TPS)
    nd = ec.next_decide
    if cfg.replan:       # Java replan triggers: new sighting / damage taken -> decide now, except mid strike (attack / chase: not interrupted)
        striking = jnp.isin(ec.act_kind, jnp.array([C.K["attack"], C.K["chase"]])) | (ec.windup > 0)
        trig = new_sight | hurt
        if cfg.replan_arrive:   # heardUnlock: a sound after quiet with no sight; hint: a relayed sighting replaces the plan (HuntBrain.hint)
            trig = trig | (hany & ~saw & ~old_ok)
        nd = jnp.where(ec.alive & ~striking & trig, jnp.minimum(nd, clock), nd)
    if cfg.hint_mem:     # EchoBehaviour heard(SIGHTING): mates in range relay their direct sighting; taken when this Echo's own sight is > SAY old and the told one is newer
        okm = ec.alive & (seen_tick >= 0) & direct & jnp.isfinite(seen_pos).all(-1)
        mt = jnp.where(mk & okm[None], seen_tick[None], -2 ** 30); jm = jnp.argmax(mt, 1); tm = mt.max(1)
        take = ec.alive & (tm > ec.hint_tick) & ((seen_tick < 0) | ~direct | (clock - seen_tick > 20))
        if cfg.replan_arrive and cfg.replan: nd = jnp.where(take & ~striking, jnp.minimum(nd, clock), nd)
        ec = ec._replace(hint_pos=jnp.where(take[:, None], seen_pos[jm], ec.hint_pos), hint_tick=jnp.where(take, tm, ec.hint_tick))
    if cfg.predictor:    # HuntBrain.learn: sightRun (1 at first sight, + perceive_every per refresh); STARE (>= 40) takes the player's live view (Arena.liveView) and keeps
        P = state.pred      # it KEEP = 1200 ticks (DEEP_STARE >= 100: 3600, fading half as fast); a quick glance (>= 4) while it lives refreshes view and clock
        run = jnp.where(refresh, jnp.where(saw, jnp.where(ec.sight_run > 0, ec.sight_run + cfg.perceive_every, 1), 0), ec.sight_run)
        live = clock < ec.lv_until
        stare = saw & (run >= 40); upd = stare | (saw & (run >= 4) & live)
        deep = (ec.lv_deep & live) | (stare & (run >= 100))
        u1, u2 = upd[:, None], upd[:, None, None]
        ec = ec._replace(sight_run=run, lv_deep=deep, lv_until=jnp.where(upd, clock + jnp.where(deep, 3600, 1200), ec.lv_until), lv_tick=jnp.where(upd, clock, ec.lv_tick),
                         lv_pos=jnp.where(u2, P.lv_pos[None], ec.lv_pos), lv_p=jnp.where(u1, P.lv_p[None], ec.lv_p), lv_dt=jnp.where(u1, P.lv_dt[None], ec.lv_dt))
    return ec._replace(next_decide=nd, seen_pos=seen_pos, seen_look=seen_look, seen_vel=seen_vel, seen_tick=seen_tick, seen_direct=direct, heard_pos=heard_pos,
                       heard_tick=heard_tick, mate_known=mk, visited=visited, heard_sig=hs, reply=rp, reply_ready=ready,
                       caller_dist=jnp.where(ready, ec.caller_dist, jnp.nan))

def _age(a, width, col, dt=1):
    """Add dt game ticks (dt/TPS s) to the age column of every width-wide slot; a slot older than SIGNAL_MEMORY becomes NaN."""
    ageing = (jnp.arange(a.shape[1]) % width == col)
    b = jnp.where(ageing[None], a + dt / C.TPS, a)
    old = jnp.repeat(b[:, col::width] > SIGNAL_MEMORY / C.TPS, width, axis=1)
    return jnp.where(old, jnp.nan, b)

def signal(echoes, cfg, e, kind, slot, clock):
    """Echo e gives a call: kind = consts.K index of signalA..F (anything else = no-op), slot = target index (C/D: 0..2 = i-th nearest known mate, 3 = /near).
    A/B reach every alive Echo within signal_range; C/D the addressed known mates; E/F the last caller of e (found as the alive Echo whose flat
    distance best matches caller_dist: the caller id is not kept in the state). Recipients get heard_sig / reply / reply_ready / caller_dist
    as HuntBrain.heardSignal / heardReply; a call A..D clears the sender's replies, E/F spend its reply_ready (replied = true)."""
    ec = echoes; E = ec.pos.shape[0]; dt = ec.pos.dtype; ids = jnp.arange(E)
    which = _WHICH[kind]; ok = (which >= 0) & ec.alive[e]; k = which
    p = ec.pos[e]; d3 = Wd.dist(ec.pos, p); fl = _flat(ec.pos, p)
    other = ec.alive & (ids != e) & (d3 <= cfg.signal_range)
    mates = other & ec.mate_known[e]
    rank = jnp.argsort(jnp.argsort(jnp.where(mates, d3, jnp.inf)))      # 0 = nearest known mate
    cd = jnp.where(slot == 3, mates & (d3 <= NEAR_MATES), mates & (rank == slot))
    cdist = jnp.where(ec.alive & (ids != e) & ~jnp.isnan(ec.caller_dist[e]), jnp.abs(fl - ec.caller_dist[e]), jnp.inf)
    ef = (ids == jnp.argmin(cdist)) & other & ec.reply_ready[e] & jnp.isfinite(cdist)
    R = ok & jnp.where(which < 2, other, jnp.where(which < 4, cd, ef))
    call = ok & (which < 4); rep = ok & (which >= 4)
    col = jnp.arange(12); c3 = col % 3
    prey = _flat(ec.seen_pos, p)                                          # caller -> the recipient's last-known prey place (NaN if none)
    vals = jnp.where(c3[None] == 0, fl[:, None], jnp.where(c3[None] == 1, 0., prey[:, None])).astype(dt)
    hs = jnp.where((R & call)[:, None] & ((col // 3) == k)[None], vals, ec.heard_sig)
    c2 = jnp.arange(4) % 2
    rvals = jnp.where(c2[None] == 0, 0., fl[:, None]).astype(dt)
    rp = jnp.where((R & rep)[:, None] & ((jnp.arange(4) // 2) == k - 4)[None], rvals, ec.reply)
    rp = jnp.where((ids == e)[:, None] & call, jnp.nan, rp)               # a new call voids the replies to my last one
    ready = jnp.where(R & call, True, jnp.where((ids == e) & rep, False, ec.reply_ready))
    cdst = jnp.where(R & call, fl, jnp.where((ids == e) & rep, jnp.nan, ec.caller_dist))
    return ec._replace(heard_sig=hs, reply=rp, reply_ready=ready, caller_dist=cdst)

def player_view(state, cfg):
    """What the player sees of each Echo (Player.nearestVisible rules: within 64, flat screen cone, clear line eye -> Echo eye).
    f32[E, 4] = (visible 0/1, dx, dz, dist); 0 everywhere when not visible."""
    w, ec, pl = state.world, state.echoes, state.players
    dt = ec.pos.dtype; up = jnp.array([0., 1., 0.], dt)
    peye = pl.pos[0] + jnp.where(pl.sneak[0], 1.27, 1.62) * up; look = _look(pl.yaw[0])
    to = ec.pos + .9 * up - peye; d = jnp.linalg.norm(to, axis=-1)
    flat = to * jnp.array([1., 0., 1.], dt); cos = jnp.sum(look * flat, -1) / jnp.maximum(jnp.linalg.norm(flat, axis=-1), 1e-9)
    los = jax.vmap(lambda p: Wd.clear(w, cfg, peye, p))(ec.pos + ECHO_EYE * up)
    vis = ec.alive & ~pl.dead[0] & (d <= cfg.sight_range) & (cos >= np.cos(np.radians(cfg.screen_half_angle))) & los
    out = jnp.stack([jnp.ones_like(d), to[:, 0], to[:, 2], d], -1)
    return jnp.where(vis[:, None], out, 0.)
