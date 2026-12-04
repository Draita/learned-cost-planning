"""Spots + planner context (docs/jax-arena-spec.md 4.6). Ports Spatial.spots/around/add/spot + HuntPlanner.merge, and builds one Echo's Ctx
(Query/Hunt/Sit/forecasts/mates/scalars) from the State as HuntBrain.tick/replan and EchoBehaviour.pack do.

Ctx field -> Java source -> exact / approx   (E = the Echo's own Echoes row; "now" = state.clock)
  tick                 Query.tick = now                                                      exact
  here                 Query.from = body pos                                                 exact
  eye, look            last.pos + (0,1.62,0), last.look (last = seen_pos/look, also hear-last)  exact given knowledge
  prey, prey_vel       last.pos (= eye - 1.62), last.vel                                     exact given knowledge
  may_strike           HuntBrain `strike` = provoked || !holdFire                            approx: True (holdFire/pressure not in state)
  sit                  HuntBrain.tick above/under/lostChase/ambush/fleeing/follow           approx: lostSince := seen_tick; fleeing without the
                       (+ spots() gets Sit.prey = lead() in lostChase)                        10-tick hysteresis; provoked := False; roofed exact
  hunt_on/hunt         Hunt(dist flat to s (99 unseen), height, secondsSinceSeen, stared, ownHealth)
                                                                                             s := seen_direct & age < perceive_every;
                                                                                             stared approx: Echo inside the player's view cone + LOS
  spot_*               Spatial.spots + merge (spots() below)                                 exact; FloodSpace openings, Memory marks,
                                                                                             quietSide skipped; keep := act_tgt when a move runs
  fc_*                 HuntBrain.forecasts: heard, director, last-seen, extrapolated         heard/last-seen exact formulas (last-seen confidence
                       (sorted by p desc, p>.05, tick+window>=now, limit 6)                   .5 const); director := newest direct sighting of a known
                                                                                             mate; extrapolated when |vel|>.5; exit/live/model: none
  m_*                  EchoBehaviour.pack mates: known (mate_known) alive Echoes, index order  pos exact; target := act_tgt of a moving mate;
                                                                                             strike := strike_at; hp := hp / e_health
  pack                 packNow = min(1, kin within ENGAGE=8 of prey / 2)                     approx: all alive Echoes != e (flat dist)
  allies               mates.size()                                                          exact given mates
  intrusion            creature.intrusion(1 - zone)                                          approx: 1 while prey known (territory not ported)
  stall                HuntBrain.stall()                                                     approx: seconds since round start (no hit log)
  rock_in              HuntBrain.rockIn() = rock_cd                                          exact given rock_cd
  mate_seen            HuntPlanner.mateSeen (sees(): half angle + LOS to the mate's head)    exact given mates
  chase_held           claims.holder(prey,"chase") != me                                     approx: a known mate that sees the prey and is nearer
  evidence_age         newest of seen / heard / hint tick, seconds                           exact given ticks (hint := director forecast)
  caller_dist, heard,  Echoes.caller_dist / heard_sig / reply / reply_ready                  passed through (layout dist, age s, caller->prey per
  reply, reply_ready                                                                          call as HuntPlanner.heard; perception must keep ages fresh)
  signal_ready         signalOn>0 && now - lastSignal >= signalCooldown                      approx: signal_on>0 and no A-D running < 200 ticks
  side_deaths, habit   MoaCost deaths / habit memory                                         approx: zeros (habit NaN when prey unknown)
  no_route, dig_breach, build_seconds, quiet_side                                            NaN / NaN / NaN / -1 (no dig/build/director state)
  Cfg.echo_memory / exact_inputs / pressure_caps (state.mem, memory.apply): side_deaths + habit exact-ish (Mem), stall / may_strike / stared / pack / chase_held exact (hit log,
  holdFire, Exposure samples, known hunting kin, Claims), hunt_on gated by Pressure; see the table in memory.py. All three default off = the rows above.
"""
import json, os
CONTACT = 1200    # EchoBehaviour.CONTACT: a clue older than this ends the hunt (Cfg.contact_gate)
import jax, jax.numpy as jnp
from . import consts as C, world as W
from .state import Ctx
from . import memory as M

_TUNE = json.load(open(os.path.join(os.path.dirname(__file__), "data", "defaults.json")))["tune"]
MERGE_DIST, MERGE_EXPOSURE = 1.5, .05
ANGLES, TOP = 6, 3
TOP = 6           # HuntBrain.TOP: forecasts kept
DECAY, HEAR_QUIET, LOST_CHASE, UNDERGROUND_DEPTH, UNDERGROUND_TICKS, ENGAGE = 400, 200, 200, 4.0, 1200, 8.0
_DY = jnp.array([0, 1, -1, 2, -2, 3, -3], jnp.int32)
_MOVE = jnp.array([C.K["move/q"], C.K["move/w"], C.K["move/r"]])
_SIGAD = jnp.array([C.K["signalA"], C.K["signalB"], C.K["signalC"], C.K["signalD"]])

def _norm(v):
    l = jnp.sqrt(jnp.sum(v * v, -1, keepdims=True))
    return jnp.where(l < 1e-9, 0., v / jnp.where(l < 1e-9, 1., l))

def _snap(w, cfg, p):
    """Spatial.add: snap to a walkable cell up to 3 up/down (order 0,1,-1,2,-2,3,-3); -> (ok, int cell)."""
    fin = jnp.isfinite(p).all()
    b = jnp.floor(jnp.where(fin, p, 0.)).astype(jnp.int32)
    oks = jax.vmap(lambda dy: W.walkable(w, cfg, b[0], b[1] + dy, b[2]))(_DY)
    return oks.any() & fin, jnp.stack([b[0], b[1] + _DY[jnp.argmax(oks)], b[2]])

def _around(c, r, a):
    t = a * 2 * jnp.pi / ANGLES + r
    return c + jnp.stack([jnp.cos(t) * r, jnp.zeros_like(t), jnp.sin(t) * r], -1)

def _compact(keep, n, *arrs, fill):
    idx = jnp.cumsum(keep) - 1
    tgt = jnp.where(keep & (idx < n), idx, n)
    return tuple(jnp.full((n,) + a.shape[1:], f, a.dtype).at[tgt].set(a, mode="drop") for a, f in zip(arrs, fill))

def spots(w, cfg, here, eye, look, fc_pos, fc_n, sit, prey, visited, keep, banned=None):
    """-> (spot_pos[MS,3], conc[MS], exp[MS], sight[MS], fresh[MS], n). sit = bool[5] (ambush, above, fleeing, follow, pursue); prey = Sit.prey.
    Exact Spatial.spots (keep, near ring, forecast rings, far ring, sit reordering, pursue prey, banned) + HuntPlanner.merge. Skipped: FloodSpace
    openings (spliced after `keep` in Java when forecasts exist), Memory.marked (risky/due/favoured), quietSide."""
    f = here.dtype
    ambush, above, follow, pursue = sit[0], sit[1], sit[3], sit[4]
    prey_ok = jnp.isfinite(prey).all()
    reorder = (above | ambush | follow) & prey_ok
    base = jnp.where(above, jnp.stack([prey[0], here[1], prey[2]]), prey)
    r = jnp.where(above, cfg.shadow_dist, jnp.where(ambush, cfg.ambush_dist, cfg.follow_dist))
    a6 = jnp.arange(ANGLES, dtype=f)
    top = jnp.arange(TOP) < jnp.minimum(fc_n, TOP)
    fp = fc_pos[:TOP]
    ring = lambda c, rr: _around(c, rr, a6)
    fring = jnp.concatenate([jax.vmap(lambda a: _around(fp, rr, a))(a6).reshape(-1, 3) for rr in (3., 7.)])   # r, a, f order
    fmask = jnp.tile(top, 2 * ANGLES)
    pts = jnp.concatenate([keep[None], ring(base, r), ring(here, 6.), fring, ring(here, 14.), prey[None]])
    msk = jnp.concatenate([jnp.ones(1, bool), jnp.full(ANGLES, True) & reorder, jnp.ones(ANGLES, bool), fmask, jnp.ones(ANGLES, bool), (pursue & prey_ok)[None]])
    ok, cell = jax.vmap(lambda p: _snap(w, cfg, p))(pts)
    ok = ok & msk
    n = pts.shape[0]
    dup = ((cell[:, None, :] == cell[None, :, :]).all(-1) & ok[None, :] & jnp.tri(n, k=-1, dtype=bool)).any(1)
    cen = cell.astype(f) + jnp.array([.5, 0., .5], f)
    keepm = ok & ~dup
    if banned is not None:
        keepm = keepm & ~(jnp.abs(cen[:, None, :] - banned[None]) < 1e-9).all(-1).any(1)
    cnt = jnp.minimum(keepm.sum(), C.MS - 1)
    (pos,) = _compact(keepm, C.MS - 1, cen, fill=(jnp.nan,))
    pos = jnp.concatenate([here[None], pos])
    valid = jnp.arange(C.MS) <= cnt
    p = jnp.where(valid[:, None], pos, here)
    # Spatial.spot
    fresh = ~(jnp.sqrt(((visited[None] - p[:, None, :]) ** 2).sum(-1)) < 10).any(1)
    has = jnp.isfinite(eye).all()
    clear = jax.vmap(lambda q: W.clear(w, cfg, eye, q + jnp.array([0., 1.6, 0.], f)))(p)
    facing = (jnp.sum(_norm(look) * _norm(p - eye), -1) + 1) / 2
    near = jnp.maximum(0., 1 - jnp.sqrt(((p - eye) ** 2).sum(-1)) / cfg.sight_range)
    ex = jnp.where(has, jnp.minimum(1., jnp.where(clear, near * (.3 + .7 * facing), .05 * near)), 0.)
    conc, sight = has & ~clear, has & clear
    # HuntPlanner.merge: spot 0 stays; a later spot is dropped when an earlier kept one (j >= 1) is as concealed, within MERGE_EXPOSURE and MERGE_DIST
    d = jnp.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))
    idx = jnp.arange(C.MS)
    def body(i, kept):
        near_dup = (kept & (idx >= 1) & (conc == conc[i]) & (jnp.abs(ex - ex[i]) <= MERGE_EXPOSURE) & (d[i] <= MERGE_DIST)).any()
        return kept.at[i].set(valid[i] & ~near_dup)
    kept = jax.lax.fori_loop(1, C.MS, body, jnp.zeros(C.MS, bool).at[0].set(True))
    pos_o, conc_o, ex_o, sig_o, fr_o = _compact(kept, C.MS, pos, conc, ex, sight, fresh, fill=(jnp.nan, False, 0., False, False))
    return pos_o, conc_o, ex_o, sig_o, fr_o, kept.sum().astype(jnp.int32)

def _flat(a, b): return jnp.sqrt((a[0] - b[0]) ** 2 + (a[2] - b[2]) ** 2)

def planner_ctx(state, cfg, e):
    """Ctx for Echo e (traced int ok: vmap over arange(E)). See the table at the top for what is exact."""
    E_, P, w, now = state.echoes, state.players, state.world, state.clock
    f = E_.pos.dtype
    nan3, nan = jnp.full(3, jnp.nan, f), jnp.asarray(jnp.nan, f)
    pos, hp = E_.pos[e], E_.hp[e]
    stick = E_.seen_tick[e]; spos = E_.seen_pos[e]
    known = jnp.isfinite(spos).all() & (stick >= 0)
    age = (now - stick).astype(f)
    eye = jnp.where(known, spos + jnp.array([0., 1.62, 0.], f), nan3)
    look = jnp.where(known, E_.seen_look[e], nan3)
    prey = jnp.where(known, spos, nan3)
    vel = jnp.where(known, E_.seen_vel[e], nan3)
    s_now = known & E_.seen_direct[e] & (age < cfg.perceive_every)
    intrusion = jnp.where(known, 1., 0.).astype(f)
    if cfg.intrude_fix:   # Java EchoBehaviour:245-249: intrusion = clamp(1 - z), z = (flat(threat, home) - radius) / radius; threat = the last place the pack knows
        ok = (E_.seen_tick >= 0) & jnp.isfinite(E_.seen_pos).all(-1)          # (own sight/hearing, or a mate's via joinHunt / Territory.role), sticky for the round
        tp = E_.seen_pos[jnp.argmax(jnp.where(ok, E_.seen_tick, -2 ** 30))]
        z = (_flat(tp, w.nest) - cfg.territory) / cfg.territory
        intrusion = jnp.where(ok.any(), jnp.clip(1. - z, 0., 1.), 0.).astype(f)
    strike = jnp.array(True)
    # ---- Sit (HuntBrain.tick) ----
    t = _TUNE
    dy_up = spos[1] - pos[1]
    above = known & (age < t["ambushTicks"]) & (dy_up > t["shadowHeight"])
    under = ~above & ~s_now & known & (-dy_up > UNDERGROUND_DEPTH) & (age < UNDERGROUND_TICKS)
    lost_chase = ~s_now & known & strike & (intrusion > 0) & (age < LOST_CHASE)
    cx, cz = jnp.floor(spos[0]).astype(jnp.int32), jnp.floor(spos[2]).astype(jnp.int32)
    cy = jnp.floor(spos[1]).astype(jnp.int32)
    blk = jax.vmap(lambda dy: W.at(w, cfg, cx, cy + dy, cz))(jnp.arange(2, 8))
    roofed = (W._T["SOLID"][blk] & (blk != C.LEAVES)).any()
    ambush = ~lost_chase & ~above & ~under & ~s_now & known & (age > 20) & (age < t["ambushTicks"]) & roofed
    to_prey = spos - pos
    tp = _norm(jnp.where(jnp.isfinite(to_prey), to_prey, 0.) * jnp.array([1., 0., 1.], f))
    flat_d = _flat(pos, jnp.where(known, spos, pos))
    fleeing = s_now & ((vel[0] * tp[0] + vel[2] * tp[2]) > t["fleeSpeed"]) & (flat_d <= t["chaseRange"])
    follow = ~lost_chase & (intrusion < .5) & ~above & ~ambush & ~under & ~fleeing & known & (age < t["followTicks"]) & (flat_d > cfg.strike_range + 2)
    pursue = under | lost_chase
    sit = jnp.stack([ambush, above, fleeing, follow, pursue])
    lead = spos + jnp.stack([vel[0], 0., vel[2]]) * jnp.minimum(age, 30.)
    sit_prey = jnp.where(known, jnp.where(lost_chase, lead, spos), nan3)
    # ---- Hunt ----
    pp = P.pos[0]; pe = pp + jnp.array([0., 1.62, 0.], f)
    plook = jnp.stack([-jnp.sin(P.yaw[0]), jnp.zeros((), f), jnp.cos(P.yaw[0])])
    parts = jnp.stack([pos + jnp.array([0., 1.45, 0.], f), pos + jnp.array([0., 2.55, 0.], f)])
    ang = jnp.degrees(jnp.arccos(jnp.clip(jnp.sum(_norm(plook) * _norm(parts - pe), -1), -1, 1))).min()
    stared = s_now & (ang <= cfg.screen_half_angle) & W.clear(w, cfg, pe, parts[0])
    hunt = jnp.stack([jnp.where(s_now, flat_d, 99.), jnp.where(known, dy_up, 0.), jnp.where(known, jnp.minimum(60., age / 20), 60.),
                      stared.astype(f), hp / cfg.e_health])
    # ---- keep + spots ----
    moving = (E_.act_kind[e][None] == _MOVE).any()
    keep = jnp.where(moving, E_.act_tgt[e], nan3)
    # ---- forecasts (HuntBrain.forecasts) ----
    heard_ok = jnp.isfinite(E_.heard_pos[e]).all() & (E_.heard_tick[e] >= 0) & (now - E_.heard_tick[e] <= HEAR_QUIET)
    mk = E_.mate_known[e] & E_.alive & (E_.seen_tick >= 0) & E_.seen_direct & jnp.isfinite(E_.seen_pos).all(-1)
    jh = jnp.argmax(jnp.where(mk, E_.seen_tick, -2 ** 30))
    hint_ok = mk.any(); hint_pos, hint_tick = E_.seen_pos[jh], E_.seen_tick[jh]
    if cfg.hint_mem: hint_ok, hint_pos, hint_tick = E_.hint_tick[e] >= 0, E_.hint_pos[e], E_.hint_tick[e]   # kept director hint (HuntBrain.hint)
    dec = lambda tk: jnp.exp(-(now - tk).astype(f) / DECAY)
    ls_ok = known & E_.seen_direct[e]
    ex_ok = ls_ok & (jnp.sqrt((vel ** 2).sum()) > .5)
    cand_pos = jnp.stack([E_.heard_pos[e], hint_pos, spos, spos + vel * 3])
    cand_p = jnp.stack([.5 * dec(E_.heard_tick[e]), .5 * dec(hint_tick), .5 * dec(stick), .6 * .5 * dec(stick)]).astype(f)
    cand_t = jnp.stack([E_.heard_tick[e], hint_tick, stick, stick + 60]).astype(jnp.int32)
    cand_w = jnp.array([600, 600, 600, 100], jnp.int32)
    cand_ok = jnp.stack([heard_ok, hint_ok, ls_ok, ex_ok])
    if cfg.predictor:    # HuntBrain pred (STARE) gates extrapolated; liveView adds 2 live predictions + 2 exits, faded by pdecay, window WAIT_AFTER = 100
        plive = now < E_.lv_until[e]; lt = E_.lv_tick[e]
        pdec = jnp.exp(-(now - lt).astype(f) / jnp.where(E_.lv_deep[e], 2. * DECAY, DECAY))
        cand_ok = cand_ok & jnp.array([True, True, True, False]) | (cand_ok & plive & (jnp.arange(4) == 3))
        cand_pos = jnp.concatenate([cand_pos, E_.lv_pos[e].astype(f)]); cand_p = jnp.concatenate([cand_p, (E_.lv_p[e] * pdec).astype(f)])
        cand_t = jnp.concatenate([cand_t, lt + E_.lv_dt[e]]); cand_w = jnp.concatenate([cand_w, jnp.full(4, 100, jnp.int32)])
        cand_ok = jnp.concatenate([cand_ok, plive & jnp.isfinite(E_.lv_pos[e]).all(-1)])
    NC = cand_ok.shape[0]
    cand_ok = cand_ok & (cand_p > .05) & (cand_t + cand_w >= now)
    order = jnp.argsort(jnp.where(cand_ok, -cand_p, jnp.inf), stable=True)[:min(NC, TOP)]
    oko = cand_ok[order]
    pad = C.MF - order.shape[0]
    fc_pos = jnp.concatenate([jnp.where(oko[:, None], cand_pos[order], jnp.nan), jnp.full((pad, 3), jnp.nan, f)])
    fc_p = jnp.concatenate([jnp.where(oko, cand_p[order], 0.), jnp.zeros(pad, f)])
    fc_tick = jnp.concatenate([jnp.where(oko, cand_t[order], 0), jnp.zeros(pad, jnp.int32)])
    fc_window = jnp.concatenate([jnp.where(oko, cand_w[order], 0), jnp.zeros(pad, jnp.int32)])
    fc_n = oko.sum().astype(jnp.int32)
    sp = spots(w, cfg, pos, eye, look, fc_pos, fc_n, sit, sit_prey, E_.visited[e], keep)
    # ---- mates ----
    mm = E_.mate_known[e] & E_.alive & (jnp.arange(C.E) != e)
    mv = lambda a, fill: _compact(mm, C.MATES, a, fill=(fill,))[0]
    mtgt_ok = (E_.act_kind[:, None] == _MOVE[None]).any(-1)
    m_pos = mv(E_.pos, jnp.nan)
    m_tgt = mv(jnp.where(mtgt_ok[:, None], E_.act_tgt, jnp.nan), jnp.nan)
    m_strike = mv(E_.strike_at, -1)
    m_hp = mv(E_.hp / cfg.e_health, jnp.nan)
    m_n = mm.sum().astype(jnp.int32)
    m_hasid = jnp.arange(C.MATES) < m_n
    # mateSeen: share of mates the player (last eye/look) sees
    msee = jax.vmap(lambda q: (jnp.degrees(jnp.arccos(jnp.clip(jnp.sum(_norm(look) * _norm(q + jnp.array([0., 1.6, 0.], f) - eye)), -1, 1))) <= cfg.screen_half_angle)
                    & W.clear(w, cfg, eye, q + jnp.array([0., 1.6, 0.], f)))(jnp.where(m_hasid[:, None], m_pos, pos))
    mate_seen = jnp.where((m_n > 0) & known, (msee & m_hasid).sum() / jnp.maximum(m_n, 1), nan).astype(f)
    # pack (kin near the prey) and chase_held
    oth = E_.alive & (jnp.arange(C.E) != e)
    dpm = jnp.sqrt((E_.pos[:, 0] - spos[0]) ** 2 + (E_.pos[:, 2] - spos[2]) ** 2)
    pack = jnp.where(known, jnp.minimum(1., (oth & (dpm <= ENGAGE)).sum() / 2.), nan).astype(f)
    sees_now = oth & E_.seen_direct & ((now - E_.seen_tick) < cfg.perceive_every) & (E_.seen_tick >= 0) & E_.mate_known[e]
    chase_held = jnp.where(known & (sees_now & (dpm < flat_d)).any(), 1., 0.).astype(f)
    # ---- evidence age ----
    ht = jnp.where(heard_ok, E_.heard_tick[e], -2 ** 30); st = jnp.where(known, stick, -2 ** 30)
    hnt = jnp.where(hint_ok, hint_tick, -2 ** 30)
    newest = jnp.maximum(jnp.maximum(ht, st), hnt)
    evidence = jnp.where(newest > -2 ** 29, jnp.maximum(0, now - newest) / 20., nan).astype(f)
    sig_run = (E_.act_kind[e] == _SIGAD).any() & (E_.act_t[e] < 200)
    ctx = Ctx(tick=now.astype(jnp.int32), here=pos, eye=eye, look=look, prey=prey, prey_vel=vel, may_strike=strike, sit=sit,
               hunt_on=(newest > now - CONTACT) if cfg.contact_gate else jnp.array(True), hunt=hunt.astype(f), spot_pos=sp[0], spot_conc=sp[1], spot_exp=sp[2], spot_sight=sp[3], spot_fresh=sp[4], spot_n=sp[5],
               fc_pos=fc_pos, fc_p=fc_p, fc_tick=fc_tick, fc_window=fc_window, fc_n=fc_n,
               m_pos=m_pos, m_tgt=m_tgt, m_strike=m_strike, m_hp=m_hp, m_hasid=m_hasid, m_n=m_n,
               pack=pack, stall=((now - state.round_start) / 20.).astype(f), rock_in=E_.rock_cd[e].astype(f), mate_seen=mate_seen, chase_held=chase_held,
               allies=m_n.astype(f), intrusion=intrusion, evidence_age=evidence, caller_dist=E_.caller_dist[e].astype(f),
               side_deaths=jnp.zeros(3, f), habit=jnp.where(known, jnp.zeros(4, f), jnp.full(4, jnp.nan, f)),
               heard=E_.heard_sig[e].astype(f), reply=E_.reply[e].astype(f),
               signal_ready=(cfg.signal_on > 0) & ((now - E_.last_sig[e] >= 200) if cfg.sig_fix else ~sig_run), reply_ready=E_.reply_ready[e] & (cfg.signal_on > 0),
               no_route=nan3, dig_breach=jnp.full(4, jnp.nan, f), build_seconds=nan, quiet_side=jnp.int32(-1))
    if state.mem is None: return ctx
    return M.apply(ctx, state, cfg, e, known, spos, pos, hp, s_now, intrusion, dpm, pe, plook)    # flagged exact inputs / memory (memory.py)
