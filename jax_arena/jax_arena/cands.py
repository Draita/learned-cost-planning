"""Candidate set + 71 features of one Echo decision: exact port of HuntPlanner.terrain / think() offers / Actions preconditions on the start state /
policed() / x(). Pure, jittable, single-world; cfg static. Pass `curious` (bool) to allow the peek goal's watch action (Goals: motives.curiosity > 0).
Java facts reproduced: policed keeps the FIRST applicable action per non-move kind, so signalC/signalD only ever offer /m0 (slots m1, m2, near stay masked);
x(signalC/mI) lists mates with an id by distance without the signal range, the offer uses the range; guards_exit is NaN (exits treated as null)."""
import math
from typing import NamedTuple
import numpy as np
import jax, jax.numpy as jnp
from . import consts as C, world as Wd
from .state import Ctx

DX = jnp.array([1, 1, 0, -1, -1, -1, 0, 1], jnp.int32)
DZ = jnp.array([0, 1, 1, 1, 0, -1, -1, -1], jnp.int32)
COVER_COS, COVER_DIST, ESC_R, CHASE_SECONDS, NEAR_MATES, NLOUD = math.cos(math.radians(30)), 14.0, Wd.ESC_R, 10.0, 16.0, 256
fin = jnp.isfinite
FLAT_MASKED = ("break", "climb")   # Cfg.flat: masked candidate kinds (jax_arena/flat.py)
_K = C.K
_X = C.X

class Extra(NamedTuple):
    """Optional planner inputs Ctx does not carry. reserved: Vec.cell positions (x+.5, y, z+.5) of spots packmates hold (all NaN = Java null);
    exits: predictor exits (x, y, z, odds), NaN rows unused; exits_known: Java exits != null. Default (None): reserved derived from the 3x3x3 cells around
    packmate targets, exits unknown (guards_exit NaN)."""
    reserved: jnp.ndarray; exits: jnp.ndarray; exits_known: jnp.ndarray

_OFF = jnp.asarray(np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)], np.float64))

def default_extra(ctx):
    f = ctx.here.dtype; fl = jnp.floor(ctx.m_tgt)
    cells = (fl[:, None, :] + _OFF[None].astype(f) + jnp.array([.5, 0, .5], f)).reshape(-1, 3)
    return Extra(cells, jnp.full((1, 4), jnp.nan, f), jnp.bool_(False))

class Terr(NamedTuple):
    has_prey: jnp.ndarray; perch: jnp.ndarray; wet: jnp.ndarray; unreach: jnp.ndarray; esc_open: jnp.ndarray; esc_covered: jnp.ndarray
    escape: jnp.ndarray; held: jnp.ndarray          # bool[8]
    breach: jnp.ndarray; breach_s: jnp.ndarray; climb_to: jnp.ndarray   # f[3] cell (NaN none), seconds, feet height (NaN none)

def _light(w, cfg, x, y, z):
    """Room.light with Java's ring scan that keeps scanning while the column found gives 0 (Wd.light stops at the first open column)."""
    i, k = x - cfg.x0, z - cfg.z0
    inb = (i >= 0) & (k >= 0) & (i < cfg.W) & (k < cfg.D)
    ic, kc = jnp.clip(i, 0, cfg.W - 1), jnp.clip(k, 0, cfg.D - 1)
    rd, rr = Wd.ring_cols(w, cfg, i, k)
    val = jnp.where(rd, 4, 15) - Wd._RING[:, 2]
    ok = (y > rr) & (val > 0)
    ring = jnp.where(ok.any(), val[jnp.argmax(ok)], 0)
    l = jnp.where(inb, jnp.where(y > w.roof[ic, kc], jnp.where(w.dark[ic, kc], 4, 15), ring), 0)
    tl = 14 - jnp.abs(w.torch[:, 0] - x) - jnp.abs(w.torch[:, 1] - y) - jnp.abs(w.torch[:, 2] - z)
    tl = jnp.where(jnp.arange(C.NTORCH) < w.torch_n, tl, -99)
    return jnp.maximum(l, jnp.max(tl))

def _hyp(a, b): return jnp.sqrt(a * a + b * b)

def xtab_jax(w, cfg, here, eye, P):
    """Exposure table: for each target P[q] the fraction of 3 clear rays eye -> points on the way from `here` to P[q] (+1.6 up); NaN without an eye."""
    f = here.dtype; nan = jnp.asarray(jnp.nan, f); has_eye = fin(eye[0])
    def expo(tp):
        pts = here + (tp - here) * jnp.array([.25, .5, .75], f)[:, None] + jnp.array([0, 1.6, 0], f)
        n = jax.vmap(lambda p: Wd.clear(w, cfg, eye, p))(pts).sum()
        return jnp.where(has_eye, n / 3.0, nan)
    return jax.vmap(expo)(P)

def loud_jax(w, cfg, here, tp):
    """route_loud: mean loudness of the cells under the straight route here -> tp (Java: n = ceil(dist) samples; fixed NLOUD buffer here)."""
    f = here.dtype
    n = jnp.maximum(1, jnp.ceil(Wd.dist(here, tp))); ii = jnp.arange(1, NLOUD + 1, dtype=f)
    v = here + (tp - here) * (ii / n)[:, None]; vc = Wd.bcell(v)
    ld = jax.vmap(lambda a, b, c: Wd.loudness(w, cfg, a, b - 1, c))(vc[:, 0], vc[:, 1], vc[:, 2])
    return jnp.where(ii <= n, ld, 0.0).sum() / n

def light_jax(w, cfg, tp):
    tc = Wd.bcell(tp)
    return _light(w, cfg, tc[0], tc[1], tc[2]) / 15.0

def _along_dir(prey, p, d):
    """HuntPlanner.along: p within COVER_DIST of the prey and within 30 degrees of escape direction d."""
    ox, oz = p[..., 0] - prey[0], p[..., 2] - prey[2]
    l = _hyp(ox, oz); dx, dz = DX[d].astype(ox.dtype), DZ[d].astype(ox.dtype)
    ls = jnp.where(l < 1, 1.0, l)
    return jnp.where(l > COVER_DIST, False, jnp.where(l < 1, True, (ox * dx + oz * dz) / (ls * _hyp(dx, dz)) >= COVER_COS))

def terrain(w, cfg, ctx):
    f = ctx.here.dtype; prey = ctx.prey; has = fin(prey[0])
    cell = Wd.bcell(jnp.where(has, prey, 0.0)); x, y, z = cell[0], cell[1], cell[2]
    top = jnp.max(jax.vmap(lambda a, b: Wd.floor_at(w, cfg, a, y, b))(x + DX, z + DZ))
    perch = (y - top).astype(f)
    wet = (Wd.liquid(w, cfg, x, y, z) | Wd.liquid(w, cfg, x, y + 1, z)).astype(f)
    unreach = (fin(ctx.no_route[0]) & (Wd.dist(ctx.no_route, prey) <= 3)).astype(f)

    def runs(dx, dz):
        def body(i, c):
            h, ok = c; cx, cz = x + dx * i, z + dz * i; fl = Wd.floor_at(w, cfg, cx, h, cz).astype(jnp.int32)
            bad = (fl - h > 1) | (h - fl > 3) | Wd.solid(w, cfg, cx, fl + 1, cz) | Wd.hazard(w, cfg, cx, fl, cz) | Wd.hazard(w, cfg, cx, fl - 1, cz)
            return fl, ok & ~bad
        return jax.lax.fori_loop(1, ESC_R + 1, body, (y, jnp.bool_(True)))[1]
    esc = jax.vmap(runs)(DX, DZ) & has
    mv = jnp.arange(C.MATES) < ctx.m_n
    mt = fin(ctx.m_tgt[:, 0])
    held = jax.vmap(lambda d: jnp.any(mv & (_along_dir(prey, ctx.m_pos, d) | (mt & _along_dir(prey, ctx.m_tgt, d)))))(jnp.arange(8)) & esc
    n, c = esc.sum(), (esc & held).sum()
    esc_open = n / 8.0; esc_cov = jnp.where(n == 0, 0.0, c / jnp.maximum(n, 1))

    rate = cfg.echo_break_rate
    def breakable(a, b, cc):
        s = Wd.break_seconds(w, cfg, a, b, cc)
        return Wd.solid(w, cfg, a, b, cc) & (s > 0) & (s / rate <= cfg.break_max) if rate > 0 else jnp.bool_(False)
    # wall(): first solid cell at the prey's feet / head height on the way from the prey towards `from`, at most 4 blocks
    dx, dz = ctx.here[0] - prey[0], ctx.here[2] - prey[2]; l = _hyp(dx, dz); ls = jnp.where(l < 1, 1.0, l)
    t = .5 * jnp.arange(1, 9, dtype=f)
    cx = jnp.floor(prey[0] + dx / ls * t).astype(jnp.int32); cz = jnp.floor(prey[2] + dz / ls * t).astype(jnp.int32)
    sol = jax.vmap(lambda a, b: jnp.stack([Wd.solid(w, cfg, a, y, b), Wd.solid(w, cfg, a, y + 1, b)]))(cx, cz) & (t <= jnp.minimum(4.0, l))[:, None] & (l >= 1)
    k = jnp.argmax(sol.reshape(-1)); wc = jnp.stack([cx[k // 2], y + k % 2, cz[k // 2]])
    wall_ok = sol.any() & breakable(wc[0], wc[1], wc[2])
    down = jnp.stack([x, y - 1, z])
    a_ok = (perch >= 2) & breakable(x, y - 1, z)
    b_ok = ~a_ok & ((esc_open <= .125) | (unreach == 1)) & wall_ok
    has_b = has & (a_ok | b_ok)
    bcell = jnp.where(a_ok, down, wc)
    # dig / coop / charge override from the planner context (cell and/or seconds)
    ov = fin(ctx.dig_breach[:3]).all()
    bcell = jnp.where(ov, ctx.dig_breach[:3].astype(jnp.int32), bcell)
    has_b = has_b | (has & ov)
    secs = jnp.where(rate > 0, Wd.break_seconds(w, cfg, bcell[0], bcell[1], bcell[2]) / max(rate, 1e-30), jnp.nan).astype(f)
    secs = jnp.where(fin(ctx.dig_breach[3]), ctx.dig_breach[3], secs)
    climb = jnp.where(has & (perch >= 2) & (perch <= cfg.climb_max), y.astype(f), jnp.nan)
    nan = jnp.asarray(jnp.nan, f)
    return Terr(has, jnp.where(has, perch, nan), jnp.where(has, wet, nan), jnp.where(has, unreach, nan), jnp.where(has, esc_open, nan),
                jnp.where(has, esc_cov, nan), esc, held, jnp.where(has_b, bcell.astype(f), nan), jnp.where(has_b, secs, nan), climb)

# ---- static slot tables ----
_KIND = np.zeros(C.MC, np.int32); _MODE = np.zeros(C.MC, np.int32)
for _r in range(3):
    for _g in range(3): _KIND[C.SLOT_MOVE + 3 * _r + _g] = _g
_KIND[C.SLOT_WAIT] = _K["wait"]
for _i, _n in enumerate(C.OTHER_KINDS): _KIND[C.SLOT_OTHER + _i] = _K[_n]
for _m in range(4): _KIND[C.SLOT_SIGC + _m] = _K["signalC"]; _KIND[C.SLOT_SIGD + _m] = _K["signalD"]; _MODE[C.SLOT_SIGC + _m] = _MODE[C.SLOT_SIGD + _m] = _m
_SLOT = {n: C.SLOT_OTHER + i for i, n in enumerate(C.OTHER_KINDS)}
_KIND_X = _KIND.copy()
for _i, _n in enumerate(C.XKINDS): _KIND_X[C.SLOT_XACT + _i] = _K[_n]     # Cfg.mate_actions: the 3 spare signalC slots carry hold / toward_mate / flank

def candidates(w, cfg, ctx: Ctx, curious=False, extra=None):
    extra = default_extra(ctx) if extra is None else extra
    f = ctx.here.dtype; nan = jnp.asarray(jnp.nan, f); inf = jnp.asarray(jnp.inf, f)
    t = terrain(w, cfg, ctx)
    here, eye, look, prey, hunt, sit = ctx.here, ctx.eye, ctx.look, ctx.prey, ctx.hunt, ctx.sit
    has_eye = fin(eye[0]); has_prey = t.has_prey
    sp, sidx = ctx.spot_pos, jnp.arange(C.MS); sval = sidx < ctx.spot_n
    ms = ctx.may_strike; on = ctx.hunt_on
    dist = lambda a, b: Wd.dist(a, b)
    fcv = jnp.arange(C.MF) < ctx.fc_n; fcd = dist(ctx.fc_pos, here)
    # startState: near = nearest forecast when the prey is seen within strike range + 2
    near = jnp.where(hunt[0] <= cfg.strike_range + 2, jnp.where(ctx.fc_n > 0, jnp.argmin(jnp.where(fcv, fcd, inf)), 0), -1)
    wok = fcv & (near != jnp.arange(C.MF)) & (ctx.tick <= ctx.fc_tick + ctx.fc_window) & (fcd <= cfg.strike_range)
    wj = jnp.argmax(wok).astype(jnp.int32)
    # holds (spot 0 only applies at the start state)
    off = lambda d: jnp.abs(_hyp(sp[0, 0] - prey[0], sp[0, 2] - prey[2]) - d) <= 3
    amb = sit[0] & off(cfg.ambush_dist); shd = ~sit[0] & sit[1] & off(cfg.shadow_dist)
    fol = ~(sit[0] | sit[1]) & ~sit[4] & sit[3] & ctx.spot_conc[0] & off(cfg.follow_dist)
    lookn = look / jnp.maximum(jnp.sqrt((look * look).sum()), 1e-9)
    to = sp[0] + jnp.array([0, 1.6, 0], f) - eye
    ang = jnp.degrees(jnp.arccos(jnp.clip((lookn * to / jnp.sqrt((to * to).sum())).sum(), -1, 1)))
    d0 = dist(eye, sp[0])
    wat = curious & fin(eye[0]) & fin(look[0]) & ctx.spot_sight[0] & (d0 >= 8) & (d0 <= .6 * cfg.sight_range) & (ang > cfg.screen_half_angle + 10)
    # far feint spot
    dp = dist(sp, prey); fok = sval & (sidx >= 1) & ctx.spot_conc & (dp >= 8) & (dp <= 24) & has_prey & ms
    far = jnp.argmax(jnp.where(fok, dp, -inf)).astype(jnp.int32)
    # mates, recipients
    mv = (jnp.arange(C.MATES) < ctx.m_n) & ctx.m_hasid
    md = jnp.where(mv, dist(ctx.m_pos, here), inf); order = jnp.argsort(md, stable=True)
    known = (md <= cfg.signal_range).sum()
    sig = ctx.signal_ready & on & (cfg.signal_on > 0); rep = ctx.reply_ready & on & (cfg.signal_on > 0)
    # moves: top K spots by chance - cost
    run_on = ms & ((ctx.intrusion > 0) | sit[4] | sit[2])
    leg_on = sit[3] & has_eye
    P = jnp.concatenate([sp, jnp.zeros((4, 3), f)])          # exposure targets: spots, then prey, wait target, breach, climb target
    ptv = jnp.where(has_prey, prey, here)
    wtp = jnp.where(wj < ctx.fc_n, ctx.fc_pos[wj], here)
    btp = jnp.where(fin(t.breach[0]), t.breach + jnp.array([.5, 0, .5], f), here)   # Java breach = Vec.cell (x+.5, y, z+.5)
    ctp = jnp.where(has_prey & fin(t.climb_to), jnp.stack([prey[0], t.climb_to, prey[2]]), here)
    P = P.at[C.MS].set(ptv).at[C.MS + 1].set(wtp).at[C.MS + 2].set(btp).at[C.MS + 3].set(ctp)
    if cfg.kernels == "fused":
        from . import warp_fused
        xtab = warp_fused.xtab(w, cfg, here, eye, P)       # ONE Warp launch for the 32 targets x 3 rays (supports omniscient: Wd.clear short-circuits there too)
    else:
        xtab = xtab_jax(w, cfg, here, eye, P)
    leg = jnp.where(leg_on, xtab[:C.MS], 0.0)
    dsp = dist(sp, here)
    lean = jnp.where(has_eye & (ctx.fc_n == 0) & ctx.spot_fresh, .02 * dist(sp, eye), 0.0)
    gait = [(.2, cfg.speed_sneak, cfg.quiet_risk), (.6, cfg.speed_walk, cfg.walk_risk), (.1, cfg.speed_run, cfg.walk_risk * .3)]
    def score(g):
        fa, sd, rk = gait[g]
        chance = 1.0 * (1 - ctx.spot_exp * fa) * (1 - .3 * leg)
        cost = dsp * 1.25 / sd * .05 + ctx.spot_exp * rk + leg * rk * dsp / 10 + lean
        return chance - cost
    sc = jnp.maximum(score(0), score(1)); sc = jnp.where(run_on, jnp.maximum(sc, score(2)), sc)
    cand = sval & (sidx >= 1)
    K = min(max(1, cfg.k_spots), C.K_SPOTS)
    topi = jnp.argsort(jnp.where(cand, -sc, inf), stable=True)[:3].astype(jnp.int32)
    nmov = jnp.minimum(cand.sum(), K)
    rk3 = jnp.arange(3)
    mmask = jnp.repeat(rk3 < nmov, 3) & jnp.tile(jnp.array([True, True, False]), 3) | jnp.repeat(rk3 < nmov, 3) & jnp.tile(jnp.array([False, False, True]), 3) & run_on
    # other kinds
    other = {"attack": ms & (near >= 0), "chase": (sit[2] & ~sit[3] & ms) | ((ctx.intrusion > 0) & ms & (hunt[2] <= CHASE_SECONDS)),
             "ambush": amb, "shadow": shd, "follow": fol, "watch": wat,
             "throw": ms & has_eye & (cfg.rock_max_range > 0) & (ctx.rock_in <= 0) & ctx.spot_sight[0] & (dist(sp[0], prey) <= cfg.rock_max_range),
             "break": ms & fin(t.breach[0]), "climb": ms & (fin(t.climb_to) | fin(ctx.build_seconds)), "feint": fok.any(),
             "signalA": sig, "signalB": sig, "signalE": rep, "signalF": rep}
    if cfg.flat: other.update({n: jnp.zeros_like(other[n]) for n in FLAT_MASKED})   # curriculum stage 1: no dig / build / pillar kinds
    omask = jnp.stack([other[n] for n in C.OTHER_KINDS])
    smask = jnp.zeros(C.MC, bool).at[C.SLOT_SIGC].set(sig & (known >= 1)).at[C.SLOT_SIGD].set(sig & (known >= 1))
    mask = jnp.concatenate([mmask, wok.any()[None], omask, smask[C.SLOT_SIGC:]])
    mask = mask & on
    mask = mask & (mask.sum() >= 2)
    mtp = ftp = here
    if cfg.mate_actions:     # offered only where the decision exists anyway (>= 2 other candidates), so `need` is unchanged
        mvl = jnp.arange(C.MATES) < ctx.m_n; mdn = jnp.where(mvl, dist(ctx.m_pos, here), inf); jm = jnp.argmin(mdn); mp = ctx.m_pos[jm]
        have = mvl.any() & mask.any(); farm = mdn[jm] > 6.0
        dd = (ptv - mp) * jnp.array([1., 0., 1.], f); fdir = dd / jnp.maximum(jnp.sqrt((dd * dd).sum()), 1e-6)
        ftp = ptv + C.FLANK_R * fdir; i_ = jnp.clip(jnp.floor(ftp[0]).astype(jnp.int32) - cfg.x0, 1, cfg.W - 2); k_ = jnp.clip(jnp.floor(ftp[2]).astype(jnp.int32) - cfg.z0, 1, cfg.D - 2)
        ftp = jnp.stack([i_ + cfg.x0 + .5, w.gh[i_, k_].astype(f), k_ + cfg.z0 + .5]); mtp = jnp.where(mvl.any(), mp, here)
        mask = mask.at[C.SLOT_XACT].set(have & farm).at[C.SLOT_XACT + 1].set(have & farm).at[C.SLOT_XACT + 2].set(have & has_prey)

    kind = jnp.asarray(_KIND_X if cfg.mate_actions else _KIND); mode = jnp.asarray(_MODE)
    idx = jnp.zeros(C.MC, jnp.int32).at[:9].set(jnp.repeat(topi, 3)).at[C.SLOT_WAIT].set(wj).at[_SLOT["feint"]].set(far)
    idx = idx.at[C.SLOT_SIGC:C.SLOT_SIGC + 4].set(jnp.arange(4)).at[C.SLOT_SIGD:].set(jnp.arange(4))

    scl = dict(mtp=mtp, ftp=ftp, here=here, eye=eye, lookn=lookn, prey=prey, ptv=ptv, wtp=wtp, btp=btp, ctp=ctp, has_eye=has_eye, has_prey=has_prey, xtab=xtab, extra=extra, order=order, md=md, mv=mv)
    if cfg.kernels == "fused" and cfg.feat > 0:
        from . import warp_fused
        tps = jax.vmap(lambda k, i: _slot_tp(ctx, t, scl, k, i))(kind, idx)       # every slot's target first, then route_loud + spot_light in ONE launch
        loud, light = warp_fused.loud_light(w, cfg, here, tps)
        x, tgt = jax.vmap(lambda k, i, m, a, b: _feat(w, cfg, ctx, t, scl, k, i, m, (a, b)))(kind, idx, mode, loud.astype(f), light.astype(f))
    else:
        feat = lambda k, i, m: _feat(w, cfg, ctx, t, scl, k, i, m)
        x, tgt = jax.vmap(feat)(kind, idx, mode)
    x = jnp.where(mask[:, None], x, jnp.asarray(jnp.nan, x.dtype))
    return x, kind, idx, tgt, mask

def _slot_tp(ctx, t, s, k, i):
    """tp: where the action of slot (k, i) takes place (Java's identity fallback to here.pos())."""
    is_ = lambda *ns: jnp.isin(k, jnp.array([_K[n] for n in ns]))
    onSpot = (k <= 2) | is_("ambush", "shadow", "follow", "watch", "feint")
    isPrey = is_("throw", "attack", "chase")
    spi = ctx.spot_pos[jnp.clip(i, 0, C.MS - 1)]
    tp = jnp.where(onSpot, spi, jnp.where(isPrey, s["ptv"], jnp.where(k == _K["break"], s["btp"], jnp.where(k == _K["climb"], s["ctp"],
         jnp.where(k == _K["wait"], s["wtp"], s["here"])))))
    return jnp.where(k == _K["toward_mate"], s["mtp"], jnp.where(k == _K["flank"], s["ftp"], tp))

def _feat(w, cfg, ctx, t, s, k, i, m, ll=None):
    """ll: optional precomputed (route_loud, spot_light) scalars of this slot (Cfg.kernels == "fused"); None = compute here."""
    f = ctx.here.dtype; nan = jnp.asarray(jnp.nan, f)
    here, eye, prey, hunt, sit = s["here"], s["eye"], s["prey"], ctx.hunt, ctx.sit
    has_eye, has_prey = s["has_eye"], s["has_prey"]
    sp = ctx.spot_pos
    isM = k <= 2
    is_ = lambda *ns: jnp.isin(k, jnp.array([_K[n] for n in ns]))
    onSpot = isM | is_("ambush", "shadow", "follow", "watch", "feint")
    isPrey = is_("throw", "attack", "chase")
    ic = jnp.clip(i, 0, C.MS - 1)
    spi = sp[ic]
    tp = _slot_tp(ctx, t, s, k, i)
    pt = jnp.where(isPrey, C.MS, jnp.where(k == _K["wait"], C.MS + 1, jnp.where(k == _K["break"], C.MS + 2, jnp.where(k == _K["climb"], C.MS + 3, 0))))
    fb = jnp.where(isPrey, ~has_prey, jnp.where(k == _K["break"], ~fin(t.breach[0]), jnp.where(k == _K["climb"], ~(has_prey & fin(t.climb_to)),
         jnp.where(k == _K["wait"], ~(i < ctx.fc_n), True))))
    atHere = ~onSpot & fb
    tab = s["xtab"]
    expo = jnp.where(onSpot, tab[ic], jnp.where(atHere, 0.0, tab[pt]))
    X = [nan] * C.XN
    S = lambda n, v: X.__setitem__(_X[n], jnp.asarray(v, f))
    hd = hunt[0]
    X[0] = jnp.where(hd >= 99, nan, jnp.minimum(99.0, hd)); X[1] = hunt[1]; X[2] = hunt[2]; X[3] = hunt[3]
    X[4] = ctx.spot_conc[0].astype(f); X[5] = ctx.spot_exp[0]; X[6] = ctx.pack
    X[7], X[8], X[9] = sit[0].astype(f), sit[1].astype(f), sit[2].astype(f); X[10] = hunt[4]
    S("travel_time", Wd.dist(here, tp) / cfg.speed_walk)
    S("route_exposure", jnp.where(has_eye, expo, nan))
    S("cover_on_arrival", jnp.where(has_eye, jnp.where(onSpot, ctx.spot_conc[ic], jnp.where(atHere, ctx.spot_conc[0], nan)), nan))
    S("evidence_age", jnp.where(has_eye, jnp.where(jnp.isnan(ctx.evidence_age), hunt[2], ctx.evidence_age), nan))
    fcv = jnp.arange(C.MF) < ctx.fc_n
    R = s["extra"].reserved; rv = fin(R[:, 0])
    ref = jnp.where(onSpot, spi, jnp.stack([jnp.floor(tp[0]) + .5, jnp.floor(tp[1]), jnp.floor(tp[2]) + .5]))
    rsv = jnp.where(rv.any(), jnp.any(rv & (jnp.abs(R - ref) < 1e-6).all(-1)).astype(f), nan)
    S("forecast_miss", jnp.where(ctx.fc_n == 0, nan, 1 - jnp.max(jnp.where(fcv, ctx.fc_p, -jnp.inf))))
    if cfg.feat > 0:
        look_ok = has_eye & fin(ctx.look[0])
        ref = jnp.where(isM, tp, here); d = ref - eye; ln = jnp.sqrt((d * d).sum())
        c = (s["lookn"] * d / jnp.where(ln < 1e-6, 1.0, ln)).sum()
        side = jnp.where(ln < 1e-6, 1, jnp.where(c > .5, 0, jnp.where(c < -.5, 2, 1)))
        S("side", jnp.where(look_ok, side, nan))
        S("side_deaths", jnp.where(look_ok, ctx.side_deaths[side], nan))
        S("allies", ctx.allies); S("intrusion", ctx.intrusion); S("chase_held", ctx.chase_held); S("mate_seen", ctx.mate_seen)
        mvl = jnp.arange(C.MATES) < ctx.m_n; tick = ctx.tick
        e = (ctx.m_strike - tick) / 20.0; eok = mvl & (ctx.m_strike >= 0)
        ke = jnp.argmin(jnp.where(eok, jnp.abs(e), jnp.inf))
        md2 = jnp.where(mvl & fin(ctx.m_tgt[:, 0]), Wd.dist(ctx.m_tgt, tp), jnp.inf)
        have = ctx.m_n >= 1
        S("mate_eta", jnp.where(have & eok.any(), e[ke], nan)); S("mate_spot_dist", jnp.where(have & fin(md2.min()), md2.min(), nan))
        for q, (a, b) in enumerate([("sig_a_0", "sig_a_1"), ("sig_b_0", "sig_b_1")]): S(a, ctx.heard[3 * q]); S(b, ctx.heard[3 * q + 1])
        for q, (a, b) in enumerate([("sig_c_0", "sig_c_1"), ("sig_d_0", "sig_d_1")]): S(a, ctx.heard[6 + 3 * q]); S(b, ctx.heard[7 + 3 * q])
        for q, n in enumerate(["sig_a_caller_prey", "sig_b_caller_prey", "sig_c_caller_prey", "sig_d_caller_prey"]): S(n, ctx.heard[3 * q + 2])
        for q, n in enumerate(["reply_e_age", "reply_e_dist", "reply_f_age", "reply_f_dist"]): S(n, ctx.reply[q])
        S("target_perch", t.perch); S("target_wet", t.wet); S("target_unreachable", t.unreach); S("escape_open", t.esc_open); S("escape_covered", t.esc_covered)
        ex = jax.vmap(lambda dd: t.escape[dd] & ~t.held[dd] & _along_dir(prey, tp, dd))(jnp.arange(8)).any()
        S("spot_covers_exit", jnp.where(has_prey, ex.astype(f), nan))
        ext = s["extra"]; ev = fin(ext.exits[:, 0])
        taken = (ctx.m_n >= 0) & jax.vmap(lambda e: jnp.any(mvl & ((Wd.dist(ctx.m_pos, e) <= 4) | (fin(ctx.m_tgt[:, 0]) & (Wd.dist(ctx.m_tgt, e) <= 4)))))(ext.exits[:, :3])
        gd = jnp.max(jnp.where(ev & (Wd.dist(tp, ext.exits[:, :3]) <= 4) & ~taken, ext.exits[:, 3], 0.0))
        S("spot_guards_exit", jnp.where(ext.exits_known & has_prey, gd, nan))
        S("reserved", rsv)
        for q, n in enumerate(["habit_perch", "habit_wet", "habit_shelter", "habit_hurt"]): S(n, ctx.habit[q])
        hpm = mvl & ~jnp.isnan(ctx.m_hp); hn = hpm.sum()
        S("mate_hp", jnp.where((ctx.m_n >= 0) & (hn > 0), jnp.where(hpm, ctx.m_hp, 0).sum() / jnp.maximum(hn, 1), nan))
        S("mates_close", jnp.where((ctx.m_n >= 0) & has_prey, (mvl & (Wd.dist(ctx.m_pos, prey) <= 6)).sum().astype(f), nan))
        S("spot_light", light_jax(w, cfg, tp) if ll is None else ll[1])
        S("route_loud", loud_jax(w, cfg, here, tp) if ll is None else ll[0])
        S("stall_seconds", ctx.stall); S("rock_ready", ctx.rock_in)
        S("prey_dist_eye", jnp.where(has_eye & (hd >= 99), Wd.dist(tp, eye), nan))
        S("rock_margin", jnp.where((k == _K["throw"]) & has_prey, cfg.rock_max_range - Wd.dist(here, prey), nan))
        S("break_seconds", jnp.where(k == _K["break"], t.breach_s, nan))
        S("climb_height", jnp.where((k == _K["climb"]) & fin(t.climb_to), t.climb_to - here[1], nan))
        j = jnp.clip(i, 0, C.MF - 1)
        ttc = jnp.where(k == _K["wait"], jnp.where(i < ctx.fc_n, jnp.maximum(0.0, (ctx.fc_tick[j] - tick) / 20.0), nan),
              jnp.where(is_("attack", "chase", "ambush", "shadow"),
                        jnp.where(has_prey, (Wd.dist(prey, jnp.where(onSpot, spi, here)) - cfg.strike_range) / cfg.speed_run, nan), nan))
        S("time_to_contact", ttc)
        cc = jnp.where(k == _K["wait"], here, spi)
        fsum = jnp.where(fcv & (Wd.dist(ctx.fc_pos, cc) <= cfg.strike_range), ctx.fc_p, 0.0).sum()
        S("forecast_cover_at_spot", jnp.where(isM | is_("ambush", "watch", "wait"), jnp.where(ctx.fc_n == 0, nan, fsum), nan))
        gm = isM | is_("feint", "watch")
        S("spot_gain_exposure", jnp.where(gm, ctx.spot_exp[ic] - ctx.spot_exp[0], nan))
        S("spot_gain_dist", jnp.where(gm & has_prey, Wd.dist(spi, prey) - Wd.dist(here, prey), nan))
        S("lead_blocks", jnp.where(isPrey & fin(ctx.prey_vel[0]), _hyp(ctx.prey_vel[0], ctx.prey_vel[2]) * (cfg.rock_windup + 20), nan))
        # signals
        isAB = is_("signalA", "signalB"); isCD = is_("signalC", "signalD"); isEF = is_("signalE", "signalF")
        order, md, mvv = s["order"], s["md"], s["mv"]
        inrange = md <= cfg.signal_range
        near_ = md <= NEAR_MATES
        selm = jnp.where(isAB, inrange, jnp.where(m == 3, near_, jnp.arange(C.MATES) == order[jnp.clip(m, 0, C.MATES - 1)]))
        selm = selm & mvv & jnp.where(isCD & (m < 3), m < mvv.sum(), True)
        cnt = selm.sum()
        rd = jnp.where(selm, md, jnp.inf).min()
        es = (ctx.m_strike - tick) / 20.0; eo = selm & (ctx.m_strike >= 0)
        ke = jnp.argmin(jnp.where(eo, jnp.abs(es), jnp.inf))
        X[_X["addr_count"]] = jnp.where(isEF, 1.0, jnp.where(isAB | isCD, cnt.astype(f), nan))
        X[_X["addr_dist"]] = jnp.where(isEF, ctx.caller_dist, jnp.where(isAB | isCD, jnp.where(cnt > 0, rd, nan), nan))
        X[_X["addr_eta"]] = jnp.where((isAB | isCD) & eo.any(), es[ke], nan)
    return jnp.stack([jnp.asarray(v, f) for v in X]), tp

def names(kind, idx, mask):
    """Java names of the masked slots (host side)."""
    out = []
    for k, i, m in zip(np.asarray(kind), np.asarray(idx), np.asarray(mask)):
        if not m: continue
        n = C.KINDS[int(k)] if int(k) < len(C.KINDS) else C.XKINDS[int(k) - len(C.KINDS)]
        if n.startswith("move"): out.append("move/%d/%s" % (i, n[-1]))
        elif n in ("wait", "ambush", "shadow", "follow", "watch", "feint"): out.append("%s/%d" % (n, i))
        elif n in ("signalC", "signalD"): out.append(n + ("/near" if i == 3 else "/m%d" % i))
        else: out.append(n)
    return out
