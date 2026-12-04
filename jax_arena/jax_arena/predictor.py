"""Live player predictor (Cfg.predictor) = Java PlayerPredictor(15, 30, 60) as Arena.feedLive runs it (every 20 ticks from round start, reset per round),
reduced to what HuntBrain.forecasts reads: the visit guesses of the spatial techniques (Spatial.predict) with their learned scores, plus the room-exit
priors of FloodSpace (opening technique + exit forecasts). Parity: tests/test_predictor.py against scripts/java/PredictorParity.java.
Ported exactly: the 8 techniques live in the arena (gaze, raycast, attention, glances, approach, occupancy, route, familiar; entrance/return/unfinished need
facts the arena never sets; rules/plans are excluded by HuntBrain), HashMap iteration order for ties (record hashCode, table size), windows every
max(20, 10 s) ticks lasting 20 s ticks, the interval hazard (Score.interval / progress) and the decayed Laplace score (Score.update, .999 per step).
Approximated: exit priors (FloodSpace.exitPrior) keyed by the opening's 4-block cell from the cached scan (extra.Scan); timed exit odds (exitTiming, >= 3
trials) are not kept, so exit forecasts always use the prior at the sighting tick. Floats are f32 (Java double; hazard is float in Java too)."""
from typing import NamedTuple
import jax, jax.numpy as jnp

HZ = (15, 30, 60); TECH = ("gaze", "raycast", "attention", "glances", "approach", "occupancy", "route", "familiar")
F, S, NI, NE, NT = 64, 3, 4, 8, len(TECH)
INTERVALS = (5, 15, 30, 60, 120, 180, 300)
def _bounds(h):
    b = []
    while not b or b[-1] < h: i = len(b); b.append(INTERVALS[i] if i < len(INTERVALS) and INTERVALS[i] < h else h)
    return b
BOUNDS = [_bounds(h) for h in HZ]
i32, f32 = jnp.int32, jnp.float32
BIG = 2 ** 30

class Pred(NamedTuple):
    cell: object; gaze: object; tick: object; ok: object; step: object; rs: object          # trail (oldest .. newest = now), step, round start
    cnt: object; w: object; pos: object; el: object; hw: object; hp: object; hzon: object; last: object; seeded: object   # Score per (horizon, technique)
    nxt: object; ws: object; wlive: object; wint: object; worg: object; wtr: object; wcell: object; wdel: object        # windows per (horizon, slot)
    g_ok: object; g_dest: object; g_p: object; g_eta: object                                                              # guesses (HuntBrain-visible)
    was_room: object; outside: object; entry: object; leaves: object; same: object; use_key: object; use_n: object; prev_ex: object  # FloodSpace exit memory
    lv_pos: object; lv_p: object; lv_dt: object                                                                           # 2 live + 2 exit forecasts (relative tick)

def init(rs=-BIG):
    z3 = lambda *s, d=f32: jnp.zeros(s, d)
    nan = lambda *s: jnp.full(s, jnp.nan, f32)
    H = len(HZ)
    return Pred(z3(F, 3, d=i32), z3(F, 3, d=i32), jnp.full(F, -BIG, i32), z3(F, d=bool), i32(0), i32(rs),
                z3(H, NT, d=i32), z3(H, NT), z3(H, NT), z3(H, NT), z3(H, NT, NI), z3(H, NT, NI), z3(H, NT, d=bool), z3(H, NT, d=i32), z3(H, NT, d=bool),
                jnp.full(H, -BIG, i32), z3(H, S, d=i32), z3(H, S, d=bool), z3(H, S, d=i32), z3(H, S, 3, d=i32), z3(H, S, NT, d=bool), z3(H, S, NT, 3, d=i32), jnp.full((H, S, NT), jnp.inf, f32),
                z3(H, NT, d=bool), z3(H, NT, 3, d=i32), z3(H, NT), jnp.full((H, NT), -1., f32),
                jnp.array(False), nan(3), nan(3), f32(0), f32(0), z3(NE, 3, d=i32), z3(NE), nan(NE, 4),
                nan(4, 3), z3(4), z3(4, d=i32))

def grid(c): return jnp.stack([c[..., 0] // 8 * 8, c[..., 1] // 4 * 4, c[..., 2] // 8 * 8], -1)
def dist(a, b): return jnp.sqrt(((a - b).astype(f32) ** 2).sum(-1))

def _pick(keys, call, val, elig):
    """Java HashMap built by merge() on the frames where `call` (key = keys[i]): the first entry in iteration order among eligible keys with the
    largest val (val/elig per frame; only a key's first frame counts). Iteration = bucket of the record hash in the final table, then newest first
    (merge links a new key at the bin head; resizes keep bin order). The table resizes at the start of a merge once size > .75 cap, and when a new
    key lands on a bin of >= 7 while the table is < 64 (treeifyBin). -> (found, frame index)."""
    ar = jnp.arange(F)
    same = (keys[:, None, :] == keys[None, :, :]).all(-1)
    first = call & ~(same & call[None, :] & (ar[None, :] < ar[:, None])).any(1)
    h = (keys[:, 0] * 31 + keys[:, 1]) * 31 + keys[:, 2]
    hs = h ^ jax.lax.shift_right_logical(h, i32(16))
    def put(i, c):
        cap, size = c; ci, fi = call[i], first[i]
        cap = jnp.where(ci & (size > cap * 3 // 4), cap * 2, cap)
        chain = (first & (ar < i) & ((hs & (cap - 1)) == (hs[i] & (cap - 1)))).sum()
        return jnp.where(fi & (chain >= 7) & (cap < 64), cap * 2, cap), size + fi.astype(i32)
    cap, _ = jax.lax.fori_loop(0, F, put, (i32(16), i32(0)))
    idx = hs & (cap - 1)
    cand = first & elig
    best = jnp.max(jnp.where(cand, val, -jnp.inf))
    j = jnp.argmin(jnp.where(cand & (val == best), idx * F + (F - 1 - ar), BIG))
    return cand.any(), j

def techniques(P, s):
    """Spatial.predict for horizon s on the trail -> (ok bool[NT], target i32[NT, 3]) in TECH order (add(): eta = max(.5, d / 4) <= 1.5 s)."""
    L = F - 1; now = P.tick[L]; here = P.cell[L]; gz = P.gaze[L]; ar = jnp.arange(F)
    m = P.ok & (P.tick >= now - max(100, min(1200, s * 60)))
    nfr = m.sum(); prev_m = jnp.concatenate([jnp.zeros(1, bool), m[:-1]])
    same = lambda k: (k[:, None, :] == k[None, :, :]).all(-1)
    # attention / glances over grid(gaze)
    gk = grid(P.gaze); sg = same(gk); wt = jnp.exp(-(now - P.tick).astype(f32) / 240.)
    cnt = (sg & m[None]).sum(1); a_ok, a_j = _pick(gk, m, (sg * (m * wt)[None]).sum(1), cnt >= 3)
    rstart = m & (~prev_m | (gk != jnp.roll(gk, 1, 0)).any(-1))
    runs = (sg & rstart[None]).sum(1); g_ok, g_j = _pick(gk, rstart, (sg * (rstart * wt)[None]).sum(1), runs >= 2)
    # approach (target = raycast)
    within = m & (now - P.tick <= 120); d = dist(P.cell, gz[None])
    lastd = jnp.where(jnp.concatenate([jnp.zeros(1, bool), within[:-1]]), jnp.roll(d, 1), jnp.inf)
    ap_ok = (nfr >= 2) & ((within & (d + 1 < lastd)).sum() >= 2) & (dist(here, gz) > 2)
    # occupancy
    ck = grid(P.cell); sc = same(ck)
    inc = m & (dist(ck, here[None]) > 5); oc = (sc & inc[None]).sum(1)
    o_ok, o_j = _pick(ck, inc, oc.astype(f32), oc >= 3)
    # route: most frequent next grid cell from here, else 1.5 s (>= 30 ticks) velocity
    hg = grid(here)
    tr = m & prev_m & (jnp.roll(ck, 1, 0) == hg).all(-1) & (ck != hg).any(-1)
    tc = (sc & tr[None]).sum(1); r_ok, r_j = _pick(ck, tr, tc.astype(f32), tr)
    back = m & (ar < L) & (now - P.tick >= 30)
    bj = jnp.where(back.any(), jnp.max(jnp.where(back, ar, -1)), jnp.argmax(m))
    dt_ = now - P.tick[bj]; dx, dz = here[0] - P.cell[bj, 0], here[2] - P.cell[bj, 2]
    spd2 = (dx * dx + dz * dz).astype(f32) * 400. / jnp.maximum(dt_, 1).astype(f32) ** 2
    hor = min(s, 6); rnd = lambda q: (2 * q * hor * 20 + dt_) // (2 * jnp.maximum(dt_, 1))      # Math.round(q * 20 / dt * hor), exact in ints
    vtgt = jnp.stack([here[0] + rnd(dx), here[1], here[2] + rnd(dz)])
    v_ok = (nfr >= 2) & (dt_ >= 10) & (spd2 >= .0625) & (spd2 <= 144.)
    rt = jnp.where(r_ok, ck[r_j], vtgt); r_ok2 = (nfr >= 2) & (r_ok | v_ok)
    # familiar: grid visit runs, > 8 away, >= 2 runs
    cstart = m & (~prev_m | (ck != jnp.roll(ck, 1, 0)).any(-1)); vis = (sc & cstart[None]).sum(1)
    f_ok, f_j = _pick(ck, cstart, vis.astype(f32), dist(ck, here[None]) > 8)
    f_ok = (nfr >= 3) & f_ok & (vis[f_j] >= 2)
    ok = jnp.stack([jnp.array(True), jnp.array(True), a_ok, g_ok, ap_ok, o_ok, r_ok2, f_ok]) & (nfr >= 1)
    tgt = jnp.stack([gz, gz, gk[a_j], gk[g_j], gz, ck[o_j], rt, ck[f_j]])
    eta = jnp.maximum(.5, dist(here[None], tgt) / 4.)
    return ok & (eta <= s * 1.5), tgt

def probability(P):
    """Score.probability for every (horizon, technique)."""
    tot = (P.pos + 1) / (P.w + 2)
    out = []
    for h, b in enumerate(BOUNDS):
        n = len(b); even = 1 - (1 - tot[h]) ** (1. / n); miss = 1.
        for i in range(n): miss = miss * (1 - (P.hp[h, :, i] + 2 * even) / (P.hw[h, :, i] + 2))
        out.append(jnp.where(P.hzon[h], 1 - miss, tot[h]))
    return jnp.stack(out)

def observe(P, tick, cell, gaze):
    """PlayerPredictor.observe of one snapshot (tick i32, player block cell i32[3], gaze cell i32[3]) -> Pred with fresh guesses."""
    tick = i32(tick) if not hasattr(tick, "dtype") else tick.astype(i32)
    P = P._replace(cell=jnp.concatenate([P.cell[1:], cell[None].astype(i32)]), gaze=jnp.concatenate([P.gaze[1:], gaze[None].astype(i32)]),
                   tick=jnp.concatenate([P.tick[1:], tick[None]]), ok=jnp.concatenate([P.ok[1:], jnp.ones(1, bool)]), step=P.step + 1)
    posg = grid(cell.astype(i32)); step = P.step
    f = P._asdict()
    for h, s in enumerate(HZ):
        b = BOUNDS[h]; n = len(b)
        order = jnp.argsort(jnp.where(f["wlive"][h], f["ws"][h], BIG))
        for r in range(S):
            k = order[r]; live = f["wlive"][h, k]; st = f["ws"][h, k]; end = st + 20 * s
            tr = f["wtr"][h, k] & live; de = f["wdel"][h, k]
            hit = tr & (tick <= end) & (posg != f["worg"][h, k]).any() & (f["wcell"][h, k] == posg[None]).all(-1) & jnp.isinf(de)
            de = jnp.where(hit, (tick - st).astype(f32) / 20., de)
            hw, hp, hz = f["hw"][h], f["hp"][h], f["hzon"][h]; done = jnp.int32(0)
            for i in range(n):
                fr = -1 if i == 0 else b[i - 1]
                do = live & (f["wint"][h, k] <= i) & (tick >= st + 20 * b[i])
                c = do & tr & (jnp.isinf(de) | (de > fr))
                hw = hw.at[:, i].add(c.astype(f32)); hp = hp.at[:, i].add((c & (de <= b[i])).astype(f32)); hz = hz | c
                done = done + do.astype(i32)
            res = live & (tick >= end); u = res & tr
            dec = .999 ** (step - f["last"][h]).astype(f32); dk = jnp.where(u, dec, 1.)
            got = jnp.isfinite(de)
            f["hw"] = f["hw"].at[h].set(hw * dk[:, None]); f["hp"] = f["hp"].at[h].set(hp * dk[:, None]); f["hzon"] = f["hzon"].at[h].set(hz)
            f["last"] = f["last"].at[h].set(jnp.where(u, step, f["last"][h])); f["cnt"] = f["cnt"].at[h].add(u.astype(i32))
            f["w"] = f["w"].at[h].set(jnp.where(u, f["w"][h] * dec + 1, f["w"][h]))
            f["pos"] = f["pos"].at[h].set(jnp.where(u, f["pos"][h] * dec + got, f["pos"][h]))
            f["el"] = f["el"].at[h].set(jnp.where(u, f["el"][h] * dec + jnp.where(got, de, 0.), f["el"][h]))
            f["wdel"] = f["wdel"].at[h, k].set(de); f["wint"] = f["wint"].at[h, k].add(done)
            f["wlive"] = f["wlive"].at[h, k].set(live & ~res)
    P = Pred(**f); prob = probability(P)
    gok, gd, gp, ge = [], [], [], []
    for h, s in enumerate(HZ):
        ok, tgt = techniques(P, s); dest = grid(tgt)
        ok = ok & (dest != posg[None]).any(-1)
        gok.append(ok & (P.cnt[h] >= 3)); gd.append(dest); gp.append(prob[h]); ge.append(jnp.where(P.pos[h] == 0, -1., P.el[h] / jnp.where(P.pos[h] == 0, 1., P.pos[h])))
        fresh = tick >= P.nxt[h]; k = jnp.argmin(P.wlive[h])
        sel = lambda a, v: a.at[h, k].set(jnp.where(fresh, v, a[h, k]))
        new = fresh & ok & ~P.seeded[h]
        P = P._replace(ws=sel(P.ws, tick), wlive=sel(P.wlive, True), wint=sel(P.wint, 0), worg=sel(P.worg, posg), wtr=sel(P.wtr, ok), wcell=sel(P.wcell, dest),
                       wdel=sel(P.wdel, jnp.full(NT, jnp.inf, f32)), nxt=P.nxt.at[h].set(jnp.where(fresh, tick + max(20, s * 10), P.nxt[h])),
                       seeded=P.seeded.at[h].set(P.seeded[h] | new), last=P.last.at[h].set(jnp.where(new, P.step, P.last[h])))
    return P._replace(g_ok=jnp.stack(gok), g_dest=jnp.stack(gd), g_p=jnp.stack(gp), g_eta=jnp.stack(ge))

def _k4(p): return jnp.floor(p[..., :3]).astype(i32) >> 2           # FloodSpace.gridKey: the opening's 4-block cell

def exits_memory(P, pos, ex):
    """FloodSpace.observe exit bookkeeping on the cached scan ex f32[NE, 4] (x, y, z, .5; NaN unused) -> (Pred, priors f32[NE]).
    entry = the opening nearest the last outside position when the player enters a room; leaving adds the nearest old opening to the use counts."""
    fin = jnp.isfinite(ex[:, 0]); in_room = fin.any(); pf = jnp.isfinite(P.prev_ex[:, 0])
    j = jnp.argmin(jnp.where(pf, jnp.linalg.norm(P.prev_ex[:, :3] - pos, axis=-1), jnp.inf)); out = _k4(P.prev_ex[j])
    left = P.was_room & ~in_room & pf.any()
    hasu = P.use_n > 0; um = hasu & (P.use_key == out).all(-1)
    slot = jnp.where(um.any(), jnp.argmax(um), jnp.argmin(hasu))
    use_key = jnp.where(left, P.use_key.at[slot].set(out), P.use_key); use_n = jnp.where(left, P.use_n.at[slot].add(1.), P.use_n)
    ent_ok = jnp.isfinite(P.entry[0])
    leaves = P.leaves + (left & ent_ok); same = P.same + (left & ent_ok & (out == _k4(P.entry)).all())
    entry = jnp.where(P.was_room & ~in_room, jnp.nan, P.entry)
    je = jnp.argmin(jnp.where(fin, jnp.linalg.norm(ex[:, :3] - P.outside, axis=-1), jnp.inf))
    entry = jnp.where(in_room & ~P.was_room & jnp.isfinite(P.outside[0]), ex[je, :3], entry)
    outside = jnp.where(in_room, P.outside, pos.astype(f32))
    ke = _k4(ex); is_ent = jnp.isfinite(entry[0]) & (ke == _k4(entry)).all(-1)
    share = jnp.where((ke[:, None] == use_key[None]).all(-1) & (use_n > 0)[None], use_n[None], 0.).sum(1) / jnp.maximum(use_n.sum(), 1e-9)
    pri = jnp.where(fin, jnp.where(is_ent, (same + 1) / (leaves + 2), jnp.where(use_n.sum() > 0, share, 0.)), 0.)
    return P._replace(was_room=in_room, outside=outside, entry=entry, leaves=leaves, same=same, use_key=use_key, use_n=use_n, prev_ex=ex), pri

def feed(P, tick, pos, yaw, ex=None, rs=None):
    """Arena.feedLive for the player at feet pos f32[3], yaw (rad): HuntBrain.snapshot (gaze = cell(pos + 4 look)), observe, then the live view
    HuntBrain reads: top-2 guesses by p (no gaze; eta >= 0; opening guesses from the exits with p > 0 per horizon) and the 2 highest-prior exits.
    lv_pos f32[4, 3], lv_p f32[4] (undecayed), lv_dt i32[4] (ticks after the sighting). ex = cached exits (None: no room scan)."""
    if rs is not None: P = jax.tree_util.tree_map(lambda a, b: jnp.where(P.rs == rs, a, b), P, init(rs))
    look = jnp.stack([-jnp.sin(yaw), 0. * yaw, jnp.cos(yaw)])
    cell = jnp.floor(pos).astype(i32); gaze = jnp.floor(pos + 4 * look).astype(i32)
    P = observe(P, tick, cell, gaze)
    ok = P.g_ok & (jnp.arange(NT) > 0)[None] & (P.g_eta >= 0)
    cp, cpos, ce = P.g_p.ravel(), P.g_dest.reshape(-1, 3), P.g_eta.ravel(); cok = ok.ravel()
    xp = jnp.full(2, jnp.nan, f32)[:, None] * jnp.ones(3); xpr = jnp.zeros(2, f32)
    if ex is not None:
        P, pri = exits_memory(P, pos, ex)
        xb = jnp.floor(ex[:, :3]).astype(i32); here = cell.astype(f32); xd = grid(xb)
        eta = jnp.maximum(.5, jnp.linalg.norm(jnp.where(jnp.isfinite(ex[:, :3]), xb.astype(f32), 0.) - here, axis=-1) / 4.)
        base = jnp.isfinite(ex[:, 0]) & (pri > 0) & (xd != grid(cell)[None]).any(-1)
        oks = jnp.concatenate([base & (eta <= 1.5 * s) for s in HZ])
        cp = jnp.concatenate([cp, jnp.tile(pri, len(HZ))]); cpos = jnp.concatenate([cpos, jnp.tile(xd, (len(HZ), 1))])
        ce = jnp.concatenate([ce, jnp.tile(eta, len(HZ))]); cok = jnp.concatenate([cok, oks])
        xo = jnp.argsort(jnp.where(jnp.isfinite(ex[:, 0]), -pri, jnp.inf), stable=True)[:2]
        xp = ex[xo, :3]; xpr = jnp.where(jnp.isfinite(ex[xo, 0]), pri[xo], 0.)
    o = jnp.argsort(jnp.where(cok, -cp, jnp.inf), stable=True)[:2]; lo = cok[o]
    lp = jnp.where(lo[:, None], cpos[o].astype(f32) + jnp.array([4., 0., 4.], f32), jnp.nan)
    return P._replace(lv_pos=jnp.concatenate([lp, xp]), lv_p=jnp.concatenate([jnp.where(lo, cp[o], 0.), xpr]),
                      lv_dt=jnp.concatenate([jnp.where(lo, jnp.round(ce[o] * 20), 0).astype(i32), jnp.zeros(2, i32)]))
