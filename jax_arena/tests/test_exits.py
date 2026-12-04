"""exits.py (Cfg.exits) vs the Java dumps: planner.exits = FloodSpace openings of the player's scan; and warp_exits (standalone, device cpu) vs the jax fallback."""
import functools
import numpy as np
import pytest
import jax, jax.numpy as jnp
from jax_arena import dump, exits, extra, consts as C


@functools.lru_cache(None)
def _fn(cfg):
    return jax.jit(lambda w, pos: exits.exits_at(w, cfg, pos))


@functools.lru_cache(None)
def _jx(cfg):
    def f(w, pos):
        t, roof, org, start = exits.window(w, cfg, pos)
        cj, fj = exits.groups(*exits.flood(t, roof, org, start))
        return t, roof, org, start, cj, fj
    return jax.jit(f)


def _java(p):
    return {(round(e["pos"][0], 1), round(e["pos"][1], 1), round(e["pos"][2], 1)) for e in p["exits"]}


def _mine(ex):
    ex = np.asarray(ex)
    return {(round(float(r[0]), 1), round(float(r[1]), 1), round(float(r[2]), 1)) for r in ex if np.isfinite(r[0])}


def _feet(pp):
    pp = np.array(pp, float); pp[1] = np.round(pp[1]) if abs(pp[1] - np.round(pp[1])) < .25 else pp[1]   # prey = eye - 1.62: feet are on block tops
    return pp


def _fuzzy(j, m, tol=2.5):
    """same count and every Java exit has one of mine within tol blocks (gap midpoints move with the scan origin)."""
    return len(j) == len(m) and all(min(np.hypot(a[0] - b[0], a[2] - b[2]) for b in m) <= tol for a in j)


def test_exits_dump_parity(dumps, worlds):
    """Java's exits are the player's scan as of the last feed (Arena.feedLive: every 20 ticks from the TRUE position, reused up to 100 ticks while the player stays in the scanned cells).
    The dump only carries the last-seen position (prey, time = tick - seenAge), so (a) scans from prey at the decision, (b) a replay of extra.scan_step's cache over the dump's
    prey trail. Origin noise moves gap midpoints by a cell or two, hence the fuzzy score next to the exact one."""
    rows = [(i, d, cfg._replace(exits=True), w) for i, (d, (cfg, w)) in enumerate(zip(dumps, worlds)) if d["planner"]["exits"] is not None and d["planner"]["prey"] is not None]
    samp = sorted((d["tick"] - d["obs_in"]["seenAge"], tuple(_feet(d["planner"]["prey"]))) for d in dumps if d["planner"]["prey"] is not None)
    at = lambda tk: np.array(min(samp, key=lambda q: abs(q[0] - tk))[1])
    cover = lambda cfg, w, pos: bool(exits.covered(w, cfg, jnp.asarray(pos, jnp.float32)))
    n = same = fz = c_same = c_fz = nonempty = c_nonempty_fz = 0; scan = None
    for i, d, cfg, w in rows:
        j = _java(d["planner"]); pp = _feet(d["planner"]["prey"]); m = _mine(_fn(cfg)(w, jnp.asarray(pp, jnp.float32)))
        for sk in range(d["arena"]["roundStart"], d["tick"] + 1, extra.FEED):
            if scan is not None and sk <= scan[3]: continue
            o = at(sk); cv = cover(cfg, w, o)
            if scan is None or sk - scan[0] >= extra.CACHE_TICKS or cv != scan[2] or np.linalg.norm(o - scan[1]) > exits.R:
                scan = (sk, o, cv, sk, _mine(_fn(cfg)(w, jnp.asarray(o, jnp.float32))))
            else: scan = scan[:3] + (sk, scan[4])
        n += 1; same += j == m; fz += _fuzzy(sorted(j), sorted(m)); c_same += j == scan[4]; c_fz += _fuzzy(sorted(j), sorted(scan[4])); nonempty += bool(j); c_nonempty_fz += bool(j) and _fuzzy(sorted(j), sorted(scan[4]))
    print("\nexit lines %d (Java non-empty %d): from prey at the decision: set-equal %d (%.1f%%) fuzzy %d (%.1f%%); with the 100-tick scan cache: set-equal %d (%.1f%%) fuzzy %d (%.1f%%), non-empty fuzzy %d" % (
        n, nonempty, same, 100 * same / max(n, 1), fz, 100 * fz / max(n, 1), c_same, 100 * c_same / max(n, 1), c_fz, 100 * c_fz / max(n, 1), c_nonempty_fz))
    assert n and c_same >= .30 * n and c_fz >= .35 * n and c_fz > fz   # the cache must beat scanning from the decision-time position


def test_default_path_unchanged(dumps, worlds):
    """cfg.exits defaults False and the default extra keeps EMPTY exits (NaN rows)."""
    from jax_arena.state import Cfg, State
    assert Cfg().exits is False and State._field_defaults["xscan"] is None
    d = dumps[0]; ex = extra.from_ctx(dump.ctx(d), jnp.asarray(d["tick"] - d["arena"]["roundStart"]))
    assert not np.isfinite(np.asarray(ex.exits)).any()


def test_warp_matches_jax_cpu(dumps, worlds):
    wp_ex = pytest.importorskip("jax_arena.warp_exits")
    done = agree = 0; seen = set()
    for d, (cfg, w) in zip(dumps, worlds):
        p = d["planner"]
        if p["prey"] is None: continue
        pos = jnp.asarray(p["prey"], jnp.float32)
        t, roof, org, start, cj, fj = _jx(cfg)(w, pos)
        misc = np.array([[*[int(v) for v in org], *[int(v) for v in start]]], np.int32)
        cw = wp_ex.run_np(np.asarray(wp_ex.flags(t))[None], np.asarray(roof)[None], misc)[0]
        key = (tuple(np.asarray(cw[:, 3]).tolist()), tuple(misc[0]))
        if key in seen: continue
        seen.add(key)
        fw = np.isfinite(cw[:, 3]); fj = np.asarray(fj) & bool(C.Y0 + int(org[2]) + int(start[2]) <= int(roof[start[0], start[1]]))   # exits_at masks a DIRECT start
        ok = (fw == fj).all() and np.allclose(cw[fw, :4], np.asarray(cj)[fj, :4])
        done += 1; agree += bool(ok)
    print("\nwarp(cpu) vs jax: %d/%d identical" % (agree, done))
    assert agree == done


MAZE = [(21 + 2 * i, 30, 6) for i in range(12)] + [(1, 1, 6)]

def _synthetic(rng, maze):
    NA, LY = exits.NA, exits.LY
    t = np.zeros((NA, NA, LY), np.uint8); t[:, :, :6] = C.STONE; roof = np.full((NA, NA), C.Y0 + LY + 5, np.int32)
    if maze:                      # serpentine 1-wide corridor box (~290 hops > exits.MAXIT, inside the radius), a hole in the outer wall at the end, open sky outside the box
        roof[:] = C.Y0 - 10; roof[20:45, 20:45] = C.Y0 + LY + 5
        t[20:45, 20:45, 6:9] = C.STONE; t[21:44, 21:44, 6:9] = C.AIR
        for i, a in enumerate(range(22, 44, 2)): t[a, 21:44, 6:9] = C.STONE; t[a, 43 if i % 2 == 0 else 21, 6:9] = C.AIR
        t[44, 21, 6:9] = C.AIR
    else:
        m = rng.random((NA, NA, LY)) < .12; m[:, :, :6] = False; t[m] = C.STONE
        t[rng.random((NA, NA)) < .03, 6] = C.WATER; t[rng.random((NA, NA)) < .02, 6:9] = C.LADDER
        roof[rng.random((NA, NA)) < .35] = C.Y0 - 10
    return t, roof


def test_warp_synthetic_matches_jax_cpu():
    """warp_exits (standalone run_np AND the jax_kernel/_jfn path, jitted + vmapped) vs exits.flood + groups on random / maze windows, incl. the 160-round cap and starts outside the window."""
    wp_ex = pytest.importorskip("jax_arena.warp_exits")
    rng = np.random.default_rng(3); NA, LY = exits.NA, exits.LY
    cases = []
    for k in range(6):
        t, roof = _synthetic(rng, k < 2)
        for s in (MAZE if k < 2 else [(2, 2, 6), (32, 32, 6), (1, 1, 6), (-3, 5, 6), (5, 70, 6), (32, 32, -2), (32, 32, LY + 3)] if k < 3 else [(32, 32, 6), (10, 40, 6)]):
            cases.append((t, roof, (0, 0, int(rng.integers(0, 3))), s))
    fn = jax.jit(jax.vmap(lambda t, roof, org, st: wp_ex.groups(t, roof, org, st)))
    T = np.stack([c[0] for c in cases]); Rf = np.stack([c[1] for c in cases]); O = jnp.asarray([c[2] for c in cases], jnp.int32); S = jnp.asarray([c[3] for c in cases], jnp.int32)
    cb, fb = (np.asarray(x) for x in fn(jnp.asarray(T), jnp.asarray(Rf), O, S))
    misc = np.concatenate([np.asarray(O), np.asarray(S)], 1)
    cn = wp_ex.run_np(np.asarray(wp_ex.flags(jnp.asarray(T))), Rf, misc)
    capped = 0
    for i, (t, roof, org, st) in enumerate(cases):
        inb = 0 <= st[0] < NA and 0 <= st[1] < NA and 0 <= st[2] < LY
        if not inb: ref_c, ref_f = np.zeros((exits.NE, 4)), np.zeros(exits.NE, bool)
        else:
            cost, cov = exits.flood(jnp.asarray(t), jnp.asarray(roof), org, st); c, f = exits.groups(cost, cov); ref_c, ref_f = np.asarray(c), np.asarray(f)
            if C.Y0 + org[2] + st[2] > roof[st[0], st[1]]: ref_f = np.zeros(exits.NE, bool)            # exits_at masks a DIRECT start
        for cw in (cb[i], cn[i]):
            fw = np.isfinite(cw[:, 3]); assert (fw == ref_f).all(), (i, st); assert np.allclose(cw[fw], ref_c[ref_f], rtol=0, atol=0), (i, st)
        capped += inb and bool(ref_f.any())
    assert capped >= 10      # the maze starts nearest the end reach the hole, the farther ones hit the 160-round cap first


def test_warp_synthetic_matches_jax_gpu():
    """Same windows as the cpu test, but warp_exits through the CUDA custom call (jit + vmap) and run_np on cuda:0 vs the jax flood on the GPU. Skips without a CUDA device."""
    if jax.default_backend() != "gpu": pytest.skip("needs a CUDA device")
    wp_ex = pytest.importorskip("jax_arena.warp_exits")
    rng = np.random.default_rng(3); NA, LY = exits.NA, exits.LY
    cases = []
    for k in range(6):
        t, roof = _synthetic(rng, k < 2)
        for s in (MAZE if k < 2 else [(2, 2, 6), (32, 32, 6), (1, 1, 6), (-3, 5, 6), (5, 70, 6), (32, 32, -2), (32, 32, LY + 3)] if k < 3 else [(32, 32, 6), (10, 40, 6)]):
            cases.append((t, roof, (0, 0, int(rng.integers(0, 3))), s))
    fn = jax.jit(jax.vmap(lambda t, roof, org, st: wp_ex.groups(t, roof, org, st)))
    T = np.stack([c[0] for c in cases]); Rf = np.stack([c[1] for c in cases]); O = jnp.asarray([c[2] for c in cases], jnp.int32); S = jnp.asarray([c[3] for c in cases], jnp.int32)
    cb, fb = (np.asarray(x) for x in fn(jnp.asarray(T), jnp.asarray(Rf), O, S))
    cn = wp_ex.run_np(np.asarray(wp_ex.flags(jnp.asarray(T))), Rf, np.concatenate([np.asarray(O), np.asarray(S)], 1), device="cuda:0")
    flood = jax.jit(lambda t, roof, org, st: exits.groups(*exits.flood(t, roof, org, st)))
    hit = 0
    for i, (t, roof, org, st) in enumerate(cases):
        if not (0 <= st[0] < NA and 0 <= st[1] < NA and 0 <= st[2] < LY): ref_c, ref_f = np.zeros((exits.NE, 4)), np.zeros(exits.NE, bool)
        else:
            c, f = flood(jnp.asarray(t), jnp.asarray(roof), jnp.asarray(org, jnp.int32), jnp.asarray(st, jnp.int32)); ref_c, ref_f = np.asarray(c), np.asarray(f)
            if C.Y0 + org[2] + st[2] > roof[st[0], st[1]]: ref_f = np.zeros(exits.NE, bool)
        for cw in (cb[i], cn[i]):
            fw = np.isfinite(cw[:, 3]); assert (fw == ref_f).all(), (i, st); assert np.allclose(cw[fw], ref_c[ref_f], rtol=0, atol=0), (i, st)
        hit += bool(ref_f.any())
    assert hit >= 10
