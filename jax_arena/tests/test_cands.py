"""cands.py parity vs Java dumps: candidate name sets, x per name (finite within 1e-6 after float32, same NaN pattern), terrain scalars."""
import functools
import numpy as np
import pytest
import jax, jax.numpy as jnp
from jax_arena import cands, dump, consts as C


@functools.lru_cache(None)
def _fn(cfg):
    return jax.jit(lambda w, ctx, ex: (cands.terrain(w, cfg, ctx), cands.candidates(w, cfg, ctx, extra=ex)))


def _extra(d, nr=256, ne=8):
    """Java planner.reserved / planner.exits as cands.Extra (these are not in Ctx)."""
    p = d["planner"]; r = np.full((nr, 3), np.nan); e = np.full((ne, 4), np.nan)
    for i, v in enumerate(p["reserved"] or []): r[i] = [v[0], v[1], v[2]]
    for i, v in enumerate(p["exits"] or []): e[i] = [*v["pos"], v["odds"]]
    return cands.Extra(jnp.asarray(r), jnp.asarray(e), jnp.asarray(p["exits"] is not None))


def _run(dumps, worlds, n=None):
    res = []
    for d, (cfg, w) in list(zip(dumps, worlds))[:n]:
        ctx = dump.ctx(d)
        terr, (x, kind, idx, tgt, mask) = jax.device_get(_fn(cfg)(w, ctx, _extra(d)))
        res.append((d, terr, cands.names(kind, idx, mask), np.asarray(x), {nm: i for i, nm in enumerate(cands.names(kind, idx, np.ones(C.MC, bool)))} if False else None, (kind, idx, mask)))
    return res


def _rows(kind, idx, mask, x):
    out = {}
    for s in np.nonzero(mask)[0]:
        out.update({cands.names(kind[s:s + 1], idx[s:s + 1], mask[s:s + 1])[0]: x[s]})
    return out


def _check(dumps, worlds, n):
    bad_names, bad_x, tot_x = [], [], 0
    cat = {}
    for li, (d, terr, nms, x, _, (kind, idx, mask)) in enumerate(_run(dumps, worlds, n)):
        want = set(d["names"])
        if set(nms) != want:
            bad_names.append((li, sorted(set(nms) - want), sorted(want - set(nms))))
            continue
        mine = _rows(kind, idx, mask, x)
        for k, name in enumerate(d["names"]):
            a = np.array([np.nan if v is None else v for v in d["x"][k]], np.float64)
            b = mine[name].astype(np.float32).astype(np.float64)
            tot_x += 1
            fa, fb = np.isfinite(a), np.isfinite(b)
            wrong = np.nonzero((fa != fb) | (fa & fb & (np.abs(a - b) > 1e-6 * np.maximum(1, np.abs(a)))))[0]
            for j in wrong:
                cat.setdefault(C.NAMES[j], []).append((li, name, a[j], b[j]))
            if len(wrong): bad_x.append((li, name))
    return bad_names, bad_x, tot_x, cat


def test_cands_parity(dumps, worlds):
    bad_names, bad_x, tot_x, cat = _check(dumps, worlds, None)
    print("\nname mismatches %d / %d lines; x rows %d bad / %d" % (len(bad_names), len(dumps), len(bad_x), tot_x))
    for b in bad_names[:10]: print("  names", b)
    for k, v in cat.items(): print("  feature %s: %d, e.g. %s" % (k, len(v), v[:3]))
    # Java ranks the top-K spots with MOA / memory factors (open decision 1); JAX uses factor 1, so near-tied spots may swap (<= 1% of lines)
    assert len(bad_names) <= max(1, len(dumps) // 100)
    assert all(set(a) | set(b) <= {n for n in set(a) | set(b) if n.startswith('move/')} for _, a, b in bad_names)
    assert not bad_x


def test_terrain_scalars(dumps, worlds):
    nbad = 0
    for d, (cfg, w) in zip(dumps, worlds):
        p = d["planner"]; ctx = dump.ctx(d)
        t = _fn(cfg)(w, ctx, _extra(d))[0]
        for nm, v in [("perch", t.perch), ("wet", t.wet), ("unreach", t.unreach), ("escOpen", t.esc_open), ("escCovered", t.esc_covered)]:
            want = np.nan if p[nm] is None else p[nm]
            if not (np.isnan(want) and np.isnan(v)) and abs(want - v) > 1e-9: nbad += 1
        if list(np.asarray(t.escape)) != p["escape"] or list(np.asarray(t.held)) != p["held"]: nbad += 1
        if (p["breach"] is None) != np.isnan(np.asarray(t.breach)[0]): nbad += 1
        if (p["climbTo"] is None) != np.isnan(float(t.climb_to)): nbad += 1
    assert nbad == 0
