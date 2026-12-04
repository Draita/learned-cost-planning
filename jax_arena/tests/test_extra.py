"""extra.py vs the Java dumps: planner.reserved / planner.exits agreement of the rule, and the x mismatches it leaves (reserved, spot_guards_exit)."""
import functools
import numpy as np
import jax, jax.numpy as jnp
from jax_arena import cands, dump, extra, consts as C


@functools.lru_cache(None)
def _fn(cfg):
    return jax.jit(lambda w, c, e: cands.candidates(w, cfg, c, extra=e))


def _rows(kind, idx, mask, x):
    return {cands.names(kind[s:s + 1], idx[s:s + 1], mask[s:s + 1])[0]: x[s] for s in np.nonzero(mask)[0]}


def _rule(d):
    return extra.from_ctx(dump.ctx(d), jnp.asarray(d["tick"] - d["arena"]["roundStart"]))

def test_extra_agreement(dumps, worlds):
    n = len(dumps); rn = rx = re = kn = 0; fn = {"reserved": 0, "spot_guards_exit": 0}; tot = 0; sub = 0
    for d, (cfg, w) in zip(dumps, worlds):
        p = d["planner"]; ex = _rule(d)
        jr = None if p["reserved"] is None else {tuple(v) for v in p["reserved"]}
        mr = np.asarray(ex.reserved); mr = {tuple(v) for v in mr if np.isfinite(v[0])} or None
        rn += (jr is None) == (mr is None); rx += jr == mr
        sub += jr is not None and mr is not None and mr < jr
        kn += (p["exits"] is not None) == bool(ex.exits_known) if p["prey"] is not None else 1
        ctx = dump.ctx(d)
        x, kind, idx, tgt, mask = jax.device_get(_fn(cfg)(w, ctx, ex))
        mine = _rows(kind, idx, mask, np.asarray(x))
        if set(mine) != set(d["names"]): continue
        for k, name in enumerate(d["names"]):
            a = np.array([np.nan if v is None else v for v in d["x"][k]], np.float64); b = mine[name].astype(np.float32).astype(np.float64)
            tot += 1
            for nm in fn:
                j = C.NAMES.index(nm); fa, fb = np.isfinite(a[j]), np.isfinite(b[j])
                fn[nm] += (fa != fb) or (fa and abs(a[j] - b[j]) > 1e-6)
    print("\nlines %d: reserved null-agree %d, set-equal %d (rule strict subset %d); exits_known agree (prey known) %d; x rows %d: bad %s" % (n, rn, rx, sub, kn, tot, fn))
    assert rn >= .8 * n and kn >= .95 * n
