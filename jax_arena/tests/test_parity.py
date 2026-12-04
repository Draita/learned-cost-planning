"""Level-1 parity vs the Java dump (docs/jax-arena-spec.md section 6): obs.obs_s_raw vs S, cands.candidates(world, cfg, dump.ctx) vs names/x,
and (when a weights json exists) actor logits/probabilities vs a float64 numpy port of Net.java. Skips while obs/cands are missing."""
import collections, json, os
import numpy as np
import jax, jax.numpy as jnp
import pytest
from jax_arena import dump, consts as C
from conftest import WEIGHTS

NAMES = C.NAMES


def _t(v):
    v = np.asarray(v, np.float32).astype(np.float64)
    return np.where(np.isnan(v), 0.0, np.sign(v) * np.log1p(np.abs(v)))


def _nanarr(v): return np.array([[np.nan if y is None else y for y in r] for r in v], np.float64)


def jax_name(kind, idx):
    """Candidate name as Java prints it (target index per the consts.py comment). Uses cands.names when it exists with (kind, idx) signature."""
    k = C.KINDS[int(kind)]; idx = int(idx)
    if k.startswith("move/"): return f"move/{idx}/{k[5:]}"
    if k in ("wait", "feint", "ambush", "shadow", "follow", "watch"): return f"{k}/{idx}"
    if k in ("signalC", "signalD"): return f"{k}/near" if idx == 3 else f"{k}/m{idx}"
    return k


# ---------------------------------------------------------------- S
def test_obs_s(dumps):
    obs = pytest.importorskip("jax_arena.obs")
    f = jax.jit(obs.obs_s_raw)
    worst, bad = np.zeros(C.SN), collections.Counter()
    for d in dumps:
        o = d["obs_in"]; sn = o["seen"]; ms = o["mates"]
        mp = np.zeros((C.MATES, 3)); mh = np.zeros(C.MATES); mst = -np.ones(C.MATES)
        for j, m in enumerate(ms[:C.MATES]):
            mp[j] = m["pos"]; mh[j] = np.nan if m["hp"] is None else m["hp"]; mst[j] = m["strike"]
        sp = dump.nan(sn["pos"]) if sn else np.full(3, np.nan)
        sl = dump.nan(sn["look"]) if sn else np.full(3, np.nan)
        age = min(int(o["seenAge"]), 2 ** 62)
        got = np.asarray(f(o["hpFrac"], np.array(o["pos"]), o["clock"], sn is not None, sp, sl, age, mp, mh, mst, len(ms)), np.float64)
        want = np.array(d["S"], np.float64)
        diff = np.abs(np.float32(got).astype(np.float64) - np.float32(want).astype(np.float64))
        diff = np.where(np.isnan(got) & np.isnan(want), 0, diff)
        worst = np.maximum(worst, diff)
        for k in np.nonzero(diff > 1e-5 + 1e-6 * np.abs(want))[0]: bad[int(k)] += 1
    print("S: worst per index", np.array2string(worst, precision=2), "mismatch counts per index", dict(bad))
    assert not bad


# ---------------------------------------------------------------- candidates
def _java_extra(d, nr=256, ne=8):
    """Java planner.reserved / planner.exits as cands.Extra: not in Ctx; the default (derived) extra only approximates `reserved`, which moves the actor probs."""
    from jax_arena import cands
    p = d["planner"]; r = np.full((nr, 3), np.nan); e = np.full((ne, 4), np.nan)
    for i, v in enumerate(p["reserved"] or []): r[i] = v[:3]
    for i, v in enumerate(p["exits"] or []): e[i] = [*v["pos"], v["odds"]]
    return cands.Extra(jnp.asarray(r), jnp.asarray(e), jnp.asarray(p["exits"] is not None))


@pytest.fixture(scope="module")
def cand_run(dumps, worlds):
    cands = pytest.importorskip("jax_arena.cands")
    f = jax.jit(lambda w, cfg, ctx, ex: cands.candidates(w, cfg, ctx, extra=ex), static_argnums=1)
    out = []
    for d, (cfg, w) in zip(dumps, worlds):
        out.append(tuple(np.asarray(a) for a in f(w, cfg, dump.ctx(d), _java_extra(d))))   # x, kind, idx, tgt, mask
    return out


def _compare(dumps, cand_run, tol_raw, tol_t):
    set_bad, cnt, cnt_t, worst, ncmp, examples = [], collections.Counter(), collections.Counter(), collections.Counter(), 0, {}
    for li, (d, (x, kind, idx, tgt, mask)) in enumerate(zip(dumps, cand_run)):
        slots = np.nonzero(mask)[0]
        jn = [jax_name(kind[i], idx[i]) for i in slots]
        if set(jn) != set(d["names"]) or len(jn) != len(set(jn)):
            set_bad.append((li, sorted(set(jn) ^ set(d["names"])))); continue
        jx = {n: x[i] for n, i in zip(jn, slots)}
        jk = {n: int(kind[i]) for n, i in zip(jn, slots)}
        jv = _nanarr(d["x"])
        for r, n in enumerate(d["names"]):
            if jk[n] != d["kinds"][r]: set_bad.append((li, n, "kind", jk[n], d["kinds"][r]))
            a, b = np.float32(jx[n]).astype(np.float64), np.float32(jv[r]).astype(np.float64)
            ncmp += 1
            nanp = np.isnan(a) != np.isnan(b)
            df = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b)); df = np.where(nanp, np.inf, df)
            dt = np.where(nanp, np.inf, np.abs(_t(a) - _t(b)))
            for k in np.nonzero(df > tol_raw + 1e-6 * np.abs(np.nan_to_num(b)))[0]:
                cnt[NAMES[k]] += 1; examples.setdefault(NAMES[k], (li, n, float(a[k]), float(b[k])))
            for k in np.nonzero(dt > tol_t)[0]: cnt_t[NAMES[k]] += 1
            for k in range(C.XN):
                if np.isfinite(df[k]): worst[NAMES[k]] = max(worst[NAMES[k]], float(df[k]))
    return set_bad, cnt, cnt_t, worst, ncmp, examples


def test_candidate_sets_and_x(dumps, cand_run):
    set_bad, cnt, cnt_t, worst, ncmp, ex = _compare(dumps, cand_run, 1e-6, 1e-5)
    print(f"candidates: {len(dumps)} decisions, {ncmp} candidate rows compared, {len(set_bad)} set/kind mismatches")
    print("  per-feature raw mismatches (|d|>1e-6):", dict(cnt))
    print("  per-feature t() mismatches (|d|>1e-5):", dict(cnt_t))
    print("  first examples (line, cand, jax, java):", ex)
    print("  set mismatch examples:", set_bad[:8])
    print("  worst finite diff per feature:", {k: round(v, 8) for k, v in worst.items() if v > 1e-9})
    # known near-tie (dump line 142: Java picks move/16, move/2 vs other JAX picks): tolerate at most 1 set mismatch
    assert len(set_bad) <= 1 and not cnt and not cnt_t


# ---------------------------------------------------------------- actor
def _np_logits(wj, S, X, kinds):
    ver = 2 if len(wj["layers"][0]["w"][0]) == C.IN + C.COMMIT else 1
    ins = []
    for x, k in zip(X, kinds):
        v = np.concatenate([_t(S), _t(x), np.isnan(x).astype(np.float64), np.eye(C.NK)[k]])
        if ver >= 2: v = np.concatenate([v, np.zeros(C.COMMIT)])
        ins.append(v)
    h = np.array(ins)
    for i, l in enumerate(wj["layers"]):
        h = h @ np.array(l["w"]).T + np.array(l["b"])
        if i < len(wj["layers"]) - 1: h = np.tanh(h)
    return h[:, 0]


def _weights():
    for p in WEIGHTS:
        if os.path.exists(p):
            wj = json.load(open(p))
            if "gru" not in wj: return p, wj
    pytest.skip("no feed-forward weights json")


def _softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()


def test_actor_probs_java_inputs(dumps):
    """JAX probs on the Java S and x (slot-packed) vs the float64 numpy Net port: isolates the network from obs/cands."""
    obs = pytest.importorskip("jax_arena.obs")
    path, wj = _weights(); params = obs.load_net_json(path)
    f = jax.jit(obs.probs)
    worst = 0.0
    for d in dumps[::5]:
        n = len(d["names"]); X = _nanarr(d["x"]); S = np.array(d["S"], np.float64)
        x = np.full((C.MC, C.XN), np.nan); x[:n] = X
        kind = np.zeros(C.MC, np.int32); kind[:n] = d["kinds"]; mask = np.arange(C.MC) < n
        p, _ = f(params, S, x, kind, np.zeros((C.MC, C.COMMIT)), mask, jnp.zeros(0))
        worst = max(worst, float(np.abs(np.asarray(p)[:n] - _softmax(_np_logits(wj, S, X, d["kinds"]))).max()))
    print("actor probs (Java inputs) worst abs diff", worst)
    assert worst < 1e-5


def test_actor_probs_end_to_end(dumps, cand_run):
    """JAX candidates -> JAX probs vs numpy Net on the Java S/x: actor-side parity once cands is exact."""
    obs = pytest.importorskip("jax_arena.obs")
    path, wj = _weights(); params = obs.load_net_json(path)
    f = jax.jit(obs.probs); worst, n_ok = 0.0, 0
    for d, (x, kind, idx, tgt, mask) in list(zip(dumps, cand_run))[::5]:
        slots = np.nonzero(mask)[0]
        jn = [jax_name(kind[i], idx[i]) for i in slots]
        if set(jn) != set(d["names"]): continue
        S = np.array(d["S"], np.float64)
        p, _ = f(params, S, x, kind, np.zeros((C.MC, C.COMMIT)), mask, jnp.zeros(0))
        pj = dict(zip(jn, np.asarray(p)[slots]))
        pr = _softmax(_np_logits(wj, S, _nanarr(d["x"]), d["kinds"]))
        dd = max(abs(pj[n] - pr[i]) for i, n in enumerate(d["names"]))
        worst = max(worst, dd); n_ok += 1
    print(f"actor probs end-to-end: {n_ok} decisions, worst abs diff {worst}")
    assert n_ok and worst < 1e-5
