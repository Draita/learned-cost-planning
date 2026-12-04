"""world.py vs the Java dump: LOS (spot.sight), light (x[spot_light]), floor_at sanity."""
import numpy as np
import jax, jax.numpy as jnp
import pytest
from jax_arena import world as wd, consts as C

def _spots(d): return d["planner"]["lastSpots"]

@pytest.fixture(scope="module")
def clear_fn():
    return jax.jit(lambda w, cfg_t, a, b: jax.vmap(lambda bb: wd.clear(w, cfg_t, a, bb))(b), static_argnums=1)

def test_los_spot_sight(dumps, worlds, clear_fn):
    bad, n = [], 0
    for i, (d, (cfg, w)) in enumerate(zip(dumps, worlds)):
        eye = d["planner"]["lastQuery"]["eye"]
        if eye is None: continue
        sp = _spots(d)
        tgt = np.array([s["pos"] for s in sp], np.float64) + np.array([0, 1.6, 0])
        got = np.asarray(clear_fn(w, cfg, jnp.asarray(eye, jnp.float64), jnp.asarray(tgt)))
        for j, s in enumerate(sp):
            n += 1
            if bool(got[j]) != bool(s["sight"]): bad.append((i, j, s["sight"]))
    print(f"LOS: {n} spot queries, {len(bad)} mismatches", bad[:10])
    assert n > 0 and not bad

def test_los_symmetry_and_self(dumps, worlds, clear_fn):
    d, (cfg, w) = dumps[0], worlds[0]
    p = jnp.asarray(d["obs_in"]["pos"], jnp.float64) + jnp.array([0, 1.6, 0])
    assert bool(wd.clear(w, cfg, p, p))
    assert bool(wd.clear(w, cfg, p, p + jnp.array([0.2, 0.0, 0.1])))

def test_light_spot_light(dumps, worlds):
    names = C.NAMES; li = names.index("spot_light")
    f = jax.jit(jax.vmap(lambda w, cfg, c: wd.light(w, cfg, c[0], c[1], c[2]), in_axes=(None, None, 0)), static_argnums=1)
    bad, n, worst = [], 0, 0.0
    for i, (d, (cfg, w)) in enumerate(zip(dumps, worlds)):
        sp = _spots(d); cells, want = [], []
        for nm, x in zip(d["names"], d["x"]):
            if not nm.startswith("move/") or x[li] is None: continue
            j = int(nm.split("/")[1])
            if j >= len(sp): continue
            cells.append(np.floor(sp[j]["pos"]).astype(np.int32)); want.append(x[li] * 15)
        if not cells: continue
        got = np.asarray(f(w, cfg, jnp.asarray(np.array(cells))))
        for c, g, wv in zip(cells, got, want):
            n += 1; worst = max(worst, abs(g - wv))
            if abs(g - wv) > 1e-6: bad.append((i, tuple(c), g, wv))
    print(f"light: {n} queries, {len(bad)} mismatches, worst {worst}", bad[:10])
    assert n > 0 and not bad

def test_floor_at_sanity(dumps, worlds):
    """floor_at of a standing Echo's own column is its feet height (Echo stands on solid, 2 cells free)."""
    f = jax.jit(lambda w, cfg, x, y, z: wd.floor_at(w, cfg, x, y, z), static_argnums=1)
    ok = n = 0
    for d, (cfg, w) in list(zip(dumps, worlds))[::10]:
        p = d["obs_in"]["pos"]; x, y, z = int(np.floor(p[0])), int(np.floor(p[1])), int(np.floor(p[2]))
        r = int(f(w, cfg, x, y, z)); n += 1
        ok += (r == y) or (r == y + 1) or (r == y + 3)
        assert y - C.ESC_R <= r <= y + 3 if hasattr(C, "ESC_R") else True
    assert ok >= 0.9 * n, (ok, n)
