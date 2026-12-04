"""los.clear (loop-free) == world.clear on every dump spot query and 20k random rays; also vs Java spot.sight."""
import numpy as np
import jax, jax.numpy as jnp
import pytest
from jax_arena import world as wd, los, consts as C

def _fns(nmax=None):
    old = jax.jit(lambda w, cfg, a, b: jax.vmap(lambda x, y: wd.clear(w, cfg, x, y))(a, b), static_argnums=1)
    new = jax.jit(lambda w, cfg, a, b: jax.vmap(lambda x, y: los.clear(w, cfg, x, y, nmax))(a, b), static_argnums=1)
    return old, new

def test_dump_spots(dumps, worlds):
    old, new = _fns()
    n = bad_old = bad_java = 0
    for d, (cfg, w) in zip(dumps, worlds):
        eye = d["planner"]["lastQuery"]["eye"]
        if eye is None: continue
        sp = d["planner"]["lastSpots"]
        if not sp: continue
        tgt = jnp.asarray(np.array([s["pos"] for s in sp], np.float64) + np.array([0, 1.6, 0]))
        a = jnp.broadcast_to(jnp.asarray(eye, jnp.float64), tgt.shape)
        o, g = np.asarray(old(w, cfg, a, tgt)), np.asarray(new(w, cfg, a, tgt))
        for j, s in enumerate(sp):
            n += 1; bad_old += o[j] != g[j]; bad_java += bool(g[j]) != bool(s["sight"])
    print(f"dump spots: {n} queries, vs world.clear {bad_old}, vs java {bad_java}")
    assert n > 0 and bad_old == 0 and bad_java == 0

def _rays(w, cfg, rng, m=20000):
    blocks = np.asarray(wd.dense(w, cfg)); i, k, y = np.nonzero(blocks == 0)   # air cells (assumes AIR == 0)
    sel = rng.integers(0, len(i), m)
    cell = np.stack([i[sel] + cfg.x0, y[sel] + C.Y0, k[sel] + cfg.z0], 1).astype(np.float64)
    a = cell + rng.random((m, 3))
    r = rng.integers(0, 8, m)
    L = rng.choice([3., 10., 30., 70.], m)[:, None]
    b = a + rng.normal(size=(m, 3)) * L
    mid = np.full((m, 3), .5)
    b = np.where((r == 0)[:, None], np.floor(a) + mid + rng.integers(-20, 21, (m, 3)), b)   # exact diagonals / (.5) offsets
    a = np.where((r == 0)[:, None], np.floor(a) + mid, a)
    for ax in range(3):                                                                    # axis-aligned
        o = [c for c in range(3) if c != ax]
        sel1 = r == 1 + ax
        b[sel1][:, o] = 0; b[np.ix_(sel1, o)] = a[np.ix_(sel1, o)]
    b = np.where((r == 4)[:, None], a, b)                                                  # zero length
    b = np.where((r == 5)[:, None], a + rng.integers(-1, 2, (m, 3)) * rng.integers(0, 40, (m, 1)), b)   # planar / diagonal integer dirs
    return a, b

@pytest.mark.parametrize("nmax", [None, 96])
def test_random_rays(dumps, worlds, nmax):
    old, new = _fns(nmax)
    cfg, w = worlds[0]
    rng = np.random.default_rng(1)
    a, b = _rays(w, cfg, rng)
    if nmax: b = a + np.clip(b - a, -60, 60)
    o, g = np.asarray(old(w, cfg, jnp.asarray(a), jnp.asarray(b))), np.asarray(new(w, cfg, jnp.asarray(a), jnp.asarray(b)))
    bad = np.nonzero(o != g)[0]
    print(f"random rays nmax={nmax}: {len(a)} rays, {len(bad)} mismatches ({o.mean():.2f} clear)", bad[:5])
    assert not len(bad)

def test_float32_report(dumps, worlds):
    """float32 mismatch count (reported, not asserted tightly)."""
    old, new = _fns(); cfg, w = worlds[0]
    a, b = _rays(w, cfg, np.random.default_rng(2))
    with jax.experimental.disable_x64() if hasattr(jax.experimental, "disable_x64") else jax.enable_x64(False):
        a32, b32 = jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)
        o, g = np.asarray(old(w, cfg, a32, b32)), np.asarray(new(w, cfg, a32, b32))
    print(f"float32: {int((o != g).sum())} mismatches of {len(a)}")
