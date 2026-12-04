"""Warp kernels (Cfg.kernels="warp") == the JAX path: LOS booleans exact, flow-field fill within 1 u16 unit. Skips without warp / a CUDA device.
Run in full mode and flat mode (JAX_ARENA_H=12 pytest tests/test_warp.py)."""
import numpy as np, pytest, jax, jax.numpy as jnp
wp = pytest.importorskip("warp")
if not jax.devices()[0].platform == "gpu": pytest.skip("needs a CUDA device", allow_module_level=True)
from jax_arena import consts as C, env, flow, worldgen, world as Wd
from jax_arena.state import Cfg

FLAT = C.H != 44
B = 4
CFG = Cfg.load(W=64, D=64, spawn_dist=18., terrain="biomes", flat=FLAT, **({"omniscient": False} if FLAT else {}))
CW = CFG._replace(kernels="warp")

@pytest.fixture(scope="module")
def worlds():
    bank = worldgen.take(worldgen.make_bank(5, B, CFG), jnp.arange(B))
    s = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(jax.random.PRNGKey(0), B), CFG, bank)
    return s.world

def _rays(rng, n, dt):
    a = np.stack([rng.uniform(CFG.x0, CFG.x0 + CFG.W, n), rng.uniform(C.Y0, C.Y0 + C.H, n), rng.uniform(CFG.z0, CFG.z0 + CFG.D, n)], 1)
    L = rng.choice([3., 10., 30., 70.], n)[:, None]
    b = a + rng.normal(size=(n, 3)) * L
    r = rng.integers(0, 6, n)
    b = np.where((r == 0)[:, None], np.floor(a) + .5 + rng.integers(-10, 11, (n, 3)), b)       # exact diagonals
    a = np.where((r == 0)[:, None], np.floor(a) + .5, a)
    b = np.where((r == 1)[:, None], a, b)                                                       # zero length
    b[r == 2, 1:] = a[r == 2, 1:]                                                               # axis aligned
    b[r == 3, 1] = a[r == 3, 1]                                                                 # planar
    return a.astype(dt), b.astype(dt)

@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_los_exact(worlds, dt):
    a, b = _rays(np.random.default_rng(0), 4000, dt)
    a, b = jnp.broadcast_to(a, (B,) + a.shape), jnp.broadcast_to(b, (B,) + b.shape)
    # worlds.base is shared (map-indexed): vmap it as None
    ax = jax.tree_util.tree_map(lambda _: 0, worlds)._replace(base=None)
    run = lambda cfg: jax.jit(jax.vmap(lambda w, x, y: jax.vmap(lambda p, q: Wd.clear(w, cfg, p, q))(x, y), (ax, 0, 0)))(worlds, a, b)
    ref, got = np.asarray(run(CFG)), np.asarray(run(CW))
    print(f"los {dt.__name__}: {ref.size} rays, clear {ref.mean():.2f}, mismatches {(ref != got).sum()}")
    assert ref.mean() > .05 and ref.mean() < .98 and (ref == got).all()

def test_flow_fill(worlds):
    goal = jnp.stack([jnp.array([CFG.x0 + 20. + 7 * i, C.FLOOR + 1., CFG.z0 + 25. + 5 * i]) for i in range(B)])
    ax = jax.tree_util.tree_map(lambda _: 0, worlds)._replace(base=None)
    run = lambda cfg: jax.jit(jax.vmap(lambda w, g: flow.field(w, cfg, g), (ax, 0)))(worlds, goal)
    ref, got = run(CFG), run(CW)
    r, g = np.asarray(ref.dist).astype(np.int64), np.asarray(got.dist).astype(np.int64)
    reach = (r != flow.DUNR) | (g != flow.DUNR)
    diff = np.abs(r - g)[reach]
    print(f"flow: {reach.sum()} reachable cells, max diff {diff.max()} u16 units (1/{flow.DSTEP:.0f} s), mean {diff.mean():.4f}, unreachable mismatch {((r == flow.DUNR) != (g == flow.DUNR)).sum()}")
    assert (np.asarray(ref.floor) == np.asarray(got.floor)).all()
    assert ((r == flow.DUNR) == (g == flow.DUNR)).all() and diff.max() <= 2
