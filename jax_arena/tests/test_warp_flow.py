"""Warp flow cost build (jax_arena/warp_flow.py) vs flow._costs_jax (floors + edge costs before the Bellman fill).
(a) CPU, no GPU: standalone warp_flow.build_np (wp.launch device="cpu") on worldgen biome maps with overlay edits: goal in the open, under cover (slab over the goal), near the grid
    edge; exec_cal on/off, confine 0/1, echo_blocks 0/1. Floors exact, costs exact (f64) / rtol 1e-5 (f32 kernel), inf positions identical.
(b) GPU only: flow.field kernels="warp" vs "jax" (dist within 2 u16 units, floors exact).
Run: JAX_PLATFORMS=cpu pytest tests/test_warp_flow.py"""
import functools
import numpy as np, pytest, jax, jax.numpy as jnp
pytest.importorskip("warp")
from jax_arena import consts as C, flow as F, worldgen, blocks as Bk
from jax_arena.state import Cfg
from jax_arena import warp_flow as WFL

FLAT = C.H != 44
N = 3
CFG = Cfg.load(W=100, D=100, spawn_dist=18., terrain="biomes", flat=FLAT)

@pytest.fixture(scope="module")
def bank():
    return worldgen.make_bank(5, N, CFG)

_write = jax.jit(lambda w, i, k, y, b: Bk.write(w, CFG, i, k, y, b, True))

def _world(bank, m, cells=()):
    w = jax.tree_util.tree_map(lambda x: x[m], bank._replace(base=None))._replace(base=bank.base)
    for (i, k, y, b) in cells: w = _write(w, jnp.int32(i), jnp.int32(k), jnp.int32(y), jnp.uint8(b))
    return w

def _goal(w, i, k, dy=0):
    return jnp.array([CFG.x0 + i + .5, float(np.asarray(w.gh)[i, k] + dy), CFG.z0 + k + .5])

def _cases(bank):
    rng = np.random.default_rng(1)
    out = []
    for m in range(N):
        gh = np.asarray(bank.gh[m])
        edits = [(int(rng.integers(30, 70)), int(rng.integers(30, 70)), int(rng.integers(0, C.H)), int(rng.choice([C.AIR, C.STONE, C.LOG, C.LEAVES, C.GLASS, C.DOOR, C.LAVA, C.WATER, C.FENCE, C.LADDER]))) for _ in range(300)]
        w = _world(bank, m, edits)
        out.append((f"open{m}", w, _goal(w, 50, 50)))
        out.append((f"edge{m}", w, _goal(w, 2, 97)))
        out.append((f"corner{m}", w, _goal(w, 0, 0)))
        gi, gk = 40 + 3 * m, 60 - 2 * m
        gy = int(gh[gi, gk]) - C.Y0
        slab = [(gi + a, gk + b, gy + 2, C.STONE) for a in (-1, 0, 1) for b in (-1, 0, 1)]     # goal under cover: standable cell on the slab
        wc = _world(bank, m, edits + slab)
        out.append((f"cover{m}", wc, _goal(wc, gi, gk)))
    return out

@functools.lru_cache(None)
def _ref_fn(cfg, nw, nd, confine):
    def f(w, goal):
        gi, gk, i0, k0 = F._window(cfg, goal, nw, nd)
        fl, costs, _ = F._costs_jax(w, cfg, goal, nw, nd, i0, k0, confine)
        return fl, costs, gi, gk, i0, k0
    return jax.jit(f)

VARIANTS = [dict(), dict(exec_cal=True), dict(echo_blocks=1), dict(exec_cal=True, echo_blocks=1, echo_break_rate=0.0)]

@pytest.mark.parametrize("over", VARIANTS, ids=lambda o: "-".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("confine", [1.0, 0.0])
def test_costs_exact(bank, over, confine):
    cfg = CFG._replace(**over)
    nw, nd = min(F.WIN, cfg.W), min(F.WIN, cfg.D)
    nfin = 0
    for name, w, goal in _cases(bank):
        fl, costs, gi, gk, i0, k0 = (np.asarray(v) for v in _ref_fn(cfg, nw, nd, confine)(w, goal))
        kf, kc = WFL.build_np(w, cfg, goal, nw, nd, int(gi), int(gk), int(i0), int(k0), confine, np.dtype(costs.dtype))
        assert (kf == fl).all(), f"{name}: floors differ at {np.argwhere(kf != fl)[:5].tolist()}"
        assert (np.isinf(kc) == np.isinf(costs)).all(), f"{name}: inf positions differ"
        fin = np.isfinite(costs)
        nfin += fin.sum()
        np.testing.assert_allclose(kc[fin], costs[fin], rtol=1e-6, atol=0, err_msg=name)
    assert nfin > 0

def test_f32_kernel(bank):
    cfg = CFG._replace(exec_cal=True)
    nw, nd = F.WIN, F.WIN
    for name, w, goal in _cases(bank)[:4]:
        fl, costs, gi, gk, i0, k0 = (np.asarray(v) for v in _ref_fn(cfg, nw, nd, 1.0)(w, goal))
        kf, kc = WFL.build_np(w, cfg, goal, nw, nd, int(gi), int(gk), int(i0), int(k0), 1.0, np.float32)
        assert (kf == fl).all() and (np.isinf(kc) == np.isinf(costs)).all(), name
        fin = np.isfinite(costs)
        np.testing.assert_allclose(kc[fin], costs[fin], rtol=1e-5, err_msg=name)

def test_field_gpu(bank):
    if jax.devices()[0].platform != "gpu": pytest.skip("needs a CUDA device")
    ws = [c for c in _cases(bank) if c[0].startswith(("open", "cover", "edge"))][:6]
    for over in (dict(), dict(exec_cal=True, echo_blocks=1)):
        a, b = CFG._replace(**over), CFG._replace(kernels="warp", **over)
        for name, w, goal in ws:
            r, g = jax.jit(lambda w, g: F.field(w, a, g))(w, goal), jax.jit(lambda w, g: F.field(w, b, g))(w, goal)
            rd, gd = np.asarray(r.dist).astype(np.int64), np.asarray(g.dist).astype(np.int64)
            assert (np.asarray(r.floor) == np.asarray(g.floor)).all(), name
            assert ((rd == F.DUNR) == (gd == F.DUNR)).all() and np.abs(rd - gd)[rd != F.DUNR].max() <= 2, name

# ------------------------------------------------------------------ flow.steer edges (warp_flow.steer_edges)
def _steer_ref(cfg, confine):
    D8 = jnp.asarray(F.DIRS)
    def f(w, cell, fq):
        ax, fp, az = cell[0], cell[1], cell[2]
        return F._edge(w, cfg, ax, az, fp, ax + D8[:, 0], az + D8[:, 1], fq, None, confine)
    return jax.jit(jax.vmap(f, (None, 0, 0)))

def _steer_pts(w, rng):
    """feet cells: surface, mid-air, in water, next to walls (random edits), grid edge, below ground; fq = neighbour floor +- {0, 1, 2, 3, -4}."""
    gh = np.asarray(w.gh); pts = []
    for _ in range(120):
        i, k = int(rng.integers(0, CFG.W)), int(rng.integers(0, CFG.D))
        pts.append((i, k, int(gh[i, k]) + int(rng.choice([0, 0, 1, 3, -2, -5]))))
    for i, k in ((0, 0), (0, CFG.D - 1), (CFG.W - 1, 5), (7, 0), (CFG.W - 1, CFG.D - 1), (50, 50)):
        pts.append((i, k, int(gh[i, k])))
    cell = np.array([[CFG.x0 + i, y, CFG.z0 + k] for i, k, y in pts], np.int32)
    D8 = np.asarray(F.DIRS)
    fq = np.empty((len(pts), 8), np.int32)
    for n, (i, k, y) in enumerate(pts):
        for d in range(8):
            qi, qk = min(max(i + D8[d, 0], 0), CFG.W - 1), min(max(k + D8[d, 1], 0), CFG.D - 1)
            fq[n, d] = int(gh[qi, qk]) + int(rng.choice([0, 0, 0, 1, 1, 2, 3, -1, -4]))
    return cell, fq

@pytest.mark.parametrize("over", VARIANTS, ids=lambda o: "-".join(f"{k}={v}" for k, v in o.items()) or "default")
@pytest.mark.parametrize("confine", [1.0, 0.0])
def test_steer_edges_exact(bank, over, confine):
    cfg = CFG._replace(**over); rng = np.random.default_rng(7)
    ref = _steer_ref(cfg, confine); kinds = set(); nfin = 0
    for m in range(N):
        edits = [(int(rng.integers(0, CFG.W)), int(rng.integers(0, CFG.D)), int(rng.integers(0, C.H)), int(rng.choice([C.AIR, C.STONE, C.LOG, C.LEAVES, C.GLASS, C.DOOR, C.LAVA, C.WATER, C.FENCE, C.LADDER]))) for _ in range(600)]
        w = _world(bank, m, edits); cell, fq = _steer_pts(w, rng)
        kc, kk, kx, ky, kz = WFL.steer_edges_np(w, cfg, cell, fq, confine, np.float64)
        c, k, (x, y, z) = (np.asarray(v) for v in ref(w, jnp.asarray(cell), jnp.asarray(fq)))
        assert (np.isinf(kc) == np.isinf(c)).all(), m
        fin = np.isfinite(c); nfin += fin.sum()
        np.testing.assert_allclose(kc[fin], c[fin], rtol=1e-6, atol=0, err_msg=str(m))
        assert (kk == k).all() and (kx == x).all() and (ky == y).all() and (kz == z).all(), (m, np.argwhere(kk != k)[:3].tolist())
        kinds |= set(k[fin].tolist())
    print("kinds", kinds); assert nfin > 0 and 0 in kinds

def test_steer_gpu(bank):
    if jax.devices()[0].platform != "gpu": pytest.skip("needs a CUDA device")
    from jax_arena import state as S
    a, b = CFG._replace(exec_cal=True, echo_blocks=1), CFG._replace(kernels="warp", exec_cal=True, echo_blocks=1)
    rng = np.random.default_rng(3); w = _world(bank, 0, []); cell, fq = _steer_pts(w, rng)
    flow = F.field(w, a, _goal(w, 50, 50))
    pos = jnp.asarray(cell[:64], jnp.float32) + .5
    f = lambda cfg: jax.jit(jax.vmap(lambda p: F.steer(flow, w, cfg, p)))
    r, g = f(a)(pos), f(b)(pos)
    for x, y in zip(r, g): np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-5)
