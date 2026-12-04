"""Warp block-work kernel (jax_arena/warp_blocks.py) vs the echo_exec fori_loop (blocks.work + _gate + blocks.place + _gate).
(a) CPU, no GPU: blk_np (warp device "cpu") + apply vs the JAX loop, in lockstep over several ticks on worldgen worlds with overlay edits; the WHOLE world (every field, exact) and wdone
    are compared after every tick. Scenarios: all Echoes digging one cell (shared slot) + a place into it right after it finished, slot eviction (24 cells, 16 slots), random mixes of
    stone / air / water / leaves / glass / log / door / bedrock / outer wall / outside / above-room cells (place into water / air / solid, bs < 0, bs == 0), change log near full,
    overlay near full (probe windows full -> type entry dropped, planes still written).
(b) GPU only: 8-world env rollout, 3 steps, kernels="warp" vs "jax" world state.
Run: JAX_PLATFORMS=cpu pytest tests/test_warp_blocks.py (also with JAX_ENABLE_X64=0)."""
import functools
import numpy as np, pytest, jax, jax.numpy as jnp
pytest.importorskip("warp")
from jax_arena import consts as C, env, worldgen, blocks as Bk, world as Wd, echo_exec as EX
from jax_arena.state import Cfg, World
from jax_arena import warp_blocks as WB

FLAT = C.H != 44
B = 2
CFG = Cfg.load(W=64, D=64, spawn_dist=18., terrain="biomes", flat=FLAT)
GPU = jax.devices()[0].platform == "gpu"
E = C.E

@pytest.fixture(scope="module")
def w0():
    cfg = CFG
    bank = worldgen.take(worldgen.make_bank(5, B, cfg), jnp.arange(B))
    s = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(jax.random.PRNGKey(0), B), cfg, bank)
    return s.world

@functools.lru_cache(None)
def _writer(cfg):
    """jit: write cells i32[N, 4] (i, k, y local, block) into every world, in order."""
    def one(w, cells):
        return jax.lax.fori_loop(0, cells.shape[0], lambda n, w: Bk.write(w, cfg, cells[n, 0], cells[n, 1], cells[n, 2], cells[n, 3].astype(jnp.uint8), True), w)
    return jax.jit(jax.vmap(one, (env.WA, 0), out_axes=env.WA))

def _write(w, cells):
    return _writer(CFG)(w, jnp.asarray(np.broadcast_to(cells, (B,) + cells.shape), jnp.int32))

@functools.lru_cache(None)
def _ref(cfg, sec):
    def one(w, wcell, dwork, pcell, dpl):
        def blk(e, c):
            w, wd = c
            w2, d1 = Bk.work(w, cfg, wcell[e], sec, True)
            w = EX._gate(dwork[e], w2, w, wcell[e], cfg)
            w = EX._gate(dpl[e], Bk.place(w, cfg, pcell[e], C.STONE, True), w, pcell[e], cfg)
            return w, wd.at[e].set(dwork[e] & d1)
        return jax.lax.fori_loop(0, E, blk, (w, jnp.zeros(E, bool)))
    return jax.jit(jax.vmap(one, (env.WA, 0, 0, 0, 0), out_axes=(env.WA, 0)))

@functools.lru_cache(None)
def _apply_b(cfg):
    return jax.jit(jax.vmap(lambda w, o: WB.apply(w, cfg, o), (env.WA, 0), out_axes=(env.WA, 0)))

def _warp_tick(cfg, w, rows, sec):
    n = lambda x: np.asarray(x)
    wcell, dwork, pcell, dpl = rows
    o = WB.blk_np(WB.geo(cfg), n(w.base), n(w.map), n(w.solid), n(w.opq), n(w.ovl), n(w.ovl_n), n(w.brk_cell), n(w.brk_prog), n(w.brk_on), n(w.chg_n),
                  wcell, dwork, pcell, dpl, sec)
    return _apply_b(cfg)(w, tuple(jnp.asarray(x) for x in o))

def _same(a, b, tag):
    for f in World._fields:
        x, y = np.asarray(getattr(a, f)), np.asarray(getattr(b, f))
        assert x.dtype == y.dtype and np.array_equal(x, y), (tag, f, np.argwhere(x != y)[:5].tolist())

def _lockstep(cfg, w, rows_fn, ticks, sec, tag):
    """Run the JAX loop and the warp kernel from the same world for `ticks` ticks, comparing the whole world and wdone after each. -> wdone counts."""
    wj = ww = w; ndone = 0; ref = _ref(cfg, sec)
    for t in range(ticks):
        rows = rows_fn(t)
        j = tuple(jnp.asarray(x) for x in (rows[0], rows[1].astype(bool), rows[2], rows[3].astype(bool)))
        wj, dj = ref(wj, *j)
        ww, dw = _warp_tick(cfg, ww, rows, sec)
        _same(wj, ww, (tag, t)); assert np.array_equal(np.asarray(dj), np.asarray(dw)), (tag, t, "wdone")
        ndone += int(np.asarray(dj).sum())
    return wj, ndone

def _cell(cfg, i, k, y): return np.array([i + cfg.x0, y + C.Y0, k + cfg.z0], np.int32)

def _pools(cfg, w, rng):
    """[B, NP, 3] world cells per world: stone, air, water, leaves / glass / log / door / ladder, bedrock layer, outer wall, outside the box, above the room. Writes the special blocks first.
    -> (world, pool)"""
    d = np.asarray(jax.vmap(lambda ww: Wd.dense(ww, cfg), (env.WA,))(w))
    spec = []
    for b in range(B):
        air = np.argwhere(d[b][2:-2, 2:-2, 2:C.H // 2] == C.AIR) + [2, 2, 2]
        sel = air[rng.choice(len(air), 12, replace=False)]
        spec.append([(int(i), int(k), int(y), blk) for (i, k, y), blk in zip(sel, [C.WATER] * 3 + [C.LEAVES] * 2 + [C.GLASS] * 2 + [C.LOG] * 2 + [C.DOOR, C.LADDER])])
    # same edits for both worlds would need same cells: write per world through a [B, N, 4] batch
    cells = np.asarray(spec, np.int32)
    w2 = _writer(cfg)(w, jnp.asarray(cells))
    d = np.asarray(jax.vmap(lambda ww: Wd.dense(ww, cfg), (env.WA,))(w2))
    pools = []
    for b in range(B):
        st = np.argwhere(d[b][3:-3, 3:-3, 3:C.H - 3] == C.STONE) + [3, 3, 3]
        ar = np.argwhere(d[b][2:-2, 2:-2, 2:C.H - 3] == C.AIR) + [2, 2, 2]
        ij = lambda a, n: a[rng.choice(len(a), n, replace=len(a) < n)]
        p = [_cell(cfg, *c) for c in ij(st, 10)] + [_cell(cfg, *c) for c in ij(ar, 4)] + [_cell(cfg, i, k, y) for i, k, y, _ in spec[b]]
        p += [_cell(cfg, 20, 20, 0), _cell(cfg, 0, 30, 10), _cell(cfg, 30, 63, 12), np.array([cfg.x0 - 3, C.Y0 + 10, cfg.z0 + 10], np.int32),
              _cell(cfg, 10, 10, C.H), _cell(cfg, 10, 10, C.H + 4), _cell(cfg, 20, 20, -2)]
        pools.append(np.stack(p))
    return w2, np.stack(pools)

def _mix(pool, seed, pw=.75, pp=.5):
    rng = np.random.default_rng(seed); NP = pool.shape[1]
    def rows(t):
        iw, ip = rng.integers(0, NP, (B, E)), rng.integers(0, NP, (B, E))
        ip = np.where(rng.random((B, E)) < .25, iw, ip)
        g = lambda ix: np.stack([pool[b][ix[b]] for b in range(B)])
        return g(iw), rng.random((B, E)) < pw, g(ip), rng.random((B, E)) < pp
    return rows

def _near_stone(pool): return pool[:, 0]

@pytest.mark.parametrize("sec", [2.0, 0.3])
def test_shared_slot_and_finish_then_place(w0, sec):
    """all Echoes dig the same stone cell; Echo 4 also places into it (finished by then when sec >= 2 -> becomes stone again), others place into it before it is done (no-op)."""
    cfg = CFG; w, pool = _pools(cfg, w0, np.random.default_rng(1)); c = _near_stone(pool)
    def rows(t):
        wc = np.repeat(c[:, None], E, 1); pc = wc.copy(); dpl = np.zeros((B, E), bool); dpl[:, 1] = dpl[:, 4] = True
        return wc, np.ones((B, E), bool), pc, dpl
    _, nd = _lockstep(cfg, w, rows, 6, sec, "shared")
    assert nd > 0

def test_slot_eviction(w0):
    """24 distinct stone cells, 6 per tick round robin, small steps: 16 slots overflow -> least-progress eviction."""
    cfg = CFG; w, pool = _pools(cfg, w0, np.random.default_rng(2)); rng = np.random.default_rng(2); d = np.asarray(jax.vmap(lambda ww: Wd.dense(ww, cfg), (env.WA,))(w))
    cells = np.stack([np.stack([_cell(cfg, *c) for c in (np.argwhere(d[b][3:-3, 3:-3, 3:C.H - 3] == C.STONE) + 3)[rng.choice(2000, 24, replace=False)]]) for b in range(B)])
    def rows(t):
        ix = (t * E + np.arange(E)) % 24; wc = cells[:, ix]
        return wc, rng.random((B, E)) < .9, wc, np.zeros((B, E), bool)
    _lockstep(cfg, w, rows, 14, 1.9, "evict")

@pytest.mark.parametrize("sec", [0.3, 2.0, 9.0])
@pytest.mark.parametrize("seed", [0, 1])
def test_random_mix(w0, sec, seed):
    cfg = CFG; w, pool = _pools(cfg, w0, np.random.default_rng(seed + 10))
    _, nd = _lockstep(cfg, w, _mix(pool, seed), 12, sec, f"mix{sec}/{seed}")
    if sec == 9.0: assert nd > 0

def test_change_log_near_full(w0):
    cfg = CFG; w, pool = _pools(cfg, w0, np.random.default_rng(3)); w = w._replace(chg_n=jnp.full(B, C.NCHG - 5, jnp.int32))
    wj, nd = _lockstep(cfg, w, _mix(pool, 3, .9, .7), 10, 9.0, "chg")
    assert (np.asarray(wj.chg_n) == C.NCHG).all() and nd > 0           # the log filled up and kept refusing entries

def test_overlay_near_full(w0):
    cfg = CFG; w, pool = _pools(cfg, w0, np.random.default_rng(4)); rng = np.random.default_rng(4)
    n = 1500
    cells = np.stack([rng.integers(2, cfg.W - 2, n), rng.integers(2, cfg.D - 2, n), rng.integers(1, C.H - 2, n), rng.choice([C.AIR, C.STONE, C.LOG, C.GLASS, C.WATER], n)], 1)
    w = _write(w, cells)
    assert (np.asarray(w.ovl_n) > C.NOV * .85).all()
    d = np.asarray(jax.vmap(lambda ww: Wd.dense(ww, cfg), (env.WA,))(w))
    ov = np.asarray(w.ovl); pool2 = pool.copy()
    for b in range(B):                                                  # half the pool: cells that live in the overlay (updates in place), half fresh (probe window mostly full)
        e = ov[b][ov[b] >= 0]; lin = e >> 8; y = lin % C.H; r = lin // C.H; k = r % cfg.D; i = r // cfg.D
        for j in range(0, pool.shape[1], 2):
            q = rng.integers(len(e)); pool2[b, j] = _cell(cfg, i[q], k[q], y[q])
    wj, nd = _lockstep(cfg, w, _mix(pool2, 4, .85, .7), 12, 9.0, "ovl")
    assert (np.asarray(wj.ovl_n) <= C.NOV).all()

@pytest.mark.skipif(not GPU, reason="needs a CUDA device")
def test_gpu_rollout_warp_equals_jax():
    B8 = 8; cfg = CFG
    bank = worldgen.take(worldgen.make_bank(5, B8, cfg), jnp.arange(B8))
    s0 = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(jax.random.PRNGKey(0), B8), cfg, bank)
    def run(c):
        @jax.jit
        def stp(s, k, t):
            dec, need = jax.vmap(env.observe, (env.SA, None))(s, c)
            a = jax.vmap(jax.vmap(lambda m, k: jax.random.categorical(k, jnp.where(m, 0., -1e9))))(dec.mask, jax.random.split(k, B8 * E).reshape(B8, E, 2))
            return jax.vmap(lambda s, a, k, d, n: env.step(s, c, a, None, k, d, n, t), (env.SA, 0, 0, 0, 0), out_axes=(env.SA, 0, 0))(s, a, jax.random.split(k, B8), dec, need)[0]
        s, key = s0, jax.random.PRNGKey(1)
        for i in range(3):
            key, k = jax.random.split(key); s = stp(s, k, jnp.int32(i))
        return s
    a, b = run(cfg), run(cfg._replace(kernels="warp"))
    _same(a.world, b.world, "rollout")
