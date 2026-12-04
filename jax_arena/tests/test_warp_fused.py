"""Fused Warp kernels (Cfg.kernels="fused", jax_arena/warp_fused.py) vs the JAX path.
(a) CPU, no GPU: standalone expo_np / ll_np on device="cpu" vs cands.xtab_jax / loud_jax / light_jax on real worldgen worlds (overlay edits, torches), real contexts
    (env.reset + sighted/unaware Echoes -> spots.planner_ctx / env.observe targets), plus long (> NLOUD) and out-of-grid targets. f32 and f64.
(b) GPU only: cands.candidates with kernels="fused" == "jax" on the same contexts.
Run: JAX_PLATFORMS=cpu pytest tests/test_warp_fused.py (also with JAX_ENABLE_X64=0)."""
import functools
import numpy as np, pytest, jax, jax.numpy as jnp
pytest.importorskip("warp")
from jax_arena import consts as C, env, worldgen, spots, cands, blocks as Bk, world as Wd
from jax_arena.state import Cfg
from jax_arena import warp_fused as WF

FLAT = C.H != 44
B = 2
CFG = Cfg.load(W=64, D=64, spawn_dist=18., terrain="biomes", flat=FLAT)
TOL = 0. if jax.config.jax_enable_x64 else 1e-7     # pure-f32 XLA CPU turns /15.0 and /3.0 into a reciprocal multiply (1 ulp, e.g. 6/15 = 0.40000004); the kernel divides exactly
GPU = jax.devices()[0].platform == "gpu"

def _edit(s, cfg, seed):
    """Overlay edits (random blocks near the nest) + a few torches, per world."""
    rng = np.random.default_rng(seed)
    cells = [(int(rng.integers(8, cfg.W - 8)), int(rng.integers(8, cfg.D - 8)), int(rng.integers(0, C.H)), int(rng.choice([C.AIR, C.STONE, C.LOG, C.LEAVES, C.GLASS, C.DOOR]))) for _ in range(300)]
    w = s.world
    for (i, k, y, b) in cells:
        w = jax.vmap(lambda ww: Bk.write(ww, cfg, jnp.int32(i), jnp.int32(k), jnp.int32(y), b, True), (env.WA,), env.WA)(w)
    tor = np.zeros((B, C.NTORCH, 3), np.int32)
    for b in range(B):
        for t in range(6): tor[b, t] = [cfg.x0 + rng.integers(10, cfg.W - 10), C.Y0 + rng.integers(14, 30), cfg.z0 + rng.integers(10, cfg.D - 10)]
    return s._replace(world=w._replace(torch=jnp.asarray(tor), torch_n=jnp.full(B, 6, jnp.int32)))

@pytest.fixture(scope="module")
def data():
    cfg = CFG
    bank = worldgen.take(worldgen.make_bank(5, B, cfg), jnp.arange(B))
    s = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(jax.random.PRNGKey(0), B), cfg, bank)
    s = _edit(s, cfg, 1)
    obs = jax.jit(lambda s: jax.vmap(env.observe, (env.SA, None))(s, cfg))
    # knowledge without a rollout (env.step needs minutes to compile on CPU): odd Echoes have sighted the player, even ones know nothing (NaN eye)
    ec, pl = s.echoes, s.players
    ppos = jnp.broadcast_to(pl.pos[:, None, 0, :] if pl.pos.ndim == 3 else pl.pos[:, None, :], ec.pos.shape)
    seen = (jnp.arange(C.E) % 2 == 1)[None, :]
    look = jnp.broadcast_to(jnp.array([1., 0., 0.], ec.pos.dtype), ec.pos.shape)
    ec = ec._replace(seen_pos=jnp.where(seen[..., None], ppos, jnp.nan), seen_look=jnp.where(seen[..., None], look, jnp.nan),
                     seen_tick=jnp.where(seen, s.clock[:, None], -1), seen_direct=jnp.broadcast_to(seen, ec.alive.shape))
    s = s._replace(echoes=ec)
    dec, need = obs(s)
    ctx = jax.jit(jax.vmap(lambda st: jax.vmap(lambda e: spots.planner_ctx(st, cfg, e))(jnp.arange(C.E)), (env.SA,)))(s)
    return cfg, s, ctx, dec

def _rows(data, dt):
    """Per (world, Echo) row inputs as numpy (dt): here, eye, tp[32, 3], P[32, 3] (+ synthetic hard targets in the last slots) and the world index."""
    cfg, s, ctx, dec = data
    n = B * C.E; g = lambda x: np.asarray(x).reshape((n,) + x.shape[2:])
    here, eye = g(ctx.here).astype(dt), g(ctx.eye).astype(dt)
    tp = g(dec.tgt).astype(dt).copy(); P = np.concatenate([g(ctx.spot_pos), g(dec.tgt)[:, :4]], 1).astype(dt)
    rng = np.random.default_rng(0)
    for r in range(n):
        d = rng.normal(size=3); d /= np.linalg.norm(d)
        hard = [here[r] + 300 * d * [1, .1, 1],                                     # dist > 256: JAX sums 256 samples, divides by n
                here[r] + 40 * d,                                                   # ordinary
                np.array([cfg.x0 - 25.3, C.Y0 + 20.5, cfg.z0 + 10.2]),              # out of the x box
                np.array([cfg.x0 + 20.5, C.Y0 + C.H + 9.5, cfg.z0 + 20.5])]         # above the room
        tp[r, 28:] = hard; P[r, 28:] = hard
    return cfg, np.repeat(np.arange(B), C.E), here, eye, tp, P, s.world, ctx, dec

def _world_np(w):
    return dict(base=np.asarray(w.base), mp=np.asarray(w.map), ovl=np.asarray(w.ovl), opq=np.asarray(w.opq), roof=np.asarray(w.roof), dark=np.asarray(w.dark).astype(np.int32),
                torch=np.asarray(w.torch), tn=np.asarray(w.torch_n))

@functools.lru_cache(None)
def _jx(cfg):
    return jax.jit(lambda wr, h, e, t, p: (cands.xtab_jax(wr, cfg, h, e, p), jax.vmap(lambda q: cands.loud_jax(wr, cfg, h, q))(t), jax.vmap(lambda q: cands.light_jax(wr, cfg, q))(t)))

def _ref(cfg, w, wi, here, eye, tp, P):
    """JAX reference for one row (world index wi)."""
    wr = jax.tree_util.tree_map(lambda x: x[wi], w._replace(base=None))._replace(base=w.base)
    jx = _jx(cfg)
    return [np.asarray(v) for v in jx(wr, jnp.asarray(here), jnp.asarray(eye), jnp.asarray(tp), jnp.asarray(P))]

@pytest.mark.parametrize("dt", [np.float32, np.float64])
@pytest.mark.parametrize("omni", [False, True])
def test_cpu_kernels_match_jax(data, dt, omni):
    if dt == np.float64 and not jax.config.jax_enable_x64: pytest.skip("f64 needs JAX_ENABLE_X64=1")
    cfg, widx, here, eye, tp, P, w, ctx, dec = _rows(data, dt)
    cfg = cfg._replace(omniscient=omni); G = WF.geo(cfg); wn = _world_np(w)
    xt = WF.expo_np(G, wn["opq"], here, eye, P)
    loud, light = WF.ll_np(G, wn["base"], wn["mp"], wn["ovl"], wn["roof"], wn["dark"], wn["torch"], wn["tn"], here, tp)
    nx = nl = nL = 0; dl = 0.; dxm = 0.; nmask = 0; ndist = 0
    mask = np.asarray(dec.mask).reshape(-1, C.MC)
    for r in range(len(here)):
        rx, rl, rg = _ref(cfg, w, widx[r], here[r], eye[r], tp[r], P[r])
        cast = lambda a: a.astype(dt)
        fin = np.isfinite(tp[r]).all(-1)
        ok = ~np.isnan(xt[r])
        assert (np.isnan(cast(rx)) == ~ok).all() and np.abs(cast(rx)[ok] - xt[r][ok]).max(initial=0) <= TOL, ("xtab", r)
        nx += 32
        assert np.abs(cast(rg)[fin] - light[r][fin]).max() <= TOL, ("light", r, cast(rg)[fin], light[r][fin])
        nl += int(fin.sum())
        d = np.abs(cast(rl)[fin] - loud[r][fin]); dl = max(dl, float(d.max()))
        assert d.max() <= 1e-6, ("loud", r, d.max())
        nL += int(fin.sum()); nmask += int(mask[r].sum())
        dist = np.sqrt(((tp[r] - here[r]) ** 2).sum(-1)); ndist += int((dist > 256).sum())
    print(f"\n{dt.__name__} omni={omni}: {len(here)} rows, xtab {nx} exact, light {nl} exact, loud {nL} max|diff| {dl:.2e} ({nmask} masked-in slots, {ndist} targets > 256 away)")
    assert ndist > 0
    assert len(np.unique(light)) > 3 and ((xt > 0) & (xt < 1)).any() == (not omni) and (loud != 1).any() and (loud != 0).any()    # not a trivial all-clear / all-sky comparison

def _count(jaxpr, name):
    n = 0
    for e in jaxpr.eqns:
        n += e.primitive.name == name
        for v in e.params.values():
            for j in (v if isinstance(v, (list, tuple)) else [v]):
                if hasattr(j, "jaxpr"): n += _count(j.jaxpr if hasattr(j.jaxpr, "eqns") else j, name)
                elif hasattr(j, "eqns"): n += _count(j, name)
    return n

def test_trace_one_launch_per_stage(data):
    """vmap over worlds of vmap over Echoes of candidates(kernels="fused") traces to exactly 2 jax_warp launches (exposure, route_loud + light) with the folded row count."""
    cfg, s, ctx, dec = data
    cf = cfg._replace(kernels="fused")
    f = lambda st, cx: jax.vmap(lambda x: cands.candidates(st.world, cf, x))(cx)
    jp = jax.make_jaxpr(jax.vmap(f, (env.SA, 0)))(s, ctx)
    assert _count(jp.jaxpr, "jax_warp") + _count(jp.jaxpr, "pure_callback") == 2   # CUDA: jax_warp; CPU: warp_glue pure_callback
    out = jax.eval_shape(jax.vmap(f, (env.SA, 0)), s, ctx)
    assert out[0].shape == (B, C.E, C.MC, C.XN)

@pytest.mark.skipif(not GPU, reason="needs a CUDA device")
def test_gpu_candidates_fused_equals_jax(data):
    cfg, s, ctx, dec = data
    cf = cfg._replace(kernels="fused")
    ax = jax.tree_util.tree_map(lambda _: 0, ctx)
    def run(c):
        return jax.jit(jax.vmap(lambda st, cx: jax.vmap(lambda x: cands.candidates(st.world, c, x))(cx), (env.SA, 0)))(s, ctx)
    x0_, k0, i0, t0, m0 = [np.asarray(v) for v in run(cfg)]
    x1, k1, i1, t1, m1 = [np.asarray(v) for v in run(cf)]
    assert (k0 == k1).all() and (i0 == i1).all() and (m0 == m1).all() and np.array_equal(t0, t1, equal_nan=True)
    assert (np.isnan(x0_) == np.isnan(x1)).all()
    d = np.nanmax(np.abs(x0_ - x1)); print("fused vs jax: max |x diff|", d); assert d <= 1e-5
