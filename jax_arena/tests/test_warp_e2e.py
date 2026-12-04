"""End-to-end CPU parity: kernels="warp"/"fused" (Warp kernels on device cpu via pure_callback, warp_glue.py) vs kernels="jax" on the full env
(reset + flow refresh + observe + step), whole State tree compared every step: ints/bools exact, floats rtol/atol 1e-6.
Run: JAX_PLATFORMS=cpu pytest tests/test_warp_e2e.py -s   (float32: JAX_ENABLE_X64=0, default conftest = float64)"""
import numpy as np, pytest, jax, jax.numpy as jnp
pytest.importorskip("warp")
from jax_arena import env, worldgen
from jax_arena.state import Cfg
from jax_arena import warp_glue, crowd, exits, warp_kernels, warp_flow, warp_blocks, warp_exits, warp_fused   # import up front: lazy imports inside a trace leak module-level jnp constants (crowd.py:11)

B, MAPS, STEPS, SIZE = 4, 2, 6, 64
FLAGS = {"default": {}, "crowd": dict(crowd=True), "exits": dict(exits=True), "exec_cal": dict(exec_cal=True), "fused": {}}

def _run(kernels, flags):
    SIZE = 72 if flags.get("exits") else 64     # exits.NA = 65 window
    cfg = Cfg.load(W=SIZE, D=SIZE, spawn_dist=min(50., .31 * SIZE), terrain="biomes", kernels=kernels, **flags)
    bank = worldgen.take(worldgen.make_bank(7, MAPS, cfg), jnp.arange(B) % MAPS)
    st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(jax.random.PRNGKey(0), B), cfg, bank)
    obs = jax.jit(jax.vmap(env.observe, (env.SA, None)), static_argnums=1)
    stp = jax.jit(jax.vmap(lambda *x: env.step(*x, flow_inside=False), (env.SA, None, 0, None, 0, 0, 0, None), out_axes=(env.SA, 0, 0)), static_argnums=1)
    ref = jax.jit(lambda s: env.refresh_flow_batch(s, cfg, B))
    key = jax.random.PRNGKey(1); hist = [st]
    for t in range(STEPS):
        key, k1, k2 = jax.random.split(key, 3)
        dec, need = obs(st, cfg)
        ch = jax.random.categorical(k1, jnp.where(dec.mask, 0., -1e9))
        if t % env.FLOW_STEPS == 0: st = ref(st)
        st, r, info = stp(st, cfg, ch, None, jax.random.split(k2, B), dec, need, jnp.int32(t))
        hist.append(st)
    return hist

@pytest.mark.parametrize("name", list(FLAGS))
def test_e2e(name):
    flags = FLAGS[name]; kw = "fused" if name == "fused" else "warp"
    a = _run("jax", flags); warp_glue.CALLS.clear(); b = _run(kw, flags); bad = []
    print(f"[{name}] warp kernels launched: {len(warp_glue.CALLS)} distinct, {sum(warp_glue.CALLS.values())} calls"); assert warp_glue.CALLS or jax.default_backend() != "cpu"   # CALLS counts CPU pure_callback launches only
    for t, (x, y) in enumerate(zip(a, b)):
        fx, _ = jax.tree_util.tree_flatten_with_path(x); fy, _ = jax.tree_util.tree_flatten_with_path(y)
        for (p, u), (_, v) in zip(fx, fy):
            u, v = np.asarray(u), np.asarray(v); n = jax.tree_util.keystr(p)
            if u.dtype.kind == "f":
                if not np.allclose(u, v, rtol=1e-6, atol=1e-6, equal_nan=True) or not np.array_equal(np.isnan(u), np.isnan(v)):
                    m = np.isfinite(u) & np.isfinite(v); bad.append((t, n, float(np.abs(u - v)[m].max()) if m.any() else float("nan"), "float"))
            elif n == ".flow.dist" and not jax.config.jax_enable_x64 and np.abs(u.astype(int) - v.astype(int)).max() <= 2: print(f"[{name}] step {t} flow.dist f32 rounding: {int((u != v).sum())} cells, max {int(np.abs(u.astype(int) - v.astype(int)).max())} u16 units (tolerated, as test_warp_flow)")
            elif not np.array_equal(u, v): bad.append((t, n, int((u != v).sum()), "int"))
    for r in bad[:40]: print(f"[{name}] step {r[0]} leaf {r[1]} maxdiff/count {r[2]} ({r[3]})")
    print(f"[{name}] {len(bad)} mismatching leaf-steps over {STEPS} steps, {B} worlds, x64={jax.config.jax_enable_x64}")
    assert not bad
