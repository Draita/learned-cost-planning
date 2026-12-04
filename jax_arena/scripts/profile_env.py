"""Profile env.step components at B worlds. Usage: python scripts/profile_env.py [B] [reps]. Times each piece jitted+vmapped, counts world.clear call sites per piece."""
import os, sys, time, faulthandler, jax, jax.numpy as jnp, numpy as np
from jax_arena import env, worldgen, world as Wd, spots, cands, obs, perception, echo_exec, player, flow, consts as C
from jax_arena.state import Cfg
faulthandler.dump_traceback_later(int(__import__('os').environ.get('PROF_TB', 0)) or 10**9, repeat=True)
B = int(sys.argv[1]) if len(sys.argv) > 1 else 64; REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
print("setup", flush=True); cfg = Cfg.load(terrain="biomes"); w1 = worldgen.make_bank(7, 1, cfg)
bank = worldgen.take(w1, jnp.zeros(B, jnp.int32))
st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(jax.random.PRNGKey(0), B), cfg, bank)
jax.block_until_ready(st); print('reset done', flush=True)
ids = jnp.arange(C.E)
from jax_arena.state import State, World
_ax = lambda a: env.SA if isinstance(a, State) else env.WA if isinstance(a, World) else 0      # the shared bank terrain (world.base) is never batched
V = lambda f: lambda *args: jax.vmap(f, tuple(_ax(a) for a in args))(*args)
calls = {"n": 0}; _orig = Wd.clear
def _counting(*a, **k): calls["n"] += 1; return _orig(*a, **k)
def timeit(name, f, *args):
    Wd.clear = _counting; calls["n"] = 0
    j = jax.jit(f); out = j(*args); jax.block_until_ready(out); n = calls["n"]; Wd.clear = _orig
    t = time.time()
    for _ in range(REPS): out = j(*args); jax.block_until_ready(out)
    dt = (time.time() - t) / REPS * 1000
    print(f"{name:34s} {dt:9.1f} ms   clear-sites {n}", flush=True); return out
key = jax.random.PRNGKey(1); ks = jax.random.split(key, B)
if os.environ.get("PROF_OBS", "gpu") == "fake":     # zero Decision (shapes only): _choose/step timings are data-independent enough; skips the multi-minute observe compile
    sh = jax.eval_shape(jax.vmap(lambda s: env.observe(s, cfg), (env.SA,)), st); dec, need = jax.tree_util.tree_map(lambda a: jnp.zeros(a.shape, a.dtype), sh)
    need = jnp.ones_like(need); dec = dec._replace(mask=jnp.ones_like(dec.mask))
    ctx_f = lambda s: jax.vmap(lambda e: spots.planner_ctx(s, cfg, e))(ids); ctx = timeit("spots.planner_ctx", V(ctx_f), st)
    cand_f = lambda w, c: jax.vmap(lambda c: cands.candidates(w, cfg, c))(c); cd = timeit("cands.candidates", V(cand_f), st.world, ctx)
    timeit("obs.obs_s (+commit,critic)", V(lambda s: (jax.vmap(lambda e: obs.obs_s(s, cfg, e))(ids), obs.critic(s, cfg))), st)
elif os.environ.get("PROF_OBS", "gpu") == "cpu":      # observe compiles for minutes on the GPU: take its Decision from the CPU backend, time the rest on the default device
    cpu = jax.devices("cpu")[0]; stc = jax.device_put(st, cpu)
    dec, need = jax.jit(jax.vmap(lambda s: env.observe(s, cfg), (env.SA,)), backend="cpu")(stc); dec, need = jax.device_put((dec, need), jax.devices()[0])
else:
    ctx_f = lambda s: jax.vmap(lambda e: spots.planner_ctx(s, cfg, e))(ids)
    ctx = timeit("spots.planner_ctx", V(ctx_f), st)
    cand_f = lambda w, c: jax.vmap(lambda c: cands.candidates(w, cfg, c))(c)
    cd = timeit("cands.candidates", V(cand_f), st.world, ctx)
    timeit("obs.obs_s (+commit,critic)", V(lambda s: (jax.vmap(lambda e: obs.obs_s(s, cfg, e))(ids), obs.critic(s, cfg))), st)
    dec, need = timeit("env.observe (total)", V(lambda s: env.observe(s, cfg)), st)
choice = jnp.zeros((B, C.E), jnp.int32)
timeit("env._choose", V(lambda s, d, n, c, k: env._choose(s, cfg, d, n, c, k)), st, dec, need, choice, ks)
timeit("env.refresh_flow", V(lambda s: env.refresh_flow(s, cfg)), st)
timeit("  flow.field only", V(lambda s: flow.field(s.world, cfg, s.players.pos[0])), st)
timeit("player.scripted", V(lambda s, k: player.scripted(s, cfg, k)), st, ks)
a = jnp.tile(jnp.array([[0, 0, 0, 0]], jnp.int32), (B, 1))
timeit("player.tick", V(lambda s, a, k: player.tick(s, cfg, a, k)), st, a, ks)
timeit("perception.sense", V(lambda s, k: perception.sense(s, cfg, k, None)), st, ks)
timeit("echo_exec.tick", V(lambda s, k: echo_exec.tick(s, cfg, k)), st, ks)
timeit("env._tick (1 game tick)", V(lambda s, k: env._tick(s, cfg, None, k)), st, ks)
timeit("env.step (10 ticks, all)", V(lambda s, c, k, d, n: env.step(s, cfg, c, None, k, d, n)), st, choice, ks, dec, need)
