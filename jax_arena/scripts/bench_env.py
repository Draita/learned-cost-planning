"""Env throughput: one jit over an N-step rollout (lax.scan of vmap(observe + random masked policy + step)), no host sync inside.
Usage: python scripts/bench_env.py --worlds 1,64,1024 --steps 32 [--maps 4]. Prints world-ticks/s (1 env step = cfg.decide_every ticks)."""
import argparse, time, jax, jax.numpy as jnp
from jax_arena import env, worldgen, consts as C
from jax_arena.state import Cfg

ap = argparse.ArgumentParser(); ap.add_argument("--worlds", default="1,64,1024"); ap.add_argument("--steps", type=int, default=32)
ap.add_argument("--maps", type=int, default=4); ap.add_argument("--chunk", type=int, default=256); ap.add_argument("--flowchunk", type=int, default=128); ap.add_argument("--kernels", choices=["jax", "warp", "fused"], default=("jax" if __import__("os").environ.get("JAX_PLATFORMS", "") == "cpu" else "warp")); ap.add_argument("--flat", action="store_true"); ap.add_argument("--omniscient", action="store_true"); ap.add_argument("--size", type=int)   # --flat: run with JAX_ARENA_H=12 for the small grid
ap.add_argument("--flags", default="", help="comma list of bool Cfg fields to set True")
a = ap.parse_args()
cfg = Cfg.load(**{f: True for f in a.flags.split(",") if f}, kernels=a.kernels, terrain="biomes", flat=a.flat, omniscient=a.omniscient, **({"W": a.size, "D": a.size, "spawn_dist": min(50., .31 * a.size)} if a.size else {})); bank1 = worldgen.make_bank(7, a.maps, cfg)

def rollout(st, key, T):
    def body(c, t):
        s, k = c; k, k1, k2 = jax.random.split(k, 3); B = s.clock.shape[0]
        dec, need = jax.vmap(env.observe, (env.SA, None))(s, cfg)
        ch = jax.random.categorical(k1, jnp.where(dec.mask, 0., -1e9))
        s = jax.lax.cond(t % env.FLOW_STEPS == 0, lambda s: env.refresh_flow_batch(s, cfg, a.flowchunk), lambda s: s, s)   # flow for `flowchunk` worlds at a time
        s, r, info = jax.vmap(lambda *x: env.step(*x, flow_inside=False), (env.SA, None, 0, None, 0, 0, 0, None), out_axes=(env.SA, 0, 0))(s, cfg, ch, None, jax.random.split(k2, B), dec, need, t)
        return (s, k), (r.sum(), info["done"].sum())
    (st, key), (r, d) = jax.lax.scan(body, (st, key), jnp.arange(T))
    return st, r.sum(), d.sum()

def chunked(st, key, T):   # B > chunk: lax.map over [B/chunk] chunks, each a vmap of `chunk` worlds (peak memory ~7.6 MB/world/step in observe+step)
    B = st.clock.shape[0]; K = max(1, B // a.chunk)
    if K == 1: return rollout(st, key, T)
    base = st.world.base                                                  # shared terrain: not reshaped, closed over by every chunk
    nb = lambda s: s._replace(world=s.world._replace(base=None))          # None leaves are skipped by tree_map
    wb = lambda s, b: s._replace(world=s.world._replace(base=b))
    sk = jax.tree_util.tree_map(lambda x: x.reshape((K, B // K) + x.shape[1:]), nb(st))
    sk, r, d = jax.lax.map(lambda c: (lambda o: (nb(o[0]), o[1], o[2]))(rollout(wb(c[0], base), c[1], T)), (sk, jax.random.split(key, K)))
    return wb(jax.tree_util.tree_map(lambda x: x.reshape((B,) + x.shape[2:]), sk), base), r.sum(), d.sum()

run = jax.jit(chunked, static_argnums=2)   # no donation: world.base is shared with the bank
print(f"backend={jax.default_backend()} steps={a.steps} ticks/step={cfg.decide_every}")
for B in map(int, a.worlds.split(",")):
    st = None; jax.clear_caches() if False else None
    bank = worldgen.take(bank1, jnp.arange(B) % a.maps)
    rs = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1); ks = jax.random.split(jax.random.PRNGKey(0), B); RC = min(B, 128)
    sl = lambda x, i: x[i:i + RC]; nb = lambda s: s._replace(world=s.world._replace(base=None))
    parts = [rs(ks[i:i + RC], cfg, bank._replace(**{f: (None if getattr(bank, f) is None else sl(getattr(bank, f), i)) for f in bank._fields if f != "base"})) for i in range(0, B, RC)]   # chunked reset: vmapped reset peaks ~6.6 MB/world
    base = bank.base; del bank   # per-world bank fields (~0.5 MB/world) are no longer needed once reset ran
    def cat(*xs):   # leaf-wise concat, freeing the chunks as we go (peak = 1 state + 1 leaf, not 2 states)
        o = jnp.concatenate(xs); [x.delete() for x in xs]; return o
    st = jax.tree_util.tree_map(cat, *[nb(p) for p in parts]); st = st._replace(world=st.world._replace(base=base)); del parts
    t = time.time(); st, r, d = run(st, jax.random.PRNGKey(1), a.steps); jax.block_until_ready(r); tc = time.time() - t
    t = time.time(); st, r, d = run(st, jax.random.PRNGKey(2), a.steps); jax.block_until_ready(r); dt = time.time() - t
    print(f"B={B:5d}  compile+run {tc:7.1f}s  run {dt:7.2f}s  world-ticks/s {B * a.steps * cfg.decide_every / dt:10.0f}  rounds done {int(d)}", flush=True)
