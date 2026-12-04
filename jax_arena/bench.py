"""World-ticks/s benchmark. `python bench.py --platform cpu|gpu --worlds 1,64,1024 [--parts los,light,cands,env]`.
los:   64 world.clear queries per world per tick; light: 64 world.light queries; cands: cands.candidates for 6 Echoes per world (contexts from the
Java dump, cycled); env: env.step (vmapped, guarded). World bank = the dump's real room tiled n times (distinct copies, realistic memory traffic).
A "world-tick" = one world advanced one tick / answered one tick's worth of queries."""
import argparse, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--platform", default="cpu"); ap.add_argument("--worlds", default="1,64,1024"); ap.add_argument("--parts", default="los,light,cands,env")
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--dump", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build-jaxdump", "dumps", "dump-Thread-0.jsonl"))
args = ap.parse_args()
if args.platform == "cpu": os.environ["JAX_PLATFORMS"] = "cpu"
else:
    os.environ.pop("JAX_PLATFORMS", None); os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
from jax_arena import world as wd, dump, consts as C


def timeit(fn, *a, reps=5):
    jax.block_until_ready(fn(*a))                      # compile + warm
    t = time.perf_counter()
    for _ in range(reps): r = fn(*a)
    jax.block_until_ready(r)
    return (time.perf_counter() - t) / reps


def tile(w, n): return jax.tree_util.tree_map(lambda a: jnp.tile(a[None], (n,) + (1,) * a.ndim), w)


def main():
    L = dump.lines(args.dump, 40); cfg = dump.room_cfg(L[0]); w1 = dump.world(L[0]); rows = []
    print("devices:", jax.devices(), "x64:", jax.config.jax_enable_x64)
    rng = np.random.default_rng(0)
    for n in [int(s) for s in args.worlds.split(",")]:
        wn = tile(w1, n); res = {"worlds": n}; q = 64
        a = jnp.asarray(np.array([cfg.x0, 64, cfg.z0]) + rng.uniform([20, 1, 20], [cfg.W - 20, 6, cfg.D - 20], (n, q, 3)), jnp.float32)
        b = a + jnp.asarray(rng.normal(0, 15, (n, q, 3)) * np.array([1, .1, 1]), jnp.float32)
        if "los" in args.parts:
            f = jax.jit(jax.vmap(lambda w, a, b: jax.vmap(lambda aa, bb: wd.clear(w, cfg, aa, bb))(a, b)))
            res["los"] = n / timeit(f, wn, a, b, reps=args.reps)
        if "light" in args.parts:
            cells = jnp.floor(a).astype(jnp.int32)
            f = jax.jit(jax.vmap(lambda w, c: jax.vmap(lambda cc: wd.light(w, cfg, cc[0], cc[1], cc[2]))(c)))
            res["light"] = n / timeit(f, wn, cells, reps=args.reps)
        if "cands" in args.parts:
            try:
                from jax_arena import cands
                cs = [dump.ctx(L[i % len(L)]) for i in range(n * C.E)]
                ctx = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs).reshape((n, C.E) + xs[0].shape), *cs)
                f = jax.jit(jax.vmap(lambda w, c: jax.vmap(lambda cc: cands.candidates(w, cfg, cc))(c)))
                res["cands"] = n / timeit(f, wn, ctx, reps=max(1, args.reps // 2))
            except ImportError: res["cands"] = None
            except Exception as e: res["cands"] = f"err {type(e).__name__}: {str(e)[:50]}"
        if "env" in args.parts:
            try:
                from jax_arena import env, worldgen
                bank = worldgen.make_bank(0, min(n, 16), cfg)
                keys = jax.random.split(jax.random.PRNGKey(0), n)
                st = jax.jit(jax.vmap(lambda k: env.reset(k, cfg, bank)))(keys)
                choice = jnp.zeros((n, C.E), jnp.int32)
                f = jax.jit(jax.vmap(lambda s, c, k: env.step(s, cfg, c, None, k)[0]))
                dt = timeit(f, st, choice, keys, reps=args.reps)
                res["env"] = n / dt                       # vmapped env.step calls per second
                res["env_ticks"] = n * cfg.decide_every / dt   # ~world-ticks/s if a step advances decide_every ticks
            except ImportError: res["env"] = None
            except Exception as e: res["env"] = f"err {type(e).__name__}: {str(e)[:50]}"
        rows.append(res); del wn
    keys = [k for k in ("los", "light", "cands", "env", "env_ticks") if any(k in r for r in rows)]
    print(f"{'worlds':>7} " + " ".join(f"{k:>14}" for k in keys) + f"   [{args.platform}; los/light/cands = worlds/s, env = steps/s, env_ticks = steps x decide_every/s]")
    for r in rows:
        cells = []
        for k in keys:
            v = r.get(k); cells.append(f"{v:,.0f}" if isinstance(v, float) else str(v))
        print(f"{r['worlds']:>7} " + " ".join(f"{c:>14}" for c in cells))


main()
