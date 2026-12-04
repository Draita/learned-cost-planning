"""Ablation profile of one env step at B worlds: time the bench rollout with one component stubbed out at a time; cost = full - variant.
Usage: python scripts/profile_ablate.py B steps [variant,...]  (variants: full noflow noobs noperc noexec noplayer). One compile per variant (~1.5 min)."""
import sys, time, jax, jax.numpy as jnp
from jax_arena import env, worldgen, perception, echo_exec, player, consts as C
from jax_arena.state import Cfg
B = int(sys.argv[1]); T = int(sys.argv[2]); VAR = (sys.argv[3] if len(sys.argv) > 3 else "full,noflow,noobs,noperc,noexec,noplayer").split(",")
cfg = Cfg.load(terrain="biomes", kernels=__import__("os").environ.get("K","jax")); bank = worldgen.take(worldgen.make_bank(7, 4, cfg), jnp.arange(B) % 4)
rs = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1); ks = jax.random.split(jax.random.PRNGKey(0), B); RC = 128
nb = lambda s: s._replace(world=s.world._replace(base=None))
parts = [rs(ks[i:i + RC], cfg, bank._replace(**{f: getattr(bank, f)[i:i + RC] for f in bank._fields if f != "base"})) for i in range(0, B, RC)]
st0 = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs), *[nb(p) for p in parts]); st0 = st0._replace(world=st0.world._replace(base=bank.base)); del parts
orig = dict(refresh=env.refresh_flow_batch, observe=env.observe, sense=perception.sense, etick=echo_exec.tick, scripted=player.scripted, ptick=player.tick)
def restore(): env.refresh_flow_batch, env.observe, perception.sense, echo_exec.tick, player.scripted, player.tick = (orig[k] for k in ("refresh", "observe", "sense", "etick", "scripted", "ptick"))
shb = jax.eval_shape(lambda s: jax.vmap(orig["observe"], (env.SA, None))(s, cfg), st0)
sh = jax.tree_util.tree_map(lambda a: jax.ShapeDtypeStruct(a.shape[1:], a.dtype), shb)
def apply(v):
    restore()
    if v == "noflow": env.refresh_flow_batch = lambda s, cfg, chunk=128: s
    if v == "noobs":
        def fake(s, cfg):
            d, n = jax.tree_util.tree_map(lambda a: jnp.zeros(a.shape, a.dtype), sh); return d._replace(mask=jnp.ones_like(d.mask)), jnp.ones_like(n)
        env.observe = fake
    if v == "noperc": perception.sense = lambda s, cfg, k, h=None: s.echoes
    if v == "noexec": echo_exec.tick = lambda s, cfg, k: s
    if v == "noplayer": player.scripted = lambda s, cfg, k: jnp.zeros(4, jnp.int32); player.tick = lambda s, cfg, a, k, wd=None: s
def rollout(st, key):
    def body(c, t):
        s, k = c; k, k1, k2 = jax.random.split(k, 3)
        dec, need = jax.vmap(env.observe, (env.SA, None))(s, cfg)
        ch = jax.random.categorical(k1, jnp.where(dec.mask, 0., -1e9))
        s = jax.lax.cond(t % env.FLOW_STEPS == 0, lambda s: env.refresh_flow_batch(s, cfg, 128), lambda s: s, s)
        s, r, info = jax.vmap(lambda *x: env.step(*x, flow_inside=False), (env.SA, None, 0, None, 0, 0, 0, None), out_axes=(env.SA, 0, 0))(s, cfg, ch, None, jax.random.split(k2, B), dec, need, t)
        return (s, k), r.sum()
    (st, key), r = jax.lax.scan(body, (st, key), jnp.arange(T)); return r.sum()
res = {}
for v in VAR:
    apply(v); f = jax.jit(lambda st, key: rollout(st, key)); t = time.time(); jax.block_until_ready(f(st0, jax.random.PRNGKey(1))); tc = time.time() - t
    t = time.time(); jax.block_until_ready(f(st0, jax.random.PRNGKey(2))); dt = (time.time() - t) / T * 1000; res[v] = dt
    print(f"{v:9s} compile {tc:6.0f}s  {dt:8.1f} ms/step ({B * C.TPS * 0 + B * cfg.decide_every / dt * 1000:9.0f} world-ticks/s)", flush=True)
if "full" in res:
    for v, d in res.items():
        if v != "full": print(f"cost {v[2:]:8s} {res['full'] - d:8.1f} ms = {100 * (res['full'] - d) / res['full']:5.1f}%")
