"""Smoke: reset, observe, step a few times on one dump room and on worldgen maps; prints timings. Usage: python scripts/smoke_env.py [B] [steps]"""
import sys, time, jax, jax.numpy as jnp, numpy as np
from jax_arena import env, dump, worldgen
from jax_arena.state import Cfg, World
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1; T = int(sys.argv[2]) if len(sys.argv) > 2 else 5
d = dump.lines("../build-jaxdump/dumps/dump-Thread-0.jsonl", 1)[0]
cfg = Cfg.load(terrain="biomes"); w1 = worldgen.make_bank(int(sys.argv[3]) if len(sys.argv) > 3 else 7, 1, cfg)
bank = worldgen.take(w1, jnp.zeros(B, jnp.int32))
print("nest", w1.nest[0], "exit", w1.exit[0], "gh nest", w1.gh[0, 80, 80])
t = time.time(); st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(jax.random.PRNGKey(0), B), cfg, bank)
jax.block_until_ready(st); print("reset", time.time() - t)
obs_f = jax.jit(jax.vmap(env.observe, (env.SA, None)), static_argnums=1)
def st_fn(s, c, k, t=0):
    dec, need = jax.vmap(env.observe, (env.SA, None))(s, c)
    a = jax.vmap(jax.vmap(lambda m, k: jax.random.categorical(k, jnp.where(m, 0., -1e9))))(dec.mask, jax.random.split(k, B * 6).reshape(B, 6, 2))
    return jax.vmap(lambda s, a, k, d, n: env.step(s, c, a, None, k, d, n, t), (env.SA, 0, 0, 0, 0), out_axes=(env.SA, 0, 0))(s, a, jax.random.split(k, B), dec, need)
step = jax.jit(st_fn, static_argnums=1)
key = jax.random.PRNGKey(1)
for i in range(T):
    key, k = jax.random.split(key); t = time.time()
    st, r, info = step(st, cfg, k, jnp.int32(i)); jax.block_until_ready(r)
    print(i, f"{time.time()-t:.3f}s r={np.asarray(r)[:4]} done={np.asarray(info['done'])[:4]} hp={np.asarray(st.players.hp[:2,0])} e_alive={np.asarray(st.echoes.alive[0]).sum()} act={np.asarray(st.echoes.act_kind[0])} seen={np.asarray(st.echoes.seen_tick[0])}")
p = np.asarray(st.players.pos[0, 0]); e = np.asarray(st.echoes.pos[0])
print("player", p, "nest", np.asarray(st.world.nest[0]), "dists", np.linalg.norm(e - p, axis=1).round(1), "dealt", float(st.metrics.dealt[0]), "rocks", np.asarray(st.rocks.owner[0]))
