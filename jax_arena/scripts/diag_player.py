"""Where does the scripted player get to? B worlds, bc weights, first round only: per-world min dist to nest, max loot_t, min hp, outcome."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, jax, jax.numpy as jnp
from jax_arena import env, worldgen, obs
from jax_arena.state import Cfg
import behaviour as bh
B = int(sys.argv[1]); steps = int(sys.argv[2]); cfg = Cfg.load(terrain="biomes", player_damage=6., dmg_taken=.48); from jax_arena import player as PL; pp = None if os.environ.get("NOPP") else PL.load_params("runs/player_d2.npz"); params = obs.load_net_json("../build/mappo/bc4-v2.json")
bank = worldgen.take(worldgen.make_bank(900000, 8, cfg), np.arange(B) % 8)
st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(jax.random.PRNGKey(0), B), cfg, bank)
step = bh.build_step(cfg, params, True, pp); key = jax.random.PRNGKey(1)
mind = np.full(B, 1e9); maxl = np.zeros(B); minhp = np.full(B, 1e9); done = np.zeros(B, bool); out = [""] * B; mine = np.full(B, 1e9)
for i in range(steps):
    key, k = jax.random.split(key); st, r, info = step(st, jax.random.split(k, B), jnp.int32(i))
    d = np.asarray(info["done"]) & ~done
    for b in np.nonzero(d)[0]: out[b] = f"step {i} kill={bool(info['kill'][b])} esc={bool(info['escaped'][b])} len={int(info['round_len'][b])}"
    done |= d; live = ~done
    pl = st.players; pos = np.asarray(pl.pos[:, 0]); nest = np.asarray(st.world.nest); ex = np.asarray(st.world.exit)
    dn = np.linalg.norm((pos - nest)[:, ::2], axis=-1); de = np.linalg.norm((pos - ex)[:, ::2], axis=-1)
    mind = np.where(live, np.minimum(mind, dn), mind); mine = np.where(live, np.minimum(mine, de), mine)
    maxl = np.where(live, np.maximum(maxl, np.asarray(pl.loot_t[:, 0])), maxl); minhp = np.where(live, np.minimum(minhp, np.asarray(pl.hp[:, 0])), minhp)
    if i % 40 == 0 and len(sys.argv) > 3: print(i, [tuple(np.round(pos[b], 1)) for b in (0, 2, 3)], 'nest', [tuple(np.round(nest[b], 0)) for b in (0, 2, 3)], 'echo_d', np.round(np.where(np.asarray(st.echoes.alive), np.linalg.norm(np.asarray(st.echoes.pos) - pos[:, None], axis=-1), 999).min(1)[[0, 2, 3]], 1), flush=True)
    if i % 40 == 0: print(i, 'hp', np.round(np.asarray(pl.hp[:8, 0]), 0), 'loot', np.asarray(pl.loot_t[:8, 0]), 'dn', np.round(dn[:8], 0), flush=True)
    if done.all(): break
print('final pos', [tuple(np.round(np.asarray(st.players.pos[b,0]),1).tolist()) for b in range(4)], 'nest', np.asarray(st.world.nest[:4]).tolist(), 'act?'); print('h', np.asarray(st.players.h[:4,0,:4]))
for b in range(B): print(b, f"nestdist_min {mind[b]:6.1f} loot_max {maxl[b]:4.0f} exitdist_min {mine[b]:6.1f} hp_min {minhp[b]:5.1f}", out[b] or "timeout/running")
print("spawn dist example", np.linalg.norm((np.asarray(st.world.nest) - np.asarray(st.world.exit))[:, ::2], axis=-1)[:4])
