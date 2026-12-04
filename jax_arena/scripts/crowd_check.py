"""Cfg.crowd A/B on the Java-trained actor (CPU ok): Echo spread near the player (mean pairwise distance of alive Echoes within 16 blocks), simultaneous engagers (dealers per hit step), kill%, Echo deaths.
Usage: JAX_PLATFORMS=cpu python scripts/crowd_check.py [--crowd] [--kernels jax|warp] --worlds 8 --rounds 16 --maps 4 --size 64 --gear iron"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, jax, jax.numpy as jnp
from jax_arena import env, worldgen, obs, consts as C
from jax_arena.state import Cfg
import behaviour as B

ap = argparse.ArgumentParser()
ap.add_argument("--crowd", action="store_true"); ap.add_argument("--kernels", choices=["jax", "warp", "fused"], default=("jax" if __import__("os").environ.get("JAX_PLATFORMS", "") == "cpu" else "warp")); ap.add_argument("--worlds", type=int, default=8); ap.add_argument("--rounds", type=int, default=16)
ap.add_argument("--maps", type=int, default=4); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--size", type=int, default=64); ap.add_argument("--gear", default="iron"); ap.add_argument("--weights", default=B.DEF_W)
ap.add_argument("--crowd-cost", type=float, default=1.0); ap.add_argument("--crowd-sep", type=float, default=1.0)
a = ap.parse_args(); t0 = time.time(); Bn = a.worlds
cfg = Cfg.load(terrain="biomes", kernels=a.kernels, crowd=a.crowd, crowd_cost=a.crowd_cost, crowd_sep=a.crowd_sep, W=a.size, D=a.size, spawn_dist=min(Cfg._field_defaults["spawn_dist"], .31 * a.size),
               **(dict(player_damage=6., dmg_taken=.48) if a.gear == "iron" else {}))
params = obs.load_net_json(a.weights); bank = worldgen.take(worldgen.make_bank(a.seed, a.maps, cfg), np.arange(Bn) % a.maps); key = jax.random.PRNGKey(a.seed)
st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(key, Bn), cfg, bank)
step = B.build_step(cfg, params, False)

@jax.jit
def geom(s):
    p, al = s.echoes.pos[..., [0, 2]], s.echoes.alive
    near = al & (jnp.linalg.norm(p - s.players.pos[:, :1, [0, 2]], axis=-1) < 16)
    d = jnp.linalg.norm(p[:, :, None] - p[:, None], axis=-1); m = near[:, :, None] & near[:, None] & ~jnp.eye(C.E, dtype=bool)
    n = m.sum((1, 2)); return jnp.where(n > 0, (d * m).sum((1, 2)) / jnp.maximum(n, 1), jnp.nan), near.sum(1)

quota = -(-a.rounds // Bn); cap = quota * (cfg.round_ticks // cfg.decide_every + 2) + 10
cnt = np.zeros(Bn, int); ed = np.zeros(Bn); kills, deaths, spreads, dealers = [], [], [], []
for i in range(cap):
    key, k = jax.random.split(key); st, r, info = step(st, jax.random.split(k, Bn), jnp.int32(i)); inf = jax.tree_util.tree_map(np.asarray, info)
    ed += inf["echo_death"].sum(-1); sp, nn = map(np.asarray, geom(st)); spreads += list(sp[np.isfinite(sp)])
    hit = inf["dealt_win"] > 0; dealers += list(inf["n_dealers"][hit])
    for b in np.nonzero(inf["done"])[0]:
        if cnt[b] < quota: kills.append(float(inf["ttk"][b] >= 0) * 100); deaths.append(ed[b])
        cnt[b] += 1; ed[b] = 0
    if (cnt >= quota).all(): break
print(f"crowd={a.crowd} kernels={a.kernels} gear={a.gear} rounds={len(kills)} steps={i+1} {time.time()-t0:.0f}s | spread(mean pairwise, <16 of player) {np.mean(spreads):.2f} | engagers/hit-step {np.mean(dealers) if dealers else float('nan'):.2f} | kill% {np.mean(kills):.1f} | echo deaths/round {np.mean(deaths):.2f}")
