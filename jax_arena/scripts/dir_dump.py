"""Dump raw director inputs + (obs, mask, action) at every director fire, for the Java parity test (core DirectorNetParityTest).
Usage (CPU ok): JAX_PLATFORMS=cpu PYTHONPATH=. python scripts/dir_dump.py --net ../build/mappo/dir-ppo-v1.json --out ../core/src/test/resources/echo/director_parity.json [--worlds 4 --rounds 4 --n 40]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
from jax_arena import env, worldgen, obs, consts as C, player, director as D, director_nn as N
from jax_arena.state import Cfg
import gap_diag as G

FLAGS = "spawn_fix,sig_fix,throw_fix,replan,player_regen,player_route,player_bow,intrude_fix,crowd,exec_cal,exits,contact_gate,pack_fix,hint_mem,director,seen_goal,player_iframes"
_orig = D.tick
def tick(s, cfg, kill, done, key=None):
    d, e, p = s.dir, s.echoes, s.players
    raw = dict(r_clock=s.clock, r_epos=e.pos, r_ehp=e.hp, r_ealive=e.alive, r_ppos=p.pos[0], r_pvel=p.vel[0], r_php=p.hp[0], r_plive=~(p.dead[0] | p.escaped[0]), r_nest=s.world.nest,
               r_last=d.last, r_on=d.on, r_strike=d.strike, r_t0=d.t0, r_act=d.act, r_part=d.part, r_rel=d.rel, r_spot=d.spot, r_tgt=d.tgt, r_rec=d.rec, r_dhp=d.hp)
    s2, info = _orig(s, cfg, kill, done, key); info.update(raw); return s2, info
D.tick = tick

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--net", required=True); ap.add_argument("--out", required=True); ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=4); ap.add_argument("--n", type=int, default=40); ap.add_argument("--seed", type=int, default=900000)
    ap.add_argument("--weights", default="../build/mappo/bc4-v2.json"); ap.add_argument("--pparams", default="runs/player_d2.npz"); ap.add_argument("--kernels", default="")
    a = ap.parse_args(); os.environ["DIRECTOR_NN"] = a.net
    fl = {f: True for f in FLAGS.split(",") if f}; fl["director"] = "nn"
    kw = dict(kernels=a.kernels) if a.kernels else {}
    cfg = Cfg.load(terrain="biomes", hz=20, player_damage=6., dmg_taken=.48, **kw, **fl)
    params = obs.load_net_json(a.weights); B = a.worlds
    bank = worldgen.take(worldgen.make_bank(a.seed, 2, cfg), np.arange(B) % 2)
    key = jax.random.PRNGKey(a.seed)
    st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(key, B), cfg, bank)
    step = G.build_step(cfg, params, True, player.load_params(a.pparams), True)
    rows = []; cap = a.rounds * (cfg.round_ticks // cfg.decide_every + 2)
    for i in range(cap):
        key, k = jax.random.split(key)
        st, r, info = step(st, jax.random.split(k, B), jnp.int32(i))
        inf = jax.tree_util.tree_map(np.asarray, info); f = inf["dir_fire"]
        for b in np.nonzero(f)[0]:
            row = {k_: np.asarray(v[b]).astype(float).tolist() if np.asarray(v[b]).dtype != bool else np.asarray(v[b]).tolist() for k_, v in inf.items() if k_.startswith("r_") or k_ in ("dir_obs", "dir_mask", "dir_act", "dir_raw")}
            rows.append(row)
        if len(rows) >= a.n * 3: break
    on = [r for r in rows if r["r_on"]]; off = [r for r in rows if not r["r_on"]]
    pick = off[: a.n // 2] + on[: a.n - a.n // 2]
    acts = sorted({int(r["dir_act"]) for r in pick}); print("rows", len(rows), "picked", len(pick), "actions seen", acts)
    json.dump(pick, open(a.out, "w"))

if __name__ == "__main__": main()
