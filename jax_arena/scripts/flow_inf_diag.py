"""Why are flow-field cells under late Echoes INF? Runs the dir_parity setup on few worlds; at rl >= --from every --every steps it classifies live Echoes
(window = 80x80 around the field's goal column): in/out of window, INF, edge-ring INF, player under cover; pickles a few late states (--save) for offline poking.
Usage: python scripts/flow_inf_diag.py --weights W --flags a,b --worlds 12 --rounds 24 --out f.json [--save s.pkl] [--gpu-owner test]"""
import argparse, json, os, sys, pickle
_LOCK = None
if __name__ == "__main__" and "--gpu-owner" in sys.argv:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from jax_arena import gpu_lock as _gl
    _o = sys.argv[sys.argv.index("--gpu-owner") + 1]; _LOCK = _gl.Lock(_o, _o, pidcheck=True); _LOCK.acquire(wait=True); _LOCK.start_heartbeat()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
from jax_arena import env, worldgen, obs, consts as C, player, flow as FL
from jax_arena.state import Cfg
import gap_diag as G

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--worlds", type=int, default=12); ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--maps", type=int, default=8); ap.add_argument("--seed", type=int, default=900000); ap.add_argument("--flags", default="spawn_fix")
    ap.add_argument("--pparams", default="runs/player_d2.npz"); ap.add_argument("--set", default=""); ap.add_argument("--kernels", default="warp"); ap.add_argument("--out"); ap.add_argument("--gpu-owner")
    ap.add_argument("--from", dest="frm", type=int, default=1200); ap.add_argument("--save"); ap.add_argument("--nsave", type=int, default=6); ap.add_argument("--ptrack", help="npz: per-step player pos / round clock / loot / nest / exit per world")
    a = ap.parse_args()
    if _LOCK is not None: import atexit; atexit.register(_LOCK.release)
    fl = {f: True for f in a.flags.split(",") if f}
    ex = {k: (float(v) if "." in v else int(v)) for k, v in (kv.split("=") for kv in a.set.split(",") if kv)}
    cfg = Cfg.load(**ex, terrain="biomes", kernels=a.kernels, hz=20, player_damage=6., dmg_taken=.48, **fl)
    params = obs.load_net_json(a.weights); B = a.worlds
    bank = worldgen.take(worldgen.make_bank(a.seed, a.maps, cfg), np.arange(B) % a.maps)
    key = jax.random.PRNGKey(a.seed)
    st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(key, B), cfg, bank)
    step = G.build_step(cfg, params, True, player.load_params(a.pparams), True)
    quota = -(-a.rounds // B); cap = quota * (cfg.round_ticks // cfg.decide_every + 2) + 10
    cnt = np.zeros(B, int); R = dict(n=0, inwin=0, outwin=0, inf_in=0, inf_out=0, ring_inf_of_out_inf=0, inf_ring_cells=0, ring_cells=0, win_cells=0, win_inf_cells=0, cover=0, cover_inf=0, nocover=0, nocover_inf=0, pl_inf=0, steps=0, saved=0)
    saved = []; trk = []
    for i in range(cap):
        key, k = jax.random.split(key)
        rl = np.asarray(st.clock - st.round_start); al = np.asarray(st.echoes.alive); pos = np.asarray(st.echoes.pos); pp = np.asarray(st.players.pos[:, 0])
        trk.append((rl.copy(), pp.copy(), np.asarray(st.players.loot_t[:, 0]), np.asarray(st.world.nest), np.asarray(st.world.exit), np.asarray(st.players.dead[:, 0]), np.asarray(st.players.escaped[:, 0])))
        if i % 3 == 0 and ((rl >= a.frm).any()):
            fd = np.asarray(jax.vmap(lambda f: FL.unpack_dist(f.dist))(st.flow)); fy = np.asarray(st.flow.floor).astype(int) + C.Y0
            for b in np.nonzero((rl >= a.frm) & (cnt < quota))[0]:
                g = np.argwhere(fd[b] == 0)
                if len(g) == 0: continue
                gi, gk = g[0]; i0 = int(np.clip(gi - 40, 0, cfg.W - 80)); k0 = int(np.clip(gk - 40, 0, cfg.D - 80)); R["steps"] += 1
                win = fd[b, i0:i0 + 80, k0:k0 + 80]; R["win_cells"] += win.size; R["win_inf_cells"] += (~np.isfinite(win)).sum()
                ring = np.concatenate([win[0], win[-1], win[:, 0], win[:, -1]]); R["ring_cells"] += ring.size; R["inf_ring_cells"] += (~np.isfinite(ring)).sum()
                # player cell: finite / floor agrees?
                R["pl_inf"] += 0
                for e in np.nonzero(al[b])[0]:
                    ci = int(np.clip(np.floor(pos[b, e, 0]) - cfg.x0, 0, cfg.W - 1)); ck = int(np.clip(np.floor(pos[b, e, 2]) - cfg.z0, 0, cfg.D - 1)); R["n"] += 1
                    inw = (i0 <= ci < i0 + 80) and (k0 <= ck < k0 + 80); inf = not np.isfinite(fd[b, ci, ck])
                    if inw: R["inwin"] += 1; R["inf_in"] += inf
                    else:
                        R["outwin"] += 1; R["inf_out"] += inf
        if (i % 3 == 0) and len(saved) < a.nsave and a.save and (rl >= a.frm + 600).any() and i > 100 * (len(saved) + 1):
            saved.append(jax.tree_util.tree_map(np.asarray, jax.device_get(st)))
        st, r, info = step(st, jax.random.split(k, B), jnp.int32(i))
        inf = jax.tree_util.tree_map(np.asarray, info)
        for w in np.nonzero(inf["done"])[0]: cnt[w] += 1
        if (cnt >= quota).all(): break
    R["frac_inf_in"] = R["inf_in"] / max(R["inwin"], 1); R["frac_inf_out"] = R["inf_out"] / max(R["outwin"], 1); R["frac_out"] = R["outwin"] / max(R["n"], 1)
    R["frac_inf_all"] = (R["inf_in"] + R["inf_out"]) / max(R["n"], 1); R["win_inf_frac"] = R["win_inf_cells"] / max(R["win_cells"], 1); R["ring_inf_frac"] = R["inf_ring_cells"] / max(R["ring_cells"], 1)
    R = {k: float(v) for k, v in R.items()}; print(json.dumps(R))
    if a.out: json.dump(R, open(a.out, "w"), indent=1)
    if a.ptrack: np.savez_compressed(a.ptrack, rl=np.stack([t[0] for t in trk]), pp=np.stack([t[1] for t in trk]), loot=np.stack([t[2] for t in trk]), nest=trk[0][3], exit=trk[0][4], dead=np.stack([t[5] for t in trk]), esc=np.stack([t[6] for t in trk]))
    if a.save: pickle.dump(dict(states=saved, cfg=cfg._asdict() if hasattr(cfg, "_asdict") else None), open(a.save, "wb"))

if __name__ == "__main__": main()
