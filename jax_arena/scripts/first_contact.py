"""JAX first-contact / wave timing per round (compare with Java rounds.csv first_strike / first_hit / first_death and java_dump HUNT waves).
Per round: first tick any Echo is in HUNT (needs Cfg.activity), first tick the pack damaged the player (first_hit, 'first strike' proxy), wave count (runs of steps with >=1 HUNT Echo,
gaps < 200 ticks merged; without activity: runs of steps with damage dealt), ttk. Same args as dir_parity.py. Out: json."""
import argparse, json, os, sys
_LOCK = None
if __name__ == "__main__" and "--gpu-owner" in sys.argv:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from jax_arena import gpu_lock as _gl
    _o = sys.argv[sys.argv.index("--gpu-owner") + 1]; _LOCK = _gl.Lock(_o, _o, pidcheck=True); _LOCK.acquire(wait=True); _LOCK.start_heartbeat()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
from jax_arena import env, worldgen, obs, consts as C, player
from jax_arena.state import Cfg
import gap_diag as G

def runs(ts, gap=200):
    out = []
    for t in ts:
        if out and t - out[-1][1] <= gap: out[-1][1] = t
        else: out.append([t, t])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--worlds", type=int, default=96); ap.add_argument("--rounds", type=int, default=288)
    ap.add_argument("--maps", type=int, default=8); ap.add_argument("--seed", type=int, default=900000); ap.add_argument("--flags", default="spawn_fix")
    ap.add_argument("--pparams", default="runs/player_d2.npz"); ap.add_argument("--set", default=""); ap.add_argument("--kernels", default="warp"); ap.add_argument("--out"); ap.add_argument("--gpu-owner")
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
    cnt = np.zeros(B, int); H = [[] for _ in range(B)]; D = [[] for _ in range(B)]; R = []
    for i in range(cap):
        key, k = jax.random.split(key)
        rl = np.asarray(st.clock - st.round_start)
        st, r, info = step(st, jax.random.split(k, B), jnp.int32(i))
        inf = jax.tree_util.tree_map(np.asarray, info)
        for w in range(B):
            if cnt[w] >= quota: continue
            if "act_mode" in inf and (inf["act_mode"][w] == 1).any(): H[w].append(int(rl[w]))
            if inf["dealt_win"][w] > 0: D[w].append(int(rl[w]))
            if inf["done"][w]:
                R.append(dict(hunt=H[w], dmg=D[w], kill=bool(inf["kill"][w]), ttk=int(inf["round_len"][w]) if inf["kill"][w] else None, esc=bool(inf["escaped"][w]))); H[w] = []; D[w] = []; cnt[w] += 1
        if (cnt >= quota).all(): break
    P = lambda x, q=(10, 50, 90): np.percentile(x, q).round(0).tolist() if len(x) else None
    fh = [r["hunt"][0] for r in R if r["hunt"]]; fd = [r["dmg"][0] for r in R if r["dmg"]]; kd = [r["dmg"][0] for r in R if r["kill"] and r["dmg"]]
    wv = [len(runs(r["hunt"])) for r in R if r["hunt"]]; wd = [len(runs(r["dmg"])) for r in R if r["dmg"]]
    kt = np.array([r["ttk"] for r in R if r["kill"]], float)
    res = dict(rounds=len(R), kill=float(np.mean([r["kill"] for r in R])), esc=float(np.mean([r["esc"] for r in R])), first_hunt_p10_50_90=P(fh), hunt_rounds=len(fh), first_dmg_p10_50_90=P(fd), dmg_rounds=len(fd),
               kill_first_dmg_p10_50_90=P(kd), waves_hunt_mean=float(np.mean(wv)) if wv else None, waves_dmg_mean=float(np.mean(wd)) if wd else None, ttk_p10_25_50_75_90=P(kt, (10, 25, 50, 75, 90)),
               late_kill_share=float((kt > 900).mean()) if len(kt) else None, hit_steps_per_round=float(np.mean([len(r["dmg"]) for r in R])), flags=a.flags)
    print(json.dumps(res, indent=1))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__": main()
