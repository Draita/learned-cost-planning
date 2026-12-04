"""Post-contact timeline (same harness as dir_parity.py): per round the per-step (10 ticks) rows
(round tick, raw damage on the player this step, player hp, Echoes alive, Echo deaths, per-Echo raw damage dealt) until done.
Usage: python scripts/post_contact.py --weights W.json --flags a,b,c [--worlds 96 --rounds 288 --seed 900000 --out f.json --gpu-owner test --kernels warp|jax]"""
import argparse, json, os, sys, time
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--worlds", type=int, default=96); ap.add_argument("--rounds", type=int, default=288)
    ap.add_argument("--maps", type=int, default=8); ap.add_argument("--seed", type=int, default=900000); ap.add_argument("--flags", default="spawn_fix")
    ap.add_argument("--pparams", default="runs/player_d2.npz"); ap.add_argument("--set", default=""); ap.add_argument("--kernels", default="warp"); ap.add_argument("--out"); ap.add_argument("--gpu-owner"); ap.add_argument("--shared-rng", action="store_true")
    a = ap.parse_args(); t0 = time.time()
    if _LOCK is not None: import atexit; atexit.register(_LOCK.release)
    fl = {f: True for f in a.flags.split(",") if f}
    ex = {k: (float(v) if "." in v else int(v)) for k, v in (kv.split("=") for kv in a.set.split(",") if kv)}
    cfg = Cfg.load(**ex, terrain="biomes", kernels=a.kernels, hz=20, player_damage=6., dmg_taken=.48, **fl)
    params = obs.load_net_json(a.weights); B = a.worlds
    bank = worldgen.take(worldgen.make_bank(a.seed, a.maps, cfg), np.arange(B) % a.maps)
    key = jax.random.PRNGKey(a.seed)
    st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(key, B), cfg, bank)
    step = G.build_step(cfg, params, True, player.load_params(a.pparams), True, a.shared_rng); wkeys = jax.random.split(jax.random.fold_in(key, 7), B)
    quota = -(-a.rounds // B); cap = quota * (cfg.round_ticks // cfg.decide_every + 2) + 10
    cnt = np.zeros(B, int); T = [[] for _ in range(B)]; rows = []
    for i in range(cap):
        key, k = jax.random.split(key)
        rl = np.asarray(st.clock - st.round_start)
        st, r, info = step(st, wkeys if a.shared_rng else jax.random.split(k, B), jnp.int32(i))
        inf = jax.tree_util.tree_map(np.asarray, info)
        ro, ra_, rp_, pp_ = (np.asarray(x) for x in (st.rocks.owner, st.rocks.age, st.rocks.pos, st.players.pos))
        for b in range(B):
            if cnt[b] >= quota: continue
            de = inf["dealt_e"][b]
            T[b].append((int(rl[b]), float(inf["dealt_win"][b]), float(inf["player_hp"][b]), int(inf["n_alive"][b]), float(inf["echo_death"][b].sum()), [(j, round(float(x), 2)) for j, x in enumerate(de) if x > 0], int(((ro[b] >= 0) & (ra_[b] <= cfg.decide_every)).sum())))
            if inf["done"][b]:
                rows.append(dict(kill=bool(inf["kill"][b]), esc=bool(inf["escaped"][b]), len=int(inf["round_len"][b]), tl=T[b])); T[b] = []; cnt[b] += 1
        if (cnt >= quota).all(): break
    if a.out: json.dump(dict(rows=rows, flags=a.flags, seconds=time.time() - t0), open(a.out, "w"))
    print(len(rows), "rounds", time.time() - t0, "s")

if __name__ == "__main__": main()
