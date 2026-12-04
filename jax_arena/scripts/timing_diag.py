"""Per-300-tick-bin pack stats in the JAX env (director runs): rounds in play, alive Echoes, Echoes with a fresh contact (<1200), mean dist to player,
director on / recovery share, action-kind shares, kills / escapes / wipes per bin. Same flags/args as dir_parity.py. Out: json."""
import argparse, json, os, sys, time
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
NB = 10; BIN = 300

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--worlds", type=int, default=100); ap.add_argument("--rounds", type=int, default=300)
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
    cnt = np.zeros(B, int); rounds = 0; p0 = np.asarray(st.players.pos[:, 0]).copy(); prev = None; NK = len(C.KINDS) + len(C.XKINDS)
    S = {k: np.zeros(NB) for k in ("n", "alive", "fresh", "dist", "dmin", "on", "rec", "kill", "esc", "wipe", "tmo", "pdead", "pdisp", "pspd", "espd", "near8", "near20", "hit", "dmg", "fmin", "finf")}; AK = np.zeros((NB, NK)); MV = np.zeros((2, NK + 1, 4))
    for i in range(cap):
        key, k = jax.random.split(key)
        ec, pl = st.echoes, st.players
        rl = np.asarray(st.clock - st.round_start); al = np.asarray(ec.alive); pos = np.asarray(ec.pos); pp = np.asarray(pl.pos[:, 0])
        sk = np.asarray(ec.seen_tick); ht = np.asarray(ec.heard_tick); clk = np.asarray(st.clock)[:, None]; ak = np.asarray(ec.act_kind); atg = np.asarray(ec.act_tgt)
        don = np.asarray(st.dir.on) if cfg.director else np.zeros(B, bool); drec = (np.asarray(st.dir.rec) > np.asarray(st.clock)) if cfg.director else np.zeros(B, bool)
        if prev is None: prev = (pp.copy(), pos.copy())
        newr = rl == 0
        p0 = np.where(newr[:, None], pp, p0); prev = (np.where(newr[:, None], pp, prev[0]), np.where(newr[:, None, None], pos, prev[1]))
        pspd = np.linalg.norm((pp - prev[0])[:, ::2], axis=-1); espd = (np.linalg.norm((pos - prev[1])[..., ::2], axis=-1) * al).sum(1) / np.maximum(al.sum(1), 1)
        prev = (pp.copy(), pos.copy())
        fd_ = np.asarray(jax.vmap(lambda f: FL.unpack_dist(f.dist))(st.flow)); ci = np.clip(np.floor(pos[..., 0]).astype(int) - cfg.x0, 0, cfg.W - 1); ck = np.clip(np.floor(pos[..., 2]).astype(int) - cfg.z0, 0, cfg.D - 1)
        fdc = np.take_along_axis(fd_.reshape(B, -1), (ci * cfg.D + ck), 1)
        st, r, info = step(st, jax.random.split(k, B), jnp.int32(i))
        inf = jax.tree_util.tree_map(np.asarray, info)
        pos2 = np.asarray(st.echoes.pos); mvd = np.linalg.norm((pos2 - pos)[..., ::2], axis=-1); okm = al & ~inf["done"][:, None]
        for w_ in np.nonzero(okm.any(1))[0]:
            for e_ in np.nonzero(okm[w_])[0]:
                q = 0 if rl[w_] < 900 else 1; kk = ak[w_, e_] if ak[w_, e_] >= 0 else NK; MV[q, kk, 0] += 1; MV[q, kk, 1] += mvd[w_, e_] < .3; MV[q, kk, 2] += mvd[w_, e_]; MV[q, kk, 3] += (mvd[w_, e_] < .3) & (np.hypot(*(atg[w_, e_] - pos[w_, e_])[::2]) > 2.)
        b = np.minimum(rl // BIN, NB - 1); live = np.array([cnt[w] < quota for w in range(B)])
        d = np.linalg.norm((pos - pp[:, None])[..., ::2], axis=-1)
        fresh = al & (np.maximum(sk, ht) >= 0) & (clk - np.maximum(sk, ht) < 1200)
        for w in np.nonzero(live)[0]:
            j = b[w]; S["n"][j] += 1; S["alive"][j] += al[w].sum(); S["fresh"][j] += fresh[w].sum(); S["on"][j] += don[w]; S["fmin"][j] += np.where(al[w] & np.isfinite(fdc[w]), fdc[w], np.inf).min() if (al[w] & np.isfinite(fdc[w])).any() else 0; S["finf"][j] += (al[w] & ~np.isfinite(fdc[w])).sum(); S["near8"][j] += (al[w] & (d[w] < 8)).sum(); S["near20"][j] += (al[w] & (d[w] < 20)).sum(); S["hit"][j] += float(inf["dealt_win"][w] > 0); S["dmg"][j] += float(inf["dealt_win"][w]); S["pdisp"][j] += np.hypot(*(pp[w] - p0[w])[::2]); S["pspd"][j] += pspd[w]; S["espd"][j] += espd[w]; S["rec"][j] += drec[w]
            if al[w].any(): S["dist"][j] += d[w][al[w]].mean(); S["dmin"][j] += d[w][al[w]].min()
            for e in np.nonzero(al[w] & (ak[w] >= 0))[0]: AK[j, ak[w, e]] += 1
            if inf["done"][w]:
                S["kill"][j] += float(inf["kill"][w]); S["esc"][j] += float(inf["escaped"][w]); S["wipe"][j] += float(inf["n_alive"][w] == 0)
                S["tmo"][j] += float((not inf["kill"][w]) and (not inf["escaped"][w]) and inf["n_alive"][w] > 0)
        for w in np.nonzero(inf["done"])[0]:
            if cnt[w] < quota: rounds += 1
            cnt[w] += 1
        if (cnt >= quota).all(): break
    n = np.maximum(S["n"], 1)
    res = dict(rounds=rounds, flags=a.flags, set=a.set, bins=[f"{j*BIN}-{(j+1)*BIN}" for j in range(NB)], steps=S["n"].tolist(),
               alive=(S["alive"] / n).round(2).tolist(), fresh=(S["fresh"] / n).round(2).tolist(), dist=(S["dist"] / n).round(1).tolist(), dmin=(S["dmin"] / n).round(1).tolist(),
               pdisp=(S["pdisp"] / n).round(1).tolist(), pspd=(S["pspd"] / n * 100 / cfg.decide_every).round(2).tolist(), espd=(S["espd"] / n * 100 / cfg.decide_every).round(2).tolist(), near8=(S["near8"] / n).round(3).tolist(), near20=(S["near20"] / n).round(3).tolist(), hits_per_round=(S["hit"] / max(rounds, 1)).round(3).tolist(), dmg_per_round=(S["dmg"] / max(rounds, 1)).round(2).tolist(), flow_min_s=(S["fmin"] / n).round(1).tolist(), flow_inf=(S["finf"] / n).round(3).tolist(), dir_on=(S["on"] / n).round(2).tolist(), dir_rec=(S["rec"] / n).round(2).tolist(),
               kill=(S["kill"] / max(rounds, 1)).round(4).tolist(), esc=(S["esc"] / max(rounds, 1)).round(4).tolist(), wipe=(S["wipe"] / max(rounds, 1)).round(4).tolist(), timeout=(S["tmo"] / max(rounds, 1)).round(4).tolist(),
               kinds=C.KINDS + C.XKINDS, mv_n=MV[..., 0].tolist(), mv_blocked=(MV[..., 3] / np.maximum(MV[..., 0], 1)).round(3).tolist(), mv_stuck=(MV[..., 1] / np.maximum(MV[..., 0], 1)).round(3).tolist(), mv_avg=(MV[..., 2] / np.maximum(MV[..., 0], 1)).round(2).tolist(), act_share=(AK / np.maximum(AK.sum(1, keepdims=True), 1)).round(3).tolist())
    print(json.dumps(res)); 
    if a.out: json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__": main()
