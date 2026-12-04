"""Director parity run (BC policy greedy in the JAX env, same flags as gap_diag): kill / deaths / round s plus the pack metrics Java is compared on at HUNT decisions
(`need` Echoes): nearest alive mate (blocks), known mates, wait offered, and the director's (obs, action) log for later BC (--dlog f.npz).
Usage: python scripts/dir_parity.py --weights W.json --flags a,b,c [--worlds 96 --rounds 288 --seed 900000 --out f.json --dlog d.npz --gpu-owner test]
Java BC v2 reference: kill .243, deaths 1.34, round 109 s, nearest mate 3.6, known mates 1.05, wait offered .85."""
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

ROCKCOLS = ["chosen", "windup_start", "cancel_nosight", "cancel_range", "preempted", "spawned", "spawn_nofree", "rock_hits", "completed_natural", "fail_after_start", "melee_hits", "throw_ticks", "pending_ticks", "pend_in_range", "pend_in_range_los", "pend_los_sightrange"]  # policy_* are added from `need` steps

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--worlds", type=int, default=96); ap.add_argument("--rounds", type=int, default=288)
    ap.add_argument("--maps", type=int, default=8); ap.add_argument("--seed", type=int, default=900000); ap.add_argument("--flags", default="spawn_fix")
    ap.add_argument("--pparams", default="runs/player_d2.npz"); ap.add_argument("--set", default=""); ap.add_argument("--kernels", default="warp"); ap.add_argument("--out"); ap.add_argument("--dlog"); ap.add_argument("--gpu-owner"); ap.add_argument("--shared-rng", action="store_true", help="yardstick: per-purpose RNG streams keyed by (world, round, step) (see gap_diag.stream_keys)"); ap.add_argument("--rockdiag", action="store_true", help="per-round throw pipeline counters (echo_exec.DIAG, Metrics.acc columns, see ROCKCOLS)"); ap.add_argument("--nn", action="store_true", help="director=\"nn\" (weights: $DIRECTOR_NN or runs/dir_nn.json)")
    a = ap.parse_args(); t0 = time.time()
    if _LOCK is not None: import atexit; atexit.register(_LOCK.release)
    fl = {f: True for f in a.flags.split(",") if f}
    if a.nn: fl["director"] = "nn"
    ex = {k: (float(v) if "." in v else int(v)) for k, v in (kv.split("=") for kv in a.set.split(",") if kv)}
    cfg = Cfg.load(**ex, terrain="biomes", kernels=a.kernels, hz=20, player_damage=6., dmg_taken=.48, **fl)
    params = obs.load_net_json(a.weights); B = a.worlds
    bank = worldgen.take(worldgen.make_bank(a.seed, a.maps, cfg), np.arange(B) % a.maps)
    key = jax.random.PRNGKey(a.seed)
    st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(key, B), cfg, bank)
    if a.rockdiag:
        from jax_arena import echo_exec as EX
        def hook(s, r, ok, m, dmg):
            Ec, P = s.echoes, s.players; th = r["active"] & (r["kind"] == C.K["throw"]); t = r["t"]
            sees = Ec.seen_direct & (Ec.seen_tick >= 0) & (s.clock - Ec.seen_tick < cfg.perceive_every) & jnp.isfinite(Ec.seen_pos).all(-1)
            far = jnp.hypot(r["pos"][:, 0] - P.pos[0, 0], r["pos"][:, 2] - P.pos[0, 2]) > cfg.rock_max_range + 2
            wu = int(cfg.rock_windup); f = r["th_fail"]
            from jax_arena import world as Wd
            up = jnp.array([0., 1.62, 0.]); los = jax.vmap(lambda p: Wd.clear(s.world, cfg, p + up, P.pos[0] + up))(r["pos"]); d3 = jnp.linalg.norm(r["pos"] - P.pos[0], axis=-1)
            col = jnp.stack([jnp.zeros(C.E, bool), th & (t == 0) & ~f, f & ~sees, f & sees & far, jnp.zeros(C.E, bool), r["spawn"] & ok, r["spawn"] & ~ok, jnp.zeros(C.E, bool),
                             th & (t == wu + EX.ROCK_FLIGHT - 1) & ~f, f & (t > 0), (dmg > 0), th, r["th_pend"], r["th_pend"] & ~far, r["th_pend"] & ~far & los, r["th_pend"] & los & (d3 <= cfg.sight_range)], -1)
            return m._replace(acc=m.acc + jnp.concatenate([col, jnp.zeros((C.E, 16 - col.shape[1]), bool)], -1).astype(m.acc.dtype))
        EX.DIAG = hook
        st = st._replace(metrics=st.metrics._replace(acc=jnp.zeros((B, C.E, 16), jnp.float32)))
        snap = np.zeros((B, C.E, 16)); dacc = np.zeros((B, 9)); dsnap = np.zeros((B, 9))
    step = G.build_step(cfg, params, True, player.load_params(a.pparams), True, a.shared_rng); wkeys = jax.random.split(jax.random.fold_in(key, 7), B); rows = []
    quota = -(-a.rounds // B); cap = quota * (cfg.round_ticks // cfg.decide_every + 2) + 10
    cnt = np.zeros(B, int); ed = np.zeros(B); kills = deaths = rounds = 0; fd, tt, esc, et = [], [], [], []; rl = []; nm, km, wt, sp_all = [], [], [], []; dl = {k: [] for k in ("obs", "mask", "act")}; hunts = fires = 0; ah = np.zeros(13, int)
    W_ = C.K["wait"]
    for i in range(cap):
        key, k = jax.random.split(key)
        pos, al, mk, sk = (np.asarray(x) for x in (st.echoes.pos, st.echoes.alive, st.echoes.mate_known, st.echoes.seen_tick)); st_clk = np.asarray(st.clock)[:, None]      # before the donated step
        st, r, info = step(st, wkeys if a.shared_rng else jax.random.split(k, B), jnp.int32(i))
        inf = jax.tree_util.tree_map(np.asarray, info)
        need = inf["need"]
        dm = np.linalg.norm(pos[:, :, None, ::2] - pos[:, None, :, ::2], axis=-1); dm = np.where(al[:, None, :] & ~np.eye(C.E, dtype=bool)[None], dm, np.inf)
        near = dm.min(-1); okn = need & np.isfinite(near)
        hunt_ph = (al & (sk >= 0) & (st_clk - sk < 1200)).any(1); allm = near[al & hunt_ph[:, None] & np.isfinite(near)]; sp_all.append(allm)
        nm.append(near[okn]); km.append(mk.sum(-1)[need]); wt.append(inf["doff"][..., W_][need])
        if "dir_fire" in inf:
            f = inf["dir_fire"]; ah += np.bincount(inf["dir_act"][f], minlength=13)[:13]; fires += int(f.sum()); hunts += int((f & (inf["dir_act"] >= 2) & inf["dir_on"]).sum())
            if a.dlog: dl["obs"].append(inf["dir_obs"][f]); dl["mask"].append(inf["dir_mask"][f]); dl["act"].append(inf["dir_act"][f])
        ed += inf["echo_death"].sum(-1)
        if a.rockdiag: tk = C.K["throw"]; ns = need & inf["sees"]; nn = ns & (inf["dist"] <= 16.); of_ = inf["doff"][..., tk]; ch_ = inf["ck"] == tk
            dacc += np.stack([need.sum(-1), (of_ & need).sum(-1), (ch_ & need).sum(-1), ns.sum(-1), (of_ & ns).sum(-1), (ch_ & ns).sum(-1), nn.sum(-1), (of_ & nn).sum(-1), (ch_ & nn).sum(-1)], -1)
        for b in np.nonzero(inf["done"])[0]:
            if cnt[b] < quota: kills += float(inf["kill"][b]); rounds += 1; fd.append(inf["first_detect"][b]); esc.append(float(inf["escaped"][b])); tt.append(inf["ttk"][b]) if inf["kill"][b] else None; et.append(inf["round_len"][b]) if inf["escaped"][b] else None; rl.append(inf["round_len"][b] / C.TPS); deaths += ed[b]
            if cnt[b] < quota:
                kl = bool(inf["kill"][b]); rows.append(dict(seed=a.seed, world=int(b), round=int(cnt[b]), idx=int(cnt[b]), kill=float(kl), ttk=float(inf["round_len"][b] / C.TPS) if kl else None, deaths=float(ed[b]), escaped=float(inf["escaped"][b]), p_hp_lost=float(inf["p_dealt"][b]), hits=float(inf["dealt"][b]), round_s=float(inf["round_len"][b] / C.TPS)))
            cnt[b] += 1; ed[b] = 0
            if a.rockdiag and cnt[b] == quota: snap[b] = np.asarray(st.metrics.acc[b]); dsnap[b] = dacc[b]
        if (cnt >= quota).all(): break
    res = dict(kill=kills / max(rounds, 1), deaths=float(deaths / max(rounds, 1)), round_s=float(np.mean(rl)), nearest_mate_mean=float(np.concatenate(nm).mean()), nearest_mate_median=float(np.median(np.concatenate(nm))),
               spread_all_mean=float(np.concatenate(sp_all).mean()), spread_all_median=float(np.median(np.concatenate(sp_all))), known_mates=float(np.concatenate(km).mean()), wait_offered=float(np.concatenate(wt).mean()), first_detect=float(np.mean([x for x in fd if x >= 0] or [-1])), detect_frac=float(np.mean([x >= 0 for x in fd])), ttk_ticks=float(np.mean(tt or [-1])), escaped=float(np.mean(esc)), ttk_hist=(np.histogram(tt, bins=[0,300,600,900,1200,1500,1800,2100,2400,2700,3001])[0] / max(rounds, 1)).round(4).tolist(), esc_hist=(np.histogram(et, bins=[0,300,600,900,1200,1500,1800,2100,2400,2700,3001])[0] / max(rounds, 1)).round(4).tolist(), rounds=rounds, decisions=int(np.concatenate(km).size),
               dir_fires=fires, act_hist=(ah / max(fires, 1)).round(4).tolist(), dir_strike_orders=hunts, seconds=time.time() - t0, flags=a.flags, shared_rng=a.shared_rng, _rows=rows)
    if a.rockdiag:
        tot = snap.sum((0, 1)); res["rockdiag"] = {n: float(tot[i] / (B * quota)) for i, n in enumerate(ROCKCOLS)}; res["rockdiag"].update({n: float(dsnap.sum(0)[i] / (B * quota)) for i, n in enumerate(["policy_decisions", "policy_throw_offered", "policy_throw_chosen", "sees_dec", "sees_throw_offered", "sees_throw_chosen", "seesnear_dec", "seesnear_throw_offered", "seesnear_throw_chosen"])}); res["rockdiag_rounds"] = B * quota
    print(json.dumps({k: v for k, v in res.items() if k != "_rows"}, indent=1))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)
    if a.dlog and dl["obs"]: np.savez_compressed(a.dlog, **{k: np.concatenate(v) for k, v in dl.items()})

if __name__ == "__main__": main()
