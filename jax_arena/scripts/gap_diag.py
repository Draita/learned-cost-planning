"""JAX-vs-Java gap diagnosis: run one policy in the JAX env and print per-round trajectory stats comparable to the Java rounds.csv
(kill/escape/timeout, loot, round s, first detect, strike vs rock damage, chosen-kind histogram per round, throws chosen without sight).
Usage: python scripts/gap_diag.py --weights W.json [--greedy] [--hz 10] [--flags exec_cal,exits,crowd,...] --out f.json
Java side: scripts/gap_java.py on build/mappo/eval/<set>/<label>/arena/*.rounds.csv."""
import argparse, json, os, sys, time
_LOCK = None
if __name__ == "__main__" and "--gpu-owner" in sys.argv:   # take build/GPU.lock BEFORE jax is imported: a waiting run must not hold a CUDA context
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from jax_arena import gpu_lock as _gl
    _o = sys.argv[sys.argv.index("--gpu-owner") + 1]; _LOCK = _gl.Lock(_o, _o, pidcheck=True); _LOCK.acquire(wait=True); _LOCK.start_heartbeat()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import jax, jax.numpy as jnp
from jax_arena import env, worldgen, obs, consts as C
from jax_arena.state import Cfg
KN = C.KINDS + C.XKINDS   # extra kinds (Cfg.mate_actions) get their own histogram columns

def stream_keys(wk, s, cfg):
    """--shared-rng: per-purpose streams from the world key wk, keyed by (round, step-in-round) so they never depend on the policy or on earlier rounds' lengths.
    -> (hunter-sampling key, env-step key, next-round spawn key)."""
    sk = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(wk, 1), s.round), (s.clock - s.round_start) // cfg.decide_every)
    return jax.random.fold_in(sk, 11), jax.random.fold_in(sk, 12), jax.random.fold_in(jax.random.fold_in(wk, 2), s.round + 1)

def build_step(cfg, params, greedy, pparams, dump=False, shared=False):
    gs = obs.gru_size(params)
    def one(s, k, t):
        dec, need = env.observe(s, cfg)
        if shared: kh, ke, rk = stream_keys(k, s, cfg); ks = jnp.concatenate([jax.random.split(kh, C.E), ke[None]])   # k = the world key; hunter draws live in their own stream
        else: ks = jax.random.split(k, C.E + 1); rk = None
        h0 = s.echoes.gru_h if gs else jnp.zeros((C.E, 0))
        lg, h1 = jax.vmap(lambda S, x, kd, cm, m, h: obs.logits(params, S, x, kd, cm, m, h))(dec.S, dec.x, dec.kind, dec.commit, dec.mask, h0)
        lg = jnp.where(dec.mask, lg, -1e9)
        ch = jnp.argmax(lg, -1) if greedy else jax.vmap(jax.random.categorical)(ks[:C.E], lg)
        if gs: s = s._replace(echoes=s.echoes._replace(gru_h=jnp.where(need[:, None], h1, h0)))
        ck = jnp.take_along_axis(dec.kind, ch[:, None], 1)[:, 0]
        ech = s.echoes; sees = ech.alive & ech.seen_direct & (ech.seen_tick >= 0) & (s.clock - ech.seen_tick < cfg.decide_every)
        loot = s.players.loot_t[0]
        occ = jnp.zeros(len(KN)).at[jnp.clip(ech.act_kind, 0)].add((ech.alive & (ech.act_kind >= 0)).astype(jnp.float32))
        occh = occ * (ech.seen_tick >= 0).any()      # hunt-only time share: the pack knows the player (Java exp files hold HuntBrain decisions only; before that Java Echoes patrol outside the brain)
        # forecast sources per live Echo (spots.planner_ctx forecasts; Java: Arena -Darena.fcTally): heard, director hint, last-seen, extrapolated
        now = s.clock; dk = lambda tk: jnp.exp(-(now - tk).astype(jnp.float32) / 400.); fin3 = lambda v: jnp.isfinite(v).all(-1)
        f_hd = fin3(ech.heard_pos) & (ech.heard_tick >= 0) & (now - ech.heard_tick <= 200) & (.5 * dk(ech.heard_tick) > .05)
        okm = ech.alive & (ech.seen_tick >= 0) & ech.seen_direct & fin3(ech.seen_pos)
        hm = ech.mate_known & okm[None]; ht = jnp.where(hm, ech.seen_tick[None], -2 ** 30).max(1)
        if cfg.hint_mem: hm = (ech.hint_tick >= 0)[:, None]; ht = ech.hint_tick
        f_hi = hm.any(1) & (.5 * dk(ht) > .05) & (ht + 600 >= now)
        f_ls = (ech.seen_tick >= 0) & fin3(ech.seen_pos) & ech.seen_direct & (.5 * dk(ech.seen_tick) > .05) & (ech.seen_tick + 600 >= now)
        f_ex = f_ls & (jnp.sqrt((jnp.nan_to_num(ech.seen_vel) ** 2).sum(-1)) > .5) & (.3 * dk(ech.seen_tick) > .05) & (ech.seen_tick + 160 >= now)
        nlv = jnp.zeros((C.E, 2))
        if cfg.predictor:   # live / exit forecasts counted per forecast (Java tallies every belief), extrapolated needs a live STARE
            pl_ = now < ech.lv_until; pdk = jnp.exp(-(now - ech.lv_tick).astype(jnp.float32) / jnp.where(ech.lv_deep, 800., 400.))
            okl = pl_[:, None] & fin3(ech.lv_pos) & (ech.lv_p * pdk[:, None] > .05) & (ech.lv_tick[:, None] + ech.lv_dt + 100 >= now)
            nlv = jnp.stack([okl[:, :2].sum(1), okl[:, 2:].sum(1)], -1).astype(jnp.float32); f_ex = f_ex & pl_
        fs = jnp.stack([f_hd, f_hi, f_ls, f_ex], -1) & ech.alive[:, None]; anyf = fs.any(-1) | (nlv.sum(1) > 0)
        fcsrc = jnp.concatenate([anyf.sum()[None], fs.sum(0), (nlv * ech.alive[:, None]).sum(0)]).astype(jnp.float32)
        s2, r, info = env.step(s, cfg, ch, pparams, ks[C.E], dec, need, t, rkey=rk)
        info = dict(info, fcsrc=fcsrc, occ=occ, occh=occh, ck=jnp.where(need, ck, -1), sees=sees, loot=loot, dist=info["dist"], p_hp=s2.players.hp[0])
        # tactic measures (pre-step state s): pincer = 2 live Echoes within 6 blocks of the player > 90 deg apart; guard = an Echo within 6 of the exit while the player has loot;
        # ambush = an Echo in move/w or wait within 8 blocks of the exit or nest; roles = distinct action kinds among live Echoes; assists = Echoes that dealt damage this round at the kill
        d = (ech.pos - s.players.pos[0])[:, [0, 2]]; r_ = jnp.linalg.norm(d, axis=-1); u = d / jnp.maximum(r_, 1e-3)[:, None]; near = ech.alive & (r_ < 6.)
        pin = ((u @ u.T < 0.) & near[:, None] & near[None]).any(); ex = s.world.exit; ne = s.world.nest
        dxe = jnp.linalg.norm((ech.pos - ex)[:, [0, 2]], axis=-1); dxn = jnp.linalg.norm((ech.pos - ne)[:, [0, 2]], axis=-1)
        waitk = (ech.act_kind == C.K["move/w"]) | (ech.act_kind == C.K["wait"]) | (ech.act_kind == C.K["ambush"])
        nk = (jnp.zeros(len(KN)).at[jnp.clip(ech.act_kind, 0)].max((ech.alive & (ech.act_kind >= 0)).astype(jnp.float32))).sum()
        info.update(t_near=near.any(), t_pin=pin, t_looted=s.players.loot_t[0] >= cfg.loot_ticks, t_guard=((dxe < 6.) & ech.alive).any() & (s.players.loot_t[0] >= cfg.loot_ticks),
                    t_amb=(waitk & ech.alive & ((dxe < 8.) | (dxn < 8.))).any(), t_roles=nk, t_assist=((s.metrics.dealt_e + info["dealt_e"]) > 0).sum())
        if dump:   # decision dump (--dump): state feats, chosen candidate feats, offered kinds (compare with Java exp files, scripts/deccmp.py)
            xc = jnp.take_along_axis(dec.x, ch[:, None, None], 1)[:, 0]
            off = (jnp.zeros((C.E, len(KN)), bool).at[jnp.arange(C.E)[:, None], jnp.clip(dec.kind, 0)].max(dec.mask))
            info.update(dS=dec.S, dXc=xc, doff=off, need=need, dH=jnp.broadcast_to((s.echoes.seen_tick >= 0).any(), need.shape),
                        dHc=s.clock - jnp.maximum(s.echoes.seen_tick, s.echoes.heard_tick) < 1200)   # dHc: this Echo's own clue < CONTACT (Java EchoBehaviour known)
        info.update(p_dealt=s.metrics.taken, p_arrows=(s.players.bow[0, 0] if cfg.player_bow else jnp.float32(0)))
        return s2, r, info
    return jax.jit(jax.vmap(one, (env.SA, 0, None), out_axes=(env.SA, 0, 0)), donate_argnums=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--worlds", type=int, default=96); ap.add_argument("--rounds", type=int, default=288)
    ap.add_argument("--maps", type=int, default=8); ap.add_argument("--seed", type=int, default=900000); ap.add_argument("--greedy", action="store_true", help="argmax policy (yardstick); default samples"); ap.add_argument("--sampled", action="store_true", help="explicit sampled policy (the default; conflicts with --greedy)")
    ap.add_argument("--pparams", default="runs/player_d2.npz"); ap.add_argument("--hz", type=int, default=20); ap.add_argument("--kernels", default="warp")
    ap.add_argument("--flags", default="spawn_fix", help="comma list of bool Cfg fields to set True"); ap.add_argument("--set", default="", help="k=v,... extra Cfg values (float)")
    ap.add_argument("--out"); ap.add_argument("--dump", help="npz path: per-decision S, chosen x, offered kinds, chosen kind"); ap.add_argument("--gpu-owner", help="hold build/GPU.lock as this owner (taken before any device work)"); ap.add_argument("--shared-rng", action="store_true", help="yardstick: per-purpose RNG streams keyed by (world, round, step) so two weight files see identical worlds/player/director randomness")
    a = ap.parse_args(); t0 = time.time()
    if a.greedy and a.sampled: ap.error("--greedy and --sampled are exclusive")
    if _LOCK is not None: import atexit; atexit.register(_LOCK.release)
    fl = {f: True for f in a.flags.split(",") if f}
    ex = {k: (float(v) if "." in v else int(v)) for k, v in (kv.split("=") for kv in a.set.split(",") if kv)}
    cfg = Cfg.load(terrain="biomes", kernels=a.kernels, hz=a.hz, player_damage=6., dmg_taken=.48, **fl, **ex)
    params = obs.load_net_json(a.weights); B = a.worlds
    bank = worldgen.take(worldgen.make_bank(a.seed, a.maps, cfg), np.arange(B) % a.maps)
    key = jax.random.PRNGKey(a.seed)
    st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(key, B), cfg, bank)
    from jax_arena import player; pp = player.load_params(a.pparams) if a.pparams else None
    step = build_step(cfg, params, a.greedy, pp, bool(a.dump), a.shared_rng); wkeys = jax.random.split(jax.random.fold_in(key, 7), B); D = dict(S=[], Xc=[], Kc=[], Off=[], H=[], Hc=[])
    quota = -(-a.rounds // B); cap = quota * (cfg.round_ticks // cfg.decide_every + 2) + 10
    NK = len(KN); hist = np.zeros((B, NK)); occ = np.zeros((B, NK)); occh = np.zeros((B, NK)); fcs = np.zeros(7); thr_ns = np.zeros(B); ed = np.zeros(B); rockd = np.zeros(B); dsum = np.zeros(B); pk = np.zeros(B); T = {k: np.zeros(B) for k in ("near", "pin", "deal1", "deal2", "looted", "guard", "amb", "roles", "steps", "assist")}; php = np.zeros(B); loot = np.zeros(B); dbin = [[] for _ in range(B)]
    minD = np.full(B, 1e9); pd = np.zeros(B); pa = np.zeros(B); near_t = np.full(B, -1.); cnt = np.zeros(B, int); rows = []; tps = C.TPS
    for i in range(cap):
        key, k = jax.random.split(key)
        st, r, info = step(st, wkeys if a.shared_rng else jax.random.split(k, B), jnp.int32(i))
        inf = jax.tree_util.tree_map(np.asarray, info)
        ck = inf["ck"]
        if a.dump and (cnt == 0).any():
            nm = inf["need"] & (cnt == 0)[:, None]; D["S"].append(inf["dS"][nm]); D["Xc"].append(inf["dXc"][nm]); D["Kc"].append(ck[nm]); D["Off"].append(inf["doff"][nm]); D["H"].append(inf["dH"][nm]); D["Hc"].append(inf["dHc"][nm])
        pd = np.where(inf["done"], pd, inf["p_dealt"]); pa = np.where(inf["done"], pa, inf["p_arrows"])
        for kk in range(NK): hist[:, kk] += (ck == kk).sum(1)
        occ += inf["occ"]; occh += inf["occh"]; fcs += inf["fcsrc"].sum(0)
        thr_ns += ((ck == C.K["throw"]) & ~inf["sees"]).sum(1)
        ed += inf["echo_death"].sum(-1); rockd += inf["dealt_win"] - inf["dealt_e"].sum(-1); dsum += inf["dealt_win"]; pk = np.maximum(pk, inf["kill"]); nd_ = inf["n_dealers"]
        for k_, v_ in (("near", inf["t_near"]), ("pin", inf["t_pin"]), ("deal1", nd_ >= 1), ("deal2", nd_ >= 2), ("looted", inf["t_looted"]), ("guard", inf["t_guard"]), ("amb", inf["t_amb"]), ("roles", inf["t_roles"]), ("steps", np.ones(B))): T[k_] += v_
        T["assist"] = np.where(inf["kill"], inf["t_assist"], T["assist"]); php = np.where(inf["done"], php, inf["p_hp"]); loot = np.maximum(loot, inf["loot"])
        d = np.where(inf["alive"], inf["dist"], 1e9).min(1); rl = inf["round_len"]
        for b in range(B):
            if len(dbin[b]) <= rl[b] // 200: dbin[b].append(d[b])
        near_t = np.where((near_t < 0) & (d < 4), rl / tps, near_t)
        for b in np.nonzero(inf["done"])[0]:
            if cnt[b] < quota:
                kill = float(pk[b] > 0); ttk_any = float(inf["ttk"][b] >= 0); esc = float(inf["escaped"][b])   # info["kill"] = player died; metrics.ttk is ALSO set by player.tick when the player kills an Echo (player.py:315)
                q = lambda a, b_: T[a][b] / T[b_][b] if T[b_][b] > 0 else np.nan
                rows.append(dict(map=int(b % a.maps), world=int(b), idx=int(cnt[b]), kill=kill, ttk_any=ttk_any, assists_per_kill=T["assist"][b] if kill else np.nan, sim_engage=q("deal2", "deal1"), pincer_rate=q("pin", "near"),
                                 guard_rate=q("guard", "looted"), escape_block=float(loot[b] >= cfg.loot_ticks and not inf["escaped"][b]) if loot[b] >= cfg.loot_ticks else np.nan,
                                 ambush_rate=q("amb", "steps"), roles=q("roles", "steps"), escaped=esc, timeout=float(not kill and not esc and rl[b] >= cfg.round_ticks), looted=float(loot[b] >= cfg.loot_ticks),
                                 round_s=rl[b] / tps, first_detect_s=inf["first_detect"][b] / tps if inf["first_detect"][b] >= 0 else np.nan,
                                 contact4_s=near_t[b], dealt=float(dsum[b]), p_dealt=float(pd[b]), p_hp_lost=float(pd[b]), hits=float(dsum[b]), ttk=rl[b] / tps if kill else np.nan, shots=float(cfg.bow_quiver - pa[b]) if cfg.player_bow else 0., p_hp_end=float(php[b]), rock_dmg=float(rockd[b]), deaths=ed[b], throw_nosight=thr_ns[b],
                                 decisions=hist[b].sum(), dist_curve=[float(x) for x in dbin[b][:15]], **{f"k_{KN[kk]}": hist[b, kk] for kk in range(NK)}, **{f"occ_{KN[kk]}": occ[b, kk] / max(occ[b].sum(), 1) for kk in range(NK)}, **{f"hocc_{KN[kk]}": occh[b, kk] / max(occh[b].sum(), 1) for kk in range(NK)}))
            cnt[b] += 1; hist[b] = 0; occ[b] = 0; occh[b] = 0; thr_ns[b] = 0; ed[b] = 0; rockd[b] = 0; dsum[b] = 0; pk[b] = 0;
            for k_ in T: T[k_][b] = 0
            loot[b] = 0; dbin[b] = []; near_t[b] = -1
        if (cnt >= quota).all(): break
    keys = [k for k in rows[0] if k not in ("dist_curve", "map", "world", "idx")]
    res = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
    res["fitness"] = 100 * res["kill"] - 10 * res["deaths"]
    res.update({f"fc_{n}": float(fcs[i + 1] / max(fcs[0], 1)) for i, n in enumerate(["heard", "director", "last-seen", "extrapolated", "live", "exit"])})   # share of Echo samples with any forecast (Java fcTally)
    dc = np.full((len(rows), 15), np.nan)
    for j, r in enumerate(rows): dc[j, :len(r["dist_curve"])] = r["dist_curve"]
    res["dist_curve_10s"] = [float(x) for x in np.nanmean(np.where(dc > 1e8, np.nan, dc), 0)]
    res["_rows"] = [{**{k: (None if r[k] != r[k] else float(r[k])) for k in ("map", "world", "idx", "kill", "round_s", "ttk", "p_hp_lost", "hits", "deaths", "escaped", "looted", "assists_per_kill", "sim_engage", "pincer_rate", "escape_block", "ambush_rate", "roles")}, "seed": a.seed, "round": r["idx"]} for r in rows]
    res["_meta"] = dict(rounds=len(rows), weights=a.weights, greedy=a.greedy, shared_rng=a.shared_rng, hz=a.hz, worlds=B, maps=a.maps, seed=a.seed, flags=a.flags, set=a.set, seconds=time.time() - t0)
    print(json.dumps({k: v for k, v in res.items() if k != "_rows"}, indent=0))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)
    if a.dump: np.savez_compressed(a.dump, **{k: np.concatenate(v) for k, v in D.items()})

if __name__ == "__main__": main()
