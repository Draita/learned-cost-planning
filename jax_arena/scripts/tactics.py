"""Tactic metrics per round for a hunter policy in the JAX env (same rollout/seeding as scripts/gap_diag.py, so kill/deaths/fitness match it), plus optional reward-term sizes.
Usage: python scripts/tactics.py --weights W.json --greedy --flags spawn_fix,<fidelity flags> --seed 900000 [--reward train/rewards/r4_x.py] --out f.json
Per round: kill (player died), deaths, escaped, fitness = 100 kill - 10 deaths, assists_per_kill (Echoes with >= 1 damage at the kill), simultaneous engagers (mean Echoes dealing damage in
steps where any did), flank_rate (steps with a flank pair / steps with an Echo within 8 of the player), escape_block (steps the looted player's path is blocked / looted steps),
ambush_rate (steps an Echo waits/ambushes within 8 of exit or nest), roles (distinct action kinds among live Echoes), mate_dist (nearest-mate distance of live Echoes, steps with >= 2 alive).
--reward adds per-term sizes: per-round sum of each term, mean over Echoes, and the term as % of the kill term (kill rate x 1.0). Output: {metric: {mean, ci}} + _rows for paired CIs."""
import argparse, importlib.util, json, os, sys, time
_LOCK = None
if __name__ == "__main__" and "--gpu-owner" in sys.argv:   # take build/GPU.lock BEFORE jax is imported
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from jax_arena import gpu_lock as _gl
    _o = sys.argv[sys.argv.index("--gpu-owner") + 1]; _LOCK = _gl.Lock(_o, _o, pidcheck=True); _LOCK.acquire(wait=True); _LOCK.start_heartbeat()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import jax, jax.numpy as jnp
from jax_arena import env, worldgen, obs, consts as C
from jax_arena.state import Cfg
from train.rewards import _credit as K

STEP = ["any_dealer", "engagers", "sim2", "flank", "blocks", "ambush", "roles", "looted"]

def build_step(cfg, params, greedy, pparams, rw=None):
    gs = obs.gru_size(params)
    def one(s, k, t):
        dec, need = env.observe(s, cfg)
        ks = jax.random.split(k, C.E + 1)
        h0 = s.echoes.gru_h if gs else jnp.zeros((C.E, 0))
        lg, h1 = jax.vmap(lambda S, x, kd, cm, m, h: obs.logits(params, S, x, kd, cm, m, h))(dec.S, dec.x, dec.kind, dec.commit, dec.mask, h0)
        lg = jnp.where(dec.mask, lg, -1e9)
        ch = jnp.argmax(lg, -1) if greedy else jax.vmap(jax.random.categorical)(ks[:C.E], lg)
        if gs: s = s._replace(echoes=s.echoes._replace(gru_h=jnp.where(need[:, None], h1, h0)))
        s2, r, info = env.step(s, cfg, ch, pparams, ks[C.E], dec, need, t)
        return s2, info
    def step(st, keys, t, accs):
        # batched: the pre-step state is needed by the credit helpers (reward(st, info, cfg) sees st BEFORE the step, as in train/ppo.py)
        pre = st; s2, info = jax.vmap(one, (env.SA, 0, None), out_axes=(env.SA, 0))(st, keys, t)
        ts = K.tactic_stats(pre, info, cfg)
        out = dict(done=info["done"], round_len=info["round_len"], kill=info["kill"], escaped=info["escaped"], ed=info["echo_death"].sum(-1), loot=info["p_loot_t"], contrib=K.contributors(pre, info).sum(-1),
                   near=((info["dist"] < K.FLANK_R) & info["alive"]).any(-1), n_alive=ts["alive"], mate_d=ts["mate_d"], **{k: ts[k] for k in STEP})
        new = {}
        if rw:
            terms = {}
            for n, m in rw:     # reward files with accumulators (update_acc/NACC) keep their own [B,E,N] array here (the trainer keeps it in State.metrics.acc), zeroed when a round ends
                pm = pre._replace(metrics=pre.metrics._replace(acc=accs[n])) if n in accs else pre
                terms.update({f"{n}.{k}": (v if v.ndim == 2 else jnp.broadcast_to(v[:, None], v.shape + (C.E,))).sum(-1) / C.E for k, v in m.terms(pm, info, cfg).items()})
                if n in accs: new[n] = jnp.where(info["done"][:, None, None], 0., m.update_acc(pm, info, cfg))
            out["terms"] = terms
        return s2, out, new
    return jax.jit(step, donate_argnums=0)


def stat(x):
    x = np.asarray([v for v in x if v is not None and v == v], float)
    return dict(mean=float(x.mean()) if len(x) else float("nan"), ci=float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan"), n=int(len(x)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--worlds", type=int, default=96); ap.add_argument("--rounds", type=int, default=288)
    ap.add_argument("--maps", type=int, default=8); ap.add_argument("--seed", type=int, default=900000); ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--pparams", default="runs/player_d2.npz"); ap.add_argument("--hz", type=int, default=20); ap.add_argument("--kernels", default="warp")
    ap.add_argument("--flags", default="spawn_fix"); ap.add_argument("--set", default=""); ap.add_argument("--reward", help="reward file(s), comma list, with terms(st, info, cfg): report term sizes")
    ap.add_argument("--out"); ap.add_argument("--gpu-owner")
    a = ap.parse_args(); t0 = time.time()
    if _LOCK is not None: import atexit; atexit.register(_LOCK.release)
    fl = {f: True for f in a.flags.split(",") if f}; ex = {k: (float(v) if "." in v else int(v)) for k, v in (kv.split("=") for kv in a.set.split(",") if kv)}
    cfg = Cfg.load(terrain="biomes", kernels=a.kernels, hz=a.hz, player_damage=6., dmg_taken=.48, **fl, **ex)
    params = obs.load_net_json(a.weights); B = a.worlds
    bank = worldgen.take(worldgen.make_bank(a.seed, a.maps, cfg), np.arange(B) % a.maps)
    key = jax.random.PRNGKey(a.seed)
    st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(key, B), cfg, bank)
    from jax_arena import player; pp = player.load_params(a.pparams) if a.pparams else None
    rw = []
    for f in filter(None, (a.reward or "").split(",")):   # comma list of reward files: every term of every file is sized in the same rollout
        n = os.path.basename(f)[:-3]; sp = importlib.util.spec_from_file_location("eureka_reward_" + n, f); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); rw.append((n, m))
    step = build_step(cfg, params, a.greedy, pp, rw); accs = {n: jnp.zeros((B, C.E, int(m.NACC)), jnp.float32) for n, m in rw if hasattr(m, "update_acc")}
    quota = -(-a.rounds // B); cap = quota * (cfg.round_ticks // cfg.decide_every + 2) + 10
    z = lambda: np.zeros(B); A = {k: z() for k in STEP + ["near", "mate_n", "mate_d", "steps", "any_dealer", "loot", "kill", "escaped", "ed", "contrib"]}; TS = {}; cnt = np.zeros(B, int); rows = []
    for i in range(cap):
        key, k = jax.random.split(key)
        st, o, accs = step(st, jax.random.split(k, B), jnp.int32(i), accs); o = jax.tree_util.tree_map(np.asarray, o)
        A["steps"] += 1
        for k_ in STEP: A[k_] += o[k_]
        A["near"] += o["near"]; two = o["n_alive"] >= 2; A["mate_n"] += two; A["mate_d"] += np.where(two, o["mate_d"], 0.)
        A["loot"] = np.maximum(A["loot"], o["loot"]); A["kill"] = np.maximum(A["kill"], o["kill"]); A["escaped"] = np.maximum(A["escaped"], o["escaped"]); A["ed"] += o["ed"]
        A["contrib"] = np.where(o["kill"], o["contrib"], A["contrib"])
        for n_, v in o.get("terms", {}).items(): TS[n_] = TS.get(n_, z()) + v
        for b in np.nonzero(o["done"])[0]:
            if cnt[b] < quota:
                q = lambda n_, d_: A[n_][b] / A[d_][b] if A[d_][b] > 0 else None
                kill = float(A["kill"][b]); rows.append(dict(
                    kill=kill, round_s=float(o["round_len"][b]) / C.TPS, ttk=float(o["round_len"][b]) / C.TPS if kill else None, deaths=float(A["ed"][b]), escaped=float(A["escaped"][b]), looted=float(A["loot"][b]), fitness=100 * kill - 10 * float(A["ed"][b]),
                    assists_per_kill=float(A["contrib"][b]) if kill else None, sim_engage=q("engagers", "any_dealer"), flank_rate=q("flank", "near"),
                    escape_block=q("blocks", "looted"), ambush_rate=q("ambush", "steps"), roles=q("roles", "steps"), mate_dist=q("mate_d", "mate_n"),
                    **{f"term_{n_}": float(v[b]) for n_, v in TS.items()}))
            cnt[b] += 1
            for k_ in A: A[k_][b] = 0
            for v in TS.values(): v[b] = 0
        if (cnt >= quota).all(): break
    rows = rows[:max(a.rounds, 0)] if len(rows) > a.rounds else rows
    res = {k: stat([r[k] for r in rows]) for k in rows[0]}
    kr = res["kill"]["mean"]
    for k in [k for k in res if k.startswith("term_")]: res[k]["pct_of_kill"] = 100 * res[k]["mean"] / kr if kr > 0 else float("nan")
    res["_rows"] = rows; res["_meta"] = dict(rounds=len(rows), weights=a.weights, greedy=a.greedy, hz=a.hz, flags=a.flags, set=a.set, reward=a.reward, seed=a.seed, seconds=time.time() - t0)
    print(json.dumps({k: ({m: round(x, 4) for m, x in v.items()} if isinstance(v, dict) and "mean" in v else v) for k, v in res.items() if k != "_rows"}, indent=0))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__": main()
