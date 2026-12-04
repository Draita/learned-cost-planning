"""Advantage by chosen action kind on BC rollouts (setup as runs/fix5/all). For each reward mode (credit / team):
critic-free Monte Carlo return (decisions with >= one full round of lookahead) and the training GAE advantage (checkpoint critic),
split by: chase offered & chosen vs chase offered & not chosen. Positive gap = PPO pushes chase up."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jax_arena import gpu_lock


def main(a):
    import jax, jax.numpy as jnp, numpy as np
    from train import ppo
    from jax_arena import env, worldgen, player, consts as C
    from jax_arena.state import Cfg
    mj = json.load(open("../tools/mappo/mappo.json"))
    cfg = Cfg.load(**dict.fromkeys(a.flags.split(","), True), hidden=mj.get("hidden", 64), hz=10, kernels=a.kernels, spawn_fix=True, player_damage=6., dmg_taken=.48)
    bank = worldgen.take(worldgen.make_bank(a.seed, min(32, a.worlds), cfg), jnp.arange(a.worlds) % min(32, a.worlds))
    net = ppo.get_net(cfg); pp = player.load_params("runs/player_d2.npz")
    lookahead = cfg.round_ticks // cfg.decide_every + 2
    T = 2 * lookahead
    out = {}
    for mode in a.modes.split(","):
        hp = {**ppo.HP, **{k: v for k, v in mj.items() if k in ppo.HP}, **ppo.FIXES, "reward": a.reward, "seed": a.seed}
        hp["credit"] = mode == "credit"
        p = net.load(a.weights)
        cp = ppo.mlp_init(jax.random.PRNGKey(1), ppo.crit_dim(hp, cfg.echoes), hp["criticHidden"], 1, 1.)
        reset, rollout, *_r = ppo.build(env, cfg, hp, a.worlds, T, net)
        _, cp, _, _, _, _, vn = ppo.load_ckpt(a.ckpt, p, cp, _r[1].init(p), _r[2].init(cp), print)
        gam, lam_s, step_s = hp["gammaS"], hp["lamS"], cfg.decide_every / ppo.TPS
        _, tc = ppo.load_reward(hp["reward"], hp["credit"])
        rows = {k: [] for k in ("mc", "adv", "chose_chase", "chase_off", "kind", "early")}
        key = jax.random.PRNGKey(a.seed)
        state = jax.jit(reset)(jax.random.fold_in(key, 3), bank)
        for r in range(a.reps):
            key, k = jax.random.split(key)
            state, _, tr, vlast = rollout(p, cp, state, k, pp, vn)
            z = jnp.zeros_like(tr.v)
            mc = ppo.gae(tr.rew, tr.need, tr.term, z, jnp.zeros_like(vlast), gam, 1., step_s, tc, None, 1.)   # v=0, lambda=1: discounted MC return to the Echo's terminal (or window end)
            adv = ppo.gae(tr.rew, tr.need, tr.term, tr.v, vlast, gam, hp["lambda"], step_s, tc, tr.bootv, lam_s)
            n = np.asarray(tr.need); kinds = np.asarray(tr.kind).astype(int); act = np.asarray(tr.act)
            ck = kinds[..., :] == C.K["chase"]; mask = np.asarray(tr.mask)
            chosen = np.take_along_axis(kinds, act[..., None], -1)[..., 0]
            off = (ck & mask).any(-1)
            early = (np.arange(T) < T - lookahead)[:, None, None] & n
            for nm, v in (("mc", np.asarray(mc)), ("adv", np.asarray(adv)), ("chose_chase", chosen == C.K["chase"]), ("chase_off", off), ("kind", chosen), ("early", early)):
                rows[nm].append(v[n])
            print(mode, r, "decisions", int(n.sum()), "kills", float(tr.kill.sum()), "rounds", float(tr.done.sum()), flush=True)
        d = {k: np.concatenate(v) for k, v in rows.items()}
        res = {}
        for sel_name, sel in (("chase_offered", d["chase_off"]), ("chase_offered_early", d["chase_off"] & d["early"])):
            cc, nc = sel & d["chose_chase"], sel & ~d["chose_chase"]
            for q in ("mc", "adv"):
                if q == "mc" and "early" not in sel_name: continue
                x, y = d[q][cc], d[q][nc]
                se = np.sqrt(x.var() / max(len(x), 1) + y.var() / max(len(y), 1))
                res[f"{sel_name}/{q}"] = dict(chase=float(x.mean()), other=float(y.mean()), gap=float(x.mean() - y.mean()), se=float(se), n_chase=int(len(x)), n_other=int(len(y)))
        per = {}
        for i, nm in enumerate(C.KINDS + C.XKINDS):
            s = d["kind"] == i
            if s.sum() > 50: per[nm] = dict(n=int(s.sum()), adv=float(d["adv"][s].mean()), mc_early=float(d["mc"][s & d["early"]].mean()) if (s & d["early"]).sum() else None)
        res["per_kind"] = per
        out[mode] = res
        print(json.dumps({mode: res}, indent=1), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu-owner", default="test"); ap.add_argument("--kernels", default="warp")
    ap.add_argument("--weights", default="runs/xact/bc4-v2x3.json"); ap.add_argument("--ckpt", default="runs/fix5/all.ck")
    ap.add_argument("--reward", default="train/rewards/fit_fast.py"); ap.add_argument("--modes", default="credit,team")
    ap.add_argument("--flags", required=True); ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="runs/diag/advkind.json")
    a = ap.parse_args()
    if a.gpu_owner == "none": main(a)
    else:
        with gpu_lock.Lock(a.gpu_owner, a.gpu_owner, pidcheck=True).hold(): main(a)
