"""Policy-gradient signal-to-noise: K independent rollout batches with the same params -> per-batch PPO gradient at ratio 1.
Reports pairwise cosine and SNR = |mean g|^2 / (per-batch noise variance), for the full advantage and for subsets of decisions.
Same setup as runs/fix5/all (hz 10, iron, fixes all, fit_fast credit). Critic from a trained checkpoint."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jax_arena import gpu_lock


def main(a):
    import jax, jax.numpy as jnp, numpy as np
    from train import ppo
    from jax_arena import env, worldgen, player
    from jax_arena.state import Cfg
    from jax_arena.consts import MC
    mj = json.load(open("../tools/mappo/mappo.json"))
    hp = {**ppo.HP, **{k: v for k, v in mj.items() if k in ppo.HP}, **ppo.FIXES, "reward": "train/rewards/fit_fast.py", "seed": a.seed}
    hp.update(lr=ppo.FIX_OPT["lr"], minibatch=ppo.FIX_OPT["minibatch"])
    cfg = Cfg.load(**dict.fromkeys(a.flags.split(","), True), hidden=mj.get("hidden", 64), hz=10, kernels=a.kernels, spawn_fix=True, player_damage=6., dmg_taken=.48)
    bank = worldgen.take(worldgen.make_bank(a.seed, min(32, a.worlds), cfg), jnp.arange(a.worlds) % min(32, a.worlds))
    net = ppo.get_net(cfg)
    p = net.load(a.weights)
    cp = ppo.mlp_init(jax.random.PRNGKey(1), ppo.crit_dim(hp, cfg.echoes), hp["criticHidden"], 1, 1.)
    reset, rollout, update, oa, oc = ppo.build(env, cfg, hp, a.worlds, a.steps, net)
    p0, cp, _, _, _, _, vn = ppo.load_ckpt(a.ckpt, p, cp, oa.init(p), oc.init(cp), print)
    p = net.load(a.weights)   # actor = the weights under test; critic + vn from the checkpoint
    pp = player.load_params("runs/player_d2.npz")
    gam, lam_s, step_s = hp["gammaS"] or hp["gamma"], hp["lamS"], cfg.decide_every / ppo.TPS
    _, tc = ppo.load_reward(hp["reward"], hp["credit"])
    h0 = jnp.zeros((cfg.gru,), jnp.float32)

    def pol(S, x, kind, commit, mask, pr):
        m = mask | ((jnp.arange(MC) == 0) & ~mask.any())
        return jnp.where(m, net.logits(pr, S, x.astype(jnp.float32), kind, commit, m, h0)[0], ppo.NEG)

    @jax.jit
    def advs(tr, vlast):
        adv = ppo.gae(tr.rew, tr.need, tr.term, tr.v, vlast, gam, hp["lambda"], step_s, tc, tr.bootv, lam_s)
        fl = lambda z: z.reshape((-1,) + z.shape[3:])
        valid = fl(tr.need); af = fl(adv); n = jnp.maximum(valid.sum(), 1)
        am = (af * valid).sum() / n; asd = jnp.sqrt((((af - am) ** 2) * valid).sum() / n)
        return (af - am) / (asd + 1e-8), valid, asd

    @jax.jit
    def gchunk(pr, S, x, k, c, mk, act, an, w):
        def obj(pr):
            lp = jnp.take_along_axis(jax.nn.log_softmax(jax.vmap(pol, (0, 0, 0, 0, 0, None))(S, x, k, c, mk, pr)), act[:, None], 1)[:, 0]
            return (lp * an * w).sum()
        return jnp.concatenate([l.ravel() for l in jax.tree_util.tree_leaves(jax.grad(obj)(pr))])

    def grads(pr, tr, vlast, CH=8192):
        an, valid, asd = advs(tr, vlast)
        idx = np.flatnonzero(np.asarray(valid)); n = len(idx)
        fl = lambda z: np.asarray(z).reshape((-1,) + z.shape[3:])[idx]
        S, x, k, c, mk, act, a_ = fl(tr.S), fl(tr.x), fl(tr.kind).astype(np.int32), fl(tr.commit).astype(np.float32), fl(tr.mask), fl(tr.act), np.asarray(an)[idx]
        pad = (-n) % CH; P = lambda z: np.concatenate([z, np.repeat(z[:1], pad, 0)]) if pad else z
        S, x, k, c, mk, act, a_ = map(P, (S, x, k, c, mk, act, a_)); w = np.r_[np.ones(n, np.float32), np.zeros(pad, np.float32)]
        g = sum(np.asarray(gchunk(pr, *(z[i:i + CH] for z in (S, x, k, c, mk, act, a_, w))), np.float64) for i in range(0, n + pad, CH)) / max(n, 1)
        return {"all": g}, dict(decisions=n, adv_sd=asd, kills=tr.kill.sum(), rounds=tr.done.sum())

    gj = grads
    key = jax.random.PRNGKey(a.seed)
    state = jax.jit(reset)(jax.random.fold_in(key, 99), bank)
    for _ in range(a.warm):       # carry the state so rounds are mid-way like in training
        key, k = jax.random.split(key); state, _, _, _ = rollout(p, cp, state, k, pp, vn)
    G, info = [], []
    for i in range(a.k):
        key, k = jax.random.split(key)
        state, _, tr, vlast = rollout(p, cp, state, k, pp, vn)
        g, inf = gj(p, tr, vlast)
        G.append(np.asarray(g["all"], np.float64)); info.append({kk: float(v) for kk, v in inf.items()})
        print(f"batch {i}: {info[-1]} |g|={np.linalg.norm(G[-1]):.4g}", flush=True)
    G = np.stack(G); K = len(G); m = G.mean(0)
    cos = [float(G[i] @ G[j] / np.linalg.norm(G[i]) / np.linalg.norm(G[j])) for i in range(K) for j in range(i + 1, K)]
    noise = ((G - m) ** 2).sum(1).mean() * K / (K - 1)          # per-batch noise power (unbiased)
    sig = max(float(m @ m) - noise / K, 0.)                      # unbiased |E g|^2
    res = dict(weights=a.weights, worlds=a.worlds, steps=a.steps, k=K, cos_mean=float(np.mean(cos)), cos_min=float(np.min(cos)), cos_max=float(np.max(cos)),
               snr_per_batch=sig / noise, batches_for_snr1=noise / max(sig, 1e-30), batches=info)
    print(json.dumps(res, indent=1)); Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu-owner", default="test"); ap.add_argument("--kernels", default="warp")
    ap.add_argument("--weights", default="runs/xact/bc4-v2x3.json"); ap.add_argument("--ckpt", default="runs/fix5/all.ck")
    ap.add_argument("--flags", required=True); ap.add_argument("--worlds", type=int, default=512); ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--warm", type=int, default=3); ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default="runs/diag/gradsnr.json")
    a = ap.parse_args()
    if a.gpu_owner == "none": main(a)
    else:
        with gpu_lock.Lock(a.gpu_owner, a.gpu_owner, pidcheck=True).hold(): main(a)
