"""Probe BC on live sampled PPO decisions. Run with PYTHONPATH=. JAX_PLATFORMS=cpu."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax_arena import consts as C, env, obs, player, worldgen
from jax_arena.state import Cfg
from train import ppo

FLAGS = ("sig_fix throw_fix replan player_regen player_route player_bow intrude_fix crowd exec_cal exits "
         "contact_gate pack_fix seen_goal player_iframes hint_mem director obs_ext mate_actions walk_route route_unstick")


def collect(args, params):
    cfg = Cfg.load(hz=10, kernels="jax", player_damage=6., dmg_taken=.48, spawn_fix=True,
                   **dict.fromkeys(FLAGS.split(), True))
    hp = dict(ppo.HP, **ppo.FIXES, reward="train/rewards/fit_fast.py")
    key = jax.random.PRNGKey(args.seed)
    bank = worldgen.take(worldgen.make_bank(args.seed, args.worlds, cfg), np.arange(args.worlds))
    reset, rollout, *_ = ppo.build(env, cfg, hp, args.worlds, args.steps, ppo.get_net(cfg))
    key, ks, kc = jax.random.split(key, 3)
    state = reset(ks, bank)
    cp = ppo.mlp_init(kc, ppo.crit_dim(hp, C.E), hp["criticHidden"], 1, 1)
    pp = player.load_params("runs/player_d2.npz")
    out = []
    for i in range(args.chunks):
        state, key, tr, _ = rollout(params, cp, state, key, pp, jnp.asarray(ppo.VN0))
        take = np.asarray(tr.need)
        out.append(tuple(np.asarray(getattr(tr, n))[take] for n in ("S", "x", "kind", "commit", "mask", "act")))
        print(f"chunk {i + 1}: {take.sum()} decisions", flush=True)
    return tuple(np.concatenate(a) for a in zip(*out))


def stats(arr, names):
    arr = arr.astype(float)
    result = {}
    for name, col in zip(names, arr.T):
        x = col[np.isfinite(col)]
        result[name] = dict(min=x.min().item(), max=x.max().item(), variance=x.var().item(),
                            missing=1 - x.size / len(col)) if x.size else dict(missing=1.)
    return result


def measure(data, params):
    S, x, kind, commit, mask, act = data
    snames = ["hp", "seen", "seen_age", "dx", "dz", "distance", "cos", "sin", "mates"]
    snames += [f"mate{i}_{k}" for i in range(4) for k in ("present", "dx", "dz", "prey_dx", "prey_dz", "hp", "strike")]
    snames += ["seen_now", "prey_hp", "closing", "lateral", "cooldown"]
    knames = C.KINDS + C.XKINDS
    c_names = ["same_kind", "same_action", "switch_age"]
    inames = snames[:C.SN] + ["x_" + n for n in C.NAMES] + ["missing_" + n for n in C.NAMES]
    inames += ["kind_" + n for n in knames[:C.NK]] + c_names + snames[C.SN:] + ["kind_" + n for n in C.XKINDS]
    h0 = jnp.zeros((obs.gru_size(params),))
    def policy(pp, s, x, k, c, m):
        return obs.probs(pp, s, x.astype(jnp.float32), k, c.astype(jnp.float32), m, h0)[0]
    pol = jax.jit(jax.vmap(policy, (None, 0, 0, 0, 0, 0)))
    inp = jax.jit(jax.vmap(lambda s, x, k, c: obs.actor_input(s, x, k, c, 2, True)))
    k = kind.astype(np.int32)
    features = np.asarray(inp(S, x, k, commit))[mask]
    p = np.asarray(pol(params, S, x, k, commit, mask))
    shuffled = np.random.default_rng(42).permutation(len(S))
    ablations = {}
    for label, s, xx, cm in (("shuffle_S", S[shuffled], x, commit), ("zero_ext", np.pad(S[:, :C.SN], ((0, 0), (0, C.EXT_S))), x, commit),
                             ("zero_finite_x", S, np.where(np.isnan(x), x, 0.), commit), ("zero_commit", S, x, np.zeros_like(commit))):
        q = np.asarray(pol(params, s, xx, k, cm, mask))
        ablations[label] = dict(mean_tv=float(np.abs(p - q).sum(1).mean() / 2),
                                argmax_flip=float(np.mean(p.argmax(1) != q.argmax(1))))
    coverage = {}
    for i, name in enumerate(knames):
        hit = (k == i) & mask
        coverage[name] = dict(offered=float(hit.any(1).mean()), probability=float((p * hit).sum(1).mean()),
                              sampled=float(hit[np.arange(len(S)), act].mean()))
    models = {}
    for label, path in (("BC", None), ("all90", "all/weights_0090.json"), ("opt90", "opt/weights_0090.json"),
                        ("small149", "small/weights_0149.json")):
        q = p if path is None else np.asarray(pol(obs.load_net_json("runs/fix5/" + path), S, x, k, commit, mask))
        mix = {name: float((q * (k == i)).sum(1).mean()) for i, name in enumerate(knames)}
        conditional = {}
        for label2, kinds in (("chase", ["chase"]), ("attack", ["attack"]), ("either", ["chase", "attack"])):
            hit = np.isin(k, [C.K[n] for n in kinds]) & mask
            conditional[label2] = float((q * hit).sum(1)[hit.any(1)].mean()) if hit.any() else None
        top = q.argmax(1)
        models[label] = dict(conditional=conditional, mean_probs=mix, greedy_slot_flip=float((top != p.argmax(1)).mean()),
                             greedy_kind_flip=float((k[np.arange(len(k)), top] != k[np.arange(len(k)), p.argmax(1)]).mean()),
                             mean_tv=float(np.abs(p - q).sum(1).mean() / 2))
    return dict(decisions=len(S), candidates=int(mask.sum()), mean_slots=float(mask.sum(1).mean()), models=models,
                direct_seen=float(S[:, C.SN].mean()), ablations=ablations, coverage=coverage,
                raw_state=stats(S, snames), raw_candidate=stats(x[mask], C.NAMES),
                actor_inputs=stats(features, inames))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=74)
    ap.add_argument("--worlds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("runs/diag_features.json"))
    a = ap.parse_args()
    weights = "runs/xact/bc4-v2x3.json"
    p = obs.load_net_json(weights)
    report = measure(collect(a, p), p)
    report.update(weights=weights, seed=a.seed, worlds=a.worlds, steps_per_world=a.steps * a.chunks)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
