"""Paired action-kind interventions using the config and round keys of the saved greedy yardstick."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jax_arena import gpu_lock


def run(a):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from gap_diag import stream_keys
    from jax_arena import consts as C, env, obs, player, worldgen
    from jax_arena.state import Cfg
    from paired_compare import paired

    reference = json.loads(Path(a.reference).read_text())
    m = reference["_meta"]
    B = m["worlds"]
    cfg = Cfg.load(terrain="biomes", kernels=a.kernels, hz=m["hz"], player_damage=6., dmg_taken=.48,
                   **dict.fromkeys(m["flags"].split(",") + list(filter(None, (a.extra or "").split(","))), True))
    net = obs.load_net_json(m["weights"])
    pp = player.load_params("runs/player_d2.npz")
    key = jax.random.PRNGKey(m["seed"])
    world_keys = jax.random.split(jax.random.fold_in(key, 7), B)
    bank = worldgen.take(worldgen.make_bank(m["seed"], m["maps"], cfg), np.arange(B) % m["maps"])
    reset = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)
    names = ["bc", "uniform", *C.KINDS, *C.XKINDS]
    reference_kills = {(r["world"], r["round"]): r["kill"] for r in reference["_rows"]}

    def one(s, wk, mode, t):
        dec, need = env.observe(s, cfg)
        kh, ke, rk = stream_keys(wk, s, cfg)
        keys = jax.random.split(kh, C.E)
        preferred = dec.mask & (dec.kind == mode)
        offered = preferred.any(-1)
        pool = jnp.where(offered[:, None], preferred, dec.mask)
        sampled = jax.vmap(jax.random.categorical)(keys, jnp.where(pool, 0., -1e9))
        h = s.echoes.gru_h
        scores, h1 = jax.vmap(lambda *args: obs.logits(net, *args))(dec.S, dec.x, dec.kind, dec.commit, dec.mask, h)
        chosen = jnp.where(mode == -2, jnp.argmax(jnp.where(dec.mask, scores, -1e9), -1), sampled)
        if obs.gru_size(net):
            s = s._replace(echoes=s.echoes._replace(gru_h=jnp.where(need[:, None], h1, h)))
        s2, _, info = env.step(s, cfg, chosen, pp, ke, dec, need, t, rkey=rk)
        return s2, (info["done"], info["kill"], need.sum(), (need & offered).sum())

    step = jax.jit(jax.vmap(one, (env.SA, 0, None, None), out_axes=(env.SA, 0)), donate_argnums=0)
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    for mode, name in enumerate(names, -2):
        if a.policies and name not in a.policies.split(","):
            continue
        quota = a.uniform_rounds if name in ("bc", "uniform") else a.fixed_rounds
        s = reset(jax.random.split(key, B), cfg, bank)
        rounds = np.zeros(B, int)
        counts = np.zeros((2, B), int)
        killed = np.zeros(B, bool)
        rows = []
        for i in range(quota * (cfg.round_ticks // cfg.decide_every + 2) + 10):
            s, data = step(s, world_keys, jnp.int32(mode), jnp.int32(i))
            done, kill, total, offered = map(np.asarray, data)
            killed |= kill
            counts += [total, offered]
            for b in np.flatnonzero(done & (rounds < quota)):
                rows.append([b, rounds[b], int(killed[b]), int(reference_kills[b, rounds[b]]), *counts[:, b]])
            rounds += done
            killed[done] = False
            counts[:, done] = 0
            if rounds.min() >= quota:
                break
        assert len(rows) == B * quota
        path = dest / (name.replace("/", "_") + ".csv")
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["world", "round", "kill", "saved_bc_kill", "decisions", "offered"])
            w.writerows(rows)
        _, _, y, bc, total, hits = np.asarray(rows).T
        print(name, len(y), y.mean(), bc.mean(), paired(bc, y), "offered", hits.sum() / total.sum(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-owner", choices=["test"], required=True)
    p.add_argument("--reference", default="runs/greedy/start.json")
    p.add_argument("--out", default="runs/diag_control")
    p.add_argument("--kernels", default="warp")
    p.add_argument("--policies", help="comma-separated subset")
    p.add_argument("--extra", help="extra bool Cfg flags (e.g. omniscient): saved_bc_kill column is then the normal-world BC")
    p.add_argument("--uniform-rounds", type=int, default=1, help="rounds per world (baseline and uniform)")
    p.add_argument("--fixed-rounds", type=int, default=1)
    args = p.parse_args()
    with gpu_lock.Lock(args.gpu_owner, args.gpu_owner, pidcheck=True).hold():
        run(args)
