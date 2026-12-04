"""Sample BC on fix5/all training maps. Count credit reaching a policy decision."""
import argparse
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
import numpy as np

from jax_arena import env, obs, player, worldgen
from jax_arena.state import Cfg
from train import ppo
from train.rewards import fit_fast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=384)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    b = args.worlds
    flags = json.load(open("runs/greedy/start.json"))["_meta"]["flags"].split(",")
    cfg = Cfg.load(kernels="jax", hz=10, player_damage=6., dmg_taken=.48,
                   **dict.fromkeys(flags, True))
    bank = worldgen.take(worldgen.make_bank(args.seed, b, cfg), np.arange(b))
    key = jax.random.PRNGKey(args.seed)
    key, reset_key = jax.random.split(key)
    st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA),
                 static_argnums=1)(jax.random.split(reset_key, b), cfg, bank)
    st = st._replace(metrics=st.metrics._replace(acc=jnp.zeros((b, cfg.echoes, 1))))
    params = obs.load_net_json("runs/xact/bc4-v2x3.json")
    opp = player.load_params("runs/player_d2.npz")
    logit = jax.vmap(jax.vmap(lambda s, x, k, c, m: obs.logits(
        params, s, x, k, c, m, jnp.zeros(0))[0]))

    @jax.jit
    def step(st, key, t):
        ka, ke = jax.random.split(key)
        d, n = jax.vmap(env.observe, (env.SA, None))(st, cfg)
        lg = logit(d.S, jnp.clip(d.x, -6e4, 6e4).astype(jnp.float16),
                   d.kind, d.commit, d.mask)
        act = jnp.where(n, jax.random.categorical(ka, lg), 0).astype(jnp.int32)
        s, _, i = jax.vmap(env.step, (env.SA, None, 0, None, 0, 0, 0, None),
                           out_axes=(env.SA, 0, 0))(st, cfg, act, opp, jax.random.split(ke, b), d, n, t)
        acc = fit_fast.update_acc_credit(st, i, cfg)
        s = s._replace(metrics=s.metrics._replace(acc=jnp.where(i["done"][:, None, None], 0., acc)))
        return s, dict(need=n, alive=st.echoes.alive, replan=n & (st.echoes.act_kind >= 0),
                       kill=i["kill"], done=i["done"], death=i["echo_death"], escaped=i["escaped"],
                       ticks=i["round_len"], total=i["dealt_win"], own=i["dealt_e"],
                       reward=fit_fast.reward_credit(st, i, cfg))

    rows = []
    for t in range(args.steps):
        key, k = jax.random.split(key)
        st, row = step(st, k, jnp.int32(t))
        rows.append(jax.device_get(row))
    d = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    n, kill, alive = d["need"], d["kill"], d["alive"]
    term = d["done"][..., None] | d["death"]
    # Isolate direct terminal-kill contribution. Value baselines and other reward held at zero.
    # Counterfactual scale = one for a kill, uniformly across all live Echoes.
    adv = []
    for start in range(0, args.steps, 128):
        sl = slice(start, start + 128)
        adv.append(np.asarray(ppo.gae((kill[..., None] * alive)[sl], n[sl], term[sl],
            np.zeros(n[sl].shape, np.float32), np.zeros(n.shape[1:], np.float32),
            .997 ** 20, .95, cfg.decide_every / 20, lam_s=.998 ** 20)))
    adv = np.concatenate(adv)[n]
    live_kill = alive & kill[..., None]
    count = lambda x: int(x.sum())
    print(json.dumps(dict(seed=args.seed, worlds=b, steps=args.steps, rounds=count(d["done"]),
        kills=count(kill), deaths=count(d["death"]), escapes=count(d["done"] & d["escaped"]),
        timeouts=count(d["done"] & ~kill & ~d["escaped"] & (d["ticks"] >= cfg.round_ticks)),
        live_slots=count(alive), decisions=count(n), replans=count(d["replan"]),
        nonzero_live_reward=count((d["reward"] != 0) & alive),
        kill_steps_live=count(live_kill), kill_steps_dead=count(~alive & kill[..., None]),
        raw_dmg=float(d["total"].sum()), credited_dmg=float(d["own"].sum()),
        direct_kill_adv_nonzero=count(adv > 0), direct_kill_adv_gt_point1=count(adv > .1),
        all_direct_kill_adv_mean=float(adv.mean())), indent=2))


if __name__ == "__main__":
    main()
