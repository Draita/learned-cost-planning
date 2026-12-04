"""PPO for the learned pack director (Cfg.director = "nn"), hunters frozen (BC v2 by default). One actor per world, one decision per director tick (100 ticks = 10 env steps).
  PYTHONPATH=. python -m train.director_ppo --worlds 512 --steps 256 --iters N --out runs/dppo1 --save runs/dppo1.ck [--resume runs/dppo1.ck] [--gpu-owner eureka]
Objective (user): kill the player as fast as possible by any means = train/rewards/_credit.fast_base without the damage shaping: kill x (1 + .5 fast bonus) - .03 per Echo death - .3 escape, TIME .0017 / game s.
The director's params are traced into the jitted rollout (director.NN_POLICY is set while tracing), so updates never recompile. Exploration policy = (1-eps) softmax + eps uniform over legal actions; the ratio,
entropy and KL-to-BC all use that mixture (the distribution that really acts). Decision data comes from env.step info (dir_obs / dir_mask / dir_raw / dir_fire), reward window of a decision =
env steps after its fire step up to the next fire (ppo.gae with the reward and terminal flag shifted by one step). A window cut by the end of the rollout bootstraps from V(obs of the last step).
--iters is the TOTAL iteration count (a resume continues from the checkpoint's iteration); exit 75 on a gpu_lock yield (rerun with --resume)."""
import argparse, json, os, sys, time
_LOCK = None
if __name__ == "__main__" and "--gpu-owner" in sys.argv:   # take build/GPU.lock BEFORE jax is imported: a waiting run must not hold a CUDA context
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from jax_arena import gpu_lock as _gl
    _o = sys.argv[sys.argv.index("--gpu-owner") + 1]; _LOCK = _gl.Lock(_o, _o, pidcheck=True); _LOCK.acquire(wait=True); _LOCK.start_heartbeat()
import numpy as np, jax, jax.numpy as jnp, optax
from jax_arena import consts as C, director as D, director_nn as N
from jax_arena.consts import TPS
from train import ppo
from train.rewards import _credit as K

HP = dict(gamma=.97, lam=.95, clip=.2, lr=3e-4, epochs=4, minibatch=2048, entropy=.01, valueCoef=.5, gradClip=.5, eps=.1, klBc=.1, klDecay=1., klFloor=0., criticHidden=64, seed=1)
FLAGS = ("sig_fix,throw_fix,replan,player_regen,player_route,player_bow,intrude_fix,crowd,exec_cal,exits,contact_gate,pack_fix,"      # runs/long1.sh
         "spawn_fix,seen_goal,player_iframes,hint_mem")
ACTS = [f"act{i}" for i in range(D.NA)]

# ---- policy: epsilon-mixed masked categorical ----
def mix_logp(p, o, mask, eps):
    """log of (1-eps) softmax(masked logits) + eps uniform over the legal actions; o[..., OD], mask[..., NA] -> [..., NA]."""
    pr = jax.nn.softmax(N.apply(p, o, mask)); u = mask / jnp.maximum(mask.sum(-1, keepdims=True), 1)
    return jnp.log((1. - eps) * pr + eps * u + 1e-30)

def sampler(p, eps):
    """director.NN_POLICY: fn(o, mask, key) -> action, sampled from the mixture."""
    return lambda o, mask, key: jax.random.categorical(key, mix_logp(p, o, mask, eps)).astype(jnp.int32)

def value(cp, o): return N.logits(cp, o)[..., 0]

def reward(info):
    """Per env step, per world [B]: R4 base (fit_fast) without the damage shaping (kill x fast bonus - death - escape; the time cost is applied per game second inside gae)."""
    return K.fast_base(None, info) - K.DMG * info["dealt_win"]

# ---- frozen hunters ----
def make_hunter(env, cfg, params, sample=False):
    """(per-world state, key) -> (state, choice[E], dec, need[E]); greedy argmax over masked logits (the yardstick policy) unless sample. GRU memory is carried in the state."""
    from jax_arena import obs
    gs = obs.gru_size(params)
    def one(s, k):
        dec, need = env.observe(s, cfg)
        h0 = s.echoes.gru_h if gs else jnp.zeros((C.E, 0))
        lg, h1 = jax.vmap(lambda S, x, kd, cm, m, h: obs.logits(params, S, x, kd, cm, m, h))(dec.S, dec.x, dec.kind, dec.commit, dec.mask, h0)
        lg = jnp.where(dec.mask, lg, -1e9)
        ch = jax.vmap(jax.random.categorical)(jax.random.split(k, C.E), lg) if sample else jnp.argmax(lg, -1)
        if gs: s = s._replace(echoes=s.echoes._replace(gru_h=jnp.where(need[:, None], h1, h0)))
        return s, ch.astype(jnp.int32), dec, need
    return one

# ---- trainer ----
def build(env, cfg, hp, B, T, hunter):
    """-> (reset, jitted rollout, jitted update, actor opt, critic opt). rollout(dp, cp, state, key, pparams) -> (state, key, traj, v_last[B], stats); hunter: make_hunter-like."""
    step_s = cfg.decide_every / TPS; mb = hp["minibatch"]; eps = hp["eps"]
    def reset(key, bank): return jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA)(jax.random.split(key, B), cfg, bank)

    def rollout(dp, cp, state, key, pparams):
        old = D.NN_POLICY; D.NN_POLICY = sampler(dp, eps)      # traced params baked into this trace only
        try:
            def body(c, t):
                st, key = c; key, k1, k2 = jax.random.split(key, 3)
                st, ch, dec, need = jax.vmap(hunter, (env.SA, 0), out_axes=(env.SA, 0, 0, 0))(st, jax.random.split(k1, B))
                st2, _, info = jax.vmap(env.step, (env.SA, None, 0, None, 0, 0, 0, None), out_axes=(env.SA, 0, 0))(st, cfg, ch, pparams, jax.random.split(k2, B), dec, need, t)
                o, m, a = info["dir_obs"].astype(jnp.float32), info["dir_mask"], info["dir_raw"]
                lp = jnp.take_along_axis(mix_logp(dp, o, m, eps), a[:, None], -1)[:, 0]
                done = info["done"].astype(bool); kill = info["kill"].astype(jnp.float32)
                tj = dict(o=o, m=m, a=a, lp=lp, v=value(cp, o), fire=info["dir_fire"].astype(bool), r=reward(info).astype(jnp.float32), done=done)
                ed = jnp.asarray(info["echo_death"]).astype(jnp.float32).sum(-1)
                sj = dict(done=done.astype(jnp.float32), kill=kill, ed=ed, ttk=jnp.where(done & (kill > 0), info["round_len"].astype(jnp.float32) / TPS, 0.),
                          esc=(done & info["escaped"].astype(bool)).astype(jnp.float32), hold=info["dir_hold"].sum(-1).astype(jnp.float32))
                return (st2, key), (tj, sj)
            (st, key), (tr, sr) = jax.lax.scan(body, (state, key), jnp.arange(T))
        finally: D.NN_POLICY = old
        return st, key, tr, value(cp, tr["o"][-1]), sr

    def loss(ps, b, adv, ret, w, ref, klc):
        p, cp = ps; ws = jnp.maximum(w.sum(), 1.); mean = lambda x: (x * w).sum() / ws
        lall = mix_logp(p, b["o"], b["m"], eps); lp = jnp.take_along_axis(lall, b["a"][:, None], 1)[:, 0]
        ent = -(jnp.exp(lall) * lall).sum(1)
        lr = jax.nn.log_softmax(jax.lax.stop_gradient(N.apply(ref, b["o"], b["m"]))); klbc = (jnp.exp(lr) * (lr - lall)).sum(1)
        ratio = jnp.exp(lp - b["lp"]); cl = hp["clip"]
        pl = -mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cl, 1 + cl) * adv))
        vl = mean((value(cp, b["o"]) - ret) ** 2)
        st = jnp.stack([mean((jnp.abs(ratio - 1) > cl).astype(jnp.float32)), mean(b["lp"] - lp), mean(ent), pl, vl, mean(klbc)])
        return pl - hp["entropy"] * mean(ent) + klc * mean(klbc) + hp["valueCoef"] * vl, st
    gradf = jax.value_and_grad(loss, has_aux=True)
    oa = optax.chain(optax.clip_by_global_norm(hp["gradClip"]), optax.adam(hp["lr"], eps=1e-5)); oc = optax.chain(optax.clip_by_global_norm(hp["gradClip"]), optax.adam(hp["lr"], eps=1e-5))

    def update(p, cp, sa, sc, tr, vlast, ref, klc, key):
        fire = tr["fire"] & (jnp.arange(T) < T - 1)[:, None]                                       # a decision at the last step has no window yet
        z1 = lambda x: x[..., None]
        rew = jnp.concatenate([tr["r"][1:], jnp.zeros((1, B), jnp.float32)]); term = jnp.concatenate([tr["done"][1:], jnp.zeros((1, B), bool)])     # window of a fire at step t = rewards of steps t+1..
        adv = ppo.gae(rew, z1(fire), z1(term), z1(tr["v"]), vlast[:, None], hp["gamma"], hp["lam"], step_s, K.TIME)[..., 0]; ret = adv + tr["v"]
        fl = lambda x: x.reshape((-1,) + x.shape[2:])
        fields = {k: fl(tr[k]) for k in ("o", "m", "a", "lp")}; valid = fire.reshape(-1); N_ = valid.shape[0]; nv = valid.sum(); nvf = jnp.maximum(nv, 1)
        advf, retf = adv.reshape(-1), ret.reshape(-1)
        am = (advf * valid).sum() / nvf; asd = jnp.sqrt((((advf - am) ** 2) * valid).sum() / nvf); advn = (advf - am) / (asd + 1e-8)
        nmb = (nv + mb - 1) // mb
        def epoch(c, k):
            perm = jnp.argsort(jax.random.uniform(k, (N_,)) + (~valid) * 2.); perm = jnp.concatenate([perm, perm[:mb]])
            def mbody(i, c):
                p, cp, sa, sc, acc = c
                idx = jax.lax.dynamic_slice(perm, (i * mb,), (mb,)); w = valid[idx].astype(jnp.float32) * ((i * mb + jnp.arange(mb)) < nv)
                b = jax.tree_util.tree_map(lambda x: x[idx], fields)
                (_, st), (ga, gc) = gradf((p, cp), b, advn[idx], retf[idx], w, ref, klc)
                ua, sa = oa.update(ga, sa, p); p = optax.apply_updates(p, ua); uc, sc = oc.update(gc, sc, cp); cp = optax.apply_updates(cp, uc)
                return p, cp, sa, sc, acc + st * w.sum()
            return jax.lax.fori_loop(0, nmb, mbody, c), None
        (p, cp, sa, sc, acc), _ = jax.lax.scan(epoch, (p, cp, sa, sc, jnp.zeros(6)), jax.random.split(key, hp["epochs"])); acc = acc / (nvf * hp["epochs"])
        vf = tr["v"].reshape(-1); rm = (retf * valid).sum() / nvf
        ev = 1 - (((retf - vf) ** 2) * valid).sum() / jnp.maximum((((retf - rm) ** 2) * valid).sum(), 1e-8)
        ah = jax.nn.one_hot(tr["a"].reshape(-1), D.NA) * valid[:, None]
        return p, cp, sa, sc, dict(clipfrac=acc[0], approx_kl=acc[1], entropy=acc[2], policy_loss=acc[3], value_loss=acc[4], kl_bc=acc[5], explained_var=ev, decisions=nv, ret_mean=rm), ah.sum(0) / nvf
    return reset, jax.jit(rollout), jax.jit(update), oa, oc

def kl_coef(it, hp): return max(hp["klFloor"], hp["klBc"] * hp["klDecay"] ** it)

def run(env, cfg, bank, hp, B, T, iters, out=None, init=None, bc=None, pparams=None, hunter=None, log=print, state=None, resume=None, save=None, lock=None, od=D.OD):
    """Train until `iters` TOTAL iterations (continues from `resume`'s iteration). init / bc: director_nn json paths (bc defaults to init; no init = random net, KL ref = that net)."""
    key = jax.random.PRNGKey(hp["seed"]); key, k0, k1, k2 = jax.random.split(key, 4)
    p = N.load(init) if init else N.init(k0, od, D.NA); ref = N.load(bc) if bc else (N.load(init) if init else p)
    cp = N.init(k1, od, 1, (hp["criticHidden"],) * 2)
    reset, rollout, update, oa, oc = build(env, cfg, hp, B, T, hunter)
    sa, sc = oa.init(p), oc.init(cp); it0 = 0
    if resume and os.path.exists(resume): p, cp, sa, sc, it0, _, _ = ppo.load_ckpt(resume, p, cp, sa, sc, log); key = jax.random.fold_in(key, it0)
    state = state if state is not None else jax.jit(reset)(k2, bank)
    if out: os.makedirs(out, exist_ok=True)
    rows = []; cum = np.zeros(5)      # rounds, kills, deaths, escapes, ttk seconds of kills
    for it in range(it0, iters):
        if lock is not None and lock.should_yield():
            if save: ppo.save_ckpt(save, p, cp, sa, sc, cfg, it)
            log(f"gpu yield at iter {it}: higher-priority owner; checkpointed, exit 75 (rerun with --resume)"); lock.release(); sys.exit(75)
        key, kr, ku = jax.random.split(key, 3); t0 = time.time()
        state, _, tr, vlast, sr = rollout(p, cp, state, kr, pparams); jax.block_until_ready(vlast); t1 = time.time()
        klc = kl_coef(it, hp)
        p, cp, sa, sc, m, ah = update(p, cp, sa, sc, tr, vlast, ref, jnp.float32(klc), ku); m = {k: float(v) for k, v in m.items()}; t2 = time.time()
        s = {k: float(v.sum()) for k, v in sr.items()}; nd = max(s["done"], 1.); cum += [s["done"], s["kill"], s["ed"], s["esc"], s["ttk"]]; cn = max(cum[0], 1.)
        m.update(it=it, rounds=s["done"], kill_rate=s["kill"] / nd, deaths_per_round=s["ed"] / nd, escape_rate=s["esc"] / nd, ttk_s=s["ttk"] / max(s["kill"], 1.), fitness=100 * s["kill"] / nd - 10 * s["ed"] / nd,
                 fitness_cum=100 * cum[1] / cn - 10 * cum[2] / cn, ttk_cum=cum[4] / max(cum[1], 1.), rew_mean=float(tr["r"].mean()), hold_mean=s["hold"] / (B * T), kl_coef=klc, eps=hp["eps"],
                 steps_per_s=B * T / (t2 - t0), rollout_s=t1 - t0, update_s=t2 - t1)
        m.update({a: float(x) for a, x in zip(ACTS, np.asarray(ah))})
        rows.append(m); log(" ".join(f"{k}={v:.4g}" for k, v in m.items()))
        if not all(np.isfinite(v) for v in m.values()): raise FloatingPointError("non-finite metrics")
        if out:
            for f in ("weights.json",) + ((f"weights_{it:04d}.json",) if it % 10 == 9 else ()): N.save(p, os.path.join(out, f + ".tmp")); os.replace(os.path.join(out, f + ".tmp"), os.path.join(out, f))
            mp = os.path.join(out, "metrics.csv"); first = not os.path.exists(mp) or it == 0
            with open(mp, "w" if first else "a") as f:
                if first: f.write(",".join(m) + "\n")
                f.write(",".join(str(v) for v in m.values()) + "\n")
        if save: ppo.save_ckpt(save, p, cp, sa, sc, cfg, it + 1)
    return p, cp, rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=512); ap.add_argument("--maps", type=int, default=16); ap.add_argument("--steps", type=int, default=256, help="env steps per iteration (10 per director decision)"); ap.add_argument("--iters", type=int, default=100, help="TOTAL iterations")
    ap.add_argument("--out", required=True); ap.add_argument("--init", default=os.path.join("runs", "dir_nn.json")); ap.add_argument("--bc", help="KL reference director (default: --init)")
    ap.add_argument("--hunters", default=os.path.join("..", "build", "mappo", "bc4-v2.json")); ap.add_argument("--hunter-sample", action="store_true", help="sample the hunters (default greedy = yardstick)")
    ap.add_argument("--pparams", default=os.path.join("runs", "player_d2.npz")); ap.add_argument("--hz", type=int, choices=[10, 20], default=10); ap.add_argument("--terrain", default="biomes")
    ap.add_argument("--kernels", choices=["jax", "warp", "fused"], default=("jax" if os.environ.get("JAX_PLATFORMS", "") == "cpu" else "warp"))
    ap.add_argument("--flags", default=FLAGS, help="bool Cfg fields set True (director='nn' and director_omniscient are implied)"); ap.add_argument("--set", default="", help="k=v,... numeric Cfg values")
    for k, v in HP.items(): ap.add_argument("--" + k.replace("_", "-"), type=type(v), help=f"hp {k} (default {v})")
    ap.add_argument("--resume"); ap.add_argument("--save"); ap.add_argument("--gpu-owner", help="gpu_lock owner (eureka/test/player): hold the lock, yield to higher priority (needs --save)")
    a = ap.parse_args(); hp = {**HP, **{k: getattr(a, k) for k in HP if getattr(a, k, None) is not None}}
    if a.gpu_owner and not a.save: ap.error("--gpu-owner requires --save")
    lock = _LOCK
    if a.gpu_owner and lock is None: from jax_arena import gpu_lock; lock = gpu_lock.Lock(a.gpu_owner, a.gpu_owner, pidcheck=True); lock.acquire(wait=True); lock.start_heartbeat()
    from jax_arena.state import Cfg
    from jax_arena import env, worldgen, obs, player
    fl = {f: True for f in a.flags.split(",") if f}; ex = {k: (float(v) if "." in v else int(v)) for k, v in (kv.split("=") for kv in a.set.split(",") if kv)}
    for n in list(fl) + list(ex):
        if n not in Cfg._fields: ap.error(f"unknown Cfg field {n}")
    cfg = Cfg.load(terrain=a.terrain, kernels=a.kernels, hz=a.hz, player_damage=6., dmg_taken=.48, **{**fl, **ex, "director": "nn", "director_omniscient": True}); cfg.check()
    nm = min(a.maps, a.worlds); bank = worldgen.take(worldgen.make_bank(hp["seed"], nm, cfg), jnp.arange(a.worlds) % nm)
    pp = player.load_params(a.pparams) if a.pparams else None; hunter = make_hunter(env, cfg, obs.load_net_json(a.hunters), a.hunter_sample)
    print("hp", json.dumps(hp), "worlds", a.worlds, "steps", a.steps, flush=True)
    try: run(env, cfg, bank, hp, a.worlds, a.steps, a.iters, a.out, a.init, a.bc, pp, hunter, resume=a.resume, save=a.save, lock=lock)
    finally:
        if lock is not None: lock.release()

if __name__ == "__main__": main()
