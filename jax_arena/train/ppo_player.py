"""PPO for the JAX Arena PLAYER (self-play counterpart of train/ppo.py). Echoes are FROZEN (loaded hunter weights); the player keeps learning from the distilled BC policy.
  PYTHONPATH=. python -m train.ppo_player --out runs/pl1 --init runs/player_d2.npz --echo build/mappo/install-weights.json --pool runs/ppool --iters 200 [--player-route|--player-nn-v2]
Alternating self-play (like Java's generations): this process trains the player; train.ppo --player-pool runs/ppool trains the Echoes against the newest snapshot (1 - poolFrac) and PFSP-drawn
older ones (poolFrac). Why alternate: one process = one learner = stationary opponent per phase, the Echo path stays bit-identical, and the low-priority player can pause on the GPU (gpu_lock).
Player = Java Player reward, FIXED (Player.java/PlayerGoap.tick, per env step): +.04 per damage dealt, +1 per kill, -(.06 + .03 * hasLoot) per hp lost, +15 escape, -15 death,
-3 round over without loot or escape (timeout / all Echoes dead). No time cost, no shaping. Rewards are divided by --rscale (5) for the optimiser only.
Realism: held per-step action, FOV + reaction delay + aim error (preal.py); KL(BC || pi) penalty annealed to a floor (+ auto boost when kl_bc > klMax) keeps it human-like.
Audit columns (metrics.csv): pillar_frac, high_frac (>4 blocks above ground), stuck_frac, inside_frac (feet box inside solid: wall glitch), timeout_rate, loot/escape/death rates.
Exit code 75 = paused for a higher-priority GPU owner (checkpoint written); --supervise relaunches until done."""
import argparse, json, os, pickle, subprocess, sys, time
if __name__ == "__main__" and "--flat" in sys.argv: from jax_arena import flat as _flat; _flat.enable()
from typing import NamedTuple
import numpy as np, jax, jax.numpy as jnp, optax
from jax_arena.consts import MC
from jax_arena import player, preal, pool as poolmod
from train import ppo

HP = dict(gamma=.985, lam=.95, clip=.2, lr=5e-5, epochs=4, minibatch=4096, entropy=.003, valueCoef=.5, gradClip=.5, criticHidden=128, klBc=.5, klDecay=.97, klFloor=.02, klMax=.6, rscale=5., seed=1)
RW = dict(dmg=.04, kill=1., hit=.06, loot_hit=.03, escape=15., death=-15., timeout=-3.)      # Java PlayerGoap.tick / endRound
NEG = ppo.NEG
EXIT_PAUSED = 75

class PT(NamedTuple):
    o: jnp.ndarray; a: jnp.ndarray; lp: jnp.ndarray; v: jnp.ndarray; crit: jnp.ndarray; r: jnp.ndarray; done: jnp.ndarray; hm: jnp.ndarray   # lp = per-head logp [..,4] ([..,5] under Cfg.player_body2: a[4] = none/block/eat/strafe L/R); hm = per-head 1 if the NET chose that head's executed value, 0 if a rule overrode it

def player_reward(pre, info, cfg):
    """Java player reward for one env step. pre = state BEFORE the step (batched), info from env.step (cfg.player_learn extras). -> (r f32[B], events dict)."""
    p0 = pre.players; f = jnp.float32
    dmg = (info["p_dmg"] - pre.metrics.taken).astype(f); hp_loss = jnp.maximum(p0.hp[:, 0] - info["p_hp"], 0.).astype(f)
    kills = (info["p_kills"] - pre.metrics.kills).astype(f); loot = info["p_loot"]; died = info["p_dead"]; esc = info["escaped"].astype(bool)
    timeout = info["done"] & ~died & ~esc & ~loot
    r = RW["dmg"] * dmg + RW["kill"] * kills - (RW["hit"] + RW["loot_hit"] * loot) * hp_loss + RW["escape"] * esc + RW["death"] * died + RW["timeout"] * timeout
    return r, dict(done=info["done"], loot=info["done"] & loot, esc=esc, died=died, timeout=timeout, kills=kills, dmg=dmg, round_len=jnp.where(info["done"], info["round_len"], 0))

def _lph(ls, a): return jnp.stack([jnp.take_along_axis(jax.nn.log_softmax(l), a[..., i:i + 1], -1)[..., 0] for i, l in enumerate(ls)], -1)
def _enth(ls): return jnp.stack([-(jax.nn.softmax(l) * jax.nn.log_softmax(l)).sum(-1) for l in ls], -1)
def _klh(ls, rs): return jnp.stack([(jax.nn.softmax(r) * (jax.nn.log_softmax(r) - jax.nn.log_softmax(l))).sum(-1) for l, r in zip(ls, rs)], -1)

def overridden(st, cfg, a):
    """bool[4] (bool[5] body2) per head: the executed action differs from the sampled one because a RULE replaced it (route / unstick / fight-back swing). Pure fn of the pre-step state (exact for the first sim tick of the step).
    Those heads are masked out of the policy-gradient / entropy / KL terms (the net did not choose them); they still feed the value targets. nn_v2: the net acts alone -> nothing masked."""
    from jax_arena import env
    if cfg.player_nn_v2: return jnp.zeros(a.shape[0], bool)
    i, d, ex = player._nearest(st); p = st.players; live = ~(p.dead[0] | p.escaped[0]); ready = ex & (d <= cfg.player_reach) & (p.swing_cd[0] == 0) & live
    a2 = player.route_act(st, cfg, a)[0] if cfg.player_route else env._unstick(st, cfg, a, d, ex)[0]
    a2 = a2.at[2].set(jnp.where(ready, 1, a2[2]))
    if cfg.player_body2: a2 = a2.at[4].set(jnp.where((st.players.b2[0, player.B_EAT] > 0) & (st.players.b2[0, player.B_APL] > 0), player.BODY_EAT, a2[4]))      # a started eat runs to the end (env._tick): the net did not choose it
    return a2 != a

def gae(r, v, done, vlast, g, lam):
    def body(c, x):
        nv, na = c; r_, v_, d_ = x; nt = 1. - d_
        a = r_ + g * nv * nt - v_ + g * lam * nt * na
        return (v_, a), a
    _, adv = jax.lax.scan(body, (vlast, jnp.zeros_like(vlast)), (r, v, done.astype(r.dtype)), reverse=True)
    return adv

def build(env, cfg, hp, B, T, enet):
    E = cfg.echoes; G = cfg.gru; h0 = jnp.zeros((G,), jnp.float32); f32 = jnp.float32
    pol = lambda p, S, x, kind, commit, mask: jnp.where((m := mask | ((jnp.arange(MC) == 0) & ~mask.any())), enet.logits(p, S, x.astype(f32), kind, commit, m, h0)[0], NEG)
    polb = jax.vmap(pol, in_axes=(None, 0, 0, 0, 0, 0)); flat = lambda a: a.reshape((B * E,) + a.shape[2:])
    nobs = player.obs_dim(cfg); CIN = nobs + 1; NH = 5 if cfg.player_body2 else 4; klw = jnp.array([1., 1, 1, 1, 0])[:NH]     # KL(BC || pi) only on the 4 old heads: BC never saw the body head
    raw_obs = lambda st: jax.vmap(player.obs, (env.SA, None))(st, cfg)
    crit_in = lambda st: jnp.concatenate([raw_obs(st), ((st.clock - st.round_start) / cfg.round_ticks).astype(f32)[:, None]], -1)   # critic sees the unmasked obs (privileged)
    cval = lambda cp, c: ppo.mlp(cp, c)[..., 0]
    percept = jax.vmap(preal.percept, (env.SA, None, 0), out_axes=(0, env.SA))
    hinside = jax.vmap(lambda w, p: player._hit(w, cfg, p), (env.WA, 0))

    def rollout(p, ep, cp, state, key):
        def body(c, t):
            st, key = c; key, k1, k2, k3, k4 = jax.random.split(key, 5)
            o, st = percept(st, cfg, jax.random.split(k1, B))
            ls = poolmod.head_logits(p, o); a, _ = poolmod.sample(ls, k2); lp = _lph(ls, a)
            st = st._replace(players=st.players._replace(h=st.players.h.at[:, 0].set(preal.hold_h(st.players.h[:, 0], a))))
            crit = crit_in(st); v = cval(cp, crit); hm = ~jax.vmap(overridden, (env.SA, None, 0))(st, cfg, a)
            dec, need = jax.vmap(env.observe, (env.SA, None))(st, cfg)
            lg = polb(ep, flat(dec.S), flat(dec.x), flat(dec.kind), flat(dec.commit), flat(dec.mask)).reshape(B, E, MC)
            ae = jnp.where(need, jax.random.categorical(k3, lg), 0)
            st2, _, info = jax.vmap(env.step, (env.SA, None, 0, None, 0, 0, 0, None), out_axes=(env.SA, 0, 0))(st, cfg, ae.astype(jnp.int32), None, jax.random.split(k4, B), dec, need, t)
            r, ev = player_reward(st, info, cfg)
            pos0, pos1 = st.players.pos[:, 0], info["p_pos"]
            ix = jnp.clip(jnp.floor(pos1[:, 0]).astype(jnp.int32) - cfg.x0, 0, cfg.W - 1); iz = jnp.clip(jnp.floor(pos1[:, 2]).astype(jnp.int32) - cfg.z0, 0, cfg.D - 1)
            agl = pos1[:, 1] - jax.vmap(lambda g, i, k: g[i, k], (0, 0, 0))(st.world.gh, ix, iz)
            near = jnp.where(st.echoes.alive, jnp.linalg.norm(st.echoes.pos - pos0[:, None], axis=-1), jnp.inf).min(1)
            ev.update(pillar=(a[:, 0] == 8) & (a[:, 2] == 2), high=agl > 4., stuck=(a[:, 0] < 8) & (near > 6.) & (jnp.hypot(*(pos1 - pos0)[:, ::2].T) < .2),
                      inside=hinside(st.world, pos0), place=a[:, 2] == 2, hit=ev["dmg"] > 0)
            return (st2, key), (PT(o, a, lp, v, crit, r.astype(f32), info["done"], hm.astype(f32)), ev)
        (st, key), (tr, ev) = jax.lax.scan(body, (state, key), jnp.arange(T))
        return st, key, tr, cval(cp, crit_in(st)), ev

    def loss(ps, b, adv, ret, w, ref, klc):
        p, cp = ps; ws = jnp.maximum(w.sum(), 1.); mean = lambda x: (x * w).sum() / ws
        ls = poolmod.head_logits(p, b.o); hm = b.hm; lp = (hm * _lph(ls, b.a)).sum(-1); ent = (hm * _enth(ls)).sum(-1); lp0 = (hm * b.lp).sum(-1)     # rule-overridden heads: no PG / entropy / KL
        kl = (hm * klw * _klh(ls, jax.lax.stop_gradient(poolmod.head_logits(ref, b.o)))).sum(-1)
        ratio = jnp.exp(lp - lp0); cl = hp["clip"]
        pl = -mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cl, 1 + cl) * adv))
        vl = mean((cval(cp, b.crit) - ret) ** 2)
        return pl - hp["entropy"] * mean(ent) + klc * mean(kl) + hp["valueCoef"] * vl, jnp.stack([pl, vl, mean(ent), mean(kl), mean(lp0 - lp), mean((jnp.abs(ratio - 1) > cl).astype(f32))])
    gradf = jax.value_and_grad(loss, has_aux=True)
    opt = optax.chain(optax.clip_by_global_norm(hp["gradClip"]), optax.adam(hp["lr"], eps=1e-5))

    def update(p, cp, so, tr, vlast, ref, klc, key, pscale=1.):          # pscale 0 = critic-only warm-up (policy gradient zeroed)
        adv = gae(tr.r / hp["rscale"], tr.v, tr.done, vlast, hp["gamma"], hp["lam"]); ret = adv + tr.v
        fl = lambda a: a.reshape((-1,) + a.shape[2:]); b = PT(fl(tr.o), fl(tr.a), fl(tr.lp), None, fl(tr.crit), None, None, fl(tr.hm))
        N = T * B; mb = min(hp["minibatch"], N); nmb = N // mb; advf = fl(adv); advn = (advf - advf.mean()) / (advf.std() + 1e-8); retf = fl(ret)
        def epoch(c, k):
            perm = jax.random.permutation(k, N)
            def mbody(i, c):
                p, cp, so, acc = c; idx = jax.lax.dynamic_slice(perm, (i * mb,), (mb,)); bb = jax.tree_util.tree_map(lambda a: a[idx], b)
                (_, st), g = gradf((p, cp), bb, advn[idx], retf[idx], jnp.ones(mb, f32), ref, klc)
                g = (jax.tree_util.tree_map(lambda x: x * pscale, g[0]), g[1]); u, so = opt.update(g, so, (p, cp)); p, cp = optax.apply_updates((p, cp), u)
                return p, cp, so, acc + st
            return jax.lax.fori_loop(0, nmb, mbody, c), None
        (p, cp, so, acc), _ = jax.lax.scan(epoch, (p, cp, so, jnp.zeros(6)), jax.random.split(key, hp["epochs"]))
        acc = acc / (nmb * hp["epochs"]); vf = tr.v.reshape(-1); rm = retf.mean()
        ev = 1 - ((retf - vf) ** 2).mean() / jnp.maximum(retf.var(), 1e-8)
        return p, cp, so, dict(policy_loss=acc[0], value_loss=acc[1], entropy=acc[2], kl_bc=acc[3], approx_kl=acc[4], clipfrac=acc[5], explained_var=ev)
    reset = lambda key, bank: jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA)(jax.random.split(key, B), cfg, bank)
    return reset, jax.jit(rollout), jax.jit(update), opt, CIN

def summarize(tr, ev, hp):
    """Per-iteration numbers from the rollout (host)."""
    g = lambda k: np.asarray(ev[k]); done = g("done"); nd = max(float(done.sum()), 1.); sm = lambda k: float(g(k).sum()) / nd
    r = np.asarray(tr.r); T, B = r.shape; n = T * B
    return dict(rounds=float(done.sum()), ret_per_round=float(r.sum()) / nd, rew_step=float(r.mean()), loot_rate=sm("loot"), escape_rate=float(g("esc").sum()) / nd, death_rate=float(g("died").sum()) / nd,
                timeout_rate=float(g("timeout").sum()) / nd, kills_per_round=sm("kills"), dmg_per_round=sm("dmg"), round_len=float(g("round_len").sum()) / nd,
                pillar_frac=float(g("pillar").sum()) / n, high_frac=float(g("high").sum()) / n, stuck_frac=float(g("stuck").sum()) / n, inside_frac=float(g("inside").sum()) / n,
                place_frac=float(g("place").sum()) / n, ovr_move=1 - float(np.asarray(tr.hm)[..., 0].mean()), ovr_verb=1 - float(np.asarray(tr.hm)[..., 2].mean()), hit_frac=float(g("hit").sum()) / n, **body_usage(tr))

def body_usage(tr):
    """body2: fraction of env steps whose SAMPLED a[4] was block / eat / strafe (zeros for 4-head runs)."""
    a = np.asarray(tr.a)
    if a.shape[-1] < 5: return {}
    return dict(block_frac=float((a[..., 4] == player.BODY_BLOCK).mean()), eat_frac=float((a[..., 4] == player.BODY_EAT).mean()), strafe_frac=float((a[..., 4] >= player.BODY_STRAFE_L).mean()))

def _leaves(t): return ppo._leaves(t)

def save_ckpt(path, p, cp, so, it, boost):
    with open(path + ".tmp", "wb") as f: pickle.dump(dict(p=_leaves(p), cp=_leaves(cp), so=_leaves(so), it=it, boost=boost), f)
    os.replace(path + ".tmp", path)

def load_ckpt(path, p, cp, so):
    d = pickle.load(open(path, "rb"))
    if not (ppo._same(p, d["p"]) and ppo._same(cp, d["cp"])): raise ValueError(f"checkpoint {path}: shapes do not match")
    so = ppo._unleaf(so, d["so"]) if ppo._same(so, d["so"]) else so
    return ppo._unleaf(p, d["p"]), ppo._unleaf(cp, d["cp"]), so, int(d["it"]), float(d.get("boost", 0.))

def run(env, cfg, bank, hp, B, T, iters, out, init, echo=None, ref=None, pool_dir=None, snap_every=10, ck=None, resume=False, lock=None, log=print, state=None, warmup=0, best_every=20):
    """Train until `iters` TOTAL iterations are done. Returns (params, rows, status) with status 'done' or 'paused' (lock lost to a higher priority; checkpoint saved)."""
    enet = ppo.get_net(cfg); key = jax.random.PRNGKey(hp["seed"]); key, k0, k1, k2 = jax.random.split(key, 4)
    p = player.load_params(init); wd = lambda q: player.widen(q, player.obs_dim(cfg), cfg.player_body2)      # ppl1-style 4-head / PO params -> body2 layout (zero input rows, zero head columns): starts as the same policy
    ref = wd(player.load_params(ref)) if ref else None; p = wd(p); ref = ref if ref is not None else jax.tree_util.tree_map(jnp.asarray, p)
    ep = enet.load(echo) if echo else enet.init(k0)
    reset, rollout, update, opt, CIN = build(env, cfg, hp, B, T, enet)
    cp = ppo.mlp_init(k1, CIN, hp["criticHidden"], 1, 1.); so = opt.init((p, cp)); it0, boost = 0, 0.
    if resume and ck and os.path.exists(ck): p, cp, so, it0, boost = load_ckpt(ck, p, cp, so); key = jax.random.fold_in(key, it0); log(f"resumed at iter {it0}")
    state = state if state is not None else jax.jit(reset)(k2, bank)
    os.makedirs(out, exist_ok=True); P = poolmod.Pool(pool_dir) if pool_dir else None
    if P is not None and not P.names(): P.save(ref, 0)                                     # p-0000 = the BC anchor
    rows = []; mf = os.path.join(out, "metrics.csv"); best = (-1e9, 0)
    for it in range(it0, iters):
        if lock is not None and lock.should_yield():
            save_ckpt(ck, p, cp, so, it, boost); log(f"paused at iter {it}: higher-priority GPU owner"); return p, rows, "paused"
        key, kr, ku = jax.random.split(key, 3); t0 = time.time()
        state, _, tr, vlast, ev = rollout(p, ep, cp, state, kr); jax.block_until_ready(vlast); t1 = time.time()
        sched = hp["klBc"] * hp["klDecay"] ** it; klc = max(sched, hp["klFloor"], boost)
        p, cp, so, m = update(p, cp, so, tr, vlast, ref, jnp.float32(klc), ku, jnp.float32(0. if it < warmup else 1.)); m = {k: float(v) for k, v in m.items()}; t2 = time.time()
        boost = min(max(boost, hp["klFloor"]) * 2, 5.) if m["kl_bc"] > hp["klMax"] else boost * .9      # keeps the policy near BC: stronger pull when it drifts
        m.update(it=it, kl_coef=klc, **summarize(tr, ev, hp), steps_per_s=B * T / (t2 - t0), rollout_s=t1 - t0, update_s=t2 - t1)
        rows.append(m); log(" ".join(f"{k}={v:.4g}" for k, v in m.items()))
        if not all(np.isfinite(v) for v in m.values()): raise FloatingPointError("non-finite metrics")
        first = it == it0 and not (it0 and os.path.exists(mf))
        with open(mf, "w" if first else "a") as f:
            if first: f.write(",".join(m) + "\n")
            f.write(",".join(str(v) for v in m.values()) + "\n")
        player.save_params(p, os.path.join(out, "player.npz"))
        if best_every and (it + 1) % best_every == 0:                                          # rolling-mean return over the last best_every iterations -> keep the best checkpoint
            roll = float(np.mean([r["ret_per_round"] for r in rows[-best_every:]])); player.save_params(p, os.path.join(out, f"player_it{it + 1}.npz"))
            if roll > best[0]:
                for f in os.listdir(out):
                    if f.startswith("player_best_it"): os.remove(os.path.join(out, f))
                best = (roll, it + 1); player.save_params(p, os.path.join(out, f"player_best_it{it + 1}.npz")); log(f"best checkpoint it={it + 1} rolling ret_per_round={roll:.3f}")
        if P is not None and (it + 1) % snap_every == 0: P.save(p)
        if ck: save_ckpt(ck, p, cp, so, it + 1, boost)
    if P is not None and iters % snap_every: P.save(p)
    return p, rows, "done"

def make_env(a, mj):
    from jax_arena.state import Cfg
    from jax_arena import env, worldgen
    cfg = Cfg.load(hidden=mj.get("hidden", 64), hz=a.hz, kernels=a.kernels, spawn_fix=a.spawn_fix, flat=a.flat, **({"player_damage": 6., "dmg_taken": .48} if a.gear == "iron" else {}),
                   **({"W": a.size, "D": a.size, "spawn_dist": min(Cfg._field_defaults["spawn_dist"], .31 * a.size)} if a.size else {}),
                   player_learn=True, player_fix=True, player_route=a.player_route, player_nn_v2=a.player_nn_v2, player_body2=a.body2)
    bank = worldgen.take(worldgen.make_bank(a.seed, min(a.maps, a.worlds), cfg), jnp.arange(a.worlds) % min(a.maps, a.worlds))
    return env, cfg, bank

def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=512); ap.add_argument("--maps", type=int, default=32); ap.add_argument("--steps", type=int, default=64); ap.add_argument("--iters", type=int, default=200, help="TOTAL iterations (resume continues up to it)")
    ap.add_argument("--out", required=True); ap.add_argument("--init", default=os.path.join(os.path.dirname(__file__), "..", "runs", "player_d2.npz"), help="player params npz: BC player_d2 or player_nn_v2 (player.load_params)")
    ap.add_argument("--bc", help="KL reference params (default = --init)"); ap.add_argument("--echo", help="frozen hunter weights json (default: random net: CPU tests only)")
    ap.add_argument("--pool", help="snapshot dir (pool.py), shared with train.ppo --player-pool"); ap.add_argument("--snap-every", type=int, default=10)
    ap.add_argument("--cfg", default=os.path.join(os.path.dirname(__file__), "..", "..", "tools", "mappo", "mappo.json"))
    ap.add_argument("--hz", type=int, choices=[10, 20], default=20); ap.add_argument("--flat", action="store_true"); ap.add_argument("--size", type=int); ap.add_argument("--kernels", choices=["jax", "warp", "fused"], default=("jax" if __import__("os").environ.get("JAX_PLATFORMS", "") == "cpu" else "warp"))
    ap.add_argument("--gear", choices=["plain", "iron"], default="plain"); ap.add_argument("--player-route", action="store_true"); ap.add_argument("--spawn-fix", action="store_true", help="Java mixed Echo layout (cfg.spawn_fix)"); ap.add_argument("--player-nn-v2", action="store_true")
    ap.add_argument("--body2", action="store_true", help="Cfg.player_body2: 5th policy head (block / eat / strafe) + obs v3; --init may be a 4-head ppl1 npz (widened)"); ap.add_argument("--warmup", type=int, default=0, help="critic-only iterations at the start (policy gradient zeroed)")
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--lr", type=float); ap.add_argument("--kl", type=float, help="initial KL(BC||pi) coefficient"); ap.add_argument("--kl-floor", type=float)
    ap.add_argument("--ckpt", help="checkpoint path (default OUT/ck.pkl)"); ap.add_argument("--resume", action="store_true", help="resume from the checkpoint if it exists")
    ap.add_argument("--lock", choices=["auto", "on", "off"], default="auto", help="GPU.lock (priority player=low): auto = only on a GPU backend"); ap.add_argument("--lock-path"); ap.add_argument("--supervise", action="store_true", help="parent loop: wait for the GPU, run, relaunch after a pause (exit 75)")
    return ap

def supervise(argv, poll=20.):
    from jax_arena import gpu_lock
    L = gpu_lock.Lock("player", "player", next((argv[i + 1] for i, x in enumerate(argv) if x == "--lock-path"), None)); child = [sys.executable, "-m", "train.ppo_player"] + [x for x in argv if x != "--supervise"] + ["--resume"]
    while True:
        while not (L.free() and not L.higher_waiting()): L.request(); print("[player] GPU busy, waiting (request filed)", flush=True); time.sleep(poll)
        env = {k: v for k, v in os.environ.items() if not (k == 'JAX_PLATFORMS' and os.environ.get('SUPERVISOR_CPU'))}      # SUPERVISOR_CPU=1: parent runs JAX on CPU (importing jax on the GPU would hold 9 GB and make nvidia_busy() true forever); the child gets the default backend
        rc = subprocess.call(child, env=env)
        if rc != EXIT_PAUSED: return rc
        print("[player] paused for a higher-priority owner; will resume", flush=True); time.sleep(poll)

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv); a = parser().parse_args(argv)
    if a.supervise: sys.exit(supervise(argv))
    mj = json.load(open(a.cfg)); hp = dict(HP, seed=a.seed)
    if a.lr: hp["lr"] = a.lr
    if a.kl is not None: hp["klBc"] = a.kl
    if a.kl_floor is not None: hp["klFloor"] = a.kl_floor
    lock = None
    if a.lock == "on" or (a.lock == "auto" and jax.default_backend() != "cpu"):
        from jax_arena import gpu_lock
        lock = gpu_lock.Lock("player", "player", a.lock_path, pidcheck=True)
        if not lock.acquire(wait=False): print("[player] GPU not free", flush=True); sys.exit(EXIT_PAUSED)
        lock.start_heartbeat()
    env, cfg, bank = make_env(a, mj)
    try: _, _, st = run(env, cfg, bank, hp, a.worlds, a.steps, a.iters, a.out, a.init, a.echo, a.bc, a.pool, a.snap_every, a.ckpt or os.path.join(a.out, "ck.pkl"), a.resume, lock, warmup=a.warmup)
    finally:
        if lock is not None: lock.release()
    sys.exit(EXIT_PAUSED if st == "paused" else 0)

if __name__ == "__main__": main()
