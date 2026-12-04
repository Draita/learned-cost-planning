"""MAPPO PPO over the JAX arena (tools/mappo/train.py + net.py equivalent). Shared actor + centralised critic, per-Echo transitions where need[e].
  PYTHONPATH=. python -m train.ppo --worlds 1024 --steps 64 --iters N --out runs/x [--init w.json] [--bc ref.json] [--hz 10|20] [--save ck.pkl] [--resume ck.pkl]
Env contract (spec 4): reset(key,cfg,world)->State; observe(state,cfg)->(Decision[E],need[E]); step(state,cfg,choice[E],pparams,key)->(State,reward,info{done,kill,echo_death})."""
import argparse, json, os, pickle, sys, time, types
_LOCK = None
if __name__ == "__main__" and "--gpu-owner" in sys.argv:   # take build/GPU.lock BEFORE jax is imported: a waiting run must not hold a CUDA context
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from jax_arena import gpu_lock as _gl
    _o = sys.argv[sys.argv.index("--gpu-owner") + 1]; _LOCK = _gl.Lock(_o, _o, pidcheck=True); _LOCK.acquire(wait=True); _LOCK.start_heartbeat()
if __name__ == "__main__" and "--flat" in sys.argv: from jax_arena import flat as _flat; _flat.enable()   # flat grid height is an import-time constant (consts.H)
from typing import NamedTuple
import numpy as np, jax, jax.numpy as jnp, optax
from jax_arena.consts import SN, CN, XN, NK, MC, TPS
from jax_arena import priv as privmod
from train.rewards._credit import tactic_stats, tactic_summary, TACTIC_KEYS

HP = dict(gamma=.97, **{"lambda": .95}, clip=.2, lr=1e-4, epochs=4, minibatch=8192, entropy=.01, valueCoef=.5, gradClip=.5, entropyFloor=.3,
          klBc=.5, klDecay=.9, criticHidden=256, k=3, seed=1, reward="default",
          # bug-fix flags (--fixes / --fx-*), all OFF = old behaviour: credit per-Echo reward; gammaS/lamS per-second SMDP discount override (None=gamma/lambda as before);
          # trunc timeout bootstrap; vnorm PopArt value targets; vclip value clip (normalised units, 0=off); dmask death mask critic input
          credit=False, gammaS=None, lamS=None, trunc=False, vnorm=False, vclip=0., dmask=False)
FIXES = dict(credit=True, trunc=True, vnorm=True, vclip=.2, dmask=True, gammaS=.997 ** TPS, lamS=.998 ** TPS)
# gamma_tick .997 per game tick: horizon 1/(1-g)=333 ticks=16.7 s at 20 ticks/s (inside the 10-20 s target; kill events ~5-60 s away), = .942/s; lambda_tick .998 = 25 s trace
FIX_OPT = dict(lr=1e-4, minibatch=8192, warmup=20)   # optimiser side of --fixes all (explicit CLI values win)
CRIT = CN + privmod.CX    # critic input = global block + per-Echo privileged block
def crit_dim(hp, E): return CRIT + ((1 + E) if hp.get("dmask") else 0)    # dmask: + alive flag + one-hot Echo id
RW = dict(damage=.05, kill=5., echo_death=-1., escape_prevented=0., fort_breached=0., forced_out=0., time=.004)   # tools/mappo/reward_default.py
NEG = -1e9
IN = SN + 2 * XN + NK

def tlog(v): return jnp.where(jnp.isnan(v), 0., jnp.sign(v) * jnp.log1p(jnp.abs(v)))

# ---- fallback actor (same architecture as the Java Net; used when jax_arena.obs is absent) ----
def _lin(key, i, o, gain):
    return {"w": jax.nn.initializers.orthogonal(gain)(key, (o, i), jnp.float32), "b": jnp.zeros(o, jnp.float32)}
def mlp_init(key, i, h, o, last):
    k = jax.random.split(key, 3)
    return {"layers": [_lin(k[0], i, h, 2 ** .5), _lin(k[1], h, h, 2 ** .5), _lin(k[2], h, o, last)]}
def mlp(p, x):
    L = p["layers"]; x = jnp.tanh(x @ L[0]["w"].T + L[0]["b"]); x = jnp.tanh(x @ L[1]["w"].T + L[1]["b"])
    return x @ L[2]["w"].T + L[2]["b"]
def _fb_logits(p, S, x, kind, commit, mask, h):
    inp = jnp.concatenate([jnp.broadcast_to(tlog(S), (x.shape[0], SN)), tlog(x), jnp.isnan(x).astype(jnp.float32), jax.nn.one_hot(kind, NK)], 1)
    return jnp.where(mask, mlp(p, inp)[:, 0], NEG), h
def _fb_save(p, path):
    d = {"obsVersion": 1, "k": 3, "layers": [{"w": np.asarray(l["w"], np.float64).tolist(), "b": np.asarray(l["b"], np.float64).tolist()} for l in p["layers"]]}
    json.dump(d, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
def _fb_load(path):
    return {"layers": [{"w": jnp.asarray(l["w"], jnp.float32), "b": jnp.asarray(l["b"], jnp.float32)} for l in json.load(open(path))["layers"]]}

def get_net(cfg, fallback=False):
    """(init(key), logits(params,S,x,kind,commit,mask,h)->(logits,h'), save, load). obs.* when available, else the local Java-shaped MLP."""
    if not fallback:
        try:
            from jax_arena import obs
            return types.SimpleNamespace(init=lambda k: obs.init_net(k, cfg.obs_version, cfg.hidden, cfg.gru), logits=obs.logits, save=obs.save_net_json, load=obs.load_net_json)
        except ImportError: pass
    return types.SimpleNamespace(init=lambda k: mlp_init(k, IN, cfg.hidden, 1, .01), logits=_fb_logits, save=_fb_save, load=_fb_load)

# ---- rewards ----
def team_reward(st, info):
    """Team-shared outcome-only reward events per world (reward_default.py: damage, kill, echo_death + escape_prevented / fort_breached / forced_out at weight 0).
    st = state BEFORE the step, info from env.step. Optional signals missing from st/info count as 0 (forced_out: the JAX arena has no shelter)."""
    z = jnp.zeros(info["done"].shape, jnp.float32); mt = getattr(st, "metrics", None)
    dealt = info["dealt"] - mt.dealt if mt is not None and "dealt" in info else z
    kill = jnp.asarray(info["kill"]).astype(jnp.float32); ed = jnp.asarray(info["echo_death"]).astype(jnp.float32).reshape(z.shape + (-1,)).sum(-1)
    fort = ((info["breach_t"] >= 0) & (mt.breach_t < 0)).astype(jnp.float32) if mt is not None and "breach_t" in info else z
    esc = (info["done"] & ~info["escaped"].astype(bool) & (kill == 0)).astype(jnp.float32) if "escaped" in info else z
    return RW["damage"] * dealt + RW["kill"] * kill + RW["echo_death"] * ed + RW["fort_breached"] * fort + RW["escape_prevented"] * esc

def load_reward(spec, credit=False):
    """--reward: 'default' | 'legacy' | path/to/file.py with `reward(st, info, cfg) -> f32[B]` (team reward per world, broadcast to every Echo) or `-> f32[B, E]` (per-Echo reward; dead Echoes' entries are ignored by the GAE; st = state BEFORE the step, info from env.step incl. the
    cooperation signals: dealt_win, dealt_e[E], n_dealers, n_alive, n_seeing, player_seen, player_hp, dist[E], alive[E], escape_prevented, fort_breached, forced_out, kill, echo_death[E]).
    Optional module constant TIME (per-second time cost used in GAE, default RW['time']). Returns (fn or None, time_cost)."""
    if spec in ("default", "legacy"): return None, RW["time"]
    import importlib.util
    sp = importlib.util.spec_from_file_location("eureka_reward", spec); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    if credit:
        if not hasattr(m, "reward_credit"): raise ValueError(f"--credit/--fixes: {spec} has no reward_credit")
        return m.reward_credit, float(getattr(m, "TIME", RW["time"]))
    return m.reward, float(getattr(m, "TIME", RW["time"]))

def load_acc(spec, credit=False):
    """Optional per-Echo round accumulators of a reward file: `update_acc(st, info, cfg) -> f32[B, E, N]` (the new accumulator given the pre-step st.metrics.acc and this step's info) and `NACC` = N.
    The trainer stores it in State.metrics.acc after every step (zeroed when a round ends); the reward reads st.metrics.acc / calls update_acc itself. -> (fn or None, N)."""
    if spec in ("default", "legacy"): return None, 0
    import importlib.util
    sp = importlib.util.spec_from_file_location("eureka_reward_a", spec); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    if credit and hasattr(m, "update_acc_credit"): return m.update_acc_credit, int(m.NACC_CREDIT)
    return (m.update_acc, int(m.NACC)) if hasattr(m, "update_acc") else (None, 0)

def reward_consts(spec):
    """Optional module constants of a reward file: {'KL_BC': ..., 'KL_FLOOR': ...} (only those present). They override --kl-bc / --kl-floor for that run."""
    if spec in ("default", "legacy"): return {}
    import importlib.util
    sp = importlib.util.spec_from_file_location("eureka_reward_c", spec); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return {k: float(getattr(m, k)) for k in ("KL_BC", "KL_FLOOR") if hasattr(m, k)}

# ---- SMDP GAE per Echo trajectory ----
def gae(rew, need, term, v, v_last, gamma, lam, step_s=1., tc=0., bootv=None, lam_s=None):
    """rew[T,B] team event reward, or [T,B,E] per-Echo reward (round 4 difference credit), need/term[T,B,E] (term = round end or this Echo died at the step), v[T,B,E], v_last[B,E] -> adv[T,B,E].
    gamma is per SECOND, step_s the seconds per env step, tc a per-second time cost applied to each decision window (undiscounted, as in data.signals).
    A decision's window runs to that Echo's next decision: events inside it are discounted gamma^(seconds since the decision), the bootstrap by
    gamma^(window seconds); terminal steps cut the bootstrap (tools/mappo/data.py gae).
    bootv[T,B,E] (fix trunc): at a term step the bootstrap is bootv (V of that step's state, for time-limit truncations; 0 elsewhere) instead of 0. lam_s: per-second lambda, the trace decays lam_s^window
    seconds (None: one `lam` per decision as before). Steps with need False carry the window, so only decision steps are transitions."""
    g1 = gamma ** step_s
    def body(c, x):
        nv, na, ra, da = c; r, n, tm, vt, bv = x
        nv = jnp.where(tm, bv, nv); na, ra, da = (jnp.where(tm, 0., z) for z in (na, ra, da))
        R = (r if r.ndim == 2 else r[:, None]) + g1 * ra; dt = step_s + da; gd = gamma ** dt
        a = R - tc * dt + gd * nv - vt + gd * (lam if lam_s is None else lam_s ** dt) * na
        return (jnp.where(n, vt, nv), jnp.where(n, a, na), jnp.where(n, 0., R), jnp.where(n, 0., dt)), jnp.where(n, a, 0.)
    z = jnp.zeros_like(v_last)
    _, adv = jax.lax.scan(body, (v_last, z, z, z), (rew, need, term, v, jnp.zeros_like(v) if bootv is None else bootv), reverse=True)
    return adv

# ---- PopArt value normalisation (fix vnorm): critic outputs normalised value, v = out * sd + mu; vn = f32[3] (mu, sd, n updates) ----
VN0 = np.array([0., 1., 0.], np.float32)
def popart_adjust(cp, mu, sd, mu2, sd2):
    """Rescale the critic's last layer so the DENORMALISED output is unchanged when (mu, sd) -> (mu2, sd2) (Preserving Outputs Precisely, van Hasselt 2016)."""
    L = cp["layers"]; last = {"w": L[2]["w"] * (sd / sd2), "b": (L[2]["b"] * sd + mu - mu2) / sd2}
    return {"layers": [L[0], L[1], last]}
def vn_update(vn, m, sd_batch, floor=1e-3):
    """EMA of the return mean/std (rate max(.1, 1/(n+1)): the first batch sets them) -> new vn."""
    beta = jnp.maximum(.1, 1. / (vn[2] + 1.)); mu = (1 - beta) * vn[0] + beta * m
    sd = jnp.maximum((1 - beta) * jnp.where(vn[2] > 0, vn[1], sd_batch) + beta * sd_batch, floor)
    return jnp.stack([mu, sd, vn[2] + 1.])

def explained_variance(ret, val, valid):
    n = jnp.maximum(valid.sum(), 1)
    def variance(x):
        mean = (x * valid).sum() / n
        return (((x - mean) ** 2) * valid).sum()
    return 1 - variance(ret - val) / jnp.maximum(variance(ret), 1e-8)

class Traj(NamedTuple):
    S: jnp.ndarray; x: jnp.ndarray; kind: jnp.ndarray; commit: jnp.ndarray; mask: jnp.ndarray; critic: jnp.ndarray
    act: jnp.ndarray; logp: jnp.ndarray; v: jnp.ndarray; need: jnp.ndarray; term: jnp.ndarray; rew: jnp.ndarray
    kill: jnp.ndarray; done: jnp.ndarray; ed: jnp.ndarray
    tac: jnp.ndarray = None    # [T,B,len(TACTIC_KEYS)] per-step tactic indicators (train/rewards/_credit.py), None/zeros for envs without the cooperation info
    bootv: jnp.ndarray = None  # [T,B,E] pre-reset cutoff value for timeout survivors, zero at other terminals
    small: jnp.ndarray = None  # [T,B] world is a small fenced map (Cfg.small_share), for the kill_small / kill_big split

def build(env, cfg, hp, B, T, net, priv_fn=None, pdec=None):
    """Returns (reset_fn, jitted rollout, jitted update, actor optimiser, critic optimiser). hp: dict as HP."""
    E = cfg.echoes; mb = hp["minibatch"]; G = cfg.gru; priv_fn = priv_fn or privmod.priv; legacy = hp["reward"] == "legacy"; rew_fn, time_cost = load_reward(hp["reward"], hp["credit"]); acc_fn, NACC = load_acc(hp["reward"], hp["credit"])
    gam = hp["gammaS"] if hp["gammaS"] is not None else hp["gamma"]; lam_s = hp["lamS"]; vn_on = hp["vnorm"]; vclip = hp["vclip"]
    step_s = cfg.decide_every / TPS    # GAME seconds per env step: env.step covers decide_every game ticks at any cfg.hz, so gamma / time cost need no hz term
    def critic_features(st, cr):
        cr, pv = cr.astype(jnp.float32), priv_fn(st, cfg).astype(jnp.float32)
        if not hp["dmask"]: return jnp.concatenate([cr, pv], -1)
        al = st.echoes.alive.astype(jnp.float32)[..., None]    # death mask: dead Echo -> zero obs + alive flag 0 + its id, so its value is a constant it can learn
        return jnp.concatenate([cr * al, pv * al, al, jnp.broadcast_to(jnp.eye(E, dtype=jnp.float32), al.shape[:-2] + (E, E))], -1)
    crit_batch = jax.vmap(critic_features, (env.SA, 0))
    def crit_in(st, dec): return crit_batch(st, dec.critic)
    h0 = jnp.zeros((G,), jnp.float32)
    def pol(p, S, x, kind, commit, mask):  # one Echo -> masked logits [MC]
        m = mask | ((jnp.arange(MC) == 0) & ~mask.any()); return jnp.where(m, net.logits(p, S, x.astype(jnp.float32), kind, commit, m, h0)[0], NEG)
    polb = jax.vmap(pol, in_axes=(None, 0, 0, 0, 0, 0))
    cval = lambda cp, c: mlp(cp, tlog(c))[..., 0]       # critic output (normalised units under vnorm)
    cvraw = lambda cp, c, vn: cval(cp, c) * vn[1] + vn[0]   # denormalised value (vn = (mu, sd); identity (0, 1) when vnorm is off)
    q16 = lambda x: jnp.clip(x, -6e4, 6e4).astype(jnp.float16)

    def reset(key, bank):
        s = jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA)(jax.random.split(key, B), cfg, bank)
        return s if acc_fn is None else s._replace(metrics=s.metrics._replace(acc=jnp.zeros((B, E, NACC), jnp.float32)))

    def rollout(p, cp, state, key, pparams, vn):
        step = env.step
        if hp["trunc"]:
            from functools import partial
            from jax_arena.obs import critic
            def cutoff_value(s):
                cr = jnp.broadcast_to(critic(s, cfg), (E, CN))
                return cvraw(cp, critic_features(s, cr), vn)
            step = partial(step, cutoff_value=cutoff_value)
        def body(c, t):
            st, key = c; key, k1, k2 = jax.random.split(key, 3)
            if pdec is not None: st, pidx = pdec(st, pparams, jax.random.fold_in(k2, 11))    # learned-player pool (pool.py): every world's opponent acts for this step
            dec, need = jax.vmap(env.observe, (env.SA, None))(st, cfg)
            x = q16(dec.x); f = lambda a: a.reshape((B * E,) + a.shape[2:])
            lg = polb(p, f(dec.S), f(x), f(dec.kind), f(dec.commit), f(dec.mask)).reshape(B, E, MC)
            a = jnp.where(need, jax.random.categorical(k1, lg), 0)
            lp = jnp.take_along_axis(jax.nn.log_softmax(lg), a[..., None], -1)[..., 0]
            crit = crit_in(st, dec); v = cvraw(cp, crit, vn)
            st2, r, info = jax.vmap(step, (env.SA, None, 0, None, 0, 0, 0, None), out_axes=(env.SA, 0, 0))(st, cfg, a.astype(jnp.int32), None if pdec is not None else pparams, jax.random.split(k2, B), dec, need, t)
            done = info["done"].astype(bool); ed = jnp.asarray(info["echo_death"]); r = r if legacy else (rew_fn(st, info, cfg) if rew_fn else team_reward(st, info))
            ed = ed.astype(bool) if ed.ndim == 2 else jnp.zeros((B, E), bool)
            if acc_fn is not None: st2 = st2._replace(metrics=st2.metrics._replace(acc=jnp.where(done[:, None, None], 0., acc_fn(st, info, cfg)).astype(jnp.float32)))    # round accumulators (zero after a round ends)
            kill = jnp.asarray(info["kill"]).astype(jnp.float32).reshape(B, -1).sum(1)
            tac = (lambda d: jnp.stack([d[k].astype(jnp.float32) for k in TACTIC_KEYS], -1))(tactic_stats(st, info, cfg)) if (hasattr(st, "echoes") and "n_dealers" in info) else jnp.zeros((B, len(TACTIC_KEYS)), jnp.float32)
            tj = Traj(dec.S, x, dec.kind.astype(jnp.int8), dec.commit.astype(jnp.float16), dec.mask, crit, a, lp, v, need,
                      done[:, None] | (ed & (not getattr(cfg, "dead_credit", False))), r.astype(jnp.float32), kill, done, ed.sum(1).astype(jnp.float32), tac, info.get("bootv"),
                      ~jnp.isnan(st.world.tfort[..., 0]) if getattr(getattr(st, "world", None), "tfort", None) is not None else jnp.zeros_like(done))
            return (st2, key), (tj if pdec is None else (tj, (pidx, done, info["kill"])))
        (st, key), tr = jax.lax.scan(body, (state, key), jnp.arange(T))
        dec, _ = jax.vmap(env.observe, (env.SA, None))(st, cfg)
        if pdec is not None: tr, aux = tr; return st, key, tr, cvraw(cp, crit_in(st, dec), vn), aux       # aux = (pool idx[T,B], done[T,B], hunters killed the player[T,B])
        return st, key, tr, cvraw(cp, crit_in(st, dec), vn)

    def loss(ps, b, adv, ret, w, ref, klc, vn):
        p, cp = ps; ws = jnp.maximum(w.sum(), 1.); mean = lambda a: (a * w).sum() / ws
        args = (b.S, b.x, b.kind.astype(jnp.int32), b.commit.astype(jnp.float32), b.mask)
        lall = jax.nn.log_softmax(polb(p, *args)); lp = jnp.take_along_axis(lall, b.act[:, None], 1)[:, 0]
        ent = -(jnp.exp(lall) * lall).sum(1)
        if ref is not None:
            lr = jax.nn.log_softmax(jax.lax.stop_gradient(polb(ref, *args)))
            klbc = (jnp.exp(lr) * (lr - lall)).sum(1)
        else: klbc = jnp.zeros_like(ent)
        ratio = jnp.exp(lp - b.logp); cl = hp["clip"]
        pl = -mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cl, 1 + cl) * adv))
        la = pl - hp["entropy"] * mean(ent) + jnp.maximum(hp["entropyFloor"] - mean(ent), 0.) + klc * mean(klbc)
        vp = cval(cp, b.critic)
        if vclip > 0:    # PPO-style value clipping around the rollout value, in normalised units
            vold = (b.v - vn[0]) / vn[1]; vl = mean(jnp.maximum((vp - ret) ** 2, (vold + jnp.clip(vp - vold, -vclip, vclip) - ret) ** 2))
        else: vl = mean((vp - ret) ** 2)
        st = jnp.stack([mean((jnp.abs(ratio - 1) > cl).astype(jnp.float32)), mean(b.logp - lp), mean(ent), pl, vl, mean(klbc)])
        return la + hp["valueCoef"] * vl, st
    gradf = jax.value_and_grad(loss, has_aux=True)

    oa = optax.chain(optax.clip_by_global_norm(hp["gradClip"]), optax.adam(hp["lr"], eps=1e-5))
    oc = optax.chain(optax.clip_by_global_norm(hp["gradClip"]), optax.adam(hp["lr"], eps=1e-5))

    def update(p, cp, sa, sc, tr, vlast, ref, klc, key, train_actor=True, vn=jnp.asarray(VN0)):
        p_in, sa_in = p, sa
        adv, ret = gae(tr.rew, tr.need, tr.term, tr.v, vlast, gam, hp["lambda"], step_s, 0. if legacy else time_cost, tr.bootv, lam_s), None
        ret = adv + tr.v
        fl = lambda a: a.reshape((-1,) + a.shape[3:])  # [T,B,E,...] -> [N,...]
        fields = Traj(fl(tr.S), fl(tr.x), fl(tr.kind), fl(tr.commit), fl(tr.mask), fl(tr.critic), fl(tr.act), fl(tr.logp), fl(tr.v), None, None, None, None, None, None)
        valid = tr.need.reshape(-1); N = valid.shape[0]; nv = valid.sum(); nvf = jnp.maximum(nv, 1)
        advf, retf = adv.reshape(-1), ret.reshape(-1)
        am = (advf * valid).sum() / nvf; asd = jnp.sqrt((((advf - am) ** 2) * valid).sum() / nvf)
        advn = (advf - am) / (asd + 1e-8)
        if vn_on:
            rm0 = (retf * valid).sum() / nvf; rsd = jnp.sqrt((((retf - rm0) ** 2) * valid).sum() / nvf); vn2 = vn_update(vn, rm0, rsd)
            cp = popart_adjust(cp, vn[0], vn[1], vn2[0], vn2[1]); vn = vn2
        tgtf = (retf - vn[0]) / vn[1]
        nmb = (nv + mb - 1) // mb
        def epoch(c, k):
            perm = jnp.argsort(jax.random.uniform(k, (N,)) + (~valid) * 2.); perm = jnp.concatenate([perm, perm[:mb]])
            def mbody(i, c):
                p, cp, sa, sc, acc = c
                idx = jax.lax.dynamic_slice(perm, (i * mb,), (mb,))
                w = valid[idx].astype(jnp.float32) * ((i * mb + jnp.arange(mb)) < nv)
                b = jax.tree_util.tree_map(lambda a: a[idx], fields)
                (_, st), (ga, gc) = gradf((p, cp), b, advn[idx], tgtf[idx], w, ref, klc, vn)
                ua, sa = oa.update(ga, sa, p); p = optax.apply_updates(p, ua)
                uc, sc = oc.update(gc, sc, cp); cp = optax.apply_updates(cp, uc)
                return p, cp, sa, sc, acc + st * w.sum()
            return jax.lax.fori_loop(0, nmb, mbody, c), None
        (p, cp, sa, sc, acc), _ = jax.lax.scan(epoch, (p, cp, sa, sc, jnp.zeros(6)), jax.random.split(key, hp["epochs"]))
        acc = acc / (nvf * hp["epochs"])
        keep = lambda new, old: jax.tree_util.tree_map(lambda n, o: jnp.where(train_actor, n, o), new, old)   # critic warmup: actor params + optimizer state frozen
        p, sa = keep(p, p_in), keep(sa, sa_in)
        rm = (retf * valid).sum() / nvf
        ev = explained_variance(retf, tr.v.reshape(-1), valid)
        m = dict(clipfrac=acc[0], approx_kl=acc[1], entropy=acc[2], policy_loss=acc[3], value_loss=acc[4], kl_bc=acc[5], explained_var=ev, decisions=nv, ret_mean=rm, vn_mu=vn[0], vn_sd=vn[1])
        return p, cp, sa, sc, m, vn
    return reset, jax.jit(rollout), jax.jit(update), oa, oc

# ---- checkpoints: params + optimizer state as flat numpy leaf lists (pickle), structure rebuilt from a fresh init ----
def _leaves(t): return [np.asarray(x) for x in jax.tree_util.tree_leaves(t)]
def _same(t, leaves): return len(jax.tree_util.tree_leaves(t)) == len(leaves) and all(np.shape(a) == np.shape(b) for a, b in zip(jax.tree_util.tree_leaves(t), leaves))
def _unleaf(t, leaves): return jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(t), [jnp.asarray(x) for x in leaves])

def kl_coef(it, origin, klbc, decay, floor=0.):
    """KL-to-BC coefficient at iteration `it` when the decay started at `origin` (kl_relative: origin is stored in the checkpoint so a resume continues the decay)."""
    return max(floor, klbc * decay ** (it - origin))

def save_ckpt(path, p, cp, sa, sc, cfg, it, kl_origin=0, vn=None):
    d = dict(p=_leaves(p), cp=_leaves(cp), sa=_leaves(sa), sc=_leaves(sc), hz=cfg.hz, it=it, kl_origin=kl_origin, vn=None if vn is None else np.asarray(vn))
    with open(path + ".tmp", "wb") as f: pickle.dump(d, f)
    os.replace(path + ".tmp", path)

def load_ckpt(path, p, cp, sa, sc, log=print):
    """-> (p, cp, sa, sc, it, kl_origin, vn) (vn: PopArt stats, identity for older checkpoints; kl_origin 0 for checkpoints from before it was stored). Params must match the net shapes; the optimizer state is kept unless its shapes differ (then reset to the fresh init)."""
    d = pickle.load(open(path, "rb"))
    if not (_same(p, d["p"]) and _same(cp, d["cp"])): raise ValueError(f"checkpoint {path}: param shapes do not match this net")
    p, cp = _unleaf(p, d["p"]), _unleaf(cp, d["cp"])
    if _same(sa, d["sa"]) and _same(sc, d["sc"]): sa, sc = _unleaf(sa, d["sa"]), _unleaf(sc, d["sc"])
    else: log("resume: optimizer state shapes differ, optimizer reset")
    vn = jnp.asarray(d["vn"], jnp.float32) if d.get("vn") is not None else jnp.asarray(VN0)
    return p, cp, sa, sc, int(d.get("it", 0)), int(d.get("kl_origin", 0)), vn

def _migrate_csv(path, cols):
    """If the existing metrics.csv header differs from `cols` (older run without the tactic columns), rewrite it with the new header; missing cells become nan."""
    lines = open(path).read().splitlines()
    if not lines or lines[0].split(",") == cols: return
    old = lines[0].split(","); out = [",".join(cols)]
    for ln in lines[1:]:
        d = dict(zip(old, ln.split(","))); out.append(",".join(d.get(c, "nan") for c in cols))
    open(path + ".tmp", "w").write("\n".join(out) + "\n"); os.replace(path + ".tmp", path)

def run(env, cfg, bank, hp, B, T, iters, out=None, init=None, bc=None, pparams=None, log=print, net=None, state=None, priv_fn=None, resume=None, save=None, pdec=None, pctx=None, on_pool=None, kl_relative=False, kl_floor=0., kl_origin=None, critic_warmup=0, lock=None):
    """kl_relative: KL decay counted from this run's first iteration; kl_floor: min KL coef (with a ref); critic_warmup: first N iterations of this run update only the critic;
    lock: held gpu_lock.Lock (heartbeat running): on should_yield() checkpoint to `save`, release, wait to re-acquire.
    pdec/pctx/on_pool: learned-player pool (pool.py): pdec = pool.make_pdecide(cfg), pctx(it) -> its context pytree, on_pool(aux, it) gets the per-step (pool idx, done, killed)."""
    net = net or get_net(cfg)
    key = jax.random.PRNGKey(hp["seed"]); key, k0, k1, k2 = jax.random.split(key, 4)
    p = net.load(init) if init else net.init(k0)
    cp = mlp_init(k1, crit_dim(hp, cfg.echoes), hp["criticHidden"], 1, 1.)
    ref = net.load(bc) if bc else None
    reset, rollout, update, oa, oc = build(env, cfg, hp, B, T, net, priv_fn, pdec)
    sa, sc = oa.init(p), oc.init(cp)
    it0 = 0; klo = 0; vn = jnp.asarray(VN0)
    if resume: p, cp, sa, sc, it0, klo, vn = load_ckpt(resume, p, cp, sa, sc, log); key = jax.random.fold_in(key, it0)   # continue params / optimizer / kl decay, fresh rollout keys
    if resume and not (save and os.path.abspath(resume) == os.path.abspath(save)): klo = it0     # resume of ANOTHER run's checkpoint: the decay restarts here (as before); of its own (yield / crash resume): it continues
    if kl_origin is not None: klo = kl_origin     # explicit: restart / shift the KL decay (e.g. a resume from another run's checkpoint)
    state = state if state is not None else jax.jit(reset)(k2, bank)
    if out: os.makedirs(out, exist_ok=True)
    rows = []; cum = np.zeros(3)   # finished-round totals (rounds, kills, echo deaths) over all iterations: rounds are counted when they end, so no window-length bias once the carried state is warm
    for it in range(it0, it0 + iters):
        if lock is not None and lock.should_yield():
            if save: save_ckpt(save, p, cp, sa, sc, cfg, it, klo, vn)
            log(f"gpu yield at iter {it}: higher-priority owner; checkpointed, exit 75 (rerun with --resume)"); lock.release(); sys.exit(75)   # exit frees the GPU memory; the wrapper re-acquires and resumes
        key, kr, ku = jax.random.split(key, 3); t0 = time.time()
        if pdec is not None: state, _, tr, vlast, aux = rollout(p, cp, state, kr, pctx(it), vn); jax.block_until_ready(vlast); on_pool and on_pool(aux, it)
        else:
            trs = []
            for j in range(hp.get("accum", 1)):     # accum > 1: K consecutive rollouts (carried state) joined along time = one K*T batch at the memory of T
                state, _, tr, vlast = rollout(p, cp, state, jax.random.fold_in(kr, j) if j else kr, pparams, vn); trs.append(tr if hp.get("accum", 1) == 1 else jax.device_get(tr))   # park on host: GPU holds one rollout at a time
            tr = trs[0] if len(trs) == 1 else jax.device_put(jax.tree_util.tree_map(lambda *a: np.concatenate(a, 0), *trs)); del trs; jax.block_until_ready(vlast)
        t1 = time.time()
        warm = it - it0 < critic_warmup
        klc = kl_coef(it, klo if kl_relative else 0, hp["klBc"], hp["klDecay"], kl_floor) if ref is not None else 0.
        p, cp, sa, sc, m, vn = update(p, cp, sa, sc, tr, vlast, ref, jnp.float32(klc), ku, jnp.bool_(not warm), vn); m = {k: float(v) for k, v in m.items()}; t2 = time.time()
        nd = max(float(tr.done.sum()), 1.)
        kr, dr = float(tr.kill.sum()) / nd, float(tr.ed.sum()) / nd
        if tr.small is not None and bool(tr.small.any()):
            sm = tr.small; dn = tr.done.astype(jnp.float32); kl = tr.kill
            m.update(kill_small=float((kl * sm).sum()) / max(float((dn * sm).sum()), 1.), kill_big=float((kl * ~sm).sum()) / max(float((dn * ~sm).sum()), 1.), rounds_small=float((dn * sm).sum()))
        cum += [float(tr.done.sum()), float(tr.kill.sum()), float(tr.ed.sum())]; cn = max(cum[0], 1.)
        m.update(fitness_cum=100 * cum[1] / cn - 10 * cum[2] / cn, it=it, it_rel=it - it0, warmup=float(warm), rounds=float(tr.done.sum()), kill_rate=kr, deaths_per_round=dr, fitness=100 * kr - 10 * dr, ret_per_round=float(tr.rew.sum()) / nd / (tr.rew.shape[-1] if tr.rew.ndim == 3 else 1), rew_mean=float(tr.rew.mean()),
                 steps_per_s=B * T / (t2 - t0), rollout_s=t1 - t0, update_s=t2 - t1, kl_coef=klc)
        if tr.tac is not None: m.update(tactic_summary(np.asarray(tr.tac, np.float64).reshape(-1, len(TACTIC_KEYS)).sum(0), tr.tac.shape[0] * tr.tac.shape[1]))   # per-iteration tactic metrics (zeros for envs without cooperation info)
        rows.append(m); log(" ".join(f"{k}={v:.4g}" for k, v in m.items()))
        if not all(np.isfinite(v) for v in m.values()): raise FloatingPointError("non-finite metrics")
        if out:
            net.save(p, os.path.join(out, "weights.json")); net.save(p, os.path.join(out, f"weights_{it:04d}.json"))
            mp = os.path.join(out, "metrics.csv"); first = it == it0 and not (resume and os.path.exists(mp))
            if not first and os.path.exists(mp): _migrate_csv(mp, list(m))   # a resumed run from before the tactic columns: pad old rows to the new header
            with open(mp, "w" if first else "a") as f:
                if first: f.write(",".join(m) + "\n")
                f.write(",".join(str(v) for v in m.values()) + "\n")
        if save: save_ckpt(save, p, cp, sa, sc, cfg, it + 1, klo, vn)
    return p, cp, rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=1024); ap.add_argument("--maps", type=int, default=32, help="distinct bank maps shared by the worlds (the base terrain is stored once per map)"); ap.add_argument("--steps", type=int, default=64); ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", required=True); ap.add_argument("--init"); ap.add_argument("--bc", help="BC reference weights json for the KL term")
    ap.add_argument("--pparams", help="frozen player policy file (player.load_params); default scripted player")
    ap.add_argument("--cfg", default=os.path.join(os.path.dirname(__file__), "..", "..", "tools", "mappo", "mappo.json")); ap.add_argument("--reward", default="default", help="default | legacy | path/to/reward.py defining reward(st, info, cfg) -> [B] or [B, E] (see load_reward; optional KL_BC / KL_FLOOR constants)"); ap.add_argument("--seed", type=int); ap.add_argument("--lr", type=float)
    ap.add_argument("--hz", type=int, choices=[10, 20], default=20, help="sim tick rate: 20 = parity, 10 = 2 game ticks per sim tick (same game time per env step)")
    ap.add_argument("--flat", action="store_true", help="curriculum stage 1: flat low terrain, no water, break/climb kinds masked, grid 12 cells tall (weights load in full mode)")
    ap.add_argument("--omniscient", action="store_true", help="curriculum stage 1: no line of sight, Echoes always perceive the player")
    ap.add_argument("--size", type=int, help="map side W = D (default 160)")
    ap.add_argument("--kernels", choices=["jax", "warp", "fused"], default=("jax" if __import__("os").environ.get("JAX_PLATFORMS", "") == "cpu" else "warp"), help="LOS + flow-field kernels (warp: GPU only, same results)")
    ap.add_argument("--spawn-fix", action="store_true", help="Java mixed Echo layout (cfg.spawn_fix)"); ap.add_argument("--gear", choices=["plain", "iron"], default="plain", help="player gear: iron = damage 6, damage taken x0.48 (yardstick geared)")
    ap.add_argument("--player-pool", help="dir of player snapshots (pool.py): worlds face the newest (1 - poolFrac) or a PFSP-drawn older snapshot (poolFrac, mappo.json) with the held-action learned-player env (Cfg.player_learn)")
    ap.add_argument("--player-route", action="store_true", help="with --player-pool: Cfg.player_route"); ap.add_argument("--player-nn-v2", action="store_true", help="with --player-pool: Cfg.player_nn_v2 (obs v2 player nets)")
    ap.add_argument("--resume", help="checkpoint from --save: params + optimizer state (optimizer reset only if shapes differ); may change --hz"); ap.add_argument("--save", help="write a checkpoint here every iteration")
    ap.add_argument("--cfg-flags", help="comma list of bool Cfg fields to set True (validated against Cfg._fields), e.g. exec_cal,exits,crowd"); ap.add_argument("--cfg-set", help="k=v,... numeric Cfg fields")
    ap.add_argument("--kl-bc", type=float, help="override klBc"); ap.add_argument("--kl-decay", type=float, help="override klDecay"); ap.add_argument("--kl-floor", type=float, default=0., help="min KL-to-BC coef")
    ap.add_argument("--kl-relative", action="store_true", help="count KL decay from this run's first iteration (resumed runs keep the anchor)")
    ap.add_argument("--kl-origin", type=int, help="iteration the KL decay counts from (default: continue from the checkpoint when --resume is the --save file, else restart at the resume iteration)")
    ap.add_argument("--entropy", type=float, help="entropy bonus (default cfg/HP .01)"); ap.add_argument("--critic-warmup", type=int, default=None, help="first N iterations of this run update only the critic")
    ap.add_argument("--fixes", choices=["all", "opt", "algo"], help="bundle of bug-fix flags (default off = old behaviour): algo = per-Echo credit + semi-MDP per-tick gamma/lambda + timeout bootstrap + PopArt + value clip + death-mask critic; opt = lr 1e-4, minibatch 8192, critic warmup 20; all = both")
    ap.add_argument("--credit", action="store_true", help="per-Echo difference-credit reward (reward file's reward_credit)"); ap.add_argument("--gamma-tick", type=float, help="per GAME tick gamma (semi-MDP: discount .^elapsed ticks); .997 = 16.7 s horizon")
    ap.add_argument("--lambda-tick", type=float, help="per game tick lambda (trace decays lambda^elapsed ticks)"); ap.add_argument("--trunc", action="store_true", help="bootstrap V at time-limit round ends instead of terminal")
    ap.add_argument("--vnorm", action="store_true", help="PopArt value normalisation"); ap.add_argument("--vclip", type=float, default=0., help="value clip (normalised units)"); ap.add_argument("--death-mask", action="store_true", help="critic input: dead Echo zeroed + alive flag + Echo id")
    ap.add_argument("--accum", type=int, default=1, help="rollouts per update (joined along time): a bigger batch without more rollout memory");
    ap.add_argument("--minibatch", type=int, help="override minibatch"); ap.add_argument("--epochs", type=int, help="override PPO epochs")
    ap.add_argument("--gpu-owner", help="gpu_lock owner name (eureka/test/player): hold the GPU lock, yield to higher priority (needs --save)")
    a = ap.parse_args()
    mj = json.load(open(a.cfg)); hp = {**HP, **{k: v for k, v in mj.items() if k in HP}}
    if a.seed is not None: hp["seed"] = a.seed
    if a.lr: hp["lr"] = a.lr
    if a.entropy is not None: hp["entropy"] = a.entropy
    hp["reward"] = a.reward
    fx = {}
    if a.fixes in ("all", "algo"): fx.update(FIXES)
    if a.credit: fx["credit"] = True
    if a.gamma_tick: fx["gammaS"] = a.gamma_tick ** TPS
    if a.lambda_tick: fx["lamS"] = a.lambda_tick ** TPS
    if a.trunc: fx["trunc"] = True
    if a.vnorm: fx["vnorm"] = True
    if a.vclip: fx["vclip"] = a.vclip
    if a.death_mask: fx["dmask"] = True
    hp.update(fx)
    if a.fixes in ("all", "opt"):
        if not a.lr: hp["lr"] = FIX_OPT["lr"]
        if not a.minibatch: hp["minibatch"] = FIX_OPT["minibatch"]
        if a.critic_warmup is None and not a.resume: a.critic_warmup = FIX_OPT["warmup"]    # a resume must not restart the warmup (it counts from the resumed iteration)
    if a.minibatch: hp["minibatch"] = a.minibatch
    hp["accum"] = a.accum
    if a.epochs: hp["epochs"] = a.epochs
    a.critic_warmup = a.critic_warmup or 0
    if a.kl_bc is not None: hp["klBc"] = a.kl_bc
    if a.kl_decay is not None: hp["klDecay"] = a.kl_decay
    if a.gpu_owner and not a.save: ap.error("--gpu-owner requires --save")
    lock = _LOCK
    if a.gpu_owner and lock is None:   # imported (not __main__): take it here, still before any device work
        from jax_arena import gpu_lock
        lock = gpu_lock.Lock(a.gpu_owner, a.gpu_owner, pidcheck=True); lock.acquire(wait=True); lock.start_heartbeat()
    from jax_arena.state import Cfg
    from jax_arena import env, worldgen
    xo = {}
    for n in filter(None, (a.cfg_flags or "").split(",")):
        if n not in Cfg._fields: ap.error(f"--cfg-flags: unknown Cfg field {n}")
        xo[n] = True
    for kv in filter(None, (a.cfg_set or "").split(",")):
        n, v = kv.split("=", 1)
        if n not in Cfg._fields: ap.error(f"--cfg-set: unknown Cfg field {n}")
        d = Cfg._field_defaults.get(n); xo[n] = int(float(v)) if isinstance(d, int) and not isinstance(d, bool) else float(v)
    cfg = Cfg.load(**xo, hidden=mj.get("hidden", 64), hz=a.hz, kernels=a.kernels, spawn_fix=a.spawn_fix, flat=a.flat, **({"player_damage": 6., "dmg_taken": .48} if a.gear == "iron" else {}), omniscient=a.omniscient, **({"W": a.size, "D": a.size, "spawn_dist": min(Cfg._field_defaults["spawn_dist"], .31 * a.size)} if a.size else {}))
    bank = worldgen.take(worldgen.make_bank(hp["seed"], min(a.maps, a.worlds), cfg), jnp.arange(a.worlds) % min(a.maps, a.worlds))   # worlds share their map's terrain
    rc = reward_consts(a.reward)      # KL_BC / KL_FLOOR in the reward file override the command line (recorded in metrics.csv kl_coef and the first log line)
    if "KL_BC" in rc: hp["klBc"] = rc["KL_BC"]
    if rc: print(f"reward file KL constants: {rc}", flush=True)
    kw = dict(kl_relative=a.kl_relative, kl_floor=rc.get("KL_FLOOR", a.kl_floor), critic_warmup=a.critic_warmup); kw["lock"] = lock
    try: _go(a, mj, hp, env, cfg, bank, kw)
    finally:
        if lock is not None: lock.release()

def _go(a, mj, hp, env, cfg, bank, kw):
    from jax_arena.state import Cfg
    pp = None
    if a.pparams:
        from jax_arena import player; pp = player.load_params(a.pparams)
    if a.player_pool:
        from jax_arena import pool as pl
        cfg = cfg._replace(player_learn=True, player_route=a.player_route or cfg.player_route, player_nn_v2=a.player_nn_v2 or cfg.player_nn_v2); P = pl.Pool(a.player_pool); frac = float(mj.get("poolFrac", .2)); st = {}
        def pctx(it):
            if it % 10 == 0 or "c" not in st: st["c"], st["names"] = P.context(frac=frac, cfg=cfg)      # re-read the pool every 10 iterations (a player trainer may add snapshots meanwhile)
            return st["c"]
        run(env, cfg, bank, hp, a.worlds, a.steps, a.iters, a.out, a.init, a.bc, None, resume=a.resume, save=a.save, pdec=pl.make_pdecide(cfg), pctx=pctx, **kw,
            on_pool=lambda aux, it: P.update(st["names"], *aux))
        return
    run(env, cfg, bank, hp, a.worlds, a.steps, a.iters, a.out, a.init, a.bc, pp, resume=a.resume, save=a.save, **kw)

if __name__ == "__main__": main()
