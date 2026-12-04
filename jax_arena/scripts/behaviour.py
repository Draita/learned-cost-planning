"""Level-3 behaviour harness: run the Java-trained actor in the JAX env, report per-round metrics (mean, 95% CI), optionally vs a Java baseline.
Usage: python scripts/behaviour.py [--weights W.json] --worlds B --rounds N --maps M --seed S [--greedy] [--out f.json] [--java base.json]
Rounds: each of B worlds contributes its first ceil(N/B) finished rounds (avoids short-round bias of 'first N to finish').
--java json: {metric: {mean, ci, n}} (ci = 95% half-width; ci may also be [lo, hi]) with the names printed below."""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
if __name__ == "__main__" and "--flat" in sys.argv: from jax_arena import flat as _flat; _flat.enable()
import jax, jax.numpy as jnp
from jax_arena import env, worldgen, obs, consts as C
from jax_arena.state import Cfg

DEF_W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "build", "mappo", "install-weights.json")
# note: kill% (ttk >= 0) and death% (p_dead_t) are the SAME quantity by construction: ttk is the time the PLAYER died (env.step), so they always match (not a bug).
NAMES = ["kill%", "escape%", "round_s", "ttk_s", "breach_s", "first_detect_s", "damage_dealt", "echo_deaths", "fitness", "dealers_round", "engagers_hit", "seen2_frac", "near2_frac", "encircle", "death%", "loot%"]

def build_step(cfg, params, greedy, pparams=None):
    gs = obs.gru_size(params)
    learn = cfg.player_learn and pparams is not None      # --learn: act like the PPO trainer (percept limits, sampled heads, action held for the env step)
    if learn:
        from jax_arena import player, preal, pool as poolmod
        pparams = player.widen(pparams, player.obs_dim(cfg), cfg.player_body2); percept = jax.vmap(preal.percept, (env.SA, None, 0), out_axes=(0, env.SA)); NA = 5 if cfg.player_body2 else 4
    def one(s, k, t):
        dec, need = env.observe(s, cfg)
        ks = jax.random.split(k, C.E + 1)
        h0 = s.echoes.gru_h if gs else jnp.zeros((C.E, 0))
        lg, h1 = jax.vmap(lambda S, x, kd, cm, m, h: obs.logits(params, S, x, kd, cm, m, h))(dec.S, dec.x, dec.kind, dec.commit, dec.mask, h0)
        lg = jnp.where(dec.mask, lg, -1e9)
        ch = jnp.argmax(lg, -1) if greedy else jax.vmap(jax.random.categorical)(ks[:C.E], lg)
        if gs:
            hn = jnp.where(need[:, None], h1, h0)
            s = s._replace(echoes=s.echoes._replace(gru_h=hn))
        return env.step(s, cfg, ch, pparams, ks[C.E], dec, need, t)
    vone = jax.vmap(one, (env.SA, 0, None), out_axes=(env.SA, 0, 0))
    if not learn: return jax.jit(vone, donate_argnums=0)
    def lstep(s, k, t):
        k1, k2, k3 = jax.random.split(k[0], 3); B = k.shape[0]
        o, s = percept(s, cfg, jax.random.split(k1, B)); a, _ = poolmod.sample(poolmod.head_logits(pparams, o), k2)
        s = s._replace(players=s.players._replace(h=s.players.h.at[:, 0].set(preal.hold_h(s.players.h[:, 0], a))))
        s, r, info = vone(s, k, t); info = dict(info, p_act=a); return s, r, info
    return jax.jit(lstep, donate_argnums=0)

@jax.jit
def coop_geom(st):
    """per world after a step: (#alive Echoes within 16 blocks horizontally, circular spread 1-|mean unit vec| of their bearings)."""
    d = st.echoes.pos[..., [0, 2]] - st.players.pos[:, :1, [0, 2]]; r = jnp.linalg.norm(d, axis=-1)
    m = st.echoes.alive & (r < 16) & (r > 1e-3); n = m.sum(-1); u = jnp.where(m[..., None], d / jnp.maximum(r, 1e-3)[..., None], 0.)
    return n, 1 - jnp.linalg.norm(u.sum(1), axis=-1) / jnp.maximum(n, 1)

def stats(v, rng):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0: return dict(mean=float("nan"), ci=float("nan"), n=0)
    if len(v) == 1: return dict(mean=float(v[0]), ci=float("nan"), n=1)
    bs = rng.choice(v, (2000, len(v))).mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(mean=float(v.mean()), ci=float((hi - lo) / 2), n=int(len(v)), sd=float(v.std(ddof=1)))

def jci(d):
    c = d.get("ci", float("nan"))
    if isinstance(c, (list, tuple)): c = (c[1] - c[0]) / 2
    return float(c)

def within(a, b):
    """Welch z-test on CI half-widths (se = ci/1.96); falls back to CI overlap."""
    sa, sb = a["ci"] / 1.96, jci(b) / 1.96
    if not (np.isfinite(sa) and np.isfinite(sb)): return "n/a"
    se = math.hypot(sa, sb)
    if se == 0: return "yes" if a["mean"] == b["mean"] else "NO"
    return "yes" if abs(a["mean"] - b["mean"]) / se <= 1.96 else "NO"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEF_W); ap.add_argument("--worlds", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=64); ap.add_argument("--maps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--pparams", help="distilled player npz (player.load_params); default scripted"); ap.add_argument("--gear", choices=["plain", "iron"], default="plain", help="iron: player_damage 6, damage taken x0.48 (armor 15, vanilla formula at 4 dmg)")
    ap.add_argument("--nn2", action="store_true", help="cfg.player_nn_v2 (needs a v2 pparams)"); ap.add_argument("--route", action="store_true", help="cfg.player_route: player follows a flow-field route to nest/exit"); ap.add_argument("--spawn-fix", action="store_true", help="cfg.spawn_fix: Java mixed Echo layout"); ap.add_argument("--body2", action="store_true", help="Cfg.player_body2: Java v2 body (rule baseline with --route and a 4-head --pparams)"); ap.add_argument("--apples", type=int, default=1); ap.add_argument("--learn", action="store_true", help="Cfg.player_learn + PPO acting path (human limits, held sampled action); needed for 5-head body2 --pparams (ppl2)"); ap.add_argument("--flat", action="store_true"); ap.add_argument("--hz", type=int, choices=[10, 20], default=20); ap.add_argument("--size", type=int); ap.add_argument("--kernels", choices=["jax", "warp", "fused"], default=("jax" if __import__("os").environ.get("JAX_PLATFORMS", "") == "cpu" else "warp")); ap.add_argument("--exec-cal", action="store_true", help="Cfg.exec_cal: Echo execution timing calibrated to Java (calib.py)"); ap.add_argument("--out"); ap.add_argument("--java"); ap.add_argument("--max-steps", type=int, default=0)
    a = ap.parse_args(); t0 = time.time()
    B = a.worlds; cfg = Cfg.load(hz=a.hz, **({} if a.flat else dict(terrain="biomes")), kernels=a.kernels, flat=a.flat, exec_cal=a.exec_cal, player_route=a.route, spawn_fix=a.spawn_fix, player_nn_v2=a.nn2, player_body2=a.body2, player_apples=a.apples, **(dict(player_learn=True, player_fix=True) if a.learn else {}), **(dict(player_damage=6., dmg_taken=.48) if a.gear == "iron" else {}), **({"W": a.size, "D": a.size, "spawn_dist": min(Cfg._field_defaults["spawn_dist"], .31 * a.size)} if a.size else {})); params = obs.load_net_json(a.weights)
    bank1 = worldgen.make_bank(a.seed, a.maps, cfg)
    idx = np.arange(B) % a.maps
    bank = worldgen.take(bank1, idx)
    key = jax.random.PRNGKey(a.seed)
    st = jax.jit(jax.vmap(env.reset, (0, None, env.WA), out_axes=env.SA), static_argnums=1)(jax.random.split(key, B), cfg, bank)
    pp = None
    if a.pparams:
        from jax_arena import player; pp = player.load_params(a.pparams)
    step = build_step(cfg, params, a.greedy, pp)
    quota = -(-a.rounds // B); steps_per_round = cfg.round_ticks // cfg.decide_every + 2
    cap = a.max_steps or quota * steps_per_round + 10
    use = np.zeros(5); nuse = 0; cnt = np.zeros(B, int); ed = np.zeros(B); rows = []; cum_de = np.zeros((B, C.E)); i_n = np.zeros(B); acc = np.zeros((B, 6)); tps = C.TPS; nan = float("nan")
    for i in range(cap):
        key, k = jax.random.split(key)
        st, r, info = step(st, jax.random.split(k, B), jnp.int32(i))
        inf = jax.tree_util.tree_map(np.asarray, info)
        ed += inf["echo_death"].sum(-1); i_n += 1
        if "p_act" in inf and inf["p_act"].shape[-1] > 4: ba = inf["p_act"][:, 4]; use += [(ba == 1).mean(), (ba == 2).mean(), (ba >= 3).mean(), 0, 0]; nuse += 1
        cum_de += inf["dealt_e"]; hit = inf["dealt_win"] > 0; acc[:, 0] += hit; acc[:, 1] += hit * inf["n_dealers"]
        sn = inf["player_seen"]; acc[:, 2] += sn; acc[:, 3] += sn & (inf["n_seeing"] >= 2)
        gn, gs = map(np.asarray, coop_geom(st)); acc[:, 4] += gn >= 2; acc[:, 5] += (gn >= 2) * gs
        for b in np.nonzero(inf["done"])[0]:
            if cnt[b] < quota:
                f = lambda v: float(v) / tps if v >= 0 else nan
                rows.append([float(inf["ttk"][b] >= 0) * 100, float(inf["escaped"][b]) * 100,
                             float(inf["round_len"][b]) / tps, f(inf["ttk"][b]), f(inf["breach_t"][b]), f(inf["first_detect"][b]),
                             float(inf["dealt"][b]), ed[b], float(inf["ttk"][b] >= 0) * 100 - 10 * ed[b], float((cum_de[b] > 0).sum()),
                             acc[b, 1] / acc[b, 0] if acc[b, 0] else nan, acc[b, 3] / acc[b, 2] if acc[b, 2] else nan, acc[b, 4] / max(i_n[b], 1), acc[b, 5] / acc[b, 4] if acc[b, 4] else nan, float(inf["p_dead_t"][b]) * 100, float(inf["p_loot_t"][b]) * 100])
            cnt[b] += 1; ed[b] = 0; cum_de[b] = 0; acc[b] = 0; i_n[b] = 0
        if (cnt >= quota).all(): break
    rows = np.array(rows, float).reshape(-1, len(NAMES)); rng = np.random.default_rng(a.seed)
    res = {n: stats(rows[:, j], rng) for j, n in enumerate(NAMES)}
    dt = time.time() - t0
    if nuse: res["body_usage"] = dict(block_frac=use[0] / nuse, eat_frac=use[1] / nuse, strafe_frac=use[2] / nuse); print("body2 action usage (sampled a[4] per env step): block %.4f eat %.4f strafe %.4f" % tuple(use[:3] / nuse))
    res["_meta"] = dict(rounds=int(len(rows)), worlds=B, maps=a.maps, greedy=a.greedy, steps=i + 1, seconds=dt, weights=os.path.basename(a.weights))
    java = json.load(open(a.java)) if a.java else None
    print(f"{len(rows)} rounds, {B} worlds, {a.maps} maps, {i+1} steps, {dt:.0f}s ({'greedy' if a.greedy else 'sampled'})")
    hdr = f"{'metric':<16}{'jax mean':>10}{'+-95%':>9}{'n':>6}" + (f"{'java mean':>11}{'+-95%':>9}{'n':>6}  within CI" if java else "")
    print(hdr)
    for n in NAMES:
        s = res[n]; line = f"{n:<16}{s['mean']:>10.3f}{s['ci']:>9.3f}{s['n']:>6}"
        if java and n in java:
            j = java[n]; line += f"{j['mean']:>11.3f}{jci(j):>9.3f}{j.get('n', 0):>6}  {within(s, j)}"
        print(line)
    if a.out: json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__": main()
