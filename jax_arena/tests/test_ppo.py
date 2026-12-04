import json, os, pickle, tempfile, types, pytest
import numpy as np, jax, jax.numpy as jnp
from jax_arena.consts import SN, CN, XN, NK, MC
from jax_arena.state import Cfg, Decision
from train import ppo

E = 6; CFG = Cfg(hidden=16)
def f_reset(key, cfg, w): return {"t": jnp.int32(0), "key": key}
def f_observe(s, cfg):
    k = jax.random.fold_in(s["key"], s["t"])
    x = jax.random.normal(k, (E, MC, XN)); x = x.at[:, 20:, :].set(jnp.nan)
    kind = jnp.tile(jnp.arange(MC) % NK, (E, 1))
    d = Decision(jnp.zeros((E, SN)), x, kind, jnp.zeros((E, MC), jnp.int32), jnp.zeros((E, MC, 3)), jnp.tile(jnp.arange(MC) < 12, (E, 1)),
                 jnp.zeros((E, MC, 3)), jnp.ones((E, CN)))
    return d, jnp.ones(E, bool)
def f_step(s, cfg, choice, pp, key, dec=None, need=None, t=None):
    r = (choice == 3).mean(); t = s["t"] + 1   # candidate slot 3 (kind 3) always pays
    return {"t": t % 8, "key": s["key"]}, r, {"done": t % 8 == 0, "kill": jnp.float32(0), "echo_death": jnp.zeros(E, bool)}
PRIV = lambda s, cfg: jnp.zeros((E, 28))
fake = types.SimpleNamespace(reset=f_reset, observe=f_observe, step=f_step, WA=0, SA=0)   # fake state is fully batched

def gae_ref(rew, need, term, v, vl, g, l, step_s=1., tc=0.):
    """Per-Echo SMDP GAE like tools/mappo/data.py: decisions at need steps, window events discounted g^(s since decision), bootstrap g^(window s)."""
    T, B, Ee = v.shape; out = np.zeros(v.shape)
    for b in range(B):
        for e in range(Ee):
            # trajectory segments: a terminal at step t ends the window of the last decision at or before t (its events include step t)
            ds = [t for t in range(T) if need[t, b, e]]
            for i, t in enumerate(ds): pass
            adv = {}
            for i in range(len(ds) - 1, -1, -1):
                t = ds[i]
                end = next((u for u in range(t, T) if term[u, b, e]), None)           # first terminal at/after t
                nxt = ds[i + 1] if i + 1 < len(ds) else T
                last = end is not None and end < nxt
                stop = end + 1 if last else nxt                                      # window = steps t..stop-1
                R = sum(rew[j, b] * g ** ((j - t) * step_s) for j in range(t, stop)); dt = (stop - t) * step_s
                gd = g ** dt
                nv = 0. if last else (v[ds[i + 1], b, e] if i + 1 < len(ds) else vl[b, e])
                nacc = 0. if last or i + 1 >= len(ds) else adv[ds[i + 1]]
                adv[t] = R - tc * dt + gd * nv - v[t, b, e] + gd * l * nacc
                out[t, b, e] = adv[t]
    return out

def test_gae_matches_numpy():
    rng = np.random.default_rng(0); T, B, Ee = 20, 3, 4
    rew = rng.normal(size=(T, B)).astype(np.float32); need = rng.random((T, B, Ee)) < .4; term = rng.random((T, B, Ee)) < .08
    v = rng.normal(size=(T, B, Ee)).astype(np.float32); vl = rng.normal(size=(B, Ee)).astype(np.float32)
    for step_s, tc in ((1., 0.), (.5, .004), (.5, 0.)):
        a = np.asarray(ppo.gae(jnp.asarray(rew), jnp.asarray(need), jnp.asarray(term), jnp.asarray(v), jnp.asarray(vl), .97, .95, step_s, tc))
        np.testing.assert_allclose(a, gae_ref(rew, need, term, v, vl, .97, .95, step_s, tc), atol=1e-4)

def test_gae_uneven_gaps_discount():
    # decisions at steps 0 and 3 (gap 3 s), reward 1 at step 1, bootstrap value 2 after the last decision
    T = 5; rew = np.zeros((T, 1), np.float32); rew[1] = 1.; need = np.zeros((T, 1, 1), bool); need[0] = need[3] = True
    v = np.zeros((T, 1, 1), np.float32); v[3] = 1.
    a = np.asarray(ppo.gae(jnp.asarray(rew), jnp.asarray(need), jnp.zeros((T, 1, 1), bool), jnp.asarray(v), jnp.full((1, 1), 2., jnp.float32), .9, 1., 1.))
    a3 = 0 + .9 ** 2 * 2 - 1                       # window steps 3,4 -> 2 s
    a0 = .9 * 1 + .9 ** 3 * 1 - 0 + .9 ** 3 * a3   # event one second in, bootstrap three seconds on
    np.testing.assert_allclose([a[0, 0, 0], a[3, 0, 0]], [a0, a3], atol=1e-5)

def test_team_reward_events():
    st = types.SimpleNamespace(metrics=types.SimpleNamespace(dealt=jnp.array([1., 0.]), breach_t=jnp.array([-1, -1])))
    info = dict(done=jnp.array([False, True]), kill=jnp.array([0., 1.]), echo_death=jnp.array([[1, 1, 0], [0, 0, 0]], bool), dealt=jnp.array([3., 0.]),
                breach_t=jnp.array([5, -1]), escaped=jnp.array([False, False]))
    np.testing.assert_allclose(ppo.team_reward(st, info), [.05 * 2 - 2, 5.], atol=1e-6)

def test_gae_plain_all_need():
    T = 5; rew = np.arange(T, dtype=np.float32)[:, None]; v = np.zeros((T, 1, 1), np.float32)
    a = np.asarray(ppo.gae(jnp.asarray(rew), jnp.ones((T, 1, 1), bool), jnp.zeros((T, 1, 1), bool), jnp.asarray(v), jnp.zeros((1, 1)), 1., 1.))
    np.testing.assert_allclose(a[:, 0, 0], [10, 10, 9, 7, 4])  # undiscounted reward-to-go from rewards 0..4

def test_bandit_learns_and_exports():
    hp = {**ppo.HP, "minibatch": 256, "lr": 3e-3, "klBc": 0., "reward": "legacy"}
    net = ppo.get_net(CFG, fallback=True)
    with tempfile.TemporaryDirectory() as d:
        p, cp, rows = ppo.run(fake, CFG, jnp.zeros(16), hp, 16, 16, 40, out=d, net=net, log=lambda *_: None, priv_fn=PRIV)
        assert rows[-1]["rew_mean"] > .5 > rows[0]["rew_mean"], (rows[0]["rew_mean"], rows[-1]["rew_mean"])
        j = json.load(open(os.path.join(d, "weights.json")))
        assert {"layers", "obsVersion", "k"} <= set(j) and j["k"] == 3 and j["obsVersion"] == 1
        assert np.array(j["layers"][0]["w"]).shape == (16, SN + 2 * XN + NK) and np.array(j["layers"][2]["w"]).shape == (1, 16)
        assert os.path.exists(os.path.join(d, "metrics.csv"))
        net.load(os.path.join(d, "weights.json"))

def test_kl_reference_jits():
    hp = {**ppo.HP, "minibatch": 128, "reward": "legacy"}
    net = ppo.get_net(CFG, fallback=True)
    with tempfile.TemporaryDirectory() as d:
        net.save(net.init(jax.random.PRNGKey(5)), os.path.join(d, "ref.json"))
        _, _, rows = ppo.run(fake, CFG, jnp.zeros(8), hp, 8, 8, 2, bc=os.path.join(d, "ref.json"), net=net, log=lambda *_: None, priv_fn=PRIV)
        assert rows[0]["kl_bc"] >= 0 and np.isfinite(rows[1]["kl_bc"])

# ---- ppo checkpoints across hz (--resume / --save)
def test_ppo_resume_across_hz():
    hp = {**ppo.HP, "minibatch": 128, "reward": "legacy"}; net = ppo.get_net(CFG, fallback=True)
    with tempfile.TemporaryDirectory() as d:
        ck = os.path.join(d, "ck.pkl"); lg = []
        p1, cp1, _ = ppo.run(fake, CFG, jnp.zeros(8), hp, 8, 8, 2, out=os.path.join(d, "a"), net=net, log=lambda *_: None, priv_fn=PRIV, save=ck)
        cfg10 = CFG._replace(hz=10)
        p3, _, rows = ppo.run(fake, cfg10, jnp.zeros(8), hp, 8, 8, 1, out=os.path.join(d, "a"), net=net, log=lg.append, priv_fn=PRIV, resume=ck, save=ck)
        assert rows[0]["it"] == 2 and not any("reset" in str(m) for m in lg)       # optimizer kept: same shapes
        assert len(open(os.path.join(d, "a", "metrics.csv")).read().splitlines()) == 4   # header + 3 iterations, appended
        # resumed params really are the saved ones: a 0-iteration resume returns them
        p2, _, _ = ppo.run(fake, cfg10, jnp.zeros(8), hp, 8, 8, 0, net=net, log=lambda *_: None, priv_fn=PRIV, resume=ck)
        assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(jax.tree_util.tree_leaves(p2), jax.tree_util.tree_leaves(p3)))
        # shape mismatch in the optimizer state resets it; mismatched params raise
        dd = pickle.load(open(ck, "rb")); dd["sa"] = [np.zeros(3)] * len(dd["sa"]); pickle.dump(dd, open(ck, "wb"))
        lg.clear(); ppo.run(fake, cfg10, jnp.zeros(8), hp, 8, 8, 1, net=net, log=lg.append, priv_fn=PRIV, resume=ck)
        assert any("optimizer reset" in m for m in lg if isinstance(m, str))
        dd["p"] = [np.zeros(3)] * len(dd["p"]); pickle.dump(dd, open(ck, "wb"))
        with pytest.raises(ValueError): ppo.run(fake, cfg10, jnp.zeros(8), hp, 8, 8, 1, net=net, log=lambda *_: None, priv_fn=PRIV, resume=ck)

def test_critic_warmup_freezes_actor_and_kl_relative():
    hp = {**ppo.HP, "minibatch": 128, "reward": "legacy"}; net = ppo.get_net(CFG, fallback=True)
    with tempfile.TemporaryDirectory() as d:
        net.save(net.init(jax.random.PRNGKey(5)), os.path.join(d, "ref.json")); ck = os.path.join(d, "ck.pkl")
        p0 = net.init(jax.random.PRNGKey(1)); net.save(p0, os.path.join(d, "init.json"))
        p, _, rows = ppo.run(fake, CFG, jnp.zeros(8), hp, 8, 8, 2, init=os.path.join(d, "init.json"), bc=os.path.join(d, "ref.json"), net=net, log=lambda *_: None, priv_fn=PRIV,
                             critic_warmup=2, kl_relative=True, kl_floor=.01, save=ck)
        assert [r["warmup"] for r in rows] == [1., 1.] and [r["it_rel"] for r in rows] == [0, 1]
        assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(p0)))
        _, _, r2 = ppo.run(fake, CFG, jnp.zeros(8), hp, 8, 8, 1, bc=os.path.join(d, "ref.json"), net=net, log=lambda *_: None, priv_fn=PRIV, resume=ck, kl_relative=True, kl_floor=.01)
        assert r2[0]["it"] == 2 and r2[0]["it_rel"] == 0 and r2[0]["kl_coef"] == hp["klBc"] and r2[0]["warmup"] == 0.

def test_kl_relative_resume_of_own_checkpoint_continues_decay():
    hp = {**ppo.HP, "minibatch": 128, "reward": "legacy"}; net = ppo.get_net(CFG, fallback=True)
    with tempfile.TemporaryDirectory() as d:
        net.save(net.init(jax.random.PRNGKey(5)), os.path.join(d, "ref.json")); ck = os.path.join(d, "ck.pkl"); kw = dict(bc=os.path.join(d, "ref.json"), net=net, log=lambda *_: None, priv_fn=PRIV, kl_relative=True)
        _, _, r1 = ppo.run(fake, CFG, jnp.zeros(8), hp, 8, 8, 3, save=ck, **kw)
        _, _, r2 = ppo.run(fake, CFG, jnp.zeros(8), hp, 8, 8, 1, save=ck, resume=ck, **kw)       # yield / crash resume: same file
        assert r2[0]["it"] == 3 and abs(r2[0]["kl_coef"] - hp["klBc"] * hp["klDecay"] ** 3) < 1e-9 and r2[0]["kl_coef"] < r1[-1]["kl_coef"]
        _, _, r3 = ppo.run(fake, CFG, jnp.zeros(8), hp, 8, 8, 1, resume=ck, **kw)                # another run's checkpoint: decay restarts
        assert r3[0]["kl_coef"] == hp["klBc"]

# ---- round 4: per-Echo reward [B,E], KL constants in the reward file, tactic columns
def _rfile(d, name, body, consts=""):
    p = os.path.join(d, name); open(p, "w").write("import jax.numpy as jnp\n" + consts + "def reward(st, info, cfg):\n" + body + "\n"); return p

def test_gae_per_echo_equals_broadcast_and_differs_per_echo():
    rng = np.random.default_rng(1); T, B, Ee = 12, 3, 4
    rew = rng.normal(size=(T, B)).astype(np.float32); need = rng.random((T, B, Ee)) < .5; term = rng.random((T, B, Ee)) < .1
    v = rng.normal(size=(T, B, Ee)).astype(np.float32); vl = rng.normal(size=(B, Ee)).astype(np.float32); args = (jnp.asarray(need), jnp.asarray(term), jnp.asarray(v), jnp.asarray(vl), .97, .95, .5, .004)
    a = np.asarray(ppo.gae(jnp.asarray(rew), *args)); b = np.asarray(ppo.gae(jnp.asarray(np.broadcast_to(rew[:, :, None], (T, B, Ee)).copy()), *args))
    assert np.array_equal(a, b)                                # [B] path is bit-identical to the broadcast [B,E] path
    r2 = np.broadcast_to(rew[:, :, None], (T, B, Ee)).copy(); r2[:, :, 0] += 1.
    c = np.asarray(ppo.gae(jnp.asarray(r2), *args)); assert not np.allclose(c[:, :, 0], b[:, :, 0]) and np.array_equal(c[:, :, 1:], b[:, :, 1:])   # Echo 0's own reward only moves Echo 0

def test_run_per_echo_reward_matches_broadcast_and_kl_consts():
    hp0 = {**ppo.HP, "minibatch": 128}; net = ppo.get_net(CFG, fallback=True)
    with tempfile.TemporaryDirectory() as d:
        r1 = _rfile(d, "r1.py", "    return 2. * info['kill'] + .1 * (info['echo_death'].sum(-1) - 3 + 3)")
        r2 = _rfile(d, "r2.py", "    r = 2. * info['kill'] + .1 * (info['echo_death'].sum(-1) - 3 + 3)\n    return jnp.broadcast_to(r[:, None], r.shape + (6,))", "KL_BC = .07\nKL_FLOOR = .01\n")
        out = []
        for r in (r1, r2):
            out.append(ppo.run(fake, CFG, jnp.zeros(8), {**hp0, "reward": r}, 8, 8, 2, net=net, log=lambda *_: None, priv_fn=PRIV))
        assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(jax.tree_util.tree_leaves(out[0][0]), jax.tree_util.tree_leaves(out[1][0])))
        assert ppo.reward_consts(r1) == {} and ppo.reward_consts(r2) == {"KL_BC": .07, "KL_FLOOR": .01} and ppo.reward_consts("default") == {}
        assert {"t_assists_per_kill", "t_sim_engage", "t_flank_rate", "t_escape_block", "t_ambush", "t_roles", "t_mate_dist"} <= set(out[0][2][0])   # tactic columns exist (zero on the fake env)

def test_metrics_csv_header_migration():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.csv"); open(p, "w").write("a,b\n1,2\n3,4\n"); ppo._migrate_csv(p, ["a", "b", "t"]); assert open(p).read().splitlines() == ["a,b,t", "1,2,nan", "3,4,nan"]
        ppo._migrate_csv(p, ["a", "b", "t"]); assert len(open(p).read().splitlines()) == 3
