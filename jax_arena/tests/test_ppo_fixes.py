"""CPU unit tests for the train/ppo.py bug-fix flags: semi-MDP GAE, truncation bootstrap, death mask, per-Echo credit sums, PopArt invariance."""
import types
import numpy as np, jax, jax.numpy as jnp
from train import ppo
from train.rewards import fit_fast as FF

def J(a, dt=jnp.float32): return jnp.asarray(a, dt)

def test_smdp_gae_hand_computed():
    # one Echo decides at steps 0 and 2 (step_s 1 s), rewards 1@0, 2@1, none later; V0=1, V2=.5, bootstrap 3; gamma .9, lambda_s .8
    T = 4; rew = np.zeros((T, 1), np.float32); rew[0] = 1.; rew[1] = 2.
    need = np.zeros((T, 1, 1), bool); need[0] = need[2] = True; v = np.zeros((T, 1, 1), np.float32); v[0] = 1.; v[2] = .5
    a = np.asarray(ppo.gae(J(rew), J(need, bool), jnp.zeros((T, 1, 1), bool), J(v), J([[3.]]), .9, .95, 1., 0., None, .8))[:, 0, 0]
    a2 = .81 * 3 - .5                                        # window 2 s, R = 0
    a0 = (1 + .9 * 2) + .81 * .5 - 1 + .81 * (.8 ** 2) * a2    # R = r0 + g r1, window 2 s, trace decays lambda_s^2
    np.testing.assert_allclose([a[0], a[2]], [a0, a2], atol=1e-5); assert a[1] == 0 and a[3] == 0       # only decision steps are transitions

def test_truncation_bootstrap():
    T = 1; rew = J([[1.]]); need = J([[[True]]], bool); term = J([[[True]]], bool); v = J([[[2.]]]); vl = J([[0.]])
    real = float(ppo.gae(rew, need, term, v, vl, .9, 1., 1.)[0, 0, 0]); tr = float(ppo.gae(rew, need, term, v, vl, .9, 1., 1., 0., v)[0, 0, 0])
    np.testing.assert_allclose([real, tr], [1 - 2, 1 + .9 * 2 - 2], atol=1e-6)    # time-limit end keeps gamma V(s), a real end cuts it
    # rollout cutoff (no terminal): bootstraps with V(s_last), not 0
    a = float(ppo.gae(J([[0.], [0.]]), J(np.array([[[True]], [[False]]]), bool), jnp.zeros((2, 1, 1), bool), J(np.zeros((2, 1, 1))), J([[5.]]), .9, 1., 1.)[0, 0, 0])
    np.testing.assert_allclose(a, .9 ** 2 * 5, atol=1e-5)

def test_death_mask_no_reward_after_death():
    T = 4; need = np.zeros((T, 1, 1), bool); need[0] = True; term = np.zeros((T, 1, 1), bool); term[1] = True   # decides at 0, dies at step 1
    v = np.zeros((T, 1, 1), np.float32); out = []
    for late in (0., 7.):
        rew = np.zeros((T, 1), np.float32); rew[1] = -1.; rew[3] = late      # a reward long after the death (team kill, mates' deaths)
        out.append(np.asarray(ppo.gae(J(rew), J(need, bool), J(term, bool), J(v), J([[9.]]), .9, .95, 1.)))
    np.testing.assert_allclose(out[0], out[1]); assert out[0][2:].sum() == 0                  # no leak across the death, dead steps carry no advantage
    np.testing.assert_allclose(out[0][0, 0, 0], -.9, atol=1e-6)                               # own death blame (window incl. death step, discounted .9^1)

def test_explained_variance_ignores_bias_and_padding():
    assert float(ppo.explained_variance(J([1, 2, 0]), J([4, 5, 90]), J([1, 1, 0]))) == 1.

def test_rollout_timeout_uses_cutoff_state_and_survivors():
    from jax_arena import env, worldgen
    from jax_arena.state import Cfg
    cfg = Cfg.load(W=40, D=40, spawn_dist=12., round_ticks=10)
    hp = {**ppo.HP, "trunc": True}
    net = ppo.get_net(cfg)
    reset, rollout, *_ = ppo.build(env, cfg, hp, 1, 1, net)
    key = jax.random.PRNGKey(2)
    bank = worldgen.take(worldgen.make_bank(2, 1, cfg), jnp.array([0]))
    st = jax.jit(reset)(key, bank)
    st = st._replace(echoes=st.echoes._replace(hp=st.echoes.hp.at[0, 0].set(0)))
    # Critic reads only round age. Before the step and after auto-reset it predicts zero.
    cp = ppo.mlp_init(key, ppo.CRIT, 1, 1, 1.)
    for layer in cp["layers"]:
        layer["w"] = jnp.ones_like(layer["w"])
    cp["layers"][0]["w"] = jnp.zeros_like(cp["layers"][0]["w"]).at[0, 46].set(1.)
    _, _, tr, vlast = rollout(net.init(key), cp, st, key, None, jnp.asarray(ppo.VN0))
    expected = np.tanh(np.tanh(np.log1p(10 / 3000)))
    assert tr.done.item() and tr.ed.item() == 1
    np.testing.assert_allclose(tr.v, 0.)
    np.testing.assert_allclose(vlast, 0.)
    np.testing.assert_allclose(tr.bootv[0, 0], [0.] + [expected] * 5, rtol=1e-5)

def _st(E=3, alive=(1, 1, 1), cum=(0., 0., 0.)):
    return types.SimpleNamespace(echoes=types.SimpleNamespace(alive=J([alive], bool), pos=J([[[5., 0, 0], [0., 0, 5.], [-5., 0, 0]]])), players=types.SimpleNamespace(pos=jnp.zeros((1, 1, 3))),
                                 world=types.SimpleNamespace(exit=J([[20., 0, 0]]), nest=J([[0., 0, 20.]])), metrics=types.SimpleNamespace(dealt_e=J([cum]), acc=jnp.zeros((1, E, 1))))
def _info(E=3, kill=0., dealt=(0., 0., 0.), ed=(0, 0, 0), done=False, esc=False, rl=0):
    return dict(kill=J([kill]), dealt_e=J([dealt]), echo_death=J([ed], bool), done=J([done], bool), escaped=J([esc], bool), round_len=J([rl], jnp.int32), dealt_win=J([sum(dealt)]),
                p_loot_t=J([False], bool), p_dead_t=J([False], bool))

def test_per_echo_credit_sums():
    # kill step, Echo0 dealt 3/4 and Echo1 1/4 of the damage: kill part sums to E x kill term (the same total as the shared scalar), split by share
    st = _st(cum=(2., 1., 0.)); inf = _info(kill=1., dealt=(1., 0., 0.), rl=3000)         # round_len 3000 -> no speed bonus: kv = 1
    r = np.asarray(FF.reward_credit(st, inf, None))[0]; dmg = FF.K.DMG * np.array([1., 0, 0])
    np.testing.assert_allclose(r - dmg, [.5 + .5 * 3 * .75, .5 + .5 * 3 * .25, .5], atol=1e-5); np.testing.assert_allclose((r - dmg).sum(), 3 * 1., atol=1e-5)
    assert r[0] > r[1] > r[2]
    # death blame only to the Echo that died; a dead Echo (pre-step) earns nothing
    r = np.asarray(FF.reward_credit(_st(alive=(1, 1, 0)), _info(ed=(0, 1, 0), dealt=(0., 0., 5.)), None))[0]
    np.testing.assert_allclose(r, [0., -FF.K.DEATH, 0.], atol=1e-7)
    # escape step: team part for all + blame for the Echo with no role events
    st = _st(); st.metrics.acc = J([[[2.], [1.], [0.]]]); r = np.asarray(FF.reward_credit(st, _info(done=True, esc=True), None))[0]
    assert r[2] < r[1] <= r[0] < 0 and abs(r[0] + FF.K.ESC * .5) < 1e-6

def test_popart_invariance():
    k = jax.random.split(jax.random.PRNGKey(0), 2); cp = ppo.mlp_init(k[0], 10, 16, 1, 1.); x = jax.random.normal(k[1], (7, 10))
    cp["layers"][2]["b"] = cp["layers"][2]["b"] + .3
    mu, sd, mu2, sd2 = 1.5, 2., -.7, .25
    before = ppo.mlp(cp, ppo.tlog(x))[..., 0] * sd + mu; cp2 = ppo.popart_adjust(cp, mu, sd, mu2, sd2); after = ppo.mlp(cp2, ppo.tlog(x))[..., 0] * sd2 + mu2
    np.testing.assert_allclose(before, after, atol=1e-5)
    vn = ppo.vn_update(jnp.asarray(ppo.VN0), 4., 2.); np.testing.assert_allclose(vn[:2], [4., 2.], atol=1e-6)    # first batch sets the stats

def test_default_flags_off_and_gae_defaults_unchanged():
    assert ppo.HP["credit"] is False and ppo.HP["trunc"] is False and ppo.HP["vnorm"] is False and ppo.HP["dmask"] is False and ppo.HP["gammaS"] is None and ppo.HP["vclip"] == 0.
    assert ppo.crit_dim(ppo.HP, 6) == ppo.CRIT and ppo.crit_dim({**ppo.HP, "dmask": True}, 6) == ppo.CRIT + 7
