"""Cfg.obs_ext / Cfg.mate_actions + obs.extend_net: zero-init extension reproduces the base net, new kinds execute, flags off = unchanged shapes."""
import sys
import numpy as np, jax, jax.numpy as jnp
import pytest
from jax_arena import consts as C, obs as O, echo_exec as X
import test_echo_exec as TE
from test_echo_exec import mk, dec

K = C.K

@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    for k, v in TE._stub_modules().items():
        monkeypatch.setitem(sys.modules, k, v)
        monkeypatch.setattr(sys.modules["jax_arena"], k.split(".")[1], v, raising=False)

def _inputs(seed=0, nx=6):
    r = np.random.default_rng(seed)
    S = jnp.asarray(r.normal(size=C.SN) * 3, jnp.float32); x = jnp.asarray(r.normal(size=(C.MC, C.XN)) * 5, jnp.float32).at[::3, 4].set(jnp.nan)
    kind = np.arange(C.MC) % C.NK; kind[-nx:] = C.NK + np.arange(nx) % C.EXT_K          # last nx candidates are the new kinds
    mask = np.ones(C.MC, bool)
    return S, x, jnp.asarray(kind, jnp.int32), jnp.asarray(r.random((C.MC, 3)), jnp.float32), jnp.asarray(mask)

def test_extend_net_reproduces_base():
    base = O.init_net(jax.random.PRNGKey(3), version=2, hidden=16)
    base = jax.tree_util.tree_map(lambda a: a + 1.5 * jax.random.normal(jax.random.PRNGKey(int(a.size)), a.shape), base)   # non-trivial weights
    ext = O.extend_net(base)
    assert O.ext_of(ext) and not O.ext_of(base) and ext["layers"][0]["w"].shape[1] == C.IN + C.COMMIT + C.EXT
    S, x, kind, cm, mask = _inputs(); h = jnp.zeros(0)
    old = mask & (kind < C.NK)
    lb, _ = O.logits(base, S, x, jnp.where(kind < C.NK, kind, 0), cm, old, h)
    # nonzero extension inputs: the zero weights must make them inert
    Sx = jnp.concatenate([S, jnp.array([1., .7, 3., -2., .5], jnp.float32)])
    le, _ = O.logits(ext, Sx, x, kind, cm, mask, h)
    np.testing.assert_allclose(np.asarray(le)[np.asarray(old)], np.asarray(lb)[np.asarray(old)], atol=1e-6)      # old candidates: identical logits
    p = jax.nn.softmax(le); assert float(p[~old].sum()) < 2e-3                                                      # new kinds: ~e^-9 each, even with big weights (their own net output is cancelled)
    assert int(jnp.argmax(le)) == int(jnp.argmax(lb))
    # S without the extension dims (obs_ext off) on an ext net: same result (zeros)
    le2, _ = O.logits(ext, S, x, kind, cm, mask, h); np.testing.assert_allclose(np.asarray(le2), np.asarray(le), atol=1e-6)

def test_ext_params_learnable_and_json(tmp_path):
    base = O.init_net(jax.random.PRNGKey(1), version=2, hidden=8); ext = O.extend_net(base, -7.)
    f = str(tmp_path / "w.json"); O.save_net_json(ext, f); l = O.load_net_json(f)
    assert O.ext_of(l) and np.allclose(np.asarray(l["kbias"]), -7.) and O.version_of(l) == 2
    S, x, kind, cm, mask = _inputs(); S = jnp.concatenate([S, jnp.ones(C.EXT_S)])
    g = jax.grad(lambda p: jax.nn.log_softmax(O.logits(p, S, x, kind, cm, mask, jnp.zeros(0))[0])[-1])(ext)
    assert float(jnp.abs(g["kbias"]).sum()) > 0 and float(jnp.abs(g["layers"][0]["w"][:, -C.EXT:]).sum()) > 0     # new candidate gets gradient into kbias and the ext columns

def test_hold_stands_toward_walks():
    cfg = TE.CFG._replace(mate_actions=True)
    s = mk([10.5, 64, 10.5], [30.5, 64, 30.5], cfg)
    pos = np.asarray(s.echoes.pos).copy(); pos[1] = [25.5, 64, 10.5]; s = s._replace(echoes=s.echoes._replace(pos=jnp.asarray(pos), alive=jnp.ones(cfg.echoes, bool)))
    step = jax.jit(lambda s: (lambda t: t._replace(clock=t.clock + cfg.dt))(X.tick(s, cfg, jax.random.PRNGKey(0))))
    h = X.start(s, cfg, 0, 0, dec("hold", [10.5, 64, 10.5]))
    for _ in range(30): h = step(h)
    assert abs(float(h.echoes.pos[0, 0]) - 10.5) < 1e-4 and int(h.echoes.act_kind[0]) == K["hold"]
    w = X.start(s, cfg, 0, 0, dec("toward_mate", [25.5, 64, 10.5]))
    for _ in range(20): w = step(w)
    assert float(w.echoes.pos[0, 0]) > 10.5 + 1.5                                           # walks (3.6 b/s)
    for _ in range(300): w = step(w)
    assert int(w.echoes.act_kind[0]) == -1 and abs(float(w.echoes.pos[0, 0]) - 25.5) <= 4.5   # ended within 4 of the mate

def test_hold_ends_when_mate_close():
    cfg = TE.CFG._replace(mate_actions=True)
    s = mk([10.5, 64, 10.5], [30.5, 64, 30.5], cfg)
    pos = np.asarray(s.echoes.pos).copy(); pos[1] = [14.5, 64, 10.5]; s = s._replace(echoes=s.echoes._replace(pos=jnp.asarray(pos), alive=jnp.ones(cfg.echoes, bool)))
    h = X.start(s, cfg, 0, 0, dec("hold", [10.5, 64, 10.5])); h = jax.jit(lambda s: X.tick(s, cfg, jax.random.PRNGKey(0)))(h)
    assert int(h.echoes.act_kind[0]) == -1                                                  # mate at 4 blocks: ends at once

def test_obs_ext_only_when_seen():
    cfg = TE.CFG._replace(obs_ext=True)
    s = mk([10.5, 64, 10.5], [20.5, 64, 10.5], cfg)
    assert np.all(np.asarray(O.obs_ext(s, cfg, 0)) == 0)                                     # never seen: nothing leaks
    ec = s.echoes._replace(seen_tick=s.echoes.seen_tick.at[0].set(0), seen_direct=s.echoes.seen_direct.at[0].set(True))
    pl = s.players._replace(vel=jnp.array([[.1, 0, .05]], jnp.float32), hp=jnp.array([10.], jnp.float32), swing_cd=jnp.array([6], jnp.int32))
    f = np.asarray(O.obs_ext(s._replace(echoes=ec, players=pl), cfg, 0))
    # player is +x of the Echo, moving +x at 2 b/s (away: closing -2) and +z at 1 b/s; hp half, cooldown half
    np.testing.assert_allclose(f, [1., .5, -2., 1., .5], atol=1e-5)
    assert np.all(np.asarray(O.obs_ext(s._replace(echoes=ec, players=pl, clock=jnp.int32(100)), cfg, 0)) == 0)   # sighting is old: zeros
