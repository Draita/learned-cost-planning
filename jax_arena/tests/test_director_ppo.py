"""train/director_ppo.py on a fake env that speaks the director info contract (CPU): shapes, finite metrics, decision windows, learning on a bandit, checkpoint resume, weights loadable."""
import os, tempfile, types
import numpy as np, jax, jax.numpy as jnp
from jax_arena import consts as C, director as D, director_nn as N
from jax_arena.state import Cfg
from train import director_ppo as DP

E = C.E; CFG = Cfg(hidden=16); GOOD = 7
def f_reset(key, cfg, w): return {"t": jnp.int32(0), "key": key, "pend": jnp.int32(-1)}
def f_hunter(s, k): return s, jnp.zeros(E, jnp.int32), None, jnp.zeros(E, bool)
def f_step(s, cfg, choice, pp, key, dec=None, need=None, t=None):
    """Every 3rd step the director fires; GOOD pays a kill on the next step, the round ends every 8 steps."""
    k = jax.random.fold_in(s["key"], s["t"]); o = jax.random.normal(k, (D.OD,)); mask = jnp.ones(D.NA, bool)
    a = D.NN_POLICY(o, mask, key); fire = s["t"] % 3 == 0; t2 = s["t"] + 1; kill = s["pend"] == GOOD
    done = t2 % 8 == 0
    s2 = {"t": t2 % 8, "key": s["key"], "pend": jnp.where(fire, a, jnp.int32(-1))}
    info = dict(done=done, kill=kill.astype(jnp.float32), echo_death=jnp.zeros(E, bool), round_len=t2 * 10, escaped=jnp.array(False), dealt_win=jnp.float32(0),
                dir_obs=o, dir_mask=mask, dir_raw=a, dir_act=a, dir_fire=fire, dir_hold=jnp.zeros(E, bool))
    return s2, jnp.float32(0), info
fake = types.SimpleNamespace(reset=f_reset, step=f_step, WA=None, SA=0)

def go(iters, tmp, **kw):
    hp = {**DP.HP, "minibatch": 64, "lr": 3e-3, "klBc": 0., "entropy": .0, **kw.pop("hp", {})}
    return DP.run(fake, CFG, None, hp, 16, 24, iters, out=tmp, hunter=f_hunter, log=lambda *_: None, **kw)

def test_shapes_and_two_iters():
    with tempfile.TemporaryDirectory() as d:
        p, cp, rows = go(2, d, save=os.path.join(d, "ck"))
        assert len(rows) == 2 and all(np.isfinite(v) for r in rows for v in r.values())
        assert rows[0]["decisions"] == 16 * 9 and 0 <= rows[0]["entropy"] <= np.log(D.NA) + 1e-3      # fires at steps 0,3,..,21 (the last step is excluded): 9 per world
        assert abs(sum(rows[0][a] for a in DP.ACTS) - 1) < 1e-4
        assert p["layers"][0]["w"].shape == (D.OD, 64) and p["layers"][-1]["w"].shape == (64, D.NA) and cp["layers"][-1]["w"].shape == (64, 1)
        q = N.load(os.path.join(d, "weights.json")); np.testing.assert_allclose(q["layers"][0]["w"], p["layers"][0]["w"], atol=1e-6)
        assert len(open(os.path.join(d, "metrics.csv")).read().splitlines()) == 3

def test_resume_continues():
    with tempfile.TemporaryDirectory() as d:
        ck = os.path.join(d, "ck"); go(2, d, save=ck)
        _, _, rows = go(3, d, save=ck, resume=ck)
        assert [r["it"] for r in rows] == [2]
        assert len(open(os.path.join(d, "metrics.csv")).read().splitlines()) == 4

def test_reward_and_window():
    info = dict(done=jnp.array([True, False]), kill=jnp.array([1., 0.]), round_len=jnp.array([1500, 100]), escaped=jnp.array([False, False]), dealt_win=jnp.array([4., 0.]), echo_death=jnp.array([[1, 0, 0, 0, 0, 0], [0] * 6], bool))
    np.testing.assert_allclose(DP.reward(info), [1 + .5 * .5 - .03, 0.], atol=1e-6)     # no damage shaping
    # kill at the step after the fire pays the firing decision, discounted one step; terminal cuts the bootstrap
    from train import ppo
    T = 4; fire = np.zeros((T, 1, 1), bool); fire[0] = True; r = np.zeros((T, 1), np.float32); r[1] = 1.
    a = np.asarray(ppo.gae(jnp.asarray(r), jnp.asarray(fire), jnp.zeros((T, 1, 1), bool), jnp.zeros((T, 1, 1)), jnp.zeros((1, 1)), .9, 1., 1.))
    np.testing.assert_allclose(a[0, 0, 0], .9, atol=1e-6)

def test_learns_bandit():
    with tempfile.TemporaryDirectory() as d:
        _, _, rows = go(40, d)
        assert rows[-1]["act%d" % GOOD] > .5 > rows[0]["act%d" % GOOD], (rows[0]["act%d" % GOOD], rows[-1]["act%d" % GOOD])
        assert rows[-1]["kill_rate"] > rows[0]["kill_rate"]
