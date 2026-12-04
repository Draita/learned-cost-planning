"""Cfg.dead_credit: a dead Echo keeps its earned kill share (reward_credit) and its return runs to round end (GAE term = round end only)."""
import types
import numpy as np, jax.numpy as jnp
from train import ppo
from train.rewards import fit_fast as FF
from tests.test_ppo_fixes import J, _st, _info

ON = types.SimpleNamespace(dead_credit=True)

def test_flag_off_unchanged_and_on_same_when_all_alive():
    st = _st(cum=(2., 1., 0.)); inf = _info(kill=1., dealt=(1., 0., 0.), rl=3000)
    np.testing.assert_allclose(FF.reward_credit(st, inf, None), FF.reward_credit(st, inf, ON), atol=1e-7)

def test_dead_echo_keeps_kill_share():
    # Echo2 died earlier after dealing half the round's damage; mates finish the kill
    st = _st(alive=(1, 1, 0), cum=(1., 0., 1.)); inf = _info(kill=1., dealt=(0., 0., 0.), rl=3000)
    off = np.asarray(FF.reward_credit(st, inf, None))[0]; on = np.asarray(FF.reward_credit(st, inf, ON))[0]
    assert off[2] == 0. and abs(on[2] - (.5 + .5 * 3 * .5)) < 1e-5
    np.testing.assert_allclose(on[:2], off[:2], atol=1e-7)
    # escape: dead Echo pays only the team part, no role blame
    on = np.asarray(FF.reward_credit(_st(alive=(1, 1, 0)), _info(done=True, esc=True), ON))[0]
    assert abs(on[2] + FF.K.ESC * .5) < 1e-6

def test_gae_reward_after_death_reaches_last_decision():
    T = 4; need = np.zeros((T, 1, 1), bool); need[0] = True; v = np.zeros((T, 1, 1), np.float32)
    term = np.zeros((T, 1, 1), bool); term[3] = True          # dead_credit: only the round end cuts (death at step 1 does not)
    rew = np.zeros((T, 1), np.float32); rew[1] = -1.; rew[3] = 7.
    a = float(ppo.gae(J(rew), J(need, bool), J(term, bool), J(v), J([[9.]]), .9, .95, 1.)[0, 0, 0])
    np.testing.assert_allclose(a, -.9 + .9 ** 3 * 7, atol=1e-5)
