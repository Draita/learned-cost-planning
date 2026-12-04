"""Cfg.sight_bonus: a direct sighting after a long gap pays sb to that Echo only; recent sightings and sb = 0 pay nothing extra."""
import types, numpy as np, jax.numpy as jnp
from train.rewards import fit_fast as FF
from tests.test_ppo_fixes import _st, _info, J

def test_sight_bonus():
    st = _st(); st.clock = J([1000], jnp.int32); st.echoes.seen_tick = J([[-1, 900, 100]], jnp.int32)   # never / 100 ticks ago / 900 ticks ago
    inf = _info(); inf["seen_e"] = J([[True, True, True]], bool)
    base = np.asarray(FF.reward_credit(st, inf, None))[0]
    r = np.asarray(FF.reward_credit(st, inf, types.SimpleNamespace(sight_bonus=.02)))[0]
    np.testing.assert_allclose(r - base, [.02, 0., .02], atol=1e-7)
    inf["seen_e"] = J([[False, True, False]], bool)
    np.testing.assert_allclose(np.asarray(FF.reward_credit(st, inf, types.SimpleNamespace(sight_bonus=.02)))[0], base, atol=1e-7)
