"""Cfg.player_regen: Java Player.java:168 natural regen, playerRegen 1/80 hp per game tick (always fed). Default off = no regen."""
import numpy as np, jax, jax.numpy as jnp
from jax_arena import env, player as P
from jax_arena.state import Cfg
from tests.test_player import CFG, mk

def _hp(cfg, n=20):
    s = mk(cfg, echoes=[(60.5, 64., 60.5)]); s = s._replace(players=s.players._replace(hp=jnp.full_like(s.players.hp, 10.)))
    pr = P.init_policy(jax.random.PRNGKey(1)); f = jax.jit(lambda s, k: env._tick(s, cfg, pr, k))
    for i in range(n): s = f(s, jax.random.PRNGKey(i))
    return float(s.players.hp[0])

def test_default_off():
    assert Cfg().player_regen is False and _hp(CFG) == 10.

def test_regen_rate():
    cfg = CFG._replace(player_regen=True); n = 20
    assert abs(_hp(cfg, n) - (10. + n * cfg.dt / 80.)) < 1e-4
