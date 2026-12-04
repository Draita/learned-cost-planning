"""Cfg.player_bow: Java PlayerGoap.shoot / Tools.shoot (stand, draw bow_draw ticks at the nearest seen Echo, full-draw arrow arrow_dmg). Default off = no bow state."""
import jax, jax.numpy as jnp
from jax_arena import player as P
from jax_arena.state import Cfg
from tests.test_player import CFG, mk

BOW = CFG._replace(player_bow=True)

def _mk(cfg, echo):
    s = mk(cfg, echoes=[echo]); return s._replace(players=s.players._replace(bow=jnp.array([[cfg.bow_quiver, 0.]], jnp.float32)))

def _draw(cfg, echo, n, key=0):
    s = _mk(cfg, echo); a = jnp.array([0, 0, 0, 0], jnp.int32); f = jax.jit(lambda s, k: P.bow_tick(s, cfg, a, k))
    for i in range(n): s, a2 = f(s, jax.random.PRNGKey(key + i))
    return s, a2

def test_default_off():
    assert Cfg().player_bow is False and mk(CFG).players.bow is None

def test_hit_chance():
    p = lambda d, v=0.: float(P.arrow_hit_p(BOW, jnp.float32(d), jnp.float32(v)))
    assert p(5) > .95 and .6 < p(12) < .9 and p(24) < p(12) and p(12, .4) < p(12)

def test_draw_release_and_damage():
    n = BOW.bow_draw // BOW.dt
    s, a2 = _draw(BOW, (5.5, 64., 13.5), n - 1)        # 8 blocks, clear line: still drawing, standing still
    assert float(s.players.bow[0, 0]) == BOW.bow_quiver and int(a2[0]) == 8 and float(s.players.bow[0, 1]) == (n - 1) * BOW.dt
    sure = BOW._replace(arrow_noise=.01)                # no aim noise: the release always hits
    s, _ = _draw(sure, (5.5, 64., 13.5), n)             # release: one arrow gone, arrow_dmg on the Echo, draw restarts
    assert float(s.players.bow[0, 0]) == BOW.bow_quiver - 1 and float(s.echoes.hp[0]) == 20. - BOW.arrow_dmg and float(s.players.bow[0, 1]) == 0.

def test_no_shot_in_melee_range():
    s, a2 = _draw(BOW, (5.5, 64., 7.5), 30)             # 2 blocks < bow_min_d: no draw, sword instead
    assert float(s.players.bow[0, 0]) == BOW.bow_quiver and int(a2[0]) == 0
