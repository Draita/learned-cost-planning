"""Cfg.player_fix: v1 NN player _unstick sees its own stuck memory (not the fresh GRU h); do_wall never walls into the player's own cell. Default (False) is unchanged."""
import os
import numpy as np, jax, jax.numpy as jnp
from jax_arena import env, player as P, consts as C
from jax_arena.state import Cfg
from tests.test_player import CFG, mk

SNAP = os.path.join(os.path.dirname(__file__), "data", "player_fix_default.npy")

def _roll(cfg, n=60):
    s = mk(cfg, echoes=[(30.5, 64., 30.5)]); pr = P.init_policy(jax.random.PRNGKey(1))
    f = jax.jit(lambda s, k: env._tick(s, cfg, pr, k)); out = []
    for i in range(n):
        s = f(s, jax.random.PRNGKey(i)); out.append(np.concatenate([np.asarray(s.players.pos[0]), np.asarray(s.players.h[0])]))
    return np.stack(out).astype(np.float32)

def test_default_unchanged():
    assert Cfg().player_fix is False
    np.testing.assert_array_equal(_roll(CFG), np.load(SNAP))

def test_unstick_fires_with_fix():
    cfg = CFG._replace(player_fix=True); s = mk(cfg, echoes=[(30.5, 64., 30.5)])
    pos = s.players.pos[0]; h = s.players.h[0].at[0].set(pos[0]).at[1].set(pos[2]).at[2].set(5.)   # snapshot taken at tick 5 at this very spot
    s = s._replace(players=s.players._replace(h=h[None]), clock=jnp.int32(30))
    a = jnp.array([0, 0, 0, 0], jnp.int32); a2, hh = env._unstick(s, cfg, a, jnp.float32(30.), jnp.bool_(True))
    assert int(a2[2]) == 3 and float(hh[3]) == 70.          # stuck: break ahead, stuck_until = clock + 40
    # through env._tick: the stored memory must survive the act step
    pr = P.init_policy(jax.random.PRNGKey(1)); s2 = env._tick(s, cfg, pr, jax.random.PRNGKey(0))
    assert float(s2.players.h[0, 2]) in (31., 5.) and float(s2.players.h[0, 3]) in (0., 70.) and float(s2.players.h[0, 2]) > 0

def test_wall_not_into_own_cell():
    for fix in (False, True):
        cfg = CFG._replace(player_fix=fix); s = mk(cfg, echoes=[(5.5, 66., 5.5)])      # Echo directly above: kd = 0 -> wall cell = own cell
        s = s._replace(players=s.players._replace(blocks=jnp.array([8], jnp.int32)))
        s = jax.jit(P.tick, static_argnums=1)(s, cfg, jnp.array([0, 0, 2, 0], jnp.int32), None)
        w = s.world; c = np.floor(np.asarray(s.players.pos[0])).astype(int)
        from jax_arena import world as W
        solid = bool(W.solid(w, cfg, c[0], c[1], c[2]))
        if fix: assert not solid
