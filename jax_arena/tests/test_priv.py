import numpy as np, jax, jax.numpy as jnp, types
from jax_arena import priv, env, world as Wd, consts as C
from jax_arena.state import Cfg, World
from jax_arena.perception import ECHO_EYE

def mkstate(cfg, ep, pp, alive=None, hp=None, wall=None, dead=False):
    E = ep.shape[0]; f = jnp.float32
    blocks = jnp.zeros((cfg.W, cfg.D, C.H), jnp.uint8)
    if wall is not None: blocks = blocks.at[wall].set(C.STONE)
    ec = types.SimpleNamespace(pos=jnp.asarray(ep, f), alive=jnp.ones(E, bool) if alive is None else jnp.asarray(alive),
                               hp=jnp.full(E, cfg.e_health, f) if hp is None else jnp.asarray(hp, f))
    pl = types.SimpleNamespace(pos=jnp.asarray(pp, f)[None], dead=jnp.array([dead]), sneak=jnp.array([False]))
    return types.SimpleNamespace(world=types.SimpleNamespace(opq=Wd.pack(blocks, C.OPAQUE), roof=None), echoes=ec, players=pl)

def test_shape_offset_hp_mates():
    cfg = Cfg(W=32, D=32, x0=0, z0=0)
    ep = np.array([[10, 64, 10], [12, 64, 10], [10, 64, 20], [30, 64, 30], [11, 64, 11], [10, 64, 13]], np.float32)
    st = mkstate(cfg, ep, [16, 65, 14], alive=[1, 1, 1, 1, 0, 1], hp=[20, 10, 20, 5, 20, 20])
    x = np.asarray(priv.priv(st, cfg)); assert x.shape == (C.E, priv.CX) and x.dtype == np.float32
    np.testing.assert_allclose(x[0, :4], [6, 1, 4, np.sqrt(53)], rtol=1e-5)
    assert x[0, 4] == 1 and x[0, 5] == 0 and x[0, 6] == 0 and x[1, 7] == .5
    # echo 0 mates: nearest alive others by horizontal distance: 1 (2,0), 5 (0,3), 2 (0,10), 3; echo 4 is dead -> skipped
    np.testing.assert_allclose(x[0, 8:24], [1, 2, 0, .5, 1, 0, 3, 1, 1, 0, 10, 1, 1, 20, 20, .25], rtol=1e-5)
    assert (x[0, 24:] == 0).all()

def test_los_blocked_and_dead_player():
    cfg = Cfg(W=32, D=32, x0=0, z0=0)
    ep = np.tile(np.array([[5, 64, 5]], np.float32), (C.E, 1)); ep[1] = [5, 64, 9]
    wall = (slice(5, 6), slice(7, 8), slice(0, C.H))        # a full-height column between echo 0/1's z axis... only blocks x=5,z=7
    st = mkstate(cfg, ep, [5, 64, 12], wall=(5, 7, slice(None)))
    x = np.asarray(priv.priv(st, cfg)); assert x[0, 4] == 0 and x[1, 4] == 1
    d = np.asarray(priv.priv(mkstate(cfg, ep, [5, 64, 12], dead=True), cfg)); assert (d[:, :5] == 0).all()
