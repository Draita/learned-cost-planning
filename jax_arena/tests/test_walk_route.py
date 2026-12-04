"""Cfg.walk_route (echo_exec.avoid): walking Echoes steer round walls instead of pushing straight into them; default off = unchanged."""
import jax, jax.numpy as jnp
from jax_arena import echo_exec as X, world as W
from test_echo_exec import mk, dec, stubs, CFG, f32     # noqa: F401  (stubs: autouse fixture)

WALL = (slice(20, 21), slice(5, 16))      # x = 20, z 5..15, 4 high: the straight line from (17.5, 10.5) to (25.5, 10.5) hits it

def _run(cfg, n, kind="move/w"):
    s = X.start(mk([17.5, 64, 10.5], [60.5, 64, 10.5], cfg=cfg, wall=WALL), cfg, 0, 0, dec(kind, [25.5, 64, 10.5]))
    one = jax.jit(lambda s: (lambda t: t._replace(clock=t.clock + 1))(X.tick(s, cfg, jax.random.PRNGKey(0))))
    for _ in range(n): s = one(s)
    return s

def test_default_off_stays_at_wall():
    s = _run(CFG, 200)
    assert float(s.echoes.pos[0, 0]) < 20.0                      # pushed into the wall, never gets through
    assert not CFG.walk_route

def test_walk_route_goes_round_wall():
    cfg = CFG._replace(walk_route=True)
    s = _run(cfg, 400)
    assert float(s.echoes.pos[0, 0]) > 23.5                      # past the wall (target 25.5: the step ends within .8)
    assert abs(float(s.echoes.pos[0, 1]) - 64) < 1e-3

def test_walk_route_run_kind_too():
    s = _run(CFG._replace(walk_route=True), 250, "move/r")
    assert float(s.echoes.pos[0, 0]) > 23.5

def test_avoid_straight_when_free():
    s = mk([5.5, 64, 5.5], [30.5, 64, 30.5], wall=WALL)
    want = f32(1., 0., 0.)
    d = X.avoid(s.world, CFG, s.echoes.pos[0], want, jnp.zeros(3), 0)
    assert jnp.allclose(d, want, atol=1e-6)                      # nothing in the way: the exact wanted heading
    d = X.avoid(s.world, CFG, f32(19.4, 64, 10.5), want, jnp.zeros(3), 0)
    assert abs(float(d[0])) < .8 and abs(float(d[2])) > .6      # wall ahead: sideways heading (never into it)
