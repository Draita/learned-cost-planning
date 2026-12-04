"""combat2: armour formula, Echo knockback, sword sweep, Echo charges (flags default off). Reference numbers are the Java formulas (Player.hurt, Arena.blastDamage, Phys.knock) evaluated by hand."""
import math
import numpy as np, jax, jax.numpy as jnp
from jax_arena import consts as C, env, player as P, combat2 as X, blocks as B
from jax_arena.state import Cfg
from tests.test_player import CFG, mk

def java_hurt(raw, arm, tough): return raw * (1 - min(20, max(arm / 5, arm - 4 * raw / (tough + 8))) / 25)

def test_flags_default_off():
    c = Cfg()
    assert not (c.echo_kb or c.player_sweep or c.armor_mc or c.echo_blasts)

def test_armor_numbers():
    for raw, arm, tough in [(4., 8., 0.), (2., 8., 0.), (7., 20., 8.), (1., 0., 0.), (16., 20., 8.), (4., 24., 12.)]:
        c = Cfg(player_armor=arm, player_tough=tough)
        assert abs(float(X.armor(c, jnp.float32(raw))) - java_hurt(raw, arm, tough)) < 1e-5
    assert abs(java_hurt(4., 8., 0.) - 3.04) < 1e-9 and abs(java_hurt(2., 8., 0.) - 1.44) < 1e-9

def _tick(s, cfg, n=1):
    pr = P.init_policy(jax.random.PRNGKey(1)); f = jax.jit(lambda s, k: env._tick(s, cfg, pr, k))
    for i in range(n): s = f(s, jax.random.PRNGKey(i))
    return s

def _swing_state(cfg, extra=()):
    s = mk(cfg, ppos=(10.5, 64., 10.5), echoes=[(12.0, 64., 10.5)] + list(extra))
    from jax_arena import combat2
    ec = s.echoes._replace(**combat2.init(cfg, C.E))
    return s._replace(echoes=ec)

def test_hit_knocks_echo_and_cancels_windup():
    cfg = CFG._replace(echo_kb=True, kernels="jax")
    s = _swing_state(cfg); s = s._replace(echoes=s.echoes._replace(windup=s.echoes.windup.at[0].set(5)))
    s = s._replace(echoes=s.echoes._replace(kbv=jnp.zeros_like(s.echoes.kbv)))
    s1 = X.after_player(s._replace(players=s.players._replace(swung=jnp.array([True]))), cfg, jnp.int32(0))
    assert abs(float(s1.echoes.kbv[0, 0]) - .4) < 1e-6 and abs(float(s1.echoes.kbv[0, 1])) < 1e-6    # .6 * 2/3, +x (away from the player)
    assert int(s1.echoes.windup[0]) == 0
    sp = s._replace(players=s.players._replace(swung=jnp.array([True]), sprint=jnp.array([True])))
    assert abs(float(X.after_player(sp, cfg, jnp.int32(0)).echoes.kbv[0, 0]) - .8) < 1e-6              # sprint hit 1.2 * 2/3
    s0 = X.after_player(s, cfg, jnp.int32(0))                                                         # no hit, no push
    assert float(jnp.abs(s0.echoes.kbv).sum()) == 0

def test_kb_moves_echo_and_relaxes():
    cfg = CFG._replace(echo_kb=True, kernels="jax")
    s = _swing_state(cfg); s = s._replace(echoes=s.echoes._replace(kbv=s.echoes.kbv.at[0, 0].set(.4)), players=s.players._replace(pos=jnp.array([[3.5, 64., 10.5]])))   # player out of reach: no swing
    x0 = float(s.echoes.pos[0, 0]); s = _tick(s, cfg, 12)
    # sum of .4 * .546^k for the push (relaxes .454 / tick) -> ~.4 / .454 = .88 blocks (the idle Echo has no wish of its own)
    assert 0.6 < float(s.echoes.pos[0, 0]) - x0 < 0.95 and float(jnp.abs(s.echoes.kbv).max()) < .01

def test_sweep_hits_neighbours_within_one_block():
    cfg = CFG._replace(player_sweep=True, kernels="jax")
    s = _swing_state(cfg, extra=[(12.8, 64., 10.5), (14.0, 64., 10.5)])
    sw = lambda s: X.after_player(s._replace(players=s.players._replace(swung=jnp.array([True]))), cfg, jnp.int32(0))
    s1 = sw(s)
    assert float(s1.echoes.hp[1]) == 19. and float(s1.echoes.hp[2]) == 20. and float(s1.echoes.hp[0]) == 20.
    assert float(s1.metrics.taken) == 1.
    s2 = sw(s._replace(echoes=s.echoes._replace(hp=s.echoes.hp.at[1].set(1.))))
    assert not bool(s2.echoes.alive[1]) and int(s2.metrics.kills) == 1 and int(s2.metrics.echo_deaths) == 1
    s3 = sw(s._replace(players=s.players._replace(sprint=jnp.array([True]))))                          # sprint hit: no sweep
    assert float(s3.echoes.hp[1]) == 20.

def _wall_state(cfg):
    """Echo 0 at x=10.5 breaking the 3-thick stone wall cell (12, 64, 10) toward the player at x=20.5; a second Echo next to the blast, one far away."""
    s = mk(cfg, ppos=(20.5, 64., 10.5), echoes=[(10.5, 64., 10.5), (12.5, 66., 10.5), (30.5, 64., 30.5)])
    w = s.world; cells = [(x, y, z) for x in (12, 13, 14) for y in (64, 65) for z in (10,)]
    for c in cells: w = B._set(w, cfg, jnp.array(c, jnp.int32), C.STONE, jnp.array(True), False)
    ec = s.echoes._replace(**X.init(cfg, C.E), charges=jnp.full(C.E, 1, jnp.int32))
    ec = ec._replace(act_kind=ec.act_kind.at[0].set(C.K["break"]), act_tgt=ec.act_tgt.at[0].set(jnp.array([12.5, 64., 10.5])), next_decide=jnp.full(C.E, 10 ** 6, jnp.int32))
    return s._replace(world=w, echoes=ec)

def test_blast_numbers():
    assert [float(B.blast_damage(d)) for d in (0., 1., 1.9)] == [15., 6., 1.]      # floor((i^2 + i) / 2 * 14 + 1)

def test_charge_plans_fuse_then_blasts():
    cfg = CFG._replace(echo_blasts=True, kernels="jax")
    s = _wall_state(cfg)
    assert bool(X.cheaper(s.world, cfg, s.echoes.pos[0], s.players.pos[0], jnp.array([12, 64, 10], jnp.int32), jnp.int32(1)))   # 3 cells x 2 high of stone by hand >> 9 s
    s = _tick(s, cfg, 2)
    e = s.echoes
    assert int(e.charges[0]) == 0 and int(e.fuse_at[0]) >= 0 and tuple(np.asarray(e.fuse_cell[0])) == (12, 64, 10)
    assert bool(jnp.all(s.world.brk_prog == 0))                      # no hand work while charging
    f0 = int(e.fuse_at[0]); h1 = float(e.hp[1]); s = _tick(s, cfg, f0 - int(s.clock) - 1)
    assert float(s.echoes.hp[1]) == h1                                                                # fuse still running
    s = _tick(s, cfg, 3)
    from jax_arena import world as Wd
    assert not bool(Wd.solid(s.world, cfg, 12, 64, 10)) and not bool(Wd.solid(s.world, cfg, 13, 65, 10))   # within radius 1.5 of the centre (12.5, 64.5, 10.5)
    assert bool(Wd.solid(s.world, cfg, 14, 64, 10))                                                  # 2 blocks away
    assert float(s.echoes.hp[0]) == 20. and float(s.echoes.hp[2]) == 20.                              # setter and far Echo unhurt
    assert float(s.echoes.hp[1]) < h1                                                                 # neighbour at d ~ 1.4 blocks
    assert int(s.echoes.fuse_at[0]) == -1

def test_charge_refill_and_off_by_default():
    cfg = CFG._replace(echo_blasts=True, kernels="jax")
    s = _wall_state(cfg); s = _tick(s, cfg, 2)
    s = s._replace(clock=jnp.int32(cfg.blast_refill + 5), echoes=s.echoes._replace(fuse_at=jnp.full(C.E, -1, jnp.int32), act_kind=jnp.full(C.E, -1, jnp.int32)))
    s = _tick(s, cfg, 1)
    assert int(s.echoes.charges[0]) == 1

def test_armor_in_pipeline():
    """A strike through env._tick lands as armour(raw), not raw * dmg_taken."""
    cfg = CFG._replace(armor_mc=True, kernels="jax", dmg_taken=.5)
    s = mk(cfg, ppos=(10.5, 64., 10.5), echoes=[(11.5, 64., 10.5)])
    e = s.echoes._replace(windup=s.echoes.windup.at[0].set(1), act_kind=s.echoes.act_kind.at[0].set(C.K["attack"]), act_tgt=s.echoes.act_tgt.at[0].set(jnp.array([10.5, 64., 10.5])))
    s = s._replace(echoes=e, players=s.players._replace(hp=jnp.full(1, 20.)))
    s = _tick(s, cfg, 1)
    got = 20. - float(s.players.hp[0])
    assert abs(got - java_hurt(cfg.e_damage, 8., 0.)) < 1e-4, got
