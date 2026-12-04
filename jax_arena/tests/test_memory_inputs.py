"""memory.py: Cfg.echo_memory / exact_inputs / pressure_caps unit tests on synthetic States (update + apply), flag-off identity, jit/vmap smoke."""
import numpy as np, jax, jax.numpy as jnp
from typing import NamedTuple
from jax_arena import consts as C, memory as M
from jax_arena.state import Cfg
from test_echo_exec import mk

ALL = dict(echo_memory=True, exact_inputs=True, pressure_caps=True, contact_gate=True)
CFG = Cfg(W=100, D=100, x0=0, z0=0, **ALL)
E = C.E
EYE, LOOK = jnp.array([20.5, 65.6, 50.5]), jnp.array([-1., 0, 0])

class Ctx(NamedTuple):
    side_deaths: object; habit: object; stall: object; pack: object; chase_held: object; may_strike: object; hunt_on: object; hunt: object

def ctx0(): return Ctx(jnp.zeros(3), jnp.full(4, jnp.nan), 0., 0., 0., 0., jnp.array(True), jnp.zeros(5))

def ap(s, e=0, cfg=CFG, intr=0., dpm=8.):
    return M.apply(ctx0(), s, cfg, e, jnp.array(True), s.echoes.seen_pos[e], s.echoes.pos[e], jnp.float32(20.), jnp.array(True), intr, dpm, EYE, LOOK)

def world(cfg=CFG, clock=1000, seen=True):
    s = mk([10.5, 64, 50.5], [20.5, 64, 50.5], cfg)
    pos = np.zeros((E, 3), np.float32); pos[:, 0] = 10.5 + np.arange(E); pos[:, 1] = 64; pos[:, 2] = 50.5
    sp = np.full((E, 3), np.nan, np.float32); st = np.full(E, -1, np.int32); sl = np.full((E, 3), np.nan, np.float32)
    if seen: sp[:] = [20.5, 64, 50.5]; st[:] = clock - 5; sl[:] = [-1, 0, 0]
    ec = s.echoes._replace(pos=jnp.asarray(pos), alive=jnp.ones(E, bool), seen_pos=jnp.asarray(sp), seen_tick=jnp.asarray(st),
                           seen_look=jnp.asarray(sl), seen_direct=jnp.asarray(st >= 0), mate_known=jnp.asarray(~np.eye(E, dtype=bool)),
                           heard_tick=jnp.full(E, -1, jnp.int32))
    return s._replace(echoes=ec, clock=jnp.int32(clock), mem=M.init(cfg, jax.random.PRNGKey(1)))

def step(s, cfg=CFG, **ch):
    """pre = s; post = s one decide step later with the given changes (echoes=..., players=..., metrics=...)."""
    post = s._replace(clock=s.clock + cfg.decide_every, **ch)
    return M.update(s, post, cfg, jnp.ones(E, bool))

def kill_echo(s, i):
    al = np.asarray(s.echoes.alive).copy(); al[i] = False
    return dict(echoes=s.echoes._replace(alive=jnp.asarray(al)))

def test_flags_off_no_mem():
    c = Cfg(W=100, D=100, x0=0, z0=0)
    assert not M.on(c) and mk([1, 64, 1], [5, 64, 5], c).mem is None

def test_death_side_and_kill_clears():
    s = world()
    s = s._replace(echoes=s.echoes._replace(act_kind=jnp.full(E, C.K["attack"], jnp.int32)))
    s = step(s)                                                  # latches the strike side
    s = step(s, **kill_echo(s, 2))
    assert int(s.mem.sd.sum()) == 1
    assert float(ap(s).side_deaths.sum()) == 1
    s2 = s._replace(mem=s.mem._replace(hurt=jnp.float32(8.)))
    assert float(ap(s2).side_deaths.sum()) == 0, "8 hurt cancels a death"
    s3 = step(s, players=s.players._replace(dead=jnp.array([True])))
    assert int(s3.mem.sd.sum()) == 0 and float(s3.mem.hurt) == 0

def test_deaths_capped_at_two():
    s = world(); s = s._replace(mem=s.mem._replace(sd=jnp.array([5, 0, 0], jnp.int32)))
    assert float(ap(s).side_deaths[0]) == 2

def test_habit_ewma_and_hurt():
    s = step(world())
    h = np.asarray(s.mem.habit); assert np.isfinite(h[:, :3]).all() and (h[:, 3] == 0).all()
    s2 = s._replace(clock=s.clock + 40)
    s2 = M.update(s2, s2._replace(echoes=s2.echoes._replace(hp=s2.echoes.hp.at[1].add(-3.)), clock=s2.clock + CFG.decide_every), CFG, jnp.ones(E, bool))
    assert abs(float(s2.mem.habit[1, 3]) - .2) < 1e-6 and float(s2.mem.habit[0, 3]) == 0

def test_stall_from_last_hit():
    s = step(world())                                            # hunt_start set
    s = s._replace(clock=s.clock + 200)
    s = step(s, metrics=s.metrics._replace(dealt=s.metrics.dealt + 2.))
    s = s._replace(clock=s.clock + 100)
    c = ap(s, intr=10.)
    assert 4.5 < float(c.stall) < 6.5, c.stall

def test_chase_claim_holder():
    s = world()
    pos = np.asarray(s.echoes.pos).copy(); pos[3] = [19.5, 64, 50.5]
    s = s._replace(echoes=s.echoes._replace(pos=jnp.asarray(pos)))
    s = step(s)
    s = s._replace(mem=s.mem._replace(claim_until=jnp.full(E, 5000, jnp.int32), claim_cost=jnp.asarray(np.where(np.arange(E) == 3, 1., 9.), jnp.float32)))
    ch = [float(ap(s, e).chase_held) for e in range(E)]
    assert ch[3] == 0 and all(c == 1 for i, c in enumerate(ch) if i != 3)

def test_may_strike_hesitate_then_attacked():
    s = world()
    s = s._replace(mem=s.mem._replace(cleared=jnp.ones(E, bool), near_since=jnp.full(E, 990, jnp.int32), brave=jnp.full(E, .15)))
    assert float(ap(s, dpm=30.).may_strike) == 0, "alone, fresh near: hesitate"
    old = s._replace(mem=s.mem._replace(near_since=jnp.zeros(E, jnp.int32)))
    assert float(ap(old, dpm=30.).may_strike) == 1, "waited long: strikes"
    hit = s._replace(mem=s.mem._replace(hurt_t=jnp.full(E, 900, jnp.int32)))
    assert float(ap(hit, dpm=30.).may_strike) == 1, "attacked: provoked"

def test_pressure_caps_territory():
    far = Cfg(W=100, D=100, x0=0, z0=0, territory=10., **ALL)
    near = Cfg(W=100, D=100, x0=0, z0=0, territory=1000., **ALL)
    nf = int(step(world(far), far).mem.hunters.sum()); nn = int(step(world(near), near).mem.hunters.sum())
    assert nn == E and nf < E, (nf, nn)

def test_jit_vmap_smoke():
    s2 = jax.jit(lambda s: step(s))(world()); assert s2.mem.sd.shape == (3,)
    cx = jax.jit(jax.vmap(lambda e: ap(s2, e)))(jnp.arange(E))
    assert cx.may_strike.shape == (E,) and np.isfinite(np.asarray(cx.stall)).all()
