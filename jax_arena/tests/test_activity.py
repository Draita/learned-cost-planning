"""Cfg.activity (activity.py): Selector branch order and constants of Java Activity.Selector / EchoBehaviour.update: a hurt Echo withdraws, heals while out of the hunt, returns after
the dwell and a fresh clue; only HUNT Echoes ask the policy (env.observe need); flag off leaves the state untouched."""
import numpy as np, jax, jax.numpy as jnp
from jax_arena import consts as C, activity as A, director as D
from jax_arena.state import Cfg
from test_echo_exec import mk

CFG = Cfg(W=100, D=100, x0=0, z0=0, contact_gate=True, hint_mem=True, activity=True)
PL = np.array([30.5, 64, 20.5]); f32 = jnp.float32
_upd = jax.jit(lambda s, hp0, k: A.update(s, CFG, hp0, k))

def world(clock=1000):
    s = mk([20.5, 64, 20.5], PL, CFG)
    ec = s.echoes
    ec = ec._replace(**A.fields(CFG, C.E, f32), hint_pos=jnp.full((C.E, 3), jnp.nan, f32), hint_tick=jnp.full(C.E, -1, jnp.int32),
                     seen_pos=ec.seen_pos.at[0].set(jnp.asarray(PL, f32)), seen_tick=ec.seen_tick.at[0].set(clock - 5))
    return s._replace(echoes=ec, clock=jnp.int32(clock))

def run(s, n, key=0, hit_at=None, hp_hit=5., fresh=False):
    """n ticks of the Selector; a blow of hp_hit at tick hit_at; fresh = a sighting every tick (the player stays in view)."""
    modes = []
    for i in range(n):
        ec = s.echoes; hp0 = ec.hp
        if hit_at is not None and i == hit_at: ec = ec._replace(hp=ec.hp.at[0].set(hp_hit))
        if fresh: ec = ec._replace(seen_tick=ec.seen_tick.at[0].set(s.clock))
        s = _upd(s._replace(echoes=ec), hp0, jax.random.PRNGKey(key + i))
        modes.append(int(s.echoes.act_mode[0])); s = s._replace(clock=s.clock + 1)
    return s, modes

def test_constants_match_java():
    assert (A.DWELL, A.CONTACT, A.SAFE, A.REGEN, A.CHASE_MAX, A.JUDGE) == (200, 1200, 200, 1200, 128., 3)

def test_known_clue_starts_the_hunt():
    s, m = run(world(), 800, fresh=True)
    assert m[-1] == A.HUNT and bool(s.echoes.approved[0])

def test_hurt_echo_withdraws_heals_and_returns():
    s, m = run(world(), 600, fresh=True); assert m[-1] == A.HUNT
    s, m = run(s, 1, hit_at=0)                                    # blow: 20 -> 5 hp (.25 < hurt .45): break off at once, even before the dwell
    assert m == [A.WITHDRAW] and int(s.echoes.act_kind[0]) == -1 and int(s.echoes.next_decide[0]) <= int(s.clock), "ends the running action, re-decides at once"
    s, m = run(s, 2000, key=777)                                  # nobody in sight any more
    mm = np.array(m); assert (mm[:150] == A.WITHDRAW).all(), "withdraws until safe (no clue for SAFE ticks) and past the dwell"
    assert A.RECOVER in mm, "recovers until healed"
    assert float(s.echoes.hp[0]) > .9 * 20, "heals out of the hunt"
    assert mm[-1] == A.EXPLORE and not bool(s.echoes.approved[0])
    s = s._replace(echoes=s.echoes._replace(hint_tick=s.echoes.hint_tick.at[0].set(s.clock)))        # a fresh director hint: a chance to hunt is taken at once
    s, m = run(s, 400, key=5, fresh=True); assert m[-1] == A.HUNT

def test_support_lowers_the_break_off_threshold():
    s = world(); ec = s.echoes
    pos = np.asarray(ec.pos).copy(); pos[1:3] = pos[0] + [3, 0, 0]
    ec = ec._replace(pos=jnp.asarray(pos), alive=jnp.arange(C.E) < 3, act_mode=jnp.array([A.HUNT, A.HUNT, A.HUNT] + [0] * (C.E - 3), jnp.int32),
                     act_since=jnp.full(C.E, -1000, jnp.int32), approved=jnp.ones(C.E, bool))
    s = s._replace(echoes=ec)
    h = ec.hp; ec2 = ec._replace(hp=h.at[0].set(.3 * 20))
    s2 = _upd(s._replace(echoes=ec2), h, jax.random.PRNGKey(0)); assert int(s2.echoes.act_mode[0]) == A.HUNT, ".3 stays above .45 - .30 = .15 with two hunting kin near"
    alone = s._replace(echoes=ec2._replace(alive=jnp.arange(C.E) < 1))
    s3 = _upd(alone, h, jax.random.PRNGKey(0)); assert int(s3.echoes.act_mode[0]) == A.WITHDRAW, ".3 < .45 alone"

def test_chase_max_gives_up():
    s = world(); far = np.asarray(s.echoes.pos).copy(); far[0] = [20.5 + 130, 64, 20.5]
    s = s._replace(echoes=s.echoes._replace(pos=jnp.asarray(far), act_mode=s.echoes.act_mode.at[0].set(A.HUNT), approved=s.echoes.approved.at[0].set(True), act_since=jnp.full(C.E, -1000, jnp.int32)))
    s2 = _upd(s, s.echoes.hp, jax.random.PRNGKey(0))
    assert int(s2.echoes.act_mode[0]) == A.EXPLORE and int(s2.echoes.gave_up[0]) == int(s.clock) and not bool(A.known(s2.echoes, s2.clock, CFG)[0])

def test_outmatched_vetoes_a_new_hunt():
    s = world(); s = s._replace(metrics=s.metrics._replace(echo_deaths=jnp.int32(3)))      # 3 fallen, alone (< 3 kin)
    s, m = run(s, 800, fresh=True)
    assert A.HUNT not in m and not bool(s.echoes.approved[0])

def test_only_hunters_are_asked_and_director_skips_withdrawing():
    CD = CFG._replace(director=True)
    s = world()._replace(dir=D.init(CD))
    s = s._replace(dir=s.dir._replace(on=jnp.array(True), part=jnp.ones(C.E, bool)))
    assert bool(D.hold(s)[0])
    s = s._replace(echoes=s.echoes._replace(act_mode=s.echoes.act_mode.at[0].set(A.WITHDRAW)))
    assert not bool(D.hold(s)[0]), "a withdrawing Echo is not on a job"

def test_flag_off_state_untouched():
    s = mk([20.5, 64, 20.5], PL, Cfg(W=100, D=100, x0=0, z0=0))
    assert s.echoes.act_mode is None and Cfg().activity is False
    assert not bool(D.hold(s._replace(dir=D.init(Cfg(director=True)))).any())
