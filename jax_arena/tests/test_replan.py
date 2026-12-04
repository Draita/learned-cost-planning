"""Cfg.replan (Java HuntBrain replan cadence): 40-tick replan of running actions, new sighting / damage triggers, strikes not interrupted; default bit-identical."""
import sys, types
import pytest
import numpy as np, jax, jax.numpy as jnp
from jax_arena import consts as C, echo_exec as X, perception as P
import test_echo_exec as TE
from test_echo_exec import mk, dec
import test_perception as TP

K = C.K
C20 = TE.CFG; C10 = C20._replace(hz=10)
RP = lambda c: c._replace(replan=True)
BIGV = 10 ** 6

@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    for k, v in TE._stub_modules().items():
        monkeypatch.setitem(sys.modules, k, v)
        monkeypatch.setattr(sys.modules["jax_arena"], k.split(".")[1], v, raising=False)

def nd(s): return int(s.echoes.next_decide[0])

def test_default_identical_and_big():
    a = X.start(mk([10.5, 64, 10.5], [30.5, 64, 30.5]), C20, 0, 0, dec("move/w", [20.5, 64, 10.5]))
    b = X.start(mk([10.5, 64, 10.5], [30.5, 64, 30.5]), C20._replace(replan=False), 0, 0, dec("move/w", [20.5, 64, 10.5]))
    assert all(bool(np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))
    assert nd(a) == 2 ** 30

def test_move_needs_decision_after_40():
    for cfg in (RP(C20), RP(C10)):
        s = X.start(mk([10.5, 64, 10.5], [30.5, 64, 30.5], cfg), cfg, 0, 0, dec("move/r", [34.5, 64, 10.5]))
        assert nd(s) == X.REPLAN
        step = jax.jit(lambda s: (lambda t: t._replace(clock=t.clock + cfg.dt))(X.tick(s, cfg, jax.random.PRNGKey(0))))
        for _ in range(30 // cfg.dt): s = step(s)
        assert nd(s) > int(s.clock)                                     # 30 ticks: still running
        for _ in range(10 // cfg.dt): s = step(s)
        assert int(s.echoes.act_kind[0]) == K["move/r"] and nd(s) <= int(s.clock)   # 40 ticks: need

def test_strike_not_interrupted():
    for k in ("attack", "chase"):
        s = X.start(mk([10.5, 64, 10.5], [14.5, 64, 10.5]), RP(C20), 0, 0, dec(k, [14.5, 64, 10.5]))
        assert nd(s) == 2 ** 30

def _sense(cfg, ec, clock, hurt=None, act=None):
    ec = ec._replace(next_decide=jnp.full(C.E, BIGV, jnp.int32))
    if act is not None: ec = ec._replace(act_kind=ec.act_kind.at[0].set(K[act]))
    pl = TP.make_player([30.5, 64, 20.5])
    for i in range(24):
        r = P.sense(types.SimpleNamespace(world=TP.make_world(), echoes=ec, players=pl, clock=jnp.int32(clock)), cfg, jax.random.PRNGKey(i), jnp.zeros(C.E, bool) if hurt is None else hurt)
        if int(r.seen_tick[0]) == clock: return r
    return r

def test_new_sight_triggers():
    cfg = TP.CFG._replace(replan=True)
    ec = TP.make_echoes(TP.E0)
    r = _sense(cfg, ec, 100)                                            # seen_tick -1 -> new sighting
    assert int(r.seen_tick[0]) == 100 and int(r.next_decide[0]) == 100
    r = _sense(cfg, ec._replace(seen_tick=ec.seen_tick.at[0].set(50)), 100)    # seen 50 ticks ago: not new
    assert int(r.seen_tick[0]) == 100 and int(r.next_decide[0]) == BIGV
    r = _sense(cfg, ec._replace(seen_tick=ec.seen_tick.at[0].set(-1 + 0)), 100, act="attack")   # strike: not interrupted
    assert int(r.next_decide[0]) == BIGV
    r = _sense(TP.CFG, ec, 100)                                         # replan off: untouched
    assert int(r.next_decide[0]) == BIGV

def test_damage_triggers():
    cfg = TP.CFG._replace(replan=True); ec = TP.make_echoes(TP.E0)
    ec = ec._replace(seen_tick=ec.seen_tick.at[0].set(95))
    h = jnp.zeros(C.E, bool).at[0].set(True)
    assert int(_sense(cfg, ec, 100, h).next_decide[0]) == 100
    assert int(_sense(cfg, ec, 100, h, act="chase").next_decide[0]) == BIGV
    assert int(_sense(cfg, ec._replace(windup=ec.windup.at[0].set(3)), 100, h).next_decide[0]) == BIGV


# ---- Cfg.replan_arrive: heardUnlock / hint / stuck (default off = unchanged) ----
RA = lambda c: c._replace(replan=True, replan_arrive=True)

def test_arrive_needs_replan():
    with pytest.raises(ValueError): TP.CFG._replace(replan_arrive=True).check()
    RA(TP.CFG).check()

def _heard(cfg, ec, clock=100, act=None):
    ec = ec._replace(next_decide=jnp.full(C.E, BIGV, jnp.int32))
    if act is not None: ec = ec._replace(act_kind=ec.act_kind.at[0].set(K[act]))
    pl = TP.make_player([20.5, 64, 20.5], moving=True)       # wall between: heard, not seen
    for i in range(24):
        r = P.sense(types.SimpleNamespace(world=TP.make_world(wall_x=15), echoes=ec, players=pl, clock=jnp.int32(clock)), cfg, jax.random.PRNGKey(i), jnp.zeros(C.E, bool))
        if int(r.heard_tick[0]) == clock: return r
    return r

def test_heard_unlock_triggers():
    ec = TP.make_echoes(TP.E0)
    ec = ec._replace(seen_tick=ec.seen_tick.at[0].set(95))       # recent own clue: new_sight cannot fire
    assert int(_heard(RA(TP.CFG), ec).next_decide[0]) == 100      # first sound after quiet -> decide now
    assert int(_heard(TP.CFG._replace(replan=True), ec).next_decide[0]) == BIGV   # replan_arrive off: untouched
    assert int(_heard(RA(TP.CFG), ec, act="attack").next_decide[0]) == BIGV      # strike not interrupted
    warm = ec._replace(heard_tick=ec.heard_tick.at[0].set(90), heard_pos=ec.heard_pos.at[0].set(jnp.array([20., 64, 20.])))
    assert int(_heard(RA(TP.CFG), warm).next_decide[0]) == BIGV  # still hearing (< HEAR_QUIET): not an unlock

def test_stuck_ends_action():
    wall = (slice(20, 21), slice(5, 16))
    def run(cfg, n):
        s = mk([19.2, 64, 10.5], [60.5, 64, 10.5], cfg, wall=wall)
        s = s._replace(echoes=s.echoes._replace(stuck=jnp.zeros(C.E, jnp.int32) if cfg.replan_arrive else None))
        s = X.start(s, cfg, 0, 0, dec("move/w", [25.5, 64, 10.5]))
        one = jax.jit(lambda s: (lambda t: t._replace(clock=t.clock + 1))(X.tick(s, cfg, jax.random.PRNGKey(0))))
        for _ in range(n): s = one(s)
        return s
    s = run(RA(C20), 25)                                           # at the wall for >= 20 ticks, still before the 40-tick replan
    assert nd(s) <= int(s.clock) and int(s.echoes.stuck[0]) == 0
    s = run(RA(C20)._replace(walk_route=True), 25)                 # steers round: never stuck
    assert nd(s) > int(s.clock)
    s = run(C20._replace(replan=True), 25)
    assert nd(s) > int(s.clock)                                    # off: waits for the 40
