"""Tick-rate option (Cfg.hz 20 = Java parity, 10 = dt 2 game ticks per sim tick): validation, gross 10 vs 20 Hz agreement, no tunnelling,
timer scaling. The clock stays in game ticks, so one game second = 20 clock ticks at either rate."""
import os, sys, tempfile
import numpy as np, pytest, jax, jax.numpy as jnp
from jax_arena import consts as C, echo_exec as X, world as Wd, player as P
from jax_arena.state import Cfg
import test_echo_exec as TE, test_player as TP
from test_echo_exec import mk as emk, dec

K = C.K
C20 = TE.CFG; C10 = C20._replace(hz=10)

@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    for k, v in TE._stub_modules().items():
        monkeypatch.setitem(sys.modules, k, v)
        monkeypatch.setattr(sys.modules["jax_arena"], k.split(".")[1], v, raising=False)

_etick = jax.jit(lambda s, cfg: (lambda t: t._replace(clock=t.clock + cfg.dt))(X.tick(s, cfg, jax.random.PRNGKey(0))), static_argnums=1)
def erun(s, cfg, ticks):                       # `ticks` GAME ticks
    for _ in range(ticks // cfg.dt): s = _etick(s, cfg)
    return s

_ptick = jax.jit(P.tick, static_argnums=1)
def prun(s, cfg, a, ticks):
    a = jnp.array(a, jnp.int32)
    def body(s, _): return _ptick(s, cfg, a, None)._replace(clock=s.clock + cfg.dt), None
    return jax.lax.scan(body, s, None, length=ticks // cfg.dt)[0]

# ---------------------------------------------------------------- Cfg
def test_cfg_hz_validation():
    assert Cfg().hz == 20 and Cfg().dt == 1 and Cfg().ticks_per_step == 10
    c = Cfg(hz=10); assert c.dt == 2 and c.ticks_per_step == 5 and c.check() is c
    for bad in (0, 5, 15, 40, 20.5):
        with pytest.raises(ValueError): Cfg(hz=bad).check()
    with pytest.raises(ValueError): Cfg(hz=10, decide_every=9).check()       # a step must hold a whole number of sim ticks
    assert Cfg.load(hz=10).hz == 10
    with pytest.raises(ValueError): Cfg.load(hz=3)

# ---------------------------------------------------------------- gross stats
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("kind", ["move/w", "move/r"])
def test_echo_travel_per_game_second(seed, kind):
    rng = np.random.default_rng(seed)
    e0 = np.array([8 + 6 * rng.random(), 64, 8 + 6 * rng.random()]); ang = rng.random() * 2 * np.pi
    tgt = e0 + 30 * np.array([np.cos(ang), 0, np.sin(ang)]); tgt[[0, 2]] = np.clip(tgt[[0, 2]], 3, 36)
    wall = (slice(int(rng.integers(14, 26)), None), slice(int(rng.integers(5, 30)), None)) if seed else None   # a step-up-proof corner for seeds 1, 2
    if wall: wall = (slice(wall[0].start, wall[0].start + 1), slice(wall[1].start, wall[1].start + 6))
    out = {}
    for cfg in (C20, C10):
        s = X.start(emk(e0.tolist(), [30.5, 64, 30.5], wall=wall), cfg, 0, 0, dec(kind, tgt.tolist()))
        a = erun(s, cfg, 60)                   # 3 game seconds
        assert int(a.clock) == 60
        out[cfg.hz] = np.linalg.norm(np.asarray(a.echoes.pos[0]) - e0) / 3.
    assert out[10] == pytest.approx(out[20], rel=.15), out
    assert out[20] > .5 * (C20.speed_walk if kind == "move/w" else C20.speed_run) or wall

@pytest.mark.parametrize("gait", [0, 1, 2])
def test_player_travel_per_game_second(gait):
    d = {hz: float(prun(TP.mk(), c, [0, gait, 0, 0], 40).players.pos[0, 0]) - 5.5 for hz, c in ((20, TP.CFG), (10, TP.CFG._replace(hz=10)))}
    assert d[10] == pytest.approx(d[20], rel=.15), d

# ---------------------------------------------------------------- no tunnelling
def test_player_no_tunnel_wall():
    for hz in (20, 10):
        cfg = TP.CFG._replace(hz=hz); s = TP.mk(ppos=(5.5, 64., 5.5))
        b = np.array(Wd.dense(s.world, cfg)); b[10, :, 16:20] = C.STONE      # one block thick, 4 high
        s = s._replace(world=s.world._replace(base=jnp.asarray(b)[None], solid=Wd.pack(b, C.SOLID), opq=Wd.pack(b, C.OPAQUE)))
        a = prun(s, cfg, [0, 2, 0, 0], 120)                                  # sprint into it for 6 game seconds
        assert float(a.players.pos[0, 0]) < 10 - .29, (hz, float(a.players.pos[0, 0]))
        assert float(a.players.pos[0, 1]) == 64.

@pytest.mark.parametrize("kind", ["move/r", "move/w"])
def test_echo_no_tunnel_wall(kind):
    for cfg in (C20, C10):
        wall = (slice(20, 21), slice(0, 40))
        s = X.start(emk([12.5, 64, 10.5], [30.5, 64, 30.5], wall=wall), cfg, 0, 0, dec(kind, [30.5, 64, 10.5]))
        a = erun(s, cfg, 160)
        assert float(a.echoes.pos[0, 0]) < 20, (cfg.hz, float(a.echoes.pos[0, 0]))

def test_fall_lands_on_floor_both_rates():
    for cfg in (C20, C10):
        s = emk([10.5, 110, 10.5], [30.5, 64, 10.5]); s = s._replace(echoes=s.echoes._replace(act_kind=s.echoes.act_kind.at[0].set(K["wait"])))
        a = erun(s, cfg, 120)
        assert abs(float(a.echoes.pos[0, 1]) - 64) < 1e-4, cfg.hz
        p = prun(TP.mk(ppos=(5.5, 100., 5.5)), TP.CFG._replace(hz=cfg.hz), [8, 0, 0, 0], 120)
        assert float(p.players.pos[0, 1]) == 64., cfg.hz

# ---------------------------------------------------------------- per-tick timers scale with dt
def test_strike_windup_and_break_timing_in_game_ticks():
    s = X.start(emk([10.5, 64, 10.5], [12.5, 64, 10.5]), C10, 0, 0, dec("attack", [12.5, 64, 10.5]))
    assert float(erun(s, C10, 8).players.hp[0]) == 20.                       # windup 10 game ticks
    b = erun(s, C10, 14)
    assert float(b.players.hp[0]) == 20. - C10.e_damage and int(b.echoes.recover[0]) > 0
    wall = (slice(20, 21), slice(5, 16))
    s = X.start(emk([17.5, 64, 10.5], [25.5, 64, 10.5], wall=wall), C10, 0, 0, dec("break", [20, 64, 10]))
    solid = lambda st: bool(Wd.dense(st.world, C10)[20, 10, 16])
    assert solid(erun(s, C10, 44)) and not solid(erun(s, C10, 56))           # same 50 game ticks of work as at 20 Hz
    s = X.start(emk([10.5, 64, 10.5], [20.5, 64, 10.5]), C10, 0, 0, dec("throw", [20.5, 64, 10.5]))
    assert float(erun(s, C10, int(C10.rock_windup)).players.hp[0]) == 20.
    assert abs(float(erun(s, C10, 60).players.hp[0]) - (20. - C10.rock_damage)) < 1e-5

def test_player_swing_cooldown_and_loot_in_game_ticks():
    c10 = TP.CFG._replace(hz=10)
    s = TP.mk(echoes=[(7.5, 64., 5.5)]); a = [8, 0, 1, 1]
    assert float(prun(s, c10, a, 26).echoes.hp[0]) == 5. and bool(prun(s, c10, a, 26).echoes.alive[0])    # hits at game ticks 0, 12, 24 (period 12, as at 20 Hz)
    s40 = prun(s, c10, a, 40)
    assert not bool(s40.echoes.alive[0]) and int(s40.metrics.kills) == 1
    def body(st, _): return _ptick(st, c10, P.scripted(st, c10), None)._replace(clock=st.clock + c10.dt), None
    l = jax.lax.scan(body, TP.mk(), None, length=200)[0]                      # scripted: walk to the nest, loot 30 game ticks, walk to the exit
    assert int(l.players.loot_t[0]) == TP.CFG.loot_ticks and bool(l.players.escaped[0])
