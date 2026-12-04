import sys, types, importlib
import numpy as np
import pytest
import jax, jax.numpy as jnp
from jax_arena import consts as C, echo_exec as X, world as W
from jax_arena.state import *

K = C.K
CFG = Cfg(W=40, D=40, x0=0, z0=0)
f32 = lambda *a: jnp.array(a, jnp.float32)

def _stub_modules():
    """Fake flow / perception (and blocks when the real one is missing) so this test stands alone."""
    flow = types.ModuleType("jax_arena.flow")
    flow.steer = lambda fl, w, cfg, pos: (jnp.array([1., 0., 0.]), jnp.zeros(3, jnp.int32), jnp.int32(0))
    perc = types.ModuleType("jax_arena.perception")
    perc.signal = lambda ec, cfg, e, kind, slot, clock: ec._replace(heard_sig=ec.heard_sig.at[:, 0].set(1.))
    mods = {"jax_arena.flow": flow, "jax_arena.perception": perc}
    try: importlib.import_module("jax_arena.blocks")
    except ImportError:
        b = types.ModuleType("jax_arena.blocks")
        def work(w, cfg, cell, sec, log):
            from jax_arena import world as W
            hit = w.brk_on & jnp.all(w.brk_cell == cell, axis=1)
            has = hit.any(); slot = jnp.where(has, jnp.argmax(hit), jnp.argmax(~w.brk_on))
            prog = jnp.where(has, w.brk_prog[slot], 0.) + sec
            done = prog >= W.break_seconds(w, cfg, cell[0], cell[1], cell[2])
            blocks = jnp.where(done, w.blocks.at[cell[0] - cfg.x0, cell[2] - cfg.z0, cell[1] - C.Y0].set(0), w.blocks)
            return w._replace(blocks=blocks, brk_cell=w.brk_cell.at[slot].set(cell), brk_prog=w.brk_prog.at[slot].set(prog), brk_on=w.brk_on.at[slot].set(~done)), done
        b.work = work
        b.place = lambda w, cfg, cell, blk, log: w._replace(blocks=w.blocks.at[cell[0] - cfg.x0, cell[2] - cfg.z0, cell[1] - C.Y0].set(blk))
        mods["jax_arena.blocks"] = b
    return mods

@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    for k, v in _stub_modules().items():
        monkeypatch.setitem(sys.modules, k, v)
        monkeypatch.setattr(sys.modules["jax_arena"], k.split(".")[1], v, raising=False)

def mk(epos, ppos, cfg=CFG, wall=None):
    E_, n = cfg.echoes, cfg.echoes
    blocks = np.zeros((cfg.W, cfg.D, C.H), np.uint8); blocks[:, :, :16] = C.STONE
    if wall: blocks[wall[0], wall[1], 16:20] = C.STONE
    z = lambda *sh, dt=jnp.float32: jnp.zeros(sh, dt)
    world = World.build(jnp.asarray(blocks), z(cfg.W, cfg.D, dt=jnp.int32), jnp.full((cfg.W, cfg.D), 64, jnp.int32), z(cfg.W, cfg.D, dt=bool),
                  z(C.NTORCH, 3, dt=jnp.int32), jnp.int32(0), f32(20, 64, 20), f32(0, 64, 0), z(C.NBRK, 3, dt=jnp.int32), z(C.NBRK), z(C.NBRK, dt=bool),
                  z(C.NCHG, 3, dt=jnp.int32), z(C.NCHG, dt=jnp.uint8), jnp.int32(0))
    pos = np.zeros((n, 3), np.float32); pos[:] = [1.5, 64, 1.5]; pos[0] = epos
    i0 = lambda v: jnp.full(n, v, jnp.int32)
    ec = Echoes(jnp.asarray(pos), z(n, 3), z(n), jnp.full(n, 20.), jnp.arange(n) == 0, i0(-1), z(n, 3), i0(0), i0(0), i0(0), i0(0), z(n), i0(0), i0(0), i0(-1),
                i0(0), jnp.full((n, 3), jnp.nan), jnp.full((n, 3), jnp.nan), z(n, 3), i0(-1), z(n, dt=bool), jnp.full((n, 3), jnp.nan), i0(-1), z(n, n, dt=bool),
                i0(-1), jnp.full((n, 12), jnp.nan), jnp.full((n, 4), jnp.nan), z(n, dt=bool), z(n), jnp.full((n, 8, 3), jnp.nan), i0(-1), i0(0), i0(0), i0(-2 ** 30), z(n, 0))
    pl = Players(jnp.asarray([ppos], jnp.float32), z(1, 3), z(1), jnp.full(1, 20.), z(1, dt=bool), z(1, dt=bool), z(1, dt=jnp.int32), z(1, dt=bool), z(1, dt=bool),
                 z(1, dt=bool), z(1, dt=bool), z(1, dt=jnp.int32), z(1, dt=jnp.int32), z(1, dt=jnp.int32), z(1, dt=jnp.int32), z(1, 0))
    rk = Rocks(z(C.NROCK, 3), z(C.NROCK, 3), jnp.full(C.NROCK, -1, jnp.int32), z(C.NROCK, dt=jnp.int32))
    fl = Flow(z(cfg.W, cfg.D), jnp.full((cfg.W, cfg.D), 64, jnp.int32), jnp.int32(0))
    mt = Metrics(jnp.float32(0), jnp.float32(0), jnp.int32(0), jnp.int32(0), *[jnp.int32(-1)] * 4)
    return State(world, ec, pl, rk, fl, mt, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.array(False), jax.random.PRNGKey(0))

def dec(kind, tgt, idx=0):
    n = C.MC
    return Decision(jnp.zeros(C.SN), jnp.zeros((n, C.XN)), jnp.full(n, K[kind], jnp.int32), jnp.full(n, idx, jnp.int32),
                    jnp.tile(f32(*tgt), (n, 1)), jnp.ones(n, bool), jnp.zeros((n, 3)), jnp.zeros(C.CN))

_one = jax.jit(lambda s: (lambda t: t._replace(clock=t.clock + 1))(X.tick(s, CFG, jax.random.PRNGKey(0))))

def run(s, n, cfg=CFG):
    for _ in range(n): s = _one(s)
    return s

def test_walk_speed():
    s = X.start(mk([10.5, 64, 10.5], [30.5, 64, 30.5]), CFG, 0, 0, dec("move/w", [20.5, 64, 10.5]))
    assert int(s.echoes.act_kind[0]) == K["move/w"] and int(s.echoes.strike_at[0]) == -1
    a = run(s, 40)
    assert abs(float(a.echoes.pos[0, 0]) - (10.5 + 40 * 3.6 / 20)) < .05          # walk speed 3.6 b/s on flat ground
    assert abs(float(a.echoes.pos[0, 1]) - 64) < 1e-4
    b = run(a, 30)
    assert abs(float(b.echoes.pos[0, 0]) - 20.5) < .8 and int(b.echoes.act_kind[0]) == -1 and int(b.echoes.next_decide[0]) <= int(b.clock)

def test_attack_after_windup():
    s = X.start(mk([10.5, 64, 10.5], [12.5, 64, 10.5]), CFG, 0, 0, dec("attack", [12.5, 64, 10.5]))
    assert int(s.echoes.strike_at[0]) >= 10
    assert float(run(s, 8).players.hp[0]) == 20.
    b = run(s, 14)
    assert float(b.players.hp[0]) == 20. - CFG.e_damage and float(b.metrics.dealt) == CFG.e_damage and int(b.echoes.recover[0]) > 0

def test_attack_out_of_reach_no_hit():
    s = X.start(mk([10.5, 64, 10.5], [10.5, 64, 20.5]), CFG, 0, 0, dec("attack", [10.5, 64, 20.5]))
    assert float(run(s, 8).players.hp[0]) == 20.

def test_throw_hits_still_player():
    s = X.start(mk([10.5, 64, 10.5], [20.5, 64, 10.5]), CFG, 0, 0, dec("throw", [20.5, 64, 10.5]))
    assert abs(float(s.echoes.rock_cd[0]) - (CFG.rock_windup + CFG.rock_recovery) / 20) < 1e-5
    assert float(run(s, int(CFG.rock_windup)).players.hp[0]) == 20.
    b = run(s, 60)
    assert abs(float(b.players.hp[0]) - (20. - CFG.rock_damage)) < 1e-5 and int(b.echoes.act_kind[0]) == -1

def test_break_wall():
    wall = (slice(20, 21), slice(5, 16))
    s = X.start(mk([17.5, 64, 10.5], [25.5, 64, 10.5], wall=wall), CFG, 0, 0, dec("break", [20, 64, 10]))
    solid = lambda st: bool(W.dense(st.world, CFG)[20, 10, 16])
    assert solid(run(s, 45))                                   # 7.5 s of work at rate 3.0 = 2.5 s = 50 ticks
    b = run(s, 56)
    assert not solid(b) and int(b.echoes.act_kind[0]) == -1

def test_signal_instant():
    s = X.start(mk([10.5, 64, 10.5], [30.5, 64, 10.5]), CFG, 0, 0, dec("signalA", [0, 0, 0]))
    assert float(s.echoes.heard_sig[0, 0]) == 1.
    assert int(run(s, 1).echoes.act_kind[0]) == -1

def test_fall_damage():
    s = mk([10.5, 80, 10.5], [30.5, 64, 10.5]); s = s._replace(echoes=s.echoes._replace(act_kind=s.echoes.act_kind.at[0].set(K["wait"])))
    b = run(s, 60)
    assert abs(float(b.echoes.pos[0, 1]) - 64) < 1e-4 and float(b.echoes.hp[0]) < 20 - 8

def test_jit_vmap_worlds():
    ss = [X.start(mk([10.5, 64, 10.5 + i], [30.5, 64, 30.5]), CFG, 0, 0, dec("move/r", [20.5, 64, 10.5 + i])) for i in range(4)]
    st = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *ss)
    out = jax.jit(jax.vmap(lambda s: X.tick(s, CFG, jax.random.PRNGKey(0))))(st)
    assert out.echoes.pos.shape == (4, CFG.echoes, 3)
    assert np.allclose(np.asarray(out.echoes.pos[:, 0, 0]), 10.5 + CFG.speed_run / 20, atol=1e-4)

CAL = CFG._replace(exec_cal=True)

def test_exec_cal_default_unchanged():
    s = X.start(mk([10.5, 64, 10.5], [12.5, 64, 10.5]), CFG, 0, 0, dec("attack", [12.5, 64, 10.5]))
    assert float(run(s, 8).players.hp[0]) == 20.                    # default windup stays 10
    assert float(run(s, 14).players.hp[0]) == 20. - CFG.e_damage

def test_exec_cal_strike_timing():
    from jax_arena import calib
    step = jax.jit(lambda s: (lambda t: t._replace(clock=t.clock + 1))(X.tick(s, CAL, jax.random.PRNGKey(0))))
    s = X.start(mk([10.5, 64, 10.5], [12.5, 64, 10.5]), CAL, 0, 0, dec("attack", [12.5, 64, 10.5]))
    for i in range(calib.WINDUP): s = step(s)   # start tick + 9 more, as Java (windup set, then --windup)
    assert float(s.players.hp[0]) == 20.
    s = step(s)
    assert float(s.players.hp[0]) == 20. - CAL.e_damage and int(s.echoes.recover[0]) == calib.RECOVERY    # lands on tick 10, recovery 14
    # 3D start range: a player 2.5 above (flat 2.0, 3D 3.2 > .95 * 3.2) is out of reach for exec_cal, in reach for the legacy flat+dy test
    up = X.start(mk([10.5, 64, 10.5], [12.5, 66.5, 10.5]), CAL, 0, 0, dec("attack", [12.5, 66.5, 10.5]))
    for i in range(3): up = step(up)
    assert int(up.echoes.windup[0]) == 0
