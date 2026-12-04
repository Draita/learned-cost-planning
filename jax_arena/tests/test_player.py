import sys, types
import numpy as np, jax, jax.numpy as jnp
from jax_arena import consts as C
from jax_arena.state import *
from jax_arena import player as P, world as Wd

try:
    from jax_arena import blocks  # noqa
except ImportError:                      # stub until blocks.py lands
    b = types.ModuleType("jax_arena.blocks")
    b.place = lambda w, cfg, cell, block, log: w._replace(blocks=w.blocks.at[cell[0] - cfg.x0, cell[2] - cfg.z0, cell[1] - C.Y0].set(block))
    b.work = lambda w, cfg, cell, sec, log: (w, jnp.bool_(False))
    sys.modules["jax_arena.blocks"] = b
    import jax_arena; jax_arena.blocks = b

CFG = Cfg(W=40, D=40, x0=0, z0=0, loot_ticks=30)
f = jnp.float32

def mk(cfg=CFG, ppos=(5.5, 64., 5.5), nest=(10., 64., 10.), exit=(25., 64., 25.), echoes=()):
    blk = np.zeros((cfg.W, cfg.D, C.H), np.uint8); blk[:, :, :16] = C.STONE
    z = lambda *s: jnp.zeros(s, f)
    w = World.build(jnp.asarray(blk), jnp.full((cfg.W, cfg.D), 0, jnp.int32), jnp.full((cfg.W, cfg.D), 64, jnp.int32), jnp.zeros((cfg.W, cfg.D), bool),
              jnp.zeros((C.NTORCH, 3), jnp.int32), jnp.int32(0), jnp.array(nest, f), jnp.array(exit, f), jnp.zeros((C.NBRK, 3), jnp.int32),
              z(C.NBRK), jnp.zeros(C.NBRK, bool), jnp.zeros((C.NCHG, 3), jnp.int32), jnp.zeros(C.NCHG, jnp.uint8), jnp.int32(0))
    E_ = C.E; i0 = jnp.zeros(E_, jnp.int32); nan = jnp.full
    pos = np.zeros((E_, 3), np.float32); alive = np.zeros(E_, bool)
    for j, q in enumerate(echoes): pos[j] = q; alive[j] = True
    e = Echoes(jnp.asarray(pos), z(E_, 3), z(E_), jnp.where(jnp.asarray(alive), 20., 0.).astype(f), jnp.asarray(alive), i0 - 1, z(E_, 3), i0, i0, i0, i0,
               z(E_), z(E_), i0, i0 - 1, i0 + 10, nan((E_, 3), jnp.nan), nan((E_, 3), jnp.nan), z(E_, 3), i0 - 1, jnp.zeros(E_, bool),
               nan((E_, 3), jnp.nan), i0 - 1, jnp.zeros((E_, E_), bool), i0 - 1, nan((E_, 12), jnp.nan), nan((E_, 4), jnp.nan), jnp.zeros(E_, bool), z(E_),
               nan((E_, 8, 3), jnp.nan), i0 - 1, i0 - 1, i0, i0 - 2 ** 30, z(E_, 0))
    one = lambda v, dt=f: jnp.array([v], dt)
    p = Players(jnp.array([ppos], f), z(1, 3), one(0.), one(20.), one(False, bool), one(False, bool), one(0, jnp.int32), one(False, bool), one(False, bool),
                one(False, bool), one(False, bool), one(-1, jnp.int32), one(8, jnp.int32), one(0, jnp.int32), one(-1, jnp.int32), z(1, P.PH))
    r = Rocks(z(C.NROCK, 3), z(C.NROCK, 3), jnp.full(C.NROCK, -1, jnp.int32), jnp.zeros(C.NROCK, jnp.int32))
    fl = Flow(jnp.zeros((cfg.W, cfg.D), f), jnp.zeros((cfg.W, cfg.D), jnp.int32), jnp.int32(0))
    s_ = lambda v: jnp.int32(v)
    m = Metrics(f(0), f(0), s_(0), s_(0), s_(-1), s_(-1), s_(-1), s_(-1))
    return State(w, e, p, r, fl, m, s_(0), s_(0), s_(0), jnp.bool_(False), jax.random.PRNGKey(0))

tick = jax.jit(P.tick, static_argnums=1)

def run(s, a, n, cfg=CFG, f_=None):
    a = jnp.array(a, jnp.int32)
    def body(s, _):
        act = a if f_ is None else f_(s, cfg)
        s = tick(s, cfg, act, None)
        return s._replace(clock=s.clock + 1), None
    return jax.lax.scan(body, s, None, length=n)[0]

def test_walk_speed():
    s = run(mk(), [0, 0, 0, 0], 20)
    assert abs(float(s.players.pos[0, 0]) - 5.5 - 4.3) < .05 and float(s.players.pos[0, 1]) == 64.

def test_sprint_sneak():
    assert abs(float(run(mk(), [0, 2, 0, 0], 20).players.pos[0, 0]) - 5.5 - 4.3 * 1.3) < .05
    assert abs(float(run(mk(), [0, 1, 0, 0], 20).players.pos[0, 0]) - 5.5 - 4.3 * .3) < .05

def _ledge(h):
    s = mk(); b = np.array(Wd.dense(s.world, CFG)); b[10:, :, 16:16 + h] = C.STONE
    return s._replace(world=s.world._replace(base=jnp.asarray(b)[None], solid=Wd.pack(b, C.SOLID), opq=Wd.pack(b, C.OPAQUE)))

def test_step_up():
    s = run(_ledge(1), [0, 0, 0, 0], 60)
    assert float(s.players.pos[0, 0]) > 13 and float(s.players.pos[0, 1]) == 65.
    s = run(_ledge(2), [0, 0, 0, 0], 60)
    assert float(s.players.pos[0, 0]) < 10 and float(s.players.pos[0, 1]) == 64.

def test_gravity_fall():
    s = mk(ppos=(5.5, 70., 5.5)); s = run(s, [8, 0, 0, 0], 40)
    assert float(s.players.pos[0, 1]) == 64.

def test_pillar():
    s = run(mk(), [8, 0, 2, 0], 60)
    assert float(s.players.pos[0, 1]) >= 66. and int(s.players.blocks[0]) < 8

def test_loot_escape_scripted():
    s = run(mk(), [8, 0, 0, 0], 400, f_=P.scripted)
    assert int(s.players.loot_t[0]) == CFG.loot_ticks and bool(s.players.escaped[0]) and int(s.metrics.escaped_t) > 0

def test_attack_kills_in_four_hits():
    s = mk(echoes=[(7.5, 64., 5.5)])
    a = [8, 0, 1, 1]
    s25 = run(s, a, 25)
    assert float(s25.echoes.hp[0]) == 5. and bool(s25.echoes.alive[0])
    s40 = run(s, a, 40)
    assert not bool(s40.echoes.alive[0]) and int(s40.metrics.kills) == 1 and float(s40.metrics.taken) == 20.
    assert int(s40.metrics.ttk) < 0      # ttk = player death only; the player killing an Echo is not a hunter kill

def test_obs_shape_policy():
    s = mk(echoes=[(8., 64., 8.)]); o = P.obs(s, CFG)
    assert o.shape == (P.PO,) and bool(jnp.isfinite(o).all())
    pr = P.init_policy(jax.random.PRNGKey(1)); a, h = P.act(pr, o, jnp.zeros(P.PH), jax.random.PRNGKey(2))
    assert a.shape == (4,) and h.shape == (P.PH,) and 0 <= int(a[0]) < 9
    g = jax.grad(P.bc_loss)(pr, o[None], a[None]); assert bool(jnp.isfinite(g["wo"]).all())

def test_jit_vmap():
    ss = [mk(ppos=(5.5 + i, 64., 5.5), echoes=[(8., 64., 8.)]) for i in range(4)]
    S = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *ss)
    sc = jax.jit(jax.vmap(P.scripted, in_axes=(0, None, None)), static_argnums=1)
    a = sc(S, CFG, None); assert a.shape == (4, 4)
    S2 = jax.jit(jax.vmap(P.tick, in_axes=(0, None, 0, None)), static_argnums=1)(S, CFG, a, None)
    assert S2.players.pos.shape == (4, 1, 3)
    o = jax.vmap(P.obs, in_axes=(0, None))(S, CFG); assert o.shape == (4, P.PO)

# ---- flow-field route (cfg.player_route)
RCFG = CFG._replace(player_route=True)

def _route_state(wall):
    s = mk(RCFG)
    if wall:
        b = np.array(Wd.dense(s.world, RCFG)); b[14:16, :30, 16:19] = C.STONE      # 3-high wall, gap at z >= 30
        s = s._replace(world=s.world._replace(base=jnp.asarray(b)[None], solid=Wd.pack(b, C.SOLID), opq=Wd.pack(b, C.OPAQUE)))
    return s._replace(pflow=P.route_fields(s.world, RCFG))

def _route_run(s, n):
    def body(s, _):
        a, wd = P.route_act(s, RCFG, jnp.array([8, 0, 0, 0], jnp.int32))
        return jax.jit(P.tick, static_argnums=1)(s, RCFG, a, None, wd)._replace(clock=s.clock + 1), None
    return jax.lax.scan(body, s, None, length=n)[0]

def test_route_empty_and_wall():
    for wall in (False, True):
        s = _route_run(_route_state(wall), 1500)
        assert int(s.players.loot_t[0]) == RCFG.loot_ticks and bool(s.players.escaped[0]), wall

def test_obs_v2_route_feats():
    V2 = RCFG._replace(player_nn_v2=True); s = _route_state(False)
    o = P.obs(s, V2); assert o.shape == (P.PO2,) and bool(jnp.isfinite(o).all())
    f = np.asarray(o[P.PO:]); assert abs(np.hypot(f[0], f[1]) - 1) < 1e-4 and f[3] > 0 and f[4] == 0     # heads to the nest: unit dir, positive length, not looted
    assert P.obs(s, RCFG).shape == (P.PO,)

def test_spawn_fix_layout():
    from jax_arena import env
    cfg = CFG._replace(spawn_fix=True); s = mk(cfg)
    ks = jax.random.split(jax.random.PRNGKey(3), 40)
    ep = np.stack([np.asarray(env._spawn(s.world, cfg, k)[0]) for k in ks])
    assert np.isfinite(ep).all()
    d = np.linalg.norm(ep[..., ::2] - np.array([10., 10.]), axis=-1)
    assert (d < 4.5).all(-1).any() and (d > 12).any()          # ring rounds and spread rounds both occur

def test_behaviour_route_moves_toward_goal():
    """Open field, nest not yet looted: the scripted-route player ends closer to the nest than it started; after looting it heads to the exit."""
    s = _route_state(False); p0 = np.asarray(s.players.pos[0]); nest = np.asarray(s.world.nest)
    s2 = _route_run(s, 60); p1 = np.asarray(s2.players.pos[0])
    assert np.hypot(*(p1 - nest)[::2]) < np.hypot(*(p0 - nest)[::2]) - 3
    assert float(s2.metrics.taken) == 0

def test_behaviour_walls_block_straight_line_but_route_goes_around():
    s = _route_run(_route_state(True), 150); x, z = float(s.players.pos[0, 0]), float(s.players.pos[0, 2])
    assert not (14 <= x <= 16 and z < 30)          # never inside the wall slab

# ---- Cfg.route_unstick: no walking route (walled-off nest) -> scripted walk / break fallback instead of standing still
def test_route_unstick_fallback():
    def st(cfg):
        s = mk(cfg, ppos=(7.4, 64., 10.5), nest=(14.5, 64., 10.5)); b = np.array(Wd.dense(s.world, cfg)); b[8:10, :, 16:19] = C.STONE      # full 3-high wall, no gap
        return s._replace(world=s.world._replace(base=jnp.asarray(b)[None], solid=Wd.pack(b, C.SOLID), opq=Wd.pack(b, C.OPAQUE)))
    s = st(RCFG); s = s._replace(pflow=P.route_fields(s.world, RCFG))
    a, wd = P.route_act(s, RCFG, jnp.array([8, 0, 0, 0], jnp.int32)); assert int(a[0]) == 8 and int(a[2]) == 0      # default: no route, stands still
    U = RCFG._replace(route_unstick=True)
    a, wd = P.route_act(s, U, jnp.array([8, 0, 0, 0], jnp.int32))
    assert int(a[0]) == 0 and int(a[2]) == 3 and float(jnp.linalg.norm(wd)) == 0.      # compass 0 = +x toward the nest, break the block ahead
    s2 = s._replace(clock=jnp.int32(120))      # every 4th 40-tick window: sidestep (compass 2) without breaking
    a, _ = P.route_act(s2, U, jnp.array([8, 0, 0, 0], jnp.int32)); assert int(a[0]) == 2 and int(a[2]) == 0
