import os, time
import numpy as np, pytest
import jax, jax.numpy as jnp
from jax_arena import consts as C, flow as F, dump
from jax_arena.state import Cfg, World

FL = C.FLOOR - C.Y0   # index of the floor feet layer
field = jax.jit(F.field, static_argnums=1)
steer = jax.jit(F.steer, static_argnums=2)

def room(n=41, build=None, **over):
    """Flat n x n room: stone below y=64, ring wall full height. build(blocks, cell(i,k,dy)) edits."""
    cfg = Cfg(W=n, D=n, x0=0, z0=0)._replace(**over)
    b = np.zeros((n, n, C.H), np.uint8); b[:, :, :FL] = C.STONE
    b[0, :, :] = b[-1, :, :] = b[:, 0, :] = b[:, -1, :] = C.STONE
    if build: build(b)
    z3 = jnp.zeros(3)
    w = World.build(blocks=jnp.asarray(b), roof=jnp.zeros((n, n), jnp.int32), gh=jnp.zeros((n, n), jnp.int32), dark=jnp.zeros((n, n), bool), torch=jnp.zeros((C.NTORCH, 3), jnp.int32),
              torch_n=jnp.int32(0), nest=z3, exit=z3, brk_cell=jnp.zeros((C.NBRK, 3), jnp.int32), brk_prog=jnp.zeros(C.NBRK), brk_on=jnp.zeros(C.NBRK, bool),
              chg_cell=jnp.zeros((C.NCHG, 3), jnp.int32), chg_old=jnp.zeros(C.NCHG, jnp.uint8), chg_n=jnp.int32(0))
    return w, cfg

def goal(i, k): return jnp.array([i + .5, float(C.FLOOR), k + .5])

def follow(fl, w, cfg, p, n=2000, step=.3, st=steer):
    p = np.array(p, np.float32); path = [p.copy()]
    for _ in range(n):
        d, nxt, need = st(fl, w, cfg, jnp.asarray(p))
        if float(jnp.abs(d).sum()) == 0: break
        p = p + step * np.array(d); path.append(p.copy())
    return np.array(path)

def test_open_floor_octile():
    w, cfg = room(41)
    fl = field(w, cfg, goal(20, 20))
    I, K = np.meshgrid(np.arange(41), np.arange(41), indexing="ij")
    dx, dz = np.abs(I - 20), np.abs(K - 20)
    ref = (np.maximum(dx, dz) + (2 ** .5 - 1) * np.minimum(dx, dz)) / cfg.speed_walk
    inner = (I > 1) & (I < 39) & (K > 1) & (K < 39)    # the confinement cost bends only the cells beside the ring wall
    assert np.allclose(np.array(F.unpack_dist(fl.dist))[inner], ref[inner], atol=4e-3)
    assert (np.array(F.unpack_floor(fl.floor))[inner] == C.FLOOR).all()

def test_wall_with_gap():
    def build(b):
        b[20, 1:-1, FL:FL + 4] = C.STONE; b[20, 30:33, :] = np.where(np.arange(C.H) < FL, C.STONE, 0)[None, :]
    w, cfg = room(41, build, echo_break_rate=0.0)       # no digging: must use the gap
    fl = field(w, cfg, goal(30, 5))
    start = (10.5, 64.0, 5.5)
    path = follow(fl, w, cfg, start)
    assert np.hypot(*(path[-1][[0, 2]] - [30.5, 5.5])) < 1.5
    cross = path[np.argmin(np.abs(path[:, 0] - 20.5))]
    assert 29.5 <= cross[2] <= 33.5, cross
    d_gap = float(F.unpack_dist(fl.dist)[10, 5]); assert d_gap > (20 / cfg.speed_walk + 10)  # detour much longer than the straight line
    # with digging enabled the wall is cheaper to break than to walk around
    fl2 = field(w, cfg._replace(echo_break_rate=3.0), goal(30, 5))
    assert float(F.unpack_dist(fl2.dist)[10, 5]) < d_gap

def test_closed_box_costs_break_time():
    def build(b):
        for i in range(18, 23):
            for k in range(18, 23):
                if max(abs(i - 20), abs(k - 20)) == 2: b[i, k, FL:FL + 4] = C.STONE
    w, cfg = room(41, build)
    g = goal(20, 20)
    fl = field(w, cfg, g)
    open_fl = field(room(41)[0], cfg, g)
    ud = F.unpack_dist; extra = float(ud(fl.dist)[10, 20] - ud(open_fl.dist)[10, 20])
    assert extra >= 2 * 7.5 / cfg.echo_break_rate - .5, extra     # feet + head cell of stone
    d, nxt, need = steer(fl, w, cfg, jnp.array([16.5, 64.0, 20.5]))
    assert int(need) == 0
    d, nxt, need = steer(fl, w, cfg, jnp.array([17.5, 64.0, 20.5]))
    assert int(need) == 1 and int(nxt[0]) == 18 and int(nxt[2]) == 20 and int(nxt[1]) in (64, 65), (need, nxt)
    # unbreakable: infinite
    w0, cfg0 = room(41, build, echo_break_rate=0.0)
    assert not np.isfinite(float(F.unpack_dist(field(w0, cfg0, g).dist)[10, 20]))
    # build instead of dig when blocks are carried and the wall is only 3 high
    wb, cfgb = room(41, build, echo_blocks=8)
    assert float(F.unpack_dist(field(wb, cfgb, g).dist)[10, 20]) < float(F.unpack_dist(fl.dist)[10, 20])

def test_steer_follows_decreasing_field():
    def build(b): b[20, 1:20, FL:FL + 3] = C.STONE; b[8:12, 8:12, FL:FL + 2] = C.STONE
    w, cfg = room(41, build, echo_break_rate=0.0)
    g = goal(35, 8); fl = field(w, cfg, g)
    for s in [(3.5, 64., 3.5), (5.2, 64., 30.7), (38.5, 64., 38.5), (15.5, 64., 8.5)]:
        path = follow(fl, w, cfg, s)
        dd = [float(F.unpack_dist(fl.dist)[int(p[0]), int(p[2])]) for p in path]
        assert np.hypot(*(path[-1][[0, 2]] - [35.5, 8.5])) < 1.5, (s, path[-1])
        assert all(b <= a + 1e-3 for a, b in zip(dd[::5], dd[5::5])) or max(np.diff(dd)) < .3
        length = np.sum(np.hypot(*np.diff(path[:, [0, 2]], axis=0).T)); assert length < 1.6 * np.hypot(s[0] - 35.5, s[2] - 8.5) + 12

def test_open_path_length():
    w, cfg = room(41); fl = field(w, cfg, goal(20, 20))
    path = follow(fl, w, cfg, (3.5, 64., 9.5))
    length = np.sum(np.hypot(*np.diff(path[:, [0, 2]], axis=0).T)); assert length < 1.06 * np.hypot(17, 11)

def test_confinement_prefers_open_detour():
    """Nav confinement cost: a 1-wide channel through a thick wall is shorter than the open gap beside it, but pinched cells (walls at head height) cost extra."""
    def build(b):
        b[15:26, 1:-1, FL:FL + 4] = C.STONE
        b[15:26, 20, FL:FL + 4] = 0                    # 1-wide channel, 11 long, on the straight line
        b[15:26, 22:25, FL:FL + 4] = 0                 # 3-wide gap two columns further
    w, cfg = room(41, build, echo_break_rate=0.0)
    g = goal(30, 20); start = (10.5, 64.0, 20.5)
    f0 = jax.jit(lambda w, g: F.field(w, cfg, g, confine=0.0)); st0 = jax.jit(lambda f, w, p: F.steer(f, w, cfg, p, confine=0.0))
    fl0, fl1 = f0(w, g), field(w, cfg, g)
    cross = lambda path: path[np.argmin(np.abs(path[:, 0] - 20.5))][2]
    p0 = follow(fl0, w, cfg, start, st=lambda f, w_, c_, p: st0(f, w_, p))
    p1 = follow(fl1, w, cfg, start)
    assert abs(cross(p0) - 20.5) < .8, cross(p0)          # no confinement cost: straight through the channel
    assert 22 <= cross(p1) <= 25, cross(p1)               # with it: the open gap
    d0, d1 = float(F.unpack_dist(fl0.dist)[10, 20]), float(F.unpack_dist(fl1.dist)[10, 20])
    assert d1 > d0 and d1 - d0 < 11 * 0.225 * 0.25 + .1   # channel cells: s = 2 -> conf 1/4 per step (<= the whole channel's price)
    # an open room keeps its octile distance away from walls
    inner = np.array(F.unpack_dist(fl1.dist))[5:10, 5:10]; assert np.isfinite(inner).all()

DUMP = os.path.join(os.path.dirname(__file__), "..", "..", "build-jaxdump", "dumps", "dump-Thread-0.jsonl")
@pytest.mark.skipif(not os.path.exists(DUMP), reason="no java dump")
def test_real_room_and_timing():
    d = dump.lines(DUMP, 1)[0]
    w, cfg = dump.world(d), dump.room_cfg(d)
    g = jnp.array([cfg.x0 + cfg.W / 2 + .5, 64.0, cfg.z0 + cfg.D / 2 + .5])
    t = time.time(); fl = field(w, cfg, g); fl.dist.block_until_ready(); t1 = time.time() - t
    t = time.time(); fl = field(w, cfg, g); fl.dist.block_until_ready(); t2 = time.time() - t
    dist = np.array(F.unpack_dist(fl.dist)); inner = dist[1:-1, 1:-1]
    frac = np.isfinite(inner).mean(); print(f"\nreal room finite {frac:.3f} max {inner[np.isfinite(inner)].max():.1f}s  compile {t1:.1f}s run {t2*1e3:.0f}ms")
    assert frac > .95
    cw = C.FLOOR
    wb = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (64,) + x.shape), w)
    gb = jnp.broadcast_to(g, (64, 3)) + jnp.arange(64)[:, None] * jnp.array([.37, 0, .21])
    vf = jax.jit(jax.vmap(F.field, in_axes=(0, None, 0)), static_argnums=1)
    r = vf(wb, cfg, gb); r.dist.block_until_ready()
    t = time.time(); r = vf(wb, cfg, gb); r.dist.block_until_ready(); t64 = time.time() - t
    print(f"64 worlds {t64*1e3:.0f}ms ({t64/64*1e3:.1f}ms/world)")
    d1, nxt, need = steer(fl, w, cfg, jnp.array([cfg.x0 + 30.5, 66.0, cfg.z0 + 30.5]))
    assert np.isfinite(np.array(d1)).all()

def test_packed_steer_matches_f32(monkeypatch):
    """u16 dist (1/128 s) vs the unquantised f32 field on random rooms: steer direction angle change and need/work-cell flips (near-tie breaks)."""
    rng = np.random.default_rng(3); ang = []; flips = []
    for s in range(4):
        def build(b, s=s):
            r = np.random.default_rng(s)
            for _ in range(25): i, k = r.integers(3, 38, 2); b[i:i + r.integers(1, 6), k:k + r.integers(1, 6), FL:FL + r.integers(1, 4)] = C.STONE
        w, cfg = room(41, build, echo_break_rate=0.0)
        g = goal(int(rng.integers(5, 36)), int(rng.integers(5, 36)))
        fq = field(w, cfg, g)
        with monkeypatch.context() as m:
            m.setattr(F, "pack_dist", lambda d: d)
            ff = jax.jit(lambda w_, g_: F.field(w_, cfg, g_))(w, g)
        assert ff.dist.dtype == jnp.float32
        free = np.array(F.unpack_floor(fq.floor)) == C.FLOOR
        cells = np.argwhere((np.array(F.unpack_dist(fq.dist)) < np.inf) & free)
        P = jnp.asarray(np.c_[cells[:, 0] + .5, np.full(len(cells), 64.0), cells[:, 1] + .5], jnp.float32)
        st = jax.jit(jax.vmap(lambda f_, p_: F.steer(f_, w, cfg, p_), in_axes=(None, 0)))
        a, b = st(fq, P), jax.jit(jax.vmap(lambda f_, p_: F.steer(f_, w, cfg, p_), in_axes=(None, 0)))(ff, P)
        dot = np.clip((np.array(a[0]) * np.array(b[0])).sum(1), -1, 1); ang += list(np.degrees(np.arccos(dot)))
        flips += list((np.array(a[2]) != np.array(b[2])) | ((np.array(a[2]) != 0) & (np.array(a[1]) != np.array(b[1])).any(1)))   # walk next-cell is unused (steer dir drives walking)
    ang = np.array(ang); print(f"steer: need/work-cell flips {np.mean(flips):.4f}, angle change mean {ang.mean():.3f} deg p99 {np.percentile(ang, 99):.1f} max {ang.max():.1f} over {len(ang)} cells")
    assert np.mean(flips) < .01 and np.percentile(ang, 99) < 5 and ang.mean() < 1

def test_max_fall_exec_cal():
    def build(b): b[1:16, 1:-1, FL:FL + 3] = C.STONE          # plateau 3 high on the west half, no ramp
    w, cfg = room(41, build, echo_break_rate=0.0)
    d = lambda c: float(F.unpack_dist(field(w, c, goal(30, 20)).dist)[8, 20])
    assert np.isfinite(d(cfg))                                   # default: drops of any height
    assert not np.isfinite(d(cfg._replace(exec_cal=True)))       # exec_cal: Java huntMaxDrop 1
    assert not np.isfinite(d(cfg._replace(max_fall=2))) and np.isfinite(d(cfg._replace(max_fall=3)))
