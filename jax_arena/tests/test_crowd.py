"""Cfg.crowd: default path bit-identical, occupancy cost bends the flow field round a mate, separation pushes apart; Warp separation == JAX on warp's CPU device (skips without warp).
CPU only: JAX_PLATFORMS=cpu pytest tests/test_crowd.py"""
import numpy as np, pytest, jax, jax.numpy as jnp
from jax_arena import consts as C, flow, crowd
from jax_arena.state import Cfg

from test_flow import room, goal

def _pos(*xz): return jnp.zeros((C.E, 3)).at[:len(xz)].set(jnp.array([[x + .5, float(C.FLOOR), z + .5] for x, z in xz]))

def test_default_identical():
    w, cfg = room(41); g = goal(5, 20); pos = _pos((14, 20)); alive = jnp.zeros(C.E, bool).at[0].set(True)
    a = flow.field(w, cfg, g); b = flow.field(w, cfg, g, crowd=(pos, alive))               # crowd=False: argument ignored
    c = flow.field(w, cfg._replace(crowd=True), g)                                         # crowd=True without positions: unchanged
    for x in (b, c): assert (np.asarray(a.dist) == np.asarray(x.dist)).all()

def test_occupancy_and_edge_cost():
    cfg = room(41)[1]._replace(crowd=True)
    pos = _pos((10, 10)); alive = jnp.zeros(C.E, bool).at[0].set(True)
    occ = np.asarray(crowd.occupancy(cfg, 0, 0, 32, 32, pos, alive))
    assert occ.sum() == 9 and occ[9:12, 9:12].all()
    qi, qk = jnp.meshgrid(jnp.arange(32), jnp.arange(32), indexing="ij"); D = jnp.asarray(flow.DIRS)
    ec = np.asarray(crowd.edge_cost(cfg, 0, 0, 32, 32, (pos, alive), jnp.clip(qi[None] + D[:, 0, None, None], 0, 31), jnp.clip(qk[None] + D[:, 1, None, None], 0, 31)))
    assert abs(ec[0, 8, 10] - crowd.CROWD) < 1e-6 and abs(ec[4, 8, 9] - crowd.CROWD * 1.4142) < 1e-5 and ec[0, 20, 20] == 0

def test_field_bends_round_mate():
    w, cfg = room(41); cfg = cfg._replace(crowd=True, crowd_cost=20.); g = goal(5, 20)
    pos = _pos((14, 20)); alive = jnp.zeros(C.E, bool).at[0].set(True)
    base = np.asarray(flow.unpack_dist(flow.field(w, cfg, g).dist)); cr = np.asarray(flow.unpack_dist(flow.field(w, cfg, g, crowd=(pos, alive)).dist))
    assert (cr >= base - 1e-2)[np.isfinite(base)].all() and cr[25, 20] > base[25, 20] + .1, "behind the mate costs more (detour)"
    assert cr[25, 20] < base[25, 20] + 3, "but cheaper than walking through it"

def test_separation_pushes_apart():
    pos = jnp.zeros((4, 3)).at[:, 0].set(jnp.array([0., 1., 10., 0.])); alive = jnp.array([True, True, True, False])
    s = np.asarray(crowd.sep_jax(pos, alive, 3.0))
    assert s[0, 0] < 0 and s[1, 0] > 0 and (s[2] == 0).all() and (s[3] == 0).all()
    d = jnp.array([1., 0., 0.]); b = crowd.blend(d, jnp.array([-1., 0.]), 1.0); assert float(jnp.linalg.norm(b)) == pytest.approx(1.0) or float(jnp.linalg.norm(b)) == 0.0

def test_warp_sep_matches_jax_on_cpu():
    wp = pytest.importorskip("warp")
    from jax_arena import warp_kernels as WK
    rng = np.random.default_rng(1); B, E = 5, C.E
    pos = rng.uniform(0, 8, (B, E, 3)).astype(np.float32); alive = rng.random((B, E)) < .8
    got = WK.sep_numpy(pos, alive, 3.0, device="cpu")
    ref = np.stack([np.asarray(crowd.sep_jax(jnp.asarray(p), jnp.asarray(a), 3.0)) for p, a in zip(pos, alive)])
    assert np.abs(got - ref).max() < 1e-4 and np.abs(ref).max() > .1

# ---- mates-only steering (flow.steer(me=...), crowd.steer_adj)
def _st(fl, w, cfg, p, me): return flow.steer(fl, w, cfg, jnp.asarray(p, jnp.float64), me=me)

def test_single_echo_steers_like_crowd_off():
    w, cfg0 = room(41); g = goal(5, 20); cfg = cfg0._replace(crowd=True, crowd_cost=20.)
    alive = jnp.zeros(C.E, bool).at[0].set(True)
    for ex, ez in ((14, 20), (14, 17), (20, 25)):
        pos = _pos((ex, ez)); fo = flow.field(w, cfg, g, crowd=(pos, alive)); f0 = flow.field(w, cfg0, g)
        assert fo.ccell is not None and f0.ccell is None
        for dx, dz in ((0, 0), (1, 0), (-1, 0), (0, 1), (1, -1), (2, 2), (-1, -1), (3, 0)):
            p = [ex + dx + .5, float(C.FLOOR), ez + dz + .5]
            a, b = _st(f0, w, cfg0, p, 0), _st(fo, w, cfg, p, 0)
            cos = float(jnp.dot(a[0], b[0]))
            if dx <= 0:                                                                      # own cell and the goal side of it: exact (the field's detour round own box is only felt behind it)
                assert np.allclose(np.asarray(a[0]), np.asarray(b[0]), atol=5e-3), (ex, ez, dx, dz, a[0], b[0])
                assert (np.asarray(a[1]) == np.asarray(b[1])).all() and int(a[2]) == int(b[2])
            assert cos > .9, (ex, ez, dx, dz, a[0], b[0])               # elsewhere only the small detour (<0.3 s) differs, not the crowd penalty

def test_second_echo_avoids_first_columns():
    def build(b): b[:, :8, :] = C.STONE; b[:, 13:, :] = C.STONE                              # corridor along x, open z 8..12
    w, cfg0 = room(41, build); cfg = cfg0._replace(crowd=True, crowd_cost=20.); g = goal(5, 12)                       # goal off the axis: breaks the up / down tie when echo 1 sidesteps
    pos = _pos((20, 10), (23, 10)); alive = jnp.zeros(C.E, bool).at[:2].set(True)
    fo = flow.field(w, cfg, g, crowd=(pos, alive)); f0 = flow.field(w, cfg0, g)
    p = [22.5, float(C.FLOOR), 10.5]                                                         # echo 1 just behind echo 0 (columns x 19..21, z 9..11)
    d0 = np.asarray(_st(f0, w, cfg0, p, 1)[0]); d1 = np.asarray(_st(fo, w, cfg, p, 1)[0])
    assert d0[0] < -.5, d0                                                            # crowd off: straight at echo 0
    assert d1[2] > .5, d1                                                 # sidesteps round echo 0 instead of walking through it
    assert (np.asarray(_st(fo, w, cfg, p, 1)[1]) != np.asarray(_st(f0, w, cfg0, p, 1)[1])).any()
