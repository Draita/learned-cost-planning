"""Shared base + bit planes + hash overlay: random write sequences keep the planes equal to C.SOLID / C.OPAQUE of a dense reference,
world.at / window match it, restore (blocks.restore and env._restore) returns to the base."""
import numpy as np, jax, jax.numpy as jnp
from jax_arena import consts as C, blocks as B, world as Wd, env
from jax_arena.state import Cfg, World
from test_blocks import mk

cfg = Cfg(W=16, D=16, x0=0, z0=0)
NB = [C.AIR, C.STONE, C.LOG, C.GLASS, C.WATER, C.FENCE, C.DOOR, C.LADDER, C.OBSIDIAN]

def bits(plane):
    p = np.asarray(plane); y = np.arange(C.H)
    return ((p[:, :, y >> 5] >> (y & 31).astype(np.uint32)) & 1).astype(bool)

def check(w, ref):
    assert (bits(w.solid) == C.SOLID[ref]).all() and (bits(w.opq) == C.OPAQUE[ref]).all()
    assert (np.asarray(Wd.dense(w, cfg)) == ref).all()

def test_random_writes_match_dense():
    rng = np.random.default_rng(0); w = mk(); ref = np.array(Wd.dense(w, cfg)); ref0 = ref.copy()
    wr = jax.jit(lambda w, i, k, y, b, d: B.write(w, cfg, i, k, y, b, d))
    for t in range(120):
        i, k, y = (int(v) for v in (rng.integers(16), rng.integers(16), rng.integers(C.H))); b = int(rng.choice(NB)); d = bool(rng.random() < .9)
        w = wr(w, i, k, y, b, d)
        if d: ref[i, k, y] = b
    check(w, ref)
    # type reads through world.at (world coordinates) and the windowed read
    ii, kk, yy = rng.integers(0, 16, 500), rng.integers(0, 16, 500), rng.integers(0, C.H, 500)
    got = np.asarray(jax.vmap(lambda a, b, c: Wd.at(w, cfg, a, c + C.Y0, b))(ii, kk, yy)); assert (got == ref[ii, kk, yy]).all()
    assert (np.asarray(Wd.window(w, cfg, 3, 5, 8, 6)) == ref[3:11, 5:11]).all()
    # out of the box: stone below / outside, air above
    assert int(Wd.at(w, cfg, -1, 20, 3)) == C.STONE and int(Wd.at(w, cfg, 3, C.Y0 - 1, 3)) == C.STONE and int(Wd.at(w, cfg, 3, C.Y0 + C.H, 3)) == C.AIR
    # blocks.restore as writes returns every logged cell (no change log here: only the logged-by-_set path is restored)
    assert int(w.ovl_n) == int((np.asarray(w.ovl) >= 0).sum())

def test_set_log_restore_both_paths():
    rng = np.random.default_rng(1); w0 = mk(); ref0 = np.array(Wd.dense(w0, cfg)); w = w0
    st = jax.jit(lambda w, c, b, d: B._set(w, cfg, c, b, d, True))
    for t in range(120):
        c = jnp.array([rng.integers(16), rng.integers(C.H) + C.Y0, rng.integers(16)], jnp.int32)
        w = st(w, c, int(rng.choice(NB)), bool(rng.random() < .9))
    assert not (np.asarray(Wd.dense(w, cfg)) == ref0).all()
    r1 = B.restore(w, cfg); check(r1, ref0)
    r2 = env._restore(w, cfg, jnp.asarray(True)); check(r2, ref0)
    assert int(r2.ovl_n) == 0 and int(r2.chg_n) == 0
    r3 = env._restore(w, cfg, jnp.asarray(False)); assert (np.asarray(Wd.dense(r3, cfg)) == np.asarray(Wd.dense(w, cfg))).all()
    assert (np.asarray(r3.solid) == np.asarray(w.solid)).all()

def test_overflow_keeps_planes_exact():
    # a full probe window drops the type entry only; planes stay exact
    w = mk(); ref = np.array(Wd.dense(w, cfg)); wr = jax.jit(lambda w, i, k, y, b: B.write(w, cfg, i, k, y, b, True))
    w = w._replace(ovl=jnp.arange(C.NOV, dtype=jnp.int32) * 0 + (jnp.int32(1) << 28))   # every slot occupied by a foreign cell
    w = wr(w, 2, 3, 4, C.STONE); ref[2, 3, 4] = C.STONE
    assert (bits(w.solid) == C.SOLID[ref]).all() and (bits(w.opq) == C.OPAQUE[ref]).all()
