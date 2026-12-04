import numpy as np, jax, jax.numpy as jnp
from jax_arena import consts as C, blocks as B, world as Wd
from jax_arena.state import Cfg, World

cfg = Cfg(W=16, D=16, x0=0, z0=0)
Y = C.Y0 + 10

def mk():
    b = np.zeros((16, 16, C.H), np.uint8)
    b[:, :, 0] = C.STONE
    b[8, 8, 10] = C.STONE; b[9, 8, 10] = C.STONE; b[0, 5, 10] = C.STONE; b[4, 4, 10] = C.OBSIDIAN
    b[3:6, 11:14, 20:23] = C.STONE; b[12, 12, 20] = C.OBSIDIAN  # blast cube at centre (4,12,Y0+21), obsidian outside
    z = jnp.zeros
    return World.build(blocks=jnp.asarray(b), roof=z((16, 16), jnp.int32), gh=z((16, 16), jnp.int32), dark=z((16, 16), bool), torch=z((C.NTORCH, 3), jnp.int32),
                 torch_n=jnp.int32(0), nest=z(3), exit=z(3), brk_cell=z((C.NBRK, 3), jnp.int32), brk_prog=z(C.NBRK), brk_on=z(C.NBRK, bool),
                 chg_cell=z((C.NCHG, 3), jnp.int32), chg_old=z(C.NCHG, jnp.uint8), chg_n=jnp.int32(0))

STONE = jnp.array([8, Y, 8], jnp.int32)
work = jax.jit(lambda w, c, s: B.work(w, cfg, c, s, True))

def test_break_ticks():
    w = mk(); rate = 3.0
    for t in range(1, 60):
        w, done = work(w, STONE, rate / 20)
        if bool(done): break
    assert t == 50 and int(Wd.at(w, cfg, 8, Y, 8)) == C.AIR and int(w.chg_n) == 1 and not bool(w.brk_on.any())

def test_shared():
    w = mk()
    for t in range(1, 60):
        w, d1 = work(w, STONE, 3 / 20); w, d2 = work(w, STONE, 3 / 20)   # two breakers per tick
        if bool(d1 | d2): break
    assert t == 25 and bool(d1) is False and bool(d2) is True and int(w.chg_n) == 1
    w = mk(); w, _ = work(w, STONE, 1.0); w, _ = work(w, jnp.array([9, Y, 8], jnp.int32), 1.0)  # separate slots
    assert int(w.brk_on.sum()) == 2

def test_obsidian_never():
    w = mk(); c = jnp.array([4, Y, 4], jnp.int32); rate = 3.0
    for _ in range(int(cfg.break_max * 20)): w, done = work(w, c, 0.0)   # touched but nothing added
    assert not bool(done)
    n = int(C.STRONG_SECONDS / rate * 20)
    for t in range(n - 1): w, done = work(w, c, rate / 20)
    assert not bool(done) and int(Wd.at(w, cfg, 4, Y, 4)) == C.OBSIDIAN
    # edge cells (outer wall / bottom layer) never break
    w2, d = work(mk(), jnp.array([0, Y, 5], jnp.int32), 1e6); assert not bool(d)
    w2, d = work(mk(), jnp.array([5, C.Y0, 5], jnp.int32), 1e6); assert not bool(d)
    # non-solid is done at once
    w2, d = work(mk(), jnp.array([6, Y, 6], jnp.int32), 0.0); assert bool(d) and int(w2.chg_n) == 0

def test_place_restore():
    w = mk(); b0 = np.array(Wd.dense(w, cfg))
    w = B.place(w, cfg, jnp.array([6, Y, 6], jnp.int32), C.STONE)
    w = B.place(w, cfg, STONE, C.LOG)                      # solid: refused
    assert int(Wd.at(w, cfg, 6, Y, 6)) == C.STONE and int(Wd.at(w, cfg, 8, Y, 8)) == C.STONE and int(w.chg_n) == 1
    w, _ = work(w, STONE, 99.0); w, _ = B.blast(w, cfg, jnp.array([4, Y + 11, 12], jnp.int32)); w, _ = work(w, jnp.array([1, Y, 1], jnp.int32), 1.0)
    w = B.place(w, cfg, jnp.array([7, Y, 7], jnp.int32), C.STONE, False)    # unlogged survives restore
    assert int(w.chg_n) > 3
    r = B.restore(w, cfg)
    exp = b0.copy(); exp[7, 7, 10] = C.STONE
    assert (np.array(Wd.dense(r, cfg)) == exp).all() and int(r.chg_n) == 0 and not bool(r.brk_on.any())

def test_blast():
    w = mk(); cell = jnp.array([4, Y + 11, 12], jnp.int32)   # centre of the stone 3x3x3 cube
    w2, n = B.blast(w, cfg, cell)
    assert int(n) == 19 and int(w2.chg_n) == 19              # 27 minus 8 corners (sqrt3 > 1.5)
    d = np.array(Wd.dense(w, cfg)) != np.array(Wd.dense(w2, cfg))
    exp = np.zeros_like(d)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if np.sqrt(dx * dx + dy * dy + dz * dz) <= 1.5: exp[4 + dx, 12 + dz, 21 + dy] = True
    assert (d == exp).all()
    # strong and out-of-range cells are kept; blast next to obsidian keeps it
    w3, n = B.blast(w, cfg, jnp.array([12, C.Y0 + 20, 12], jnp.int32)); assert int(n) == 0 and int(Wd.at(w3, cfg, 12, C.Y0 + 20, 12)) == C.OBSIDIAN

def test_blast_damage():
    for d in [0, .5, 1, 1.5, 1.99]:
        i = max(0, 1 - d / 2); assert float(B.blast_damage(jnp.float32(d))) == np.floor((i * i + i) / 2 * 14 + 1)
    assert float(B.blast_damage(jnp.float32(0))) == 15

def test_jit_vmap():
    from jax_arena import env
    A = env.WA                                                   # shared base: in_axes None (World is a tuple: wrap in_axes in a tuple)
    ws = jax.tree.map(lambda *a: jnp.stack(a), *[mk() for _ in range(4)])._replace(base=mk().base)
    cells = jnp.stack([jnp.array([8, Y, 8], jnp.int32)] * 4)
    secs = jnp.array([0.0, 3.0, 7.5, 10.0])
    w2, done = jax.jit(jax.vmap(lambda w, c, s: B.work(w, cfg, c, s, True), (A, 0, 0), out_axes=(A, 0)))(ws, cells, secs)
    assert done.tolist() == [False, False, True, True]
    w3, n = jax.jit(jax.vmap(lambda w: B.blast(w, cfg, jnp.array([4, Y + 11, 12], jnp.int32)), (A,), out_axes=(A, 0)))(w2)
    assert n.tolist() == [19] * 4
    r = jax.jit(jax.vmap(lambda w: B.restore(w, cfg), (A,), out_axes=A))(w3)
    d0 = np.array(Wd.dense(mk(), cfg))
    assert all((np.array(Wd.dense(jax.tree.map(lambda x: x[i], r._replace(base=None))._replace(base=r.base), cfg)) == d0).all() for i in range(4))
