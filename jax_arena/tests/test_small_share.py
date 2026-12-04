"""Cfg.small_share (worldgen.Gen.small_arena): small fenced arenas mixed into a full-size bank. CPU."""
import os; os.environ.setdefault("JAX_PLATFORMS", "cpu")
import math, numpy as np
from jax_arena import consts as C, worldgen
from jax_arena.state import Cfg

def cfgs(**o): return Cfg.load(terrain="mixed", W=112, D=112, spawn_dist=36., **o)

def test_share0_identical():
    c0, c1 = cfgs(), cfgs(small_share=0.0, small_size=24)
    for sd in (3 * 100003, 5 * 100003 + 1):
        a, b = worldgen.make_world(sd, c0), worldgen.make_world(sd, c1)
        assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    assert worldgen.make_bank(3, 4, c0).tfort is None

def test_share_half():
    cfg = cfgs(small_share=.5); n = 6; bank = worldgen.make_bank(3, n, cfg)
    tf = np.asarray(bank.tfort); ex = np.asarray(bank.exit); nest = np.asarray(bank.nest)
    S = cfg.small_size; lo = cfg.W // 2 - S // 2; hi = lo + S; small = [i for i in range(n) if int((i + 1) * .5) > int(i * .5)]
    assert small == [1, 3, 5] and list(~np.isnan(tf[:, 0])) == [i in small for i in range(n)]
    plain = worldgen.make_world(3 * 100003 + 0, cfgs())
    assert np.array_equal(plain["blocks"], np.asarray(bank.base[0]))                  # a non-small map is the old map
    for i in range(n):
        b = np.asarray(bank.base[i])
        fenced = (b[lo, lo:hi] == C.OBSIDIAN).all() and (b[lo:hi, hi - 1] == C.OBSIDIAN).all()
        assert fenced == (i in small)
        if i not in small: continue
        x, z = int(tf[i, 0]) - cfg.x0, int(tf[i, 2]) - cfg.z0
        assert (b[lo:lo + 2, lo:hi] == C.OBSIDIAN).all() and (b[lo:hi, hi - 2:hi] == C.OBSIDIAN).all() and (b[lo:hi, lo:lo + 2] == C.OBSIDIAN).all()
        assert (b[lo, lo, :] == C.OBSIDIAN).all()                                    # full height
        assert lo + 2 <= x < hi - 2 and lo + 2 <= z < hi - 2
        want = min(cfg.spawn_dist, .31 * S); d = math.hypot(tf[i, 0] - nest[i, 0], tf[i, 2] - nest[i, 2])
        assert abs(d - want) < 2.5, d
        y = int(tf[i, 1]) - C.Y0; assert not C.SOLID[b[x, z, y]] and not C.SOLID[b[x, z, y + 1]] and C.SOLID[b[x, z, y - 1]]
        ex_x, ex_z = int(ex[i, 0]) - cfg.x0, int(ex[i, 2]) - cfg.z0
        assert lo + 2 <= ex_x < hi - 2 and lo + 2 <= ex_z < hi - 2

def test_small_beats_tfort():
    cfg = cfgs(small_share=1.0, tfort_share=1.0, small_size=32); w = worldgen.make_world(3 * 100003, cfg, True, True)
    lo = cfg.W // 2 - 16; assert (w["blocks"][lo, lo:lo + 32] == C.OBSIDIAN).all()
    sp = w["tfort"] - np.array([cfg.x0, 0, cfg.z0], np.float32); assert lo + 2 <= sp[0] < lo + 30
