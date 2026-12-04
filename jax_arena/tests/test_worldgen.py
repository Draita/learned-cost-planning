import os, time
import numpy as np
import pytest
import jax.numpy as jnp
from jax_arena import consts as C, dump, world as W, worldgen as G
from jax_arena.state import Cfg, World

DUMP = os.path.join(os.path.dirname(__file__), "..", "..", "build-jaxdump", "dumps", "dump-Thread-0.jsonl")
CFG = Cfg()

def jw(w): return G.to_world(w)

def test_shapes_dtypes():
    w = G.make_world(1, CFG)
    assert w["blocks"].shape == (160, 160, C.H) and w["blocks"].dtype == np.uint8
    assert w["roof"].shape == (160, 160) and w["roof"].dtype == np.int32 and w["gh"].dtype == np.int32 and w["dark"].dtype == bool
    assert w["torch"].shape == (C.NTORCH, 3) and w["nest"].shape == (3,) and w["exit"].dtype == np.float32
    b = G.make_bank(1, 2, CFG)
    assert b.base.shape == (2, 160, 160, C.H) and b.torch_n.shape == (2,)

@pytest.mark.parametrize("terrain", ["flat", "forest", "hills", "mixed", "biomes"])
def test_nest_exit_standable(terrain):
    cfg = CFG._replace(terrain=terrain)
    for seed in (3, 4):
        w = G.make_world(seed, cfg); jwd = jw(w)
        for p in (w["nest"], w["exit"]):
            c = np.floor(p).astype(int)
            assert bool(W.standable(jwd, cfg, *c)), (terrain, seed, p)
        e, pl = G.spawn(w, cfg, np.random.default_rng(seed))
        assert e.shape == (cfg.echoes, 3) and pl.shape == (3,)
        for p in list(e) + [pl]: assert bool(W.standable(jwd, cfg, *np.floor(p).astype(int))), (terrain, p)

def test_tools_present():
    w = G.make_world(5, CFG._replace(terrain="mixed")); b = w["blocks"]
    for t in (C.LAVA, C.DOOR, C.FENCE, C.GATE, C.LADDER, C.LOG, C.LEAVES, C.WATER): assert (b == t).any(), t

def test_base():
    cfg = CFG._replace(terrain="flat", pillars=0, walls=0, tools=False); w = G.make_world(1, cfg)
    G.add_base(w, cfg, cfg.x0 + 30, cfg.z0 + 30, "obsidian")
    assert (w["blocks"] == C.OBSIDIAN).sum() > 50 and (w["blocks"] == C.DOOR).sum() == 2

@pytest.mark.skipif(not os.path.exists(DUMP), reason="no java dump")
def test_java_stats():
    d = dump.lines(DUMP, 1)[0]; jv = np.asarray(W.dense(dump.world(d), dump.room_cfg(d))); cfg = dump.room_cfg(d)
    def stats(b):
        s = (C.SOLID[b]).mean((0, 1)); return dict(bands=[s[i:i + 11].mean() for i in (0, 11, 22, 33)], water=(b == C.WATER).sum(), leaves=(b == C.LEAVES).sum(), log=(b == C.LOG).sum())
    j = stats(jv); ws = [stats(G.make_world(s, cfg._replace(terrain="biomes"))["blocks"]) for s in (1, 2, 3)]
    print("java", j); print("jax", ws)
    for k in ("water", "leaves", "log"):
        m = np.mean([x[k] for x in ws])
        f = 4 if k == "water" else 2.5  # one Java sample; value-noise biomes flood less than BigTerrain's
        assert j[k] / f <= m <= j[k] * f + 50, (k, j[k], m)
    for i in range(4):
        m = np.mean([x["bands"][i] for x in ws]); assert abs(m - j["bands"][i]) < max(.12, .4 * j["bands"][i]), (i, j["bands"], m)

def test_speed():
    t = time.time(); G.make_world(7, CFG._replace(terrain="biomes")); dt = time.time() - t
    print(f"biomes map {dt:.2f}s"); assert dt < 30
