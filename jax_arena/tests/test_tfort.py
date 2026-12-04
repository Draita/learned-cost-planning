"""T-fortress (jax_arena/tfort.py): layout invariants, Java parity (shared golden with arena TFortTest), map-bank integration. CPU."""
import json, os
from collections import deque
import numpy as np, jax
import jax.numpy as jnp
from jax_arena import consts as C, tfort, worldgen, env
from jax_arena.state import Cfg

GOLD = os.path.join(os.path.dirname(__file__), "..", "..", "arena", "src", "test", "resources", "echo", "tfort_golden.json")
PASS = {C.AIR, C.DOOR, C.LADDER}

def grid(lay):
    return {(x, y, z): t for x, y, z, t in lay["cells"]}

def reach_out(lay):
    """Walk (feet at y 0, 2 free cells, solid floor below, doors open) from the spawn to outside the pad."""
    g = grid(lay); R = lay["radius"]; sx, sz = lay["spawn"]
    ok = lambda x, z: g.get((x, 0, z), C.AIR) in PASS and g.get((x, 1, z), C.AIR) in PASS and C.SOLID[g.get((x, -1, z), C.STONE)] and g.get((x, -1, z), C.STONE) != C.LAVA
    seen = {(sx, sz)}; q = deque(seen)
    assert ok(sx, sz)
    while q:
        x, z = q.popleft()
        if max(abs(x), abs(z)) >= R: return True
        for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (x + a, z + b)
            if n not in seen and ok(*n): seen.add(n); q.append(n)
    return False

def test_deterministic_and_varied():
    assert tfort.layout(5) == tfort.layout(5)
    ps = [tuple(tfort.layout(s)["params"].values()) for s in range(40)]
    assert len(set(ps)) > 20
    for k in ("rot", "L1", "L2", "moat", "doors", "arm"): assert len({p[list(tfort.layout(0)["params"]).index(k)] for p in ps}) >= 2

def test_invariants():
    for s in range(60):
        l = tfort.layout(s); g = grid(l); types = set(g.values())
        assert C.LAVA in types and C.DOOR in types and C.STONE in types      # moat, narrow doors; towers: ladder or 1x1 pillar
        assert l["radius"] <= 16 and 1 <= l["params"]["doors"] <= 3
        assert reach_out(l), f"seed {s}: player cannot walk out"            # exit stays reachable through a door + causeway
        sx, sz = l["spawn"]; assert g.get((sx, 3, sz), C.AIR) == C.AIR and g.get((sx, -1, sz), C.STONE) == C.STONE
    assert sum(C.OBSIDIAN in set(grid(tfort.layout(s)).values()) for s in range(60)) > 20

def test_java_golden():
    gold = json.load(open(GOLD))
    for s, v in gold.items():
        l = tfort.layout(int(s)); assert [list(c) for c in l["cells"]] == v["cells"] and list(l["spawn"]) == v["spawn"] and l["radius"] == v["radius"]

def cfgf(**o): return Cfg.load(terrain="mixed", W=112, D=112, spawn_dist=36., tfort_share=1.0, **o)

def test_bank_and_reset():
    cfg = cfgf(); bank = worldgen.make_bank(3, 2, cfg)
    assert bank.tfort.shape == (2, 3) and not np.isnan(np.asarray(bank.tfort)).any()
    for i in range(2):
        w = worldgen.take(bank, jnp.array([i, i]))
        w1 = jax.tree.map(lambda a: a[0], w)._replace(base=bank.base)
        b = np.asarray(bank.base[i]); sp = np.asarray(bank.tfort[i]); x, z, y = int(sp[0]) - cfg.x0, int(sp[2]) - cfg.z0, int(sp[1]) - C.Y0
        assert (b == C.LAVA).sum() > 50 and (b == C.DOOR).sum() >= 2
        assert b[x, z, y] == C.AIR and C.SOLID[b[x, z, y - 1]] and not C.SOLID[b[x, z, y + 1]]
        st = env.reset(jax.random.PRNGKey(0), cfg, w1)
        assert np.allclose(np.asarray(st.players.pos[0]), sp)
        assert np.hypot(sp[0] - np.asarray(w1.nest)[0], sp[2] - np.asarray(w1.nest)[2]) >= 18

def test_share_and_default_identical():
    cfg = cfgf(); cfg2 = Cfg.load(terrain="mixed", W=112, D=112, spawn_dist=36., tfort_share=.25)
    b = worldgen.make_bank(3, 8, cfg2); n = ~np.isnan(np.asarray(b.tfort)[:, 0]); assert n.sum() == 2 and n[3] and n[7]
    c0 = Cfg.load(terrain="mixed", W=112, D=112, spawn_dist=36.); b0 = worldgen.make_bank(3, 1, c0)
    assert b0.tfort is None
    w0 = worldgen.make_world(3 * 100003, c0); w1 = worldgen.make_world(3 * 100003, Cfg.load(terrain="mixed", W=112, D=112, spawn_dist=36., tfort_share=.5))
    assert np.array_equal(w0["blocks"], w1["blocks"])                       # a non-fort map of a tfort bank is the old map (separate rng stream)
