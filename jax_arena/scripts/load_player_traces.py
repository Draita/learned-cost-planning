"""Loader + parity check for Java player traces (arena PlayerTrace.java, -Darena.ptrace=<dir>) -> arrays for player.bc_loss.
Record (little endian, 352 B): 83 f32 obs (player.obs layout) | i32 move 0-8, gait 0-2, verb 0-4, look 0-1 | i32 game tick. File p_<seed>_<gear>_<round>_<player>.bin.
Obs layout (PO=83): [0:3] (nest-pos)/(32,8,32); [3:6] (exit-pos)/(32,8,32); [6] hp/20; [7] loot ticks/300 (1 once looted); [8] looted; [9] min(blocks,16)/16;
[10] max(0,cd-charge)/12; [11:14] vel(blocks/tick)*5; [14:16] sin,cos yaw (look=(-sin,0,cos)); [16:18] flat dist nest, exit /32; [18] 0;
[19:44] 5x5 height grid (x-major, clip((top-y)/4,-2,2)); [44:68] view 6 x (vis,dx,dz,dist) in Java echo-list order (plain cone 55 deg + LOS, no realistic perception);
[68:83] 3 nearest echoes x (rel xyz/16, hp/20, 1) if within 32 and LOS. Gaps vs the JAX obs: echo slot order is Java list order; Java Room.solid vs JAX solid_col assumed equal.
Action mapping: move = compass of body wish (8 = no wish); gait sneak 1 / sprint 2; verb swing 1 > place 2 > break 3 > loot 4; look = 1 when yaw within 15 deg of the nearest
echo and the move dir is >30 deg off it. Java 'place' covers bridge/shelter/fence blocks, not only pillar/wall. Traces keep ticks t % 3 == 0 (obs = pre-tick state).
Usage: JAX_ARENA_H=44 JAX_PLATFORMS=cpu python scripts/load_player_traces.py <dir> [--fit N] [--width 83|88]"""
import glob, os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

PO, NA = 83, 4
NR = 5      # obs v2: 5 route features appended (arena.ptrace.route=true): unit dx, dz, dy/4 to the first waypoint, route length/32 (clip 4), goal = exit
def dtype(po): return np.dtype([("obs", "<f4", po), ("act", "<i4", NA), ("tick", "<i4")])
DT = dtype(PO)
NACT = (9, 3, 5, 2)

def round_key(f):
    """File p_<seed>_<gear>_<round>_<player>.bin -> (seed, gear, round): all players of one round share it."""
    return tuple(os.path.basename(f)[2:-4].split("_")[:3])

def _width(f, width):
    """Obs width: explicit `width` (PO or PO+NR), else read from the file size, which must be an exact multiple of exactly one known record (PO=83 -> 352 B, PO+NR=88 -> 372 B)."""
    if width is not None: assert width in (PO, PO + NR), width; return width
    sz = os.path.getsize(f); ok = [w for w in (PO, PO + NR) if sz % dtype(w).itemsize == 0]
    assert len(ok) == 1, f"{f}: {sz} B is ambiguous or not a multiple of a known record (pass width=83 or 88)"
    return ok[0]

def load(d, split_mod=10, width=None):
    """-> dict obs f32[N,PO], act i32[N,4], tick, round (id of the (seed, gear, round) key), is_val (SEED ids with id % split_mod == 0: every round/gear/player of one seed, i.e. one world, lands on the same side, no world leaks between train and val), seed (seed id)."""
    fs = sorted(glob.glob(os.path.join(d, "p_*.bin"))); o, a, t, r = [], [], [], []
    dt = dtype(_width(fs[0], width)); keys = {}; seeds = {}; sd = []
    for f in fs:
        x = np.fromfile(f, dt); k = keys.setdefault(round_key(f), len(keys))
        o.append(x["obs"]); a.append(x["act"]); t.append(x["tick"]); r.append(np.full(len(x), k, np.int32)); sd.append(np.full(len(x), seeds.setdefault(round_key(f)[0], len(seeds)), np.int32))
    out = dict(obs=np.concatenate(o), act=np.concatenate(a), tick=np.concatenate(t), round=np.concatenate(r), seed=np.concatenate(sd), files=fs)
    out["is_val"] = out["seed"] % split_mod == 0
    return out

def check(D):
    """Parity / sanity asserts against the JAX player format."""
    o, a = D["obs"], D["act"]
    assert o.shape[1] in (PO, PO + NR) and np.isfinite(o).all()
    try:
        from jax_arena import player as P
        assert P.PO == PO, (P.PO, PO); assert tuple(P.NACT) == NACT
    except ImportError: pass
    assert all(0 <= a[:, i].min() and a[:, i].max() < n for i, n in enumerate(NACT)), "action out of head range"
    assert np.allclose(o[:, 14] ** 2 + o[:, 15] ** 2, 1, atol=1e-4), "yaw sin/cos"
    assert o[:, 19:44].min() >= -2 and o[:, 19:44].max() <= 2
    assert np.allclose(o[:, 16], np.hypot(o[:, 0], o[:, 2]), atol=1e-4) and np.allclose(o[:, 17], np.hypot(o[:, 3], o[:, 5]), atol=1e-4), "flat dists"
    assert ((o[:, 8] == 0) | (o[:, 8] == 1)).all() and (o[:, 7] >= 0).all() and (o[:, 7] <= 1).all()
    ev = o[:, 68:83].reshape(-1, 3, 5); vw = o[:, 44:68].reshape(-1, 6, 4)
    assert ((ev[..., 4] == 0) | (ev[..., 4] == 1)).all() and (ev[ev[..., 4] == 0] == 0).all(), "ev mask"
    assert ((vw[..., 0] == 0) | (vw[..., 0] == 1)).all() and (vw[vw[..., 0] == 0] == 0).all(), "view mask"
    assert (np.where(vw[..., 0] == 1, vw[..., 3], 0) <= 64 + 1e-3).all()
    return {k: int((a[:, i] >= 0).sum()) for i, k in enumerate(("move", "gait", "verb", "look"))}

def summary(D):
    a = D["act"]; n = len(a)
    print(f"{n} samples, {len(D['files'])} files, {len(set(D['round'].tolist()))} rounds, val {int(D['is_val'].sum())}")
    for i, (nm, k) in enumerate(zip(("move", "gait", "verb", "look"), NACT)):
        print(nm, np.bincount(a[:, i], minlength=k).tolist())

def fit(D, n=1000, steps=60):
    """Tiny CPU sanity fit of player.bc_loss on n samples; returns (loss0, loss1)."""
    import jax, jax.numpy as jnp
    from jax_arena import player as P
    rs = np.random.RandomState(0); ix = rs.choice(len(D["obs"]), min(n, len(D["obs"])), replace=False)
    ob, ac = jnp.asarray(D["obs"][ix]), jnp.asarray(D["act"][ix])
    p = P.init_policy(jax.random.PRNGKey(0)); m = jax.tree_util.tree_map(jnp.zeros_like, p); v = m
    g = jax.jit(jax.value_and_grad(P.bc_loss)); l0 = float(P.bc_loss(p, ob, ac)); tm = jax.tree_util.tree_map
    for i in range(1, steps + 1):                      # plain Adam
        _, gr = g(p, ob, ac); m = tm(lambda a, b: .9 * a + .1 * b, m, gr); v = tm(lambda a, b: .999 * a + .001 * b * b, v, gr)
        p = tm(lambda w, a, b: w - 3e-3 * (a / (1 - .9 ** i)) / (jnp.sqrt(b / (1 - .999 ** i)) + 1e-8), p, m, v)
    return l0, float(P.bc_loss(p, ob, ac))

if __name__ == "__main__":
    d = sys.argv[1]; D = load(d, width=int(sys.argv[sys.argv.index("--width") + 1]) if "--width" in sys.argv else None); print("parity ok", check(D)); summary(D)
    if "--fit" in sys.argv: print("bc_loss fit (before, after):", fit(D, int(sys.argv[sys.argv.index("--fit") + 1])))
