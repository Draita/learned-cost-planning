"""BC-distill the JAX player policy on Java realistic-player traces (scripts/load_player_traces.py), class-weighted, h = 0 per sample.
Usage: python scripts/distill_player.py <trace_dir> <out.npz> [--steps 4000] [--lr 2e-3] [--pw 0.5] [--width 83|88]  (val = whole rounds, split by (seed,gear,round); --width is needed only when a file size fits both record sizes) (weights w_c = clip((N / (K n_c)) ** pw, 1, 30) on the verb, look and gait heads)"""
import sys, os, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, jax, jax.numpy as jnp, optax
from jax_arena import player as P
import load_player_traces as L
a = sys.argv; steps = int(a[a.index("--steps") + 1]) if "--steps" in a else 4000; lr = float(a[a.index("--lr") + 1]) if "--lr" in a else 2e-3
pw = float(a[a.index("--pw") + 1]) if "--pw" in a else .5
wd = int(a[a.index("--width") + 1]) if "--width" in a else None
D = L.load(a[1], width=wd); L.check(D); L.summary(D); tr, va = ~D["is_val"], D["is_val"]
assert not set(D["seed"][tr].tolist()) & set(D["seed"][va].tolist()) and va.any() and tr.any(), "train/val must be disjoint non-empty seed (world) sets"
X, Y = jnp.asarray(D["obs"][tr]), jnp.asarray(D["act"][tr]); Xv, Yv = jnp.asarray(D["obs"][va]), jnp.asarray(D["act"][va])
W = []
for i, k in enumerate(P.NACT):
    n = np.bincount(D["act"][tr][:, i], minlength=k).astype(float) + 1; W.append(jnp.asarray(np.clip((n.sum() / (k * n)) ** (pw if i >= 1 else 0.), 1, 30), jnp.float32))
def loss(p, x, y):
    ls, _ = P.logits(p, x, jnp.zeros(x.shape[:-1] + (p["wh"].shape[0],)))
    return sum((-jnp.take_along_axis(jax.nn.log_softmax(l), y[:, i:i + 1], -1)[:, 0] * W[i][y[:, i]]).sum() / W[i][y[:, i]].sum() for i, l in enumerate(ls))
p = P.init_policy(jax.random.PRNGKey(0), po=X.shape[1]); opt = optax.adam(optax.cosine_decay_schedule(lr, steps)); s = opt.init(p)
@jax.jit
def upd(p, s, k):
    ix = jax.random.randint(k, (4096,), 0, X.shape[0]); l, g = jax.value_and_grad(loss)(p, X[ix], Y[ix]); u, s = opt.update(g, s); return optax.apply_updates(p, u), s, l
def evalv(p):
    ls, _ = P.logits(p, Xv, jnp.zeros((Xv.shape[0], p["wh"].shape[0]))); r = []
    for i, l in enumerate(ls):
        pr = np.asarray(jnp.argmax(l, -1)); y = np.asarray(Yv[:, i]); r.append((float((pr == y).mean()), {c: float((pr[y == c] == c).mean()) for c in range(P.NACT[i]) if (y == c).sum() > 0}))
    return r
k = jax.random.PRNGKey(1); t0 = time.time()
for i in range(steps):
    k, k1 = jax.random.split(k); p, s, l = upd(p, s, k1)
    if i % 500 == 0 or i == steps - 1: print(i, float(l), f"{time.time() - t0:.0f}s", flush=True)
for nm, (acc, rec) in zip(("move", "gait", "verb", "look"), evalv(p)): print(nm, "val acc", round(acc, 3), "recall by class", {c: round(v, 2) for c, v in rec.items()})
P.save_params(p, a[2])
