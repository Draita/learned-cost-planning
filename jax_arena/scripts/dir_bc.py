"""BC for the learned director: masked cross-entropy of director_nn on teacher (obs, mask, act) logs (runs/dirnn/d_*.npz). Held-out = last 10% of rows by file order of seeds
(whole files: --holdout-file). Usage (CPU): JAX_PLATFORMS=cpu python scripts/dir_bc.py --data 'runs/dirnn/d_*.npz' --out runs/dir_nn.json [--epochs 60]"""
import argparse, glob, os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, jax, jax.numpy as jnp
from jax_arena import director_nn as N, director as D

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", default="64,64"); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--bs", type=int, default=1024); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); fs = sorted(glob.glob(a.data)); assert fs, "no data"
    ld = [np.load(f) for f in fs]; hold = ld[-1]; tr = ld[:-1] or ld
    cat = lambda L, k: np.concatenate([d[k] for d in L])
    X, M, Y = cat(tr, "obs").astype(np.float32), cat(tr, "mask"), cat(tr, "act").astype(np.int32)
    Xh, Mh, Yh = hold["obs"].astype(np.float32), hold["mask"], hold["act"].astype(np.int32)
    print("train", len(Y), "held-out", len(Yh), "files", fs); print("act hist train", np.bincount(Y, minlength=D.NA).tolist(), "majority acc held", np.bincount(Yh).max() / len(Yh))
    p = N.init(jax.random.PRNGKey(a.seed), X.shape[1], D.NA, tuple(int(h) for h in a.hidden.split(",")))
    def loss(p, x, m, y):
        lg = jax.nn.log_softmax(N.apply(p, x, m)); return -jnp.take_along_axis(lg, y[:, None], 1).mean()
    mom = jax.tree_util.tree_map(jnp.zeros_like, p); vel = jax.tree_util.tree_map(jnp.zeros_like, p)
    @jax.jit
    def step(p, mom, vel, t, x, m, y, lr):
        l, g = jax.value_and_grad(loss)(p, x, m, y)
        mom = jax.tree_util.tree_map(lambda m_, g_: .9 * m_ + .1 * g_, mom, g); vel = jax.tree_util.tree_map(lambda v_, g_: .999 * v_ + .001 * g_ ** 2, vel, g)
        p = jax.tree_util.tree_map(lambda p_, m_, v_: p_ - lr * (m_ / (1 - .9 ** t)) / (jnp.sqrt(v_ / (1 - .999 ** t)) + 1e-8), p, mom, vel); return p, mom, vel, l
    acc = jax.jit(lambda p, x, m, y: (jnp.argmax(N.apply(p, x, m), -1) == y).mean())
    rng = np.random.default_rng(a.seed); n = len(Y); t = 0; nb = max(n // a.bs, 1)
    for ep in range(a.epochs):
        perm = rng.permutation(n); lr = a.lr * (.5 * (1 + np.cos(np.pi * ep / a.epochs)) * .95 + .05)
        for i in range(nb):
            ix = perm[i * a.bs:(i + 1) * a.bs]; t += 1; p, mom, vel, l = step(p, mom, vel, t, X[ix], M[ix], Y[ix], lr)
        if ep % 10 == 9 or ep == a.epochs - 1: print(f"ep {ep+1} loss {float(l):.4f} train acc {float(acc(p, X[:50000], M[:50000], Y[:50000])):.4f} held acc {float(acc(p, Xh, Mh, Yh)):.4f}", flush=True)
    pr = np.asarray(jnp.argmax(N.apply(p, Xh, Mh), -1)); cm = np.zeros((D.NA, D.NA), int); np.add.at(cm, (Yh, pr), 1); print("held confusion rows=teacher\n", cm)
    ns = Yh != D.A_STRIKE; print(f"held acc over all {float((pr == Yh).mean()):.4f}; over non-STRIKE teacher decisions ({int(ns.sum())}) {float((pr[ns] == Yh[ns]).mean()):.4f}")
    N.save(p, a.out); print("saved", a.out)

if __name__ == "__main__": main()
