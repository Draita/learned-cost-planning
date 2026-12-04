"""Weights round trip: JAX-trained weights json (train.ppo net.save) -> numpy reference (tools/mappo/net.probs_np, the forward MappoNetTest proves == Java Net) vs JAX obs.logits,
on random v2 decisions incl. NaN and commit inputs. Two steps (torch lives on the Windows python, jax in WSL):
  python scripts/weights_roundtrip.py ref W.json out.json     (Windows python: cases + reference probs)
  python scripts/weights_roundtrip.py jax W.json out.json     (WSL venv: max |p_jax - p_ref|)"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
mode, f, out = sys.argv[1:4]
if mode == "ref":
    sys.path.insert(0, os.path.join(H, "..", "..", "tools", "mappo")); import net as N
    d = json.load(open(f)); r = np.random.default_rng(5); cases = []
    for _ in range(300):
        n = int(r.integers(2, 12))
        s = (r.normal(size=N.SN) * r.choice([.1, 1, 30], size=N.SN)).astype(np.float32).astype(np.float64)
        x = r.normal(size=(n, N.XN)) * r.choice([.1, 1, 50, 2000], size=N.XN); x[r.random(x.shape) < .3] = np.nan; x = x.astype(np.float32).astype(np.float64)
        kinds = r.integers(0, N.KINDS, size=n)
        cm = np.stack([r.integers(0, 2, n), r.integers(0, 2, n), np.full(n, float(r.choice([0., 1.5, 12., 60.])))], 1).astype(np.float64)
        p, _ = N.probs_np(d, s, x, kinds, cm, None)
        cases.append(dict(s=s.tolist(), x=np.where(np.isnan(x), 1e300, x).tolist(), kinds=kinds.tolist(), cm=cm.tolist(), p=np.asarray(p).tolist()))
    json.dump(cases, open(out, "w"))
else:
    sys.path.insert(0, os.path.join(H, "..")); import jax, jax.numpy as jnp; from jax_arena import obs
    params = obs.load_net_json(f); worst = 0.
    for c in json.load(open(out)):
        x = np.array(c["x"]); x[x > 1e299] = np.nan; n = len(c["kinds"])
        lg, _ = obs.logits(params, jnp.asarray(c["s"], jnp.float32), jnp.asarray(x, jnp.float32), jnp.asarray(c["kinds"]), jnp.asarray(c["cm"], jnp.float32), jnp.ones(n, bool), jnp.zeros(0))
        worst = max(worst, float(np.abs(np.asarray(jax.nn.softmax(lg)) - np.asarray(c["p"])).max()))
    print(f, "max |p_jax - p_java_ref| =", worst)
