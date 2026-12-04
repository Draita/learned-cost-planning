"""Learned pack director network (Cfg.director = "nn"): masked-logit MLP over director.observe's obs (OD) -> NA actions, one decision per director tick.
Weights json like the hunter nets: {"layers":[{"w":[in][out],"b":[out]},...], "kind":"director_nn"}. default_policy() loads $DIRECTOR_NN or runs/dir_nn.json and bakes the weights
into the jitted step; greedy = argmax of masked logits (illegal = -1e9), `sample` (module flag) samples instead (PPO collection)."""
import json, os
import numpy as np, jax, jax.numpy as jnp

SAMPLE = False
DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "dir_nn.json")

def init(key, od, na, hidden=(64, 64)):
    sz = (od,) + tuple(hidden) + (na,); ks = jax.random.split(key, len(sz) - 1); L = []
    for k, i, o in zip(ks, sz[:-1], sz[1:]):
        L.append({"w": jax.random.normal(k, (i, o), jnp.float32) * (2. / i) ** .5, "b": jnp.zeros(o, jnp.float32)})
    L[-1]["w"] = L[-1]["w"] * .01
    return {"layers": L}

def logits(p, o):
    x = o
    for l in p["layers"][:-1]: x = jnp.tanh(x @ l["w"] + l["b"])
    l = p["layers"][-1]; return x @ l["w"] + l["b"]

def apply(p, o, mask): return jnp.where(mask, logits(p, o), -1e9)

def save(p, path):
    json.dump({"kind": "director_nn", "layers": [{"w": np.asarray(l["w"], np.float64).tolist(), "b": np.asarray(l["b"], np.float64).tolist()} for l in p["layers"]]}, open(path, "w"))

def load(path):
    d = json.load(open(path)); return {"layers": [{"w": jnp.asarray(np.array(l["w"]), jnp.float32), "b": jnp.asarray(np.array(l["b"]), jnp.float32)} for l in d["layers"]]}

def policy(p, sample=False):
    def f(o, mask, key):
        lg = apply(p, o, mask)
        return (jax.random.categorical(key, lg) if sample and key is not None else jnp.argmax(lg)).astype(jnp.int32)
    return f

_CACHE = {}
def default_policy():
    path = os.environ.get("DIRECTOR_NN", DEFAULT)
    if path not in _CACHE: _CACHE[path] = policy(load(path), SAMPLE)
    return _CACHE[path]
