"""Writes the Java/Python parity fixture: random actor weights + random decisions (NaN as null) + the expected softmax from the numpy float64 reference.
Run:  python parity_check.py   -> echo_entity/arena/src/test/resources/mappo/parity.json  (MappoNetTest reads it)
"""
import json, os, numpy as np
import net as N

out = os.path.join(N.HERE, "..", "..", "arena", "src", "test", "resources", "mappo", "parity.json")
rng = np.random.default_rng(7)
H = 16
shapes = [(N.IN, H), (H, H), (H, 1)]
layers = [{"w": (rng.normal(size=(o, i)) * (1.0 / np.sqrt(i)) * 1.5).tolist(), "b": (rng.normal(size=o) * 0.2).tolist()} for i, o in shapes]
cases = []
for _ in range(12):
    n = int(rng.integers(2, 9))
    s = rng.normal(size=N.SN) * rng.choice([0.1, 1, 30], size=N.SN)
    x = rng.normal(size=(n, N.XN)) * rng.choice([0.1, 1, 50, 2000], size=N.XN)
    x[rng.random(x.shape) < 0.3] = np.nan
    kinds = rng.integers(0, N.KINDS, size=n)
    s32 = s.astype(np.float32).astype(np.float64); x32 = x.astype(np.float32).astype(np.float64)
    p = N.probs_np(layers, s32, x32, kinds)
    cases.append({"s": s32.tolist(), "x": [[None if np.isnan(v) else v for v in r] for r in x32], "kinds": kinds.tolist(), "probs": p.tolist()})
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump({"xn": N.XN, "sn": N.SN, "kinds": N.KINDS, "weights": {"layers": layers}, "cases": cases}, open(out, "w"))
print("wrote", out, "IN", N.IN, "XN", N.XN)
