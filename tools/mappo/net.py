"""MAPPO actor/critic (same forward pass and input transform as lastnative.arena.mappo.Net) and JSON weight export."""
import json, os, numpy as np, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SN, CN, KINDS = 37, 48, 21
XN = len(json.load(open(os.path.join(HERE, "..", "..", "configs", "schema", "hunt_schema.json")))["names"])
IN = SN + 2 * XN + KINDS


def t_np(v):
    """Signed log compression, NaN -> 0 (float64 for parity checks)."""
    v = np.asarray(v, dtype=np.float32).astype(np.float64)
    return np.where(np.isnan(v), 0.0, np.sign(v) * np.log1p(np.abs(v)))


def t_torch(v):
    return torch.where(torch.isnan(v), torch.zeros_like(v), torch.sign(v) * torch.log1p(v.abs()))


def mlp(i, h, o, last_gain):
    m = nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))
    for l in (m[0], m[2]):
        nn.init.orthogonal_(l.weight, 2 ** 0.5); nn.init.zeros_(l.bias)
    nn.init.orthogonal_(m[4].weight, last_gain); nn.init.zeros_(m[4].bias)
    return m


def actor(h): return mlp(IN, h, 1, 0.01)
def critic(h): return mlp(CN, h, 1, 1.0)


def export(m, path):
    layers = [{"w": l.weight.detach().cpu().double().tolist(), "b": l.bias.detach().cpu().double().tolist()} for l in m if isinstance(l, nn.Linear)]
    tmp = path + ".tmp"
    json.dump({"layers": layers}, open(tmp, "w"))
    os.replace(tmp, path)


def load(m, path):
    ls = json.load(open(path))["layers"]
    with torch.no_grad():
        for l, d in zip([x for x in m if isinstance(x, nn.Linear)], ls):
            l.weight.copy_(torch.tensor(d["w"])); l.bias.copy_(torch.tensor(d["b"]))


def actor_input_np(s, x, kinds):
    """float64 reference input for one decision: s [SN], x [n,XN] (NaN allowed), kinds [n]."""
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    n = len(x)
    oh = np.zeros((n, KINDS)); oh[np.arange(n), kinds] = 1
    return np.concatenate([np.tile(t_np(s), (n, 1)), t_np(x), np.isnan(x).astype(np.float64), oh], axis=1)


def probs_np(layers, s, x, kinds):
    h = actor_input_np(s, x, kinds)
    for i, l in enumerate(layers):
        h = h @ np.array(l["w"]).T + np.array(l["b"])
        if i < len(layers) - 1: h = np.tanh(h)
    z = h[:, 0]; z = np.exp(z - z.max())
    return z / z.sum()
