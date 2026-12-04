"""Java twin of contact_diag.py's decision half: HuntBrain decisions from the Arena experience files (build/mappo/eval/<set>/<label>/exp + arena/geared.rounds.csv),
binned by the evidence age the policy sees (x[14], s; NaN = none) and early/late round phase (late = round tick >= 900, round start = end - rounds.csv ticks).
usage: contact_java.py EVAL_DIR [out.json]   (EVAL_DIR = build/mappo/eval/ref288n/bc4-v2). Reports decisions per round, chosen kind shares, mean seen age S[2], dist to the last seen place S[5]."""
import sys, os, glob, csv, json, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "mappo")); sys.path.insert(0, os.path.join(HERE, ".."))
import data as D
from net import XN
from jax_arena import consts as C
BN = ["fresh<5s", "5-30s", "30-60s", ">60s/none"]; EDGE = np.array([5., 30., 60.]); KN = C.KINDS
d = sys.argv[1]
rows = {(int(r["seed"]), int(r["round"])): r for r in csv.DictReader(open(os.path.join(d, "arena", "geared.rounds.csv")))}
Z = lambda *s: np.zeros(s)
ndec = Z(2, 4); deck = Z(2, 4, len(KN)); ev = Z(2, 4); s2 = Z(2, 4); s5 = Z(2, 4); n5 = Z(2, 4); off = Z(2, 4, len(KN)); rounds = 0
for f in sorted(glob.glob(os.path.join(d, "exp", "exp-*.bin"))):
    seed = int(re.search(r"-(\d+)\.bin", f).group(1))
    for rd in D.parse_file(f):
        if rd["end"] is None: continue
        r = rows.get((seed, rd["round"]))
        if r is None: continue
        rounds += 1; rs = rd["end"] - float(r["ticks"])
        for (tick, echo, n, chosen, logp, S, c, kind, xb, secs, hh, fl) in rd["D"]:
            x = np.frombuffer(np.ascontiguousarray(xb[chosen]).tobytes(), ">f4")[:XN]
            e = x[14]; b = 3 if not np.isfinite(e) else int(np.searchsorted(EDGE, e, side="right")); p = int(tick - rs >= 900)
            ndec[p, b] += 1; ev[p, b] += e if np.isfinite(e) else 0; s2[p, b] += S[2]
            if S[1] > 0: s5[p, b] += S[5]; n5[p, b] += 1
            k = int(kind[chosen]); deck[p, b, k] += 1 if k < len(KN) else 0
R = max(rounds, 1); q = lambda a, b: a / np.maximum(b, 1)
res = dict(rounds=rounds, bins=BN, phases=["early<900", "late>=900"], decisions_per_round=(ndec / R).round(2).tolist(), dec_kind_share=q(deck, deck.sum(-1, keepdims=True)).round(3).tolist(),
           mean_evidence_age_s=q(ev, ndec).round(1).tolist(), mean_seen_age_s=q(s2, ndec).round(1).tolist(), mean_dist_to_last_seen=q(s5, n5).round(1).tolist(), kinds=KN)
print(json.dumps(res))
if len(sys.argv) > 2: json.dump(res, open(sys.argv[2], "w"), indent=1)
