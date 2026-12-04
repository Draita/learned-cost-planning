"""Bins Java per-Echo-step dump (arena.contactDump) by contact age: fresh<100 / 100-600 / 600-1200 / >1200|none ticks, early/late (round tick >=900).
cols: arena,round,rtick,echo,activity,hp,dist,contact_age,seen_age,hint_age,d(lastseen->player),d(hint->player),known,seenNow. usage: contact_java_dump.py dump.csv [out.json]"""
import sys, json, collections
import numpy as np
a = np.genfromtxt(sys.argv[1], delimiter=",", dtype=str, invalid_raise=False)
a = a[[len(r) >= 14 for r in a]] if a.ndim == 1 else a
rt = a[:, 2].astype(float); dist = a[:, 6].astype(float); ca = a[:, 7].astype(float); hint = a[:, 9].astype(float); dls = a[:, 10].astype(float); dh = a[:, 11].astype(float)
act = a[:, 4]; known = a[:, 12].astype(float)
rounds = len(set(map(tuple, a[:, :2]))); E = [100, 600, 1200]
b = np.where(ca < 0, 3, np.searchsorted(E, ca, side="right")); ph = (rt >= 900).astype(int); out = {"rounds": rounds}
for p in (0, 1):
    for k in range(4):
        m = (b == k) & (ph == p); n = max(m.sum(), 1)
        hs = m & (hint >= 0); ls = m & (dls >= 0)
        c = collections.Counter(act[m]); tot = sum(c.values()) or 1
        out[f"{'EL'[p]}{k}"] = dict(steps_per_round=round(m.sum() * 20 / rounds, 1), dist=round(dist[m].mean() if m.any() else 0, 1), known=round(known[m].mean() if m.any() else 0, 2),
            hint_share=round(hs.sum() / n, 2), hint_err=round(dh[hs].mean() if hs.any() else 0, 1), hint_age=round(hint[hs].mean() if hs.any() else 0, 0), belief_err=round(dls[ls].mean() if ls.any() else 0, 1),
            act={k_: round(v / tot, 2) for k_, v in c.most_common(5)})
print(json.dumps(out, indent=1))
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], "w"), indent=1)
