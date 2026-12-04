"""E2: python scripts/e2_pair.py runs/fix_audit TAG   (TAG = base | sgpi): fitness +-95% CI per policy and seed set, paired diff long1 - BC (pairs by world, round idx)."""
import json, sys, numpy as np
D, tag = sys.argv[1], sys.argv[2]
def fit(r): return 100 * r["kill"] - 10 * r["deaths"]
def ci(x): return 1.96 * np.std(x, ddof=1) / len(x) ** .5
allb, alll = [], []
for s in (900000, 1000000):
    R = {p: json.load(open(f"{D}/e2_{p}_{tag}_{s}.json")) for p in ("bc", "l1")}
    row = {p: {(r["world"], r["idx"]): r for r in R[p]["_rows"]} for p in R}
    for p in R:
        f = np.array([fit(r) for r in R[p]["_rows"]]); k = np.array([r["kill"] for r in R[p]["_rows"]]); d = np.array([r["deaths"] for r in R[p]["_rows"]])
        print(f"{tag} seed {s} {p}: n={len(f)} fitness {f.mean():.1f} +-{ci(f):.1f}  kill {k.mean():.3f}  deaths {d.mean():.2f}  round_s {R[p]['round_s']:.0f}")
    keys = sorted(set(row["bc"]) & set(row["l1"])); df = np.array([fit(row["l1"][k]) - fit(row["bc"][k]) for k in keys])
    fb = np.array([fit(r) for r in R["bc"]["_rows"]]); fl = np.array([fit(r) for r in R["l1"]["_rows"]])
    print(f"  diff long1-BC: paired {df.mean():+.1f} +-{ci(df):.1f} (n={len(df)}, corr {np.corrcoef([fit(row['bc'][k]) for k in keys], [fit(row['l1'][k]) for k in keys])[0, 1]:.2f}); unpaired {fl.mean() - fb.mean():+.1f} +-{1.96 * (fl.var(ddof=1) / len(fl) + fb.var(ddof=1) / len(fb)) ** .5:.1f}")
    allb += list(fb); alll += list(fl)
fb, fl = np.array(allb), np.array(alll)
print(f"{tag} pooled 2 seed sets: BC {fb.mean():.1f} +-{ci(fb):.1f}  long1 {fl.mean():.1f} +-{ci(fl):.1f}  diff {fl.mean() - fb.mean():+.1f} +-{1.96 * (fl.var(ddof=1) / len(fl) + fb.var(ddof=1) / len(fb)) ** .5:.1f}")
