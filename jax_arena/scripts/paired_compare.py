"""Paired comparison of two yardstick runs made with --shared-rng (gap_diag.py / dir_parity.py --out files, or a bare JSON list of rows).
Rows join on (seed, world, round); with shared RNG both runs saw identical worlds/player/director randomness, so the paired CI is much tighter than the unpaired one.
Usage: python scripts/paired_compare.py A.json B.json [--cols kill,ttk,deaths,p_hp_lost,hits,escaped] [--boot 4000]   (diff = B - A)"""
import argparse, json, sys
import numpy as np

def load(p):
    d = json.load(open(p)); r = d["_rows"] if isinstance(d, dict) else d
    return {(x.get("seed"), x.get("world"), x.get("round", x.get("idx"))): x for x in r}

def col(rows, keys, c): return np.array([np.nan if rows[k].get(c) is None else rows[k][c] for k in keys], float)

def paired(a, b, boot=4000, seed=0):
    m = ~(np.isnan(a) | np.isnan(b)); a, b = a[m], b[m]; d = b - a; n = len(d)
    if n < 2: return dict(n=n, diff=float("nan"), p_lo=float("nan"), p_hi=float("nan"), u_lo=float("nan"), u_hi=float("nan"))
    rng = np.random.default_rng(seed); ix = rng.integers(0, n, (boot, n)); bm = d[ix].mean(1)
    se_u = np.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n)
    return dict(n=n, diff=float(d.mean()), p_lo=float(np.percentile(bm, 2.5)), p_hi=float(np.percentile(bm, 97.5)), u_lo=float(d.mean() - 1.96 * se_u), u_hi=float(d.mean() + 1.96 * se_u))

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("A"); ap.add_argument("B"); ap.add_argument("--cols", default="kill,ttk,deaths,p_hp_lost,hits,escaped"); ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args(argv); A, B = load(a.A), load(a.B); keys = sorted(set(A) & set(B), key=str)
    print(f"paired rows: {len(keys)} (A {len(A)}, B {len(B)}); diff = B - A; paired = bootstrap 95% CI of the mean pair diff, unpaired = normal 95% CI of the independent-samples diff")
    out = {}
    for c in a.cols.split(","):
        if not keys or all(c not in A[k] for k in keys): continue
        r = paired(col(A, keys, c), col(B, keys, c), a.boot); out[c] = r
        wp, wu = r["p_hi"] - r["p_lo"], r["u_hi"] - r["u_lo"]
        print(f"{c:10s} n={r['n']:4d} diff {r['diff']:+.4f}  paired [{r['p_lo']:+.4f},{r['p_hi']:+.4f}]  unpaired [{r['u_lo']:+.4f},{r['u_hi']:+.4f}]  width ratio {wp / wu if wu else float('nan'):.2f}")
    return out

if __name__ == "__main__": main()
