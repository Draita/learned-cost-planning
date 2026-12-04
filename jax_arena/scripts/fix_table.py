"""Compact table of gap_diag json files: python scripts/fix_table.py runs/fix_audit/*.json  (kill, deaths, fitness, round s, contact4, +-95% CI of fitness from _rows)"""
import json, sys, numpy as np
print(f"{'name':28s} n    kill  deaths fit   +-CI  round_s  c4_s  escaped")
for f in sys.argv[1:]:
    d = json.load(open(f)); r = d["_rows"]; fit = np.array([100 * x["kill"] - 10 * x["deaths"] for x in r])
    print(f"{f.split('/')[-1][:-5]:28s} {len(r):<4d} {d['kill']:.3f} {d['deaths']:.2f}   {d['fitness']:6.1f} {1.96 * fit.std(ddof=1) / len(fit) ** .5:4.1f}  {d['round_s']:6.1f}  {d.get('contact4_s', float('nan')):5.1f}  {d['escaped']:.3f}")
