"""Arena v3 calibration vs CraftGround combat/base.

Usage: python tools/eval/calib.py [folder with cg731.rounds.csv and dist.rounds.csv] [combat.jsonl]
Run first: gradlew campaign --args="configs/arena/calib.json build/arena/calib"  (see configs/arena/calib.json).
CG reference = build/craftground/results/combat.jsonl line 6 (the single run quoted as dealt 23.0 / taken 120.4 / deaths 4);
lines 2 and 7 are shown as the CG spread. CG has no first-hit field, so first_hit (Echo -> player, ticks) is Arena only.
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

folder = Path(sys.argv[1] if len(sys.argv) > 1 else 'build/arena/calib')
cg_file = Path(sys.argv[2] if len(sys.argv) > 2 else 'build/craftground/results/combat.jsonl')
M = [('dealt', 'Echo dmg to player'), ('dealt_raw', 'dmg pre-armor'), ('taken', 'dmg Echoes took'), ('deaths', 'Echo deaths'), ('first_hit', 'first hit tick'), ('first_attempt', 'first attempt'), ('kill', 'player dead')]


def load(name):
    p = folder / f'{name}.rounds.csv'
    return list(csv.DictReader(p.open())) if p.exists() else []


def col(rows, k):
    out = []
    for r in rows:
        try:
            v = float(r[k])
        except (KeyError, ValueError):
            continue
        if k in ('first_hit', 'first_attempt') and v < 0:
            continue  # no hit that round
        out.append(v)
    return out


def q(v):
    if len(v) < 2:
        return (v[0], v[0]) if v else (float('nan'),) * 2
    c = st.quantiles(v, n=4, method='inclusive')
    return c[0], c[2]


cg = [json.loads(l)['final'] for l in cg_file.read_text().splitlines() if l.strip()]
ref, lo, hi = cg[5], cg[1], cg[6]  # 1-based lines 6, 2, 7
one = load('cg731')
for vname in [v for v in ('dist', 'aim', 'ring') if load(v)]:
    dist = load(vname)
    print(f'\n== Arena variant {vname}: n={len(dist)} seeds; cg731 n={len(one)}')
    print(f'CraftGround {cg_file.name}: ref=line 6, spread=lines 2 and 7; Arena dist n={len(dist)} seeds, cg731 n={len(one)}')
    print(f'{"metric":20}{"CG ref":>8}{"CG l2":>8}{"CG l7":>8} | {"A seed731":>10}{"A mean":>8}{"A median":>9}{"A IQR":>14}{"err% mean":>10}{"err% med":>9}')
    for k, label in M:
        c = [x.get(k) for x in (ref, lo, hi)]
        d, s = col(dist, k), col(one, k)
        mean, med = (st.mean(d), st.median(d)) if d else (float('nan'),) * 2
        a, b = q(d) if d else (float('nan'),) * 2
        def err(x):
            return f'{100 * (x - c[0]) / c[0]:+.0f}%' if c[0] else '-'
        cgs = [f'{x:8.1f}' if x is not None else f'{"n/a":>8}' for x in c]
        print(f'{label:20}{"".join(cgs)} | {(f"{s[0]:.1f}" if s else "-"):>10}{mean:8.1f}{med:9.1f}{f"{a:.1f}-{b:.1f}":>14}{(err(mean) if c[0] is not None else "n/a"):>10}{(err(med) if c[0] is not None else "n/a"):>9}')
    print('\nCG has no first-hit field; first hit is Arena-only. Arena rows with no hit are excluded from first_hit.')
