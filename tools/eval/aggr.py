"""Aggression table from Campaign rounds.csv files: python tools/eval/aggr.py <label>=<folder> ... (variants core border armed). Rows without a value (-1) are skipped for first_*."""
import csv, statistics as st, sys
from pathlib import Path
COLS = [('kill', 'player dies %', 100), ('deaths', 'Echo deaths', 1), ('first_attempt', 'first attempt', 1), ('first_hit', 'first hit', 1), ('hits_pm', 'hits/min', 1),
        ('dmg_pm', 'dmg/min', 1), ('oos_pursue', 'oos pursue', 1), ('oos_gaveup', 'oos give-up', 1), ('oos_reacq', 'oos reacq', 1), ('coll_ticks', 'E-E coll ticks', 1)]
print(f'{"run":22}{"n":>5}' + ''.join(f'{c[1]:>15}' for c in COLS))
for a in sys.argv[1:]:
    label, folder = a.split('=')
    for v in ('core', 'border', 'armed'):
        p = Path(folder) / f'{v}.rounds.csv'
        if not p.exists(): continue
        rows = list(csv.DictReader(p.open()))
        out = []
        for k, _, mul in COLS:
            xs = []
            for r in rows:
                try: x = float(r[k])
                except (KeyError, ValueError): continue
                if k.startswith('first_') and x < 0: continue
                xs.append(x)
            out.append(f'{mul * st.mean(xs):15.1f}' if xs else f'{"n/a":>15}')
        print(f'{label + "/" + v:22}{len(rows):5}' + ''.join(out))
