"""Campaign rows -> learning-curve tables (block means over rounds) and a whole-run table with seed-level bootstrap CIs.

Usage: python tools/eval/curves.py build/arena/campaign [--block=10] [--ref=base] [--cols=kill,deaths,...] [--plot=out.png]
Input: <dir>/<variant>.rounds.csv (Campaign output; one row per seed and round). Rates are per round, averaged per seed first,
then over seeds. `*` = 95% bootstrap CI of (variant - ref) over seeds excludes 0 (paired by seed).
"""
import random
import sys
from pathlib import Path

import pandas as pd

args = [a for a in sys.argv[1:] if not a.startswith('--')]
opt = {a.split('=')[0][2:]: (a.split('=', 1)[1] if '=' in a else True) for a in sys.argv[1:] if a.startswith('--')}
folder = Path(args[0] if args else 'build/arena/campaign')
block = int(opt.get('block', 10))
ref = opt.get('ref', None)
cols = opt.get('cols', 'kill,looted,deaths,dealt,taken,first_attempt,first_hit,hits_pm,dmg_pm,oos_pursue,oos_gaveup,oos_reacq,oos_give_ticks,coll_ticks,strikes,flank_hits,simultaneous,attempts,hesitations,strikes_after_loss,hunt_after_loss,avoids,collisions,help_sent,war_size,pop_end,alliances').split(',')

data = {}
for p in sorted(folder.glob('*.rounds.csv')):
    d = pd.read_csv(p)
    for c in ('first_strike', 'first_attempt', 'first_hit', 'oos_give_ticks'):
        if c in d: d[c] = d[c].where(d[c] >= 0)
    d['hes_rate'] = d['hesitations'] / d['attempts'].clip(lower=1)
    d['atk_per_hunt'] = d['attempts']
    data[p.name[:-len('.rounds.csv')]] = d
if ref is None or ref not in data:
    ref = next(iter(data)) if data else None


def boot(a, b, n=1000):
    """95% CI of mean(a-b) over paired seeds."""
    rnd = random.Random(0)
    diff = [x - y for x, y in zip(a, b)]
    m = [sum(rnd.choice(diff) for _ in diff) / len(diff) for _ in range(n)]
    m.sort()
    return m[int(.025 * n)], m[int(.975 * n)]


def per_seed(d, c):
    return d.groupby('seed')[c].mean()


print(f'== whole run (all rounds), mean over seeds; ref = {ref}')
head = ['variant', 'seeds', 'rounds'] + cols
rows = [head]
for name, d in data.items():
    line = [name, str(d.seed.nunique()), str(d['round'].max() + 1)]
    for c in cols:
        v = per_seed(d, c)
        cell = f'{v.mean():.2f}'
        if name != ref and len(v) == len(per_seed(data[ref], c)) and len(v) > 2:
            lo, hi = boot(v.values, per_seed(data[ref], c).values)
            if lo > 0 or hi < 0:
                cell += '*'
        line.append(cell)
    rows.append(line)
w = [max(len(r[i]) for r in rows) for i in range(len(head))]
for r in rows:
    print('  '.join(c.ljust(x) for c, x in zip(r, w)))

print(f'\n== learning curve: blocks of {block} rounds (mean over seeds)')
cc = [c for c in ('kill', 'deaths', 'dealt', 'taken', 'hes_rate', 'hunt_after_loss', 'pop_end') if c in data[ref].columns]
for name, d in data.items():
    d = d.assign(blk=d['round'] // block)
    t = d.groupby(['seed', 'blk'])[cc].mean().groupby('blk').mean()
    print(f'-- {name}')
    print(t.round(2).to_string())

if opt.get('plot'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for i, c in enumerate(['kill', 'deaths', 'taken', 'hes_rate']):
        for name, d in data.items():
            s = d.assign(blk=d['round'] // block).groupby(['seed', 'blk'])[c].mean().groupby('blk').mean()
            ax[i].plot(s.index * block, s.values, label=name)
        ax[i].set_title(c)
        ax[i].set_xlabel('round')
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(opt['plot'], dpi=110)
    print('plot ->', opt['plot'])
