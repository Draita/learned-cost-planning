"""Arena rows -> table with 95% bootstrap CIs vs a reference variant, CPU per component, optional plot.

Usage: python tools/eval/aggregate.py build/arena/sweep [--ref baseline] [--plot out.png]
Columns reuse CraftGround names (deaths, dealt, taken, vetoes, msgs.s, hunting_max); see tools/craftground/aggregate.py.
"""
import json
import random
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith('--')]
opt = {a.split('=')[0][2:]: (a.split('=', 1)[1] if '=' in a else True) for a in sys.argv[1:] if a.startswith('--')}
folder = Path(args[0] if args else 'build/arena/sweep')
ref = opt.get('ref', 'baseline')
rows = {p.stem: [json.loads(l) for l in p.read_text().splitlines() if l.strip()] for p in sorted(folder.glob('*.jsonl'))}

METRICS = [('kill', lambda r: r['player_dead']), ('deaths', lambda r: r['deaths']), ('dealt', lambda r: r['dealt']), ('taken', lambda r: r['taken']),
           ('simul', lambda r: r['simultaneous']), ('back', lambda r: r['back_hit_rate']), ('arr_spread', lambda r: r['arrival_spread']),
           ('ang_spread', lambda r: r['angular_spread']), ('gap', lambda r: r['longest_gap']), ('hunt_max', lambda r: r['hunting_max']),
           ('vetoes', lambda r: r['vetoes']), ('msgs_s', lambda r: r['msgs']['s'])]


def vals(rs, f):
    return [v for v in (f(r) for r in rs) if v is not None]


def mean(v):
    return sum(v) / len(v) if v else float('nan')


def ci_diff(a, b, n=1000):
    """95% bootstrap CI of mean(a) - mean(b), paired by seed when both have the same length."""
    if not a or not b:
        return None
    rnd, d = random.Random(0), []
    paired = len(a) == len(b)
    for _ in range(n):
        if paired:
            idx = [rnd.randrange(len(a)) for _ in a]
            d.append(mean([a[i] for i in idx]) - mean([b[i] for i in idx]))
        else:
            d.append(mean([rnd.choice(a) for _ in a]) - mean([rnd.choice(b) for _ in b]))
    d.sort()
    return d[int(.025 * n)], d[int(.975 * n)]


head = ['variant', 'n'] + [m for m, _ in METRICS]
table = [head]
for name, rs in rows.items():
    line = [name, str(len(rs))]
    for m, f in METRICS:
        v = vals(rs, f)
        cell = f'{mean(v):.2f}' if v else '-'
        if name != ref and ref in rows and m in ('kill', 'deaths', 'dealt', 'simul', 'arr_spread'):
            c = ci_diff(v, vals(rows[ref], f))
            if c and (c[0] > 0 or c[1] < 0):
                cell += '*'  # 95% CI of the difference to ref excludes 0
        line.append(cell)
    table.append(line)
w = [max(len(r[i]) for r in table) for i in range(len(head))]
for r in table:
    print('  '.join(c.ljust(x) for c, x in zip(r, w)))
print(f'\n* = 95% bootstrap CI of the difference to {ref} excludes 0 (paired by seed)\n')

comp = ['perception', 'comms', 'decide', 'kin', 'talk', 'explore', 'territory', 'body']
print('us per tick (all Echoes) by component (noisy: wall clock under parallel load)')
print('variant'.ljust(22) + ''.join(c.rjust(11) for c in comp))
for name, rs in rows.items():
    ticks = sum(r['ticks'] for r in rs) or 1
    print(name.ljust(22) + ''.join(f"{sum(r['cpu_ns'][c] for r in rs) / ticks / 1e3:11.1f}" for c in comp))

if opt.get('plot'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    names = list(rows)
    for i, (m, f) in enumerate([METRICS[0], METRICS[4], METRICS[6]]):
        ax[i].bar(names, [mean(vals(rows[n], f)) for n in names], color='#4c78a8')
        ax[i].set_title(m)
        ax[i].tick_params(axis='x', rotation=60)
    fig.tight_layout()
    fig.savefig(opt['plot'], dpi=110)
    print('plot ->', opt['plot'])
