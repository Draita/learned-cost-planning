"""Campaign rounds CSVs -> coop ranking table (paired vs baseline).

Usage: python tools/eval/coop_agg.py <out dir(s)...> [--ref=baseline] [--sort=kill] [--md]
Rows are (seed, round) pairs; CI = 95% bootstrap of the paired difference (rounds resampled; `seedCI` = same with seeds as clusters, the honest one for n<8 seeds).
Columns: kill% (player death), ttk (ticks, kills only), deaths (Echoes lost/round), simul, back% (strikes from behind), fs (first strike tick), hes (hesitations/round),
coll (Echo-Echo contact ticks/round), us/t (control call microseconds per tick, noisy), loot%, pHP (player hp at end), flag = OVERPOWERED when kill% >= 85 and the player dealt little.
"""
import csv, random, re, sys
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith('--')]
opt = {a.split('=')[0][2:]: (a.split('=', 1)[1] if '=' in a else True) for a in sys.argv[1:] if a.startswith('--')}
ref = opt.get('ref', 'baseline')


def load(folder):
    out = {}
    for p in sorted(Path(folder).glob('*.rounds.csv')):
        lines = p.read_text().splitlines()
        head = lines[0].split(',')
        rows = []
        for l in lines[1:]:
            l = re.sub(r'\{[^}]*\}', lambda m: m.group(0).replace(',', ';'), l)
            v = l.split(',')
            if len(v) == len(head): rows.append(dict(zip(head, v)))
        out[p.name[:-len('.rounds.csv')]] = rows
    return out


def f(r, k):
    try: return float(r[k])
    except (KeyError, ValueError): return None


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float('nan')


def col(rs, k, cond=None):
    return [f(r, k) for r in rs if cond is None or cond(r)]


def ci(a, b, cluster=None, n=600):
    """paired by position; a,b lists of equal length (None skipped pairwise). cluster = seed ids to resample by."""
    pairs = [(x, y, c) for x, y, c in zip(a, b, cluster or range(len(a))) if x is not None and y is not None]
    if len(pairs) < 3: return None
    rnd = random.Random(0)
    if cluster:
        by = {}
        for x, y, c in pairs: by.setdefault(c, []).append(x - y)
        keys = list(by); d = []
        for _ in range(n):
            s = [v for k in (rnd.choice(keys) for _ in keys) for v in by[k]]
            d.append(sum(s) / len(s))
    else:
        diffs = [x - y for x, y, _ in pairs]; d = []
        for _ in range(n):
            s = [rnd.choice(diffs) for _ in diffs]
            d.append(sum(s) / len(s))
    d.sort()
    return d[int(.025 * n)], d[int(.975 * n) - 1]


def stats(name, rs, base):
    kill = col(rs, 'kill')
    cell = {'variant': name, 'n': str(len(rs)), 'kill%': f'{100 * mean(kill):.0f}'}
    sel = {}
    if base and name != ref and len(base) == len(rs):
        bk = col(base, 'kill'); seeds = [r['seed'] for r in rs]
        c = ci(kill, bk); cs = ci(kill, bk, seeds)
        d = 100 * mean([x - y for x, y in zip(kill, bk)])
        cell['dKill'] = f'{d:+.0f}' + ('*' if c and (c[0] > 0 or c[1] < 0) else '')
        cell['CI'] = f'[{100 * c[0]:+.0f},{100 * c[1]:+.0f}]' if c else '-'
        cell['seedCI'] = f'[{100 * cs[0]:+.0f},{100 * cs[1]:+.0f}]' if cs else '-'
        dd = [x - y for x, y in zip(col(rs, 'dealt'), col(base, 'dealt')) if x is not None and y is not None]
        cd = ci(col(rs, 'dealt'), col(base, 'dealt'))
        cell['dDealt'] = f'{mean(dd):+.1f}' + ('*' if cd and (cd[0] > 0 or cd[1] < 0) else '')
        sel['dd'] = mean(dd); sel['d'] = d; sel['lo'] = c[0] * 100 if c else 0; sel['hi'] = c[1] * 100 if c else 0
    else:
        cell.update({'dDealt': '-', 'dKill': '-', 'CI': '-', 'seedCI': '-'})
    ticks = sum(f(r, 'ticks') or 0 for r in rs) or 1
    cell['ttk'] = f"{mean(col(rs, 'ticks', lambda r: r['kill'] == '1')):.0f}"
    cell['dealt'] = f"{mean(col(rs, 'dealt')):.0f}"
    cell['deaths'] = f"{mean(col(rs, 'deaths')):.2f}"
    cell['simul'] = f"{mean(col(rs, 'simultaneous')):.1f}"
    st = sum(f(r, 'strikes') or 0 for r in rs)
    cell['back%'] = f"{100 * sum(f(r, 'flank_hits') or 0 for r in rs) / st:.0f}" if st else '-'
    cell['fs'] = f"{mean(col(rs, 'first_strike', lambda r: f(r, 'first_strike') is not None and f(r, 'first_strike') >= 0)):.0f}"
    cell['hes'] = f"{mean(col(rs, 'hesitations')):.1f}"
    cell['coll'] = f"{mean(col(rs, 'coll_ticks')):.0f}"
    cell['us/t'] = f"{1000 * sum(f(r, 'brain_ctl_ms') or 0 for r in rs) / ticks:.0f}"
    cell['loot%'] = f"{100 * mean(col(rs, 'looted')):.0f}"
    cell['pHP'] = f"{mean(col(rs, 'p_hp')):.1f}"
    h = len(rs) // 2
    cell['learn'] = ''
    if rs and all('round' in r for r in rs):
        rr = sorted({int(r['round']) for r in rs}); mid = rr[len(rr) // 2]
        e = mean([f(r, 'kill') for r in rs if int(r['round']) < mid]); l = mean([f(r, 'kill') for r in rs if int(r['round']) >= mid])
        cell['learn'] = f'{100 * (l - e):+.0f}'
    cell['flag'] = 'OVERPOWERED' if mean(kill) >= .85 and mean(col(rs, 'taken')) < 40 else ''
    cell['_d'] = sel.get('dd', 0.0) if opt.get('sort') == 'dealt' else sel.get('d', 0.0)
    return cell


def main():
    allrows = {}
    for d in args:
        for k, v in load(d).items(): allrows[k] = v
    base = allrows.get(ref)
    cells = [stats(k, v, base) for k, v in allrows.items()]
    head = ['variant', 'n', 'kill%', 'dKill', 'CI', 'seedCI', 'dealt', 'dDealt', 'ttk', 'fs', 'deaths', 'simul', 'back%', 'hes', 'coll', 'us/t', 'loot%', 'pHP', 'learn', 'flag']
    cells.sort(key=lambda c: (c['variant'] != ref, -c['_d']))
    w = [max(len(h), *(len(c[h]) for c in cells)) for h in head]
    if opt.get('md'):
        print('| ' + ' | '.join(head) + ' |'); print('|' + '---|' * len(head))
        for c in cells: print('| ' + ' | '.join(c[h] for h in head) + ' |')
    else:
        print('  '.join(h.ljust(x) for h, x in zip(head, w)))
        for c in cells: print('  '.join(c[h].ljust(x) for h, x in zip(head, w)))
    print(f'\n* = 95% CI of the paired kill% difference to {ref} excludes 0 (rounds as units); seedCI = seeds as clusters. learn = kill% of 2nd half of rounds minus 1st half.')


main()
