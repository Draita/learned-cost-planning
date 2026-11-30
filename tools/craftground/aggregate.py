"""Compact table of build/craftground/results/*.jsonl (latest row per scenario/variant by default; --all for every row)."""
import json
import sys
from pathlib import Path

folder = next((Path(a) for a in sys.argv[1:] if not a.startswith('--')), Path(__file__).resolve().parents[2] / 'build/craftground/results')
rows = [json.loads(l) for p in sorted(folder.glob('*.jsonl')) for l in p.read_text().splitlines() if l.strip()]
if '--all' not in sys.argv:
    rows = list({(r['scenario'], r['variant']): r for r in rows}.values())
cols = ('scenario/variant', 'live', 'records', 'hunt', 'hunt_max', 'dead', 'det', 'dealt', 'taken', 'veto', 'msgs s/d/c/x', 'learn', 'out h/d/b', 'mspt', 'mspt_max', 'secs')
table = [cols]
for r in rows:
    f = r.get('final') or {}
    j = lambda d: '/'.join(str(d[k]) for k in d) if d else '-'
    table.append((f"{r['scenario']}/{r['variant']}", f.get('live', '-'), r.get('records', '-'), f.get('hunting', '-'), r.get('hunting_max', '-'), f.get('deaths', '-'), f.get('detections', '-'),
                  f.get('dealt', '-'), f.get('taken', '-'), f.get('vetoes', '-'), j(f.get('msgs')), f.get('learning', '-'), j(f.get('outcomes')),
                  f.get('mspt', '-'), r.get('mspt_max', '-'), r.get('seconds', '-')))
width = [max(len(str(row[i])) for row in table) for i in range(len(cols))]
for row in table:
    print('  '.join(str(c).ljust(w) for c, w in zip(row, width)))
