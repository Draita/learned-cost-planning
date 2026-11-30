#!/usr/bin/env python3
"""Writes core/src/test/resources/echo/hunt_tiny_model.json (a tiny schema model) and hunt_tiny_expected.json (CatBoost's own probabilities for probe rows),
which HuntModelSchemaTest checks the Java evaluator against. Re-run only when the schema changes.
With the argument `player` it does the same for configs/schema/player_schema.json (arena/src/test/resources/echo/player_tiny_*.json)."""
import json
import sys
from pathlib import Path
import numpy as np
from catboost import CatBoostClassifier

root = Path(__file__).resolve().parents[2]
kind = 'player' if sys.argv[1:] == ['player'] else 'hunt'
schema = json.loads((root / f'configs/schema/{kind}_schema.json').read_text())
names, actions = schema['names'], schema['actions']
rng = np.random.default_rng(7)
n = 600
x = rng.normal(size=(n, len(names))) * 3
x[rng.random(x.shape) < .25] = np.nan
acts = rng.integers(0, len(actions), n)
onehot = np.eye(len(actions))[acts]
X = np.hstack([x, onehot])
score = np.nan_to_num(x[:, 0]) * .3 - np.nan_to_num(x[:, 5]) * .2 + (acts == 4) * 1.2 - (acts == 2) * 1.0
y = (score + rng.normal(size=n) > 0).astype(int)
m = CatBoostClassifier(iterations=12, depth=3, learning_rate=.3, verbose=False, random_seed=3).fit(X, y)
out = root / ('core' if kind == 'hunt' else 'arena') / 'src/test/resources/echo'
tmp = out / '_tmp.json'
m.save_model(str(tmp), format='json')
doc = json.loads(tmp.read_text()); tmp.unlink()
doc['echo_schema'] = {'version': schema['version'], 'names': names, 'actions': actions}
(out / f'{kind}_tiny_model.json').write_text(json.dumps(doc))
probe = X[:40]
p = m.predict_proba(probe)[:, 1]
rows = [{'action': actions[int(a)], 'x': [None if np.isnan(v) else float(v) for v in r[:len(names)]], 'p': float(q)} for a, r, q in zip(acts[:40], probe, p)]
(out / f'{kind}_tiny_expected.json').write_text(json.dumps(rows))
print('fixture written', len(rows))
