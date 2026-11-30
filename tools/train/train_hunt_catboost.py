#!/usr/bin/env python3
"""Trains the hunt model from /out/records/hunt-*.jsonl and exports CatBoost JSON for the mod.

Label: damaged = the player was hit by the creature within the decision's window. Only complete=true rows are used.
Split: whole episodes go to either train or held-out, chosen by --seed, so no episode leaks across the split.
Gate: the model must beat a constant (training-rate) baseline on held-out log loss, or nothing is saved (exit 2).
Export: refit on all rows, then save_model(format="json"). Copy the file to the mod config as echo-hunt-model.json.

    python train_hunt_catboost.py --records /out/records --out echo-hunt-model.json
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

# Must match lastnative.goap.HuntModel.NAMES, in the same order.
NAMES = ['dist', 'height', 'seconds_since_seen', 'stared', 'hidden', 'exposure', 'spooked', 'ambush', 'above',
         'fleeing', 'own_health', 'action', 'gait']
# Must match lastnative.goap.HuntModel.ACTIONS. The action is categorical: one column per kind is appended after NAMES
# and the ordinal column is zeroed, so no split can treat it as a number.
ACTIONS = ['move/q', 'move/w', 'wait', 'freeze', 'attack', 'chase', 'ambush', 'shadow', 'move/r', 'follow', 'watch']
ACTION = NAMES.index('action')


def load(records):
    rows = []
    for path in sorted(Path(records).glob('hunt-*.jsonl')):
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a row cut short by a crash
            if 'names' in row:
                if list(row['names']) != NAMES:
                    raise SystemExit(f'{path.name}: feature names differ from HuntModel.NAMES, regenerate the logs')
                continue
            if row.get('complete') is True:
                row['_group'] = f"{path.name}/{row['episode']}"
                rows.append(row)
    return rows


def logloss(y, p):
    eps = 1e-15
    return -sum(t * math.log(min(max(q, eps), 1 - eps)) + (1 - t) * math.log(min(max(1 - q, eps), 1 - eps))
                for t, q in zip(y, p)) / len(y)


def auc(y, s):
    """Rank-based AUC with tied scores sharing their average rank. nan when one class is missing."""
    pairs = sorted(zip(s, y))
    pos = sum(y)
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float('nan')
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        average_rank = (i + 1 + j) / 2
        rank_sum += average_rank * sum(t for _, t in pairs[i:j])
        i = j
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--records', default='/out/records')
    ap.add_argument('--out', default='echo-hunt-model.json')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--holdout', type=float, default=.2, help='share of episodes held out')
    ap.add_argument('--iterations', type=int, default=300)
    ap.add_argument('--depth', type=int, default=4)
    ap.add_argument('--learning-rate', type=float, default=.05)
    ap.add_argument('--min-rows', type=int, default=500)
    args = ap.parse_args()

    try:
        from catboost import CatBoostClassifier
    except ImportError:
        print('catboost is not installed for this Python. Install it with: python -m pip install catboost', file=sys.stderr)
        raise SystemExit(1)

    rows = load(args.records)
    if len(rows) < args.min_rows:
        raise SystemExit(f'only {len(rows)} complete rows in {args.records}; need {args.min_rows}')
    groups = sorted({r['_group'] for r in rows})
    random.Random(args.seed).shuffle(groups)
    held = set(groups[:max(1, round(len(groups) * args.holdout))])
    train = [r for r in rows if r['_group'] not in held]
    test = [r for r in rows if r['_group'] in held]

    def xy(rs):
        xs = []
        for r in rs:
            x = [float(v) for v in r['features']]
            kind = int(x[ACTION])
            x[ACTION] = 0.0
            xs.append(x + [1.0 if i == kind else 0.0 for i in range(len(ACTIONS))])
        return xs, [1 if r['damaged'] else 0 for r in rs]

    x_tr, y_tr = xy(train)
    x_te, y_te = xy(test)
    if len(set(y_tr)) < 2 or not y_te:
        raise SystemExit('training split needs both classes and the held-out split needs rows; collect more episodes')

    params = dict(loss_function='Logloss', iterations=args.iterations, depth=args.depth,
                  learning_rate=args.learning_rate, random_seed=args.seed, verbose=False)
    model = CatBoostClassifier(**params).fit(x_tr, y_tr)
    p = [float(q) for q in model.predict_proba(x_te)[:, 1]]
    base_rate = sum(y_tr) / len(y_tr)
    model_ll = logloss(y_te, p)
    base_ll = logloss(y_te, [base_rate] * len(y_te))

    print(f'rows {len(rows)} (train {len(train)}, held-out {len(test)}), episodes {len(groups)} '
          f'(held-out {len(held)}), damaged rate train {base_rate:.3f}')
    print('per scenario (rows, damaged rate):')
    by = {}
    for r in rows:
        n, d = by.get(r['scenario'], (0, 0))
        by[r['scenario']] = (n + 1, d + (1 if r['damaged'] else 0))
    for name in sorted(by):
        n, d = by[name]
        print(f'  {name}: {n} rows, {d / n:.3f} damaged')
    print(f'held-out log loss: model {model_ll:.4f}, constant baseline {base_ll:.4f}')
    print(f'held-out AUC: model {auc(y_te, p):.4f} (constant baseline 0.5)')

    if model_ll >= base_ll:
        print('gate: the model does not beat the constant baseline on held-out episodes; nothing saved', file=sys.stderr)
        raise SystemExit(2)

    x_all, y_all = xy(rows)
    final = CatBoostClassifier(**params).fit(x_all, y_all)
    final.save_model(args.out, format='json')
    print(f'saved {args.out} (refit on all {len(rows)} rows)')


if __name__ == '__main__':
    main()
