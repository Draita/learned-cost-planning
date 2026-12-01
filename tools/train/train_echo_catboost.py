#!/usr/bin/env python3
"""Trains the Echo hunter's long-term brain (CatBoost) from MoaCost journals and exports the JSON the mod loads.

Input: one or more journals (files, or folders searched recursively for echo-moa-hunter.csv and echo-moa-hunter.csv.1). Each input is one
GENERATION, oldest first, in the order given; a folder that holds gen-NN subfolders is expanded into its generations (sorted by name).
Rows: JSON lines {kind, x, result, run, stall, ...}; result SUCCESS / FAILURE / TIMEOUT rows are used (censored, cancelled and death rows are not outcomes).
Labels and weights (self-preservation vs stalemate): a death stays a full failure. An attempt still open when the round or hunt ended with no verdict is
journaled TIMEOUT: label 0 like a failure but a weaker one. Per row, with S = 1 + stall_factor * min(stall_seconds, stall_cap) / 60 and stall_seconds =
seconds since the pack last hurt this player at the attempt's start (row key "stall", else feature stall_seconds, else 0):
    SUCCESS  label 1, weight 1
    FAILURE  label 0, weight S           (a death = FAILURE, so a stalemate that lasts raises the price of every failed row, never a reason to idle)
    TIMEOUT  label 0, weight timeout_weight * S      (--timeout-weight 0.3, --stall-factor 0.1 per minute, --stall-cap 600 s => S is at most 2.0)
Kill weight (--kill-weight, default 3, 1 = off): any row whose target died (journal death row) within --kill-window ticks after the attempt began weighs that much more.
--advantage (off by default): train weight is also scaled by |y - b|, b = out-of-fold mean of the model over all actions at that row's x (did the action beat what the situation gives anyway);
labels stay 0/1 and the held-out metrics stay on the plain success labels.
The kill soft-credit (--long-horizon) applies to FAILURE rows only: a TIMEOUT never gets it (a stalemate that a later fight ended is still a stalemate for
that attempt, and the credit would turn a non-event into a partial success). The credited copy of a FAILURE (label 1, weight g) carries no S.
Features: HuntSchema (configs/schema/hunt_schema.json, written by lastnative.goap.HuntSchema): x exactly the schema width, then one 0/1
column per action. ALT rows (the alternatives passed over at a decision, in echo-moa-hunter-alt.csv next to the journal) are loaded when present
and counted, but carry no label and are not trained on yet.
Weights: recency = 0.5 ** ((last_generation - generation) / --half-life), --half-life default 3 generations; --balance-worlds additionally gives every
world (one MoaCost instance: its "run" id) the same total weight, so one long world cannot dominate.
Split: whole worlds are held out, chosen by a hash of the world key and --seed (stable across calls, so a later generation's model never trained on an
earlier held-out world). Held-out loss is recency weighted (the next generation looks like the latest ones) and also reported unweighted.
Gate: the model must beat (a) the constant baseline and (b) the previous model (--prev) on held-out log loss. The exported model is trained on the
train split only (--refit trains on all rows instead: for a final release with no later gate).
Exit code: 0 new model saved, 2 constant baseline not beaten (nothing saved), 3 previous model kept (nothing saved), 4 too little data, 1 error.

    python train_echo_catboost.py build/brain-train/run1/gen-* --out build/brain-train/run1/model-03.json --prev build/brain-train/run1/model-02.json
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

SCHEMA_FILE = Path(__file__).resolve().parents[2] / 'configs' / 'schema' / 'hunt_schema.json'
JOURNAL = 'echo-moa-hunter.csv'


def load_schema(path=SCHEMA_FILE):
    schema = json.loads(Path(path).read_text(encoding='utf-8'))
    if not all(k in schema for k in ('version', 'names', 'actions')):
        raise SystemExit(f'{path}: schema needs version, names and actions')
    java = Path(__file__).resolve().parents[2] / 'core' / 'src' / 'main' / 'java' / 'lastnative' / 'goap' / 'HuntSchema.java'
    if Path(path).name == 'hunt_schema.json' and java.is_file():  # HuntModel rejects any model stamped with another version than HuntSchema.VERSION
        m = re.search(r'VERSION\s*=\s*(\d+)', java.read_text(encoding='utf-8'))
        if m and int(m.group(1)) != schema['version']:
            raise SystemExit(f'{path} version {schema["version"]} != HuntSchema.VERSION {m.group(1)}: regenerate the schema (HuntSchema) before training')
    return schema


def find_journals(path, journal=JOURNAL):
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted(q for q in p.rglob(journal + '*') if (q.name == journal or q.name[len(journal):len(journal) + 1] == '.' and q.name[len(journal) + 1:].isdigit()) and q.is_file() and not {'merged', 'showcase', 'arena'} & set(q.relative_to(p).parts[:-1]))


def expand(inputs, journal=JOURNAL):
    """Each returned item is one generation: a list of journal files."""
    gens = []
    for item in inputs:
        p = Path(item)
        subs = sorted(c for c in p.iterdir() if c.is_dir() and c.name.startswith('gen-')) if p.is_dir() else []
        for q in (subs or [p]):
            files = find_journals(q, journal)
            if files:
                gens.append(files)
    return gens


CACHE_VERSION = 1
ALT_ROWS = [0]  # ALT rows seen (alternatives passed over; unlabelled)


def load_rows(gens, width, actions, long_horizon=0, long_half=600, timeout_weight=0.3, stall_factor=0.1, stall_cap=600.0, stall_idx=None, kill_weight=3.0, kill_window=200, g0=0):
    """Returns X (rows x width, NaN = unknown), action index, y, generation, world key, row weight factor.
    long_horizon > 0: a FAILURE whose target was killed (journal event "!target", same run) within long_horizon ticks of the
    attempt's start also counts as a partial success: a copy labelled 1 with weight g = 0.5^(dt / long_half), the failure keeping
    1 - g. Setups that pay off later than the 200-tick trial (herding, blocking, waiting out a camper) then score.
    TIMEOUT rows: label 0, weight timeout_weight, no kill credit. FAILURE and TIMEOUT weights are multiplied by
    1 + stall_factor * min(stall_seconds, stall_cap) / 60 (stall_seconds from the row's "stall", else x[stall_idx], else 0).
    Kill weight: a row whose target was killed (journal death row "!target", same run) within kill_window ticks after the attempt started (the attempt led to
    the death or ran in the final window before it), whatever its result, weighs kill_weight times more."""
    xs, acts, ys, gen_of, worlds, mult = [], [], [], [], [], []
    for g, files in enumerate(gens, g0):
        # pass 1: every file of the generation (rotated .csv.1 included), so a kill and its attempts may sit in different files
        kills, loaded = {}, []
        for f in files:
            rows = []
            with open(f, encoding='utf-8', errors='replace') as fh:
                for line in fh:
                    if not line.startswith('{'):
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    d = r.get('death')
                    if isinstance(d, str) and d.startswith('!') and 'tick' in r:
                        kills.setdefault((r.get('run'), d[1:]), []).append(r['tick'])
                        continue
                    rows.append(r)
            loaded.append((f, rows))
            alt = f.with_name(f.name.replace('.csv', '-alt.csv', 1))  # alternatives passed over: loaded and counted, no label, not trained on
            if alt.is_file():
                with open(alt, encoding='utf-8', errors='replace') as fh:
                    n_alt = sum(1 for line in fh if line.startswith('{') and '"ALT"' in line)
                ALT_ROWS[0] += n_alt
        # pass 2: label rows
        for f, rows in loaded:
            if True:
                for r in rows:
                    res = r.get('result')
                    if res not in ('SUCCESS', 'FAILURE', 'TIMEOUT') or r.get('kind') not in actions or not isinstance(r.get('x'), list):
                        continue
                    if len(r['x']) != width:
                        raise SystemExit(f'{f}: row has {len(r["x"])} features but the schema is {width} wide (schema file out of date with the journal writer?)')
                    x = [float('nan') if v is None else float(v) for v in r['x']]
                    world = f'{g}|{r["run"]}' if r.get('run') else f'{g}|{f.parent}'
                    stall = r.get('stall')
                    if not isinstance(stall, (int, float)):
                        stall = x[stall_idx] if stall_idx is not None and stall_idx < len(x) else 0.0
                    if not math.isfinite(stall):
                        stall = 0.0
                    s_mult = 1 + stall_factor * min(max(stall, 0.0), stall_cap) / 60.0
                    late = 0.0
                    if long_horizon > 0 and res == 'FAILURE' and r.get('target') and 'tick' in r:
                        dts = [k - r['tick'] for k in kills.get((r.get('run'), r['target']), []) if 0 < k - r['tick'] <= long_horizon]
                        if dts:
                            late = 0.5 ** (min(dts) / long_half)
                    elif long_horizon > 0 and res == 'FAILURE' and isinstance(r.get('late'), (int, float)) and r['late'] > 0:
                        late = min(float(r['late']), 1.0)  # player attempts: PlayerGoap books its own late credit (loot/escape after); -1 = plain failure
                    if kill_weight != 1 and r.get('target') and 'tick' in r and any(0 <= k - r['tick'] <= kill_window for k in kills.get((r.get('run'), r['target']), [])):
                        s_mult *= kill_weight
                        base_k = kill_weight
                    else:
                        base_k = 1.0
                    base = 1.0 if res == 'SUCCESS' else s_mult if res == 'FAILURE' else timeout_weight * s_mult
                    if res == 'SUCCESS':
                        base *= base_k
                    for label, m in ((1 if res == 'SUCCESS' else 0, (1 - late) * base), (1, late * base_k)):
                        if m <= 0:
                            continue
                        xs.append(x)
                        acts.append(actions.index(r['kind']))
                        ys.append(label)
                        gen_of.append(g)
                        worlds.append(world)
                        mult.append(m)
    return (np.array(xs, dtype=np.float64).reshape(-1, width), np.array(acts, dtype=np.int64), np.array(ys, dtype=np.int64),
            np.array(gen_of, dtype=np.int64), np.array(worlds), np.array(mult, dtype=np.float64))


def _load_one(args):
    g, files, rest = args
    ALT_ROWS[0] = 0
    r = load_rows([files], *rest, g0=g)
    return r, ALT_ROWS[0]


def load_rows_cached(gens, width, actions, *rest, journal=JOURNAL, workers=4):
    """load_rows, one generation at a time, each cached as train-cache-<journal>.npz in the generation's folder (key: every parameter + path/size/mtime of its
    journals and alt files), so a later call parses only new or changed generations; uncached ones parse in parallel processes. Same arrays as load_rows."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    out, todo = [None] * len(gens), []
    for g, files in enumerate(gens):
        stats = [(str(f), f.stat().st_size, f.stat().st_mtime_ns) + ((lambda a: (a.stat().st_size, a.stat().st_mtime_ns))(f.with_name(f.name.replace('.csv', '-alt.csv', 1))) if f.with_name(f.name.replace('.csv', '-alt.csv', 1)).is_file() else ()) for f in files]
        key = hashlib.sha1(repr((CACHE_VERSION, g, width, actions, rest, stats)).encode()).hexdigest()
        path = Path(os.path.commonpath([str(f.parent) for f in files])) / f'train-cache-{journal}.npz'
        if path.is_file():
            try:
                with np.load(path) as z:
                    if str(z['key']) == key:
                        out[g] = ((z['x'].astype(np.float64), z['a'], z['y'], z['g'], z['w'], z['m']), int(z['alt']))
                        continue
            except Exception:
                pass
        todo.append((g, files, path, key))
    def store(item, res):
        g, files, path, key = item
        (x, a, y, gg, w, m), alt = res
        out[g] = res
        try:
            tmp = path.with_name(path.name + '.tmp.npz')
            np.savez(tmp, key=key, x=x.astype(np.float32) if np.array_equal(x.astype(np.float32).astype(np.float64), x, equal_nan=True) else x, a=a, y=y, g=gg, w=w, m=m, alt=alt)
            os.replace(tmp, path)
        except OSError:
            pass
    if len(todo) > 1 and workers > 1:
        with ProcessPoolExecutor(min(workers, len(todo))) as ex:
            for item, res in zip(todo, ex.map(_load_one, [(g, files, (width, actions) + tuple(rest)) for g, files, _, _ in todo])):
                store(item, res)
    else:
        for item in todo:
            store(item, _load_one((item[0], item[1], (width, actions) + tuple(rest))))
    ALT_ROWS[0] = sum(o[1] for o in out)
    parts = [o[0] for o in out]
    return (np.concatenate([p[0] for p in parts]).reshape(-1, width), np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]),
            np.concatenate([p[3] for p in parts]), np.concatenate([p[4] for p in parts]), np.concatenate([p[5] for p in parts]))


def oof_baseline(X, x, acts, y, w, worlds, params, n_actions, seed, folds=4):
    """The success rate of all actions in a row's situation: the mean over every action of the out-of-fold model's p at that row's x (folds split by world)."""
    from catboost import CatBoostClassifier
    keys = sorted(set(worlds), key=lambda k: hashlib.md5(f'{seed}|{k}'.encode()).hexdigest())
    fold = {k: i % folds for i, k in enumerate(keys)}
    fo = np.array([fold[k] for k in worlds])
    b = np.full(len(y), float(np.average(y, weights=w)))
    for f in range(min(folds, len(keys))):
        tf, ff = fo != f, fo == f
        if ff.sum() == 0 or len(set(y[tf])) < 2:
            continue
        m = CatBoostClassifier(**params).fit(X[tf], y[tf], sample_weight=w[tf])
        xf = x[ff]
        b[ff] = np.mean([m.predict_proba(design(xf, np.full(len(xf), a), n_actions))[:, 1] for a in range(n_actions)], axis=0)
    return b


def design(x, acts, n_actions):
    onehot = np.zeros((len(acts), n_actions))
    onehot[np.arange(len(acts)), acts] = 1
    return np.hstack([x, onehot])


def is_held(world, seed, holdout):
    h = int(hashlib.md5(f'{seed}|{world}'.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < holdout


def logloss(y, p, w=None):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    l = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.average(l, weights=w))


def auc(y, s):
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    s_sorted, y_sorted = s[order], y[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = (i + 1 + j) / 2
        i = j
    return float((ranks[y_sorted == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def predict_json(model, X):
    """Probabilities of a CatBoost JSON model (oblivious trees, float features), exactly as lastnative.goap.HuntModel does."""
    nan_high = {}
    for f in model.get('features_info', {}).get('float_features', []):
        nan_high[f.get('flat_feature_index', f.get('feature_index'))] = f.get('nan_value_treatment') == 'AsTrue'
    scale = model['scale_and_bias'][0]
    b = model['scale_and_bias'][1]
    X = np.asarray(X, dtype=np.float32)  # CatBoost compares float32 values with float32 borders
    raw = np.full(len(X), b[0] if isinstance(b, list) else b, dtype=np.float64)
    for tree in model['oblivious_trees']:
        index = np.zeros(len(X), dtype=np.int64)
        for d, s in enumerate(tree['splits']):
            col = X[:, s['float_feature_index']]
            above = np.where(np.isnan(col), nan_high.get(s['float_feature_index'], False), col > np.float32(s['border']))
            index |= above.astype(np.int64) << d
        raw += scale * np.array(tree['leaf_values'])[index]
    return 1 / (1 + np.exp(-raw))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='+', help='generations, oldest first (journal files or folders)')
    ap.add_argument('--out', required=True, help='model JSON to write when the gate passes')
    ap.add_argument('--metrics', help='metrics JSON (default: <out> with .metrics.json)')
    ap.add_argument('--prev', help='previous model JSON: the new one must also beat it on the held-out worlds')
    ap.add_argument('--schema', default=str(SCHEMA_FILE), help='schema json: configs/schema/hunt_schema.json (default) or player_schema.json (Arena player macro model)')
    ap.add_argument('--journal', default=JOURNAL, help='journal file name to read: echo-moa-hunter.csv (default) or echo-player.csv')
    ap.add_argument('--half-life', type=float, default=3.0, help='generations until a row weighs half (0 = no recency weighting)')
    ap.add_argument('--balance-worlds', action='store_true')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--holdout', type=float, default=.2, help='share of worlds held out')
    ap.add_argument('--iterations', type=int, default=400)
    ap.add_argument('--depth', type=int, default=6)
    ap.add_argument('--learning-rate', type=float, default=.05)
    ap.add_argument('--l2', type=float, default=10.0)
    ap.add_argument('--threads', type=int, default=-1)
    ap.add_argument('--min-rows', type=int, default=500)
    ap.add_argument('--folds', type=int, default=0, help='>1: gate on ALL worlds of the latest generation, out of fold (K world folds, each fit on every other row), '
                    'instead of one hashed world split; the exported model is then fit on all rows. Steadier than a few held-out worlds')
    ap.add_argument('--long-horizon', type=int, default=1200, help='ticks after an attempt in which a kill of its target still credits it in part (0 = off)')
    ap.add_argument('--long-half', type=float, default=600, help='ticks until that late credit halves')
    ap.add_argument('--kill-weight', type=float, default=3.0, help='extra sample weight of hunter rows whose target (the player) died within --kill-window ticks of the attempt start (1 = off)')
    ap.add_argument('--kill-window', type=int, default=200, help='ticks after an attempt starts in which a death of its target counts as led-to / final window')
    ap.add_argument('--advantage', action='store_true', help='score actions against the situation baseline: train weight x |y - b|, b = out-of-fold mean over all actions at that x (default off; metrics stay on the plain success labels)')
    ap.add_argument('--timeout-weight', type=float, default=0.3, help='weight of a TIMEOUT row (attempt still open when the round/hunt ended unresolved; label 0)')
    ap.add_argument('--stall-factor', type=float, default=0.1, help='FAILURE/TIMEOUT weight x (1 + this * min(stall_seconds, cap) / 60): extra weight per minute since the pack last hurt the player')
    ap.add_argument('--stall-cap', type=float, default=600.0, help='stall seconds beyond which the stall multiplier stops growing')
    ap.add_argument('--ablation', action=argparse.BooleanOptionalAction, default=True, help='also fit with the action columns removed on the same folds/rows and report held_out_auc_no_action and action_auc_gain (diagnostic only: never affects the gate or the saved model; roughly doubles fit time)')
    ap.add_argument('--no-cache', action='store_true', help='parse every journal again (default: per-generation cache train-cache-<journal>.npz next to the journals)')
    ap.add_argument('--task-type', default='CPU', choices=['CPU', 'GPU'], help='CatBoost device. GPU measured ~6x faster for the hunter fits at equal held-out quality, but results differ numerically from CPU')
    ap.add_argument('--refit', action='store_true', help='export a model refit on all rows (no held-out) once the gate has passed')
    args = ap.parse_args()
    metrics_path = Path(args.metrics) if args.metrics else Path(args.out).with_suffix('.metrics.json')

    try:
        from catboost import CatBoostClassifier
    except ImportError:
        print('catboost is not installed for this Python. Install it with: python -m pip install catboost', file=sys.stderr)
        raise SystemExit(1)

    schema = load_schema(args.schema)
    names, actions = schema['names'], schema['actions']
    gens = expand(args.inputs, args.journal)
    if not gens:
        print(f'no {args.journal} journals found', file=sys.stderr)
        raise SystemExit(4)
    x, acts, y, gen, worlds, mult = (load_rows if args.no_cache else lambda *a: load_rows_cached(*a, journal=args.journal, workers=min(8, max(1, args.threads if args.threads > 0 else 8))))(gens, len(names), actions, args.long_horizon, args.long_half,
                                                  args.timeout_weight, args.stall_factor, args.stall_cap, names.index('stall_seconds') if 'stall_seconds' in names else None, args.kill_weight, args.kill_window)
    print(f'{ALT_ROWS[0]} ALT rows loaded (unlabelled, not trained on)')
    print(f'long-horizon credit: {int(((y == 1) & (mult < 1)).sum())} failures partly credited by a later kill; mean row weight factor {float(mult.mean()) if len(mult) else 0:.3f}')
    metrics = {'schema_version': schema['version'], 'generations': len(gens), 'rows': int(len(y)), 'gate': 'none'}

    def finish(code, gate, note):
        metrics['gate'] = gate
        metrics['exit'] = code
        metrics_path.write_text(json.dumps(metrics, indent=1), encoding='utf-8')
        print(note, file=sys.stderr if code else sys.stdout)
        raise SystemExit(code)

    if len(y) < args.min_rows:
        finish(4, 'too_little_data', f'only {len(y)} usable rows over {len(gens)} generation(s); need {args.min_rows}')
    last = len(gens) - 1
    w = np.ones(len(y)) if args.half_life <= 0 else 0.5 ** ((last - gen) / args.half_life)
    uniq, inverse, counts = np.unique(worlds, return_inverse=True, return_counts=True)
    if args.balance_worlds:
        w = w * (len(y) / len(uniq)) / counts[inverse]
    w = w * mult  # long-horizon split (a partly credited failure weighs (1 - g) as 0 and g as 1) x stall multiplier x timeout weight
    X = design(x, acts, len(actions))
    params = dict(loss_function='Logloss', iterations=args.iterations, depth=args.depth, learning_rate=args.learning_rate,
                  l2_leaf_reg=args.l2, random_seed=args.seed, verbose=False, thread_count=args.threads)
    if args.task_type == 'GPU':
        params.update(task_type='GPU', devices='0')
    wt = w  # training weights: w, or with --advantage w x |y - baseline| (did the action beat what the situation gives anyway)
    if args.advantage:
        if len(set(y)) < 2:
            finish(4, 'too_little_data', 'advantage needs both classes')
        base_s = oof_baseline(X, x, acts, y, w, worlds, params, len(actions), args.seed)
        wt = w * np.maximum(np.abs(y - base_s), 0.05)
        metrics['advantage'] = True
        print(f'advantage: mean baseline {float(base_s.mean()):.3f}, mean |y - b| {float(np.abs(y - base_s).mean()):.3f}')
    if args.folds > 1:
        # every world of the latest generation is scored by a model that never saw it (nor, for --prev, did the previous model: it predates them)
        te = gen == last
        lw = sorted(set(worlds[te]), key=lambda k: hashlib.md5(f'{args.seed}|{k}'.encode()).hexdigest())
        fold = {k: i % args.folds for i, k in enumerate(lw)}
        fo = np.array([fold.get(k, -1) for k in worlds])
        p_all, base_all, p_na_all = np.full(len(y), np.nan), np.full(len(y), np.nan), np.full(len(y), np.nan)
        nf = len(names)  # X = [features | action one-hot]: the first nf columns are the action-free design
        for f in range(min(args.folds, len(lw))):
            tf, ff = fo != f, fo == f
            if len(set(y[tf])) < 2:
                finish(4, 'too_little_data', 'a fold has one class only; collect more worlds')
            p_all[ff] = CatBoostClassifier(**params).fit(X[tf], y[tf], sample_weight=w[tf]).predict_proba(X[ff])[:, 1]
            base_all[ff] = np.average(y[tf], weights=w[tf])
            if args.ablation:
                p_na_all[ff] = CatBoostClassifier(**params).fit(X[tf][:, :nf], y[tf], sample_weight=wt[tf]).predict_proba(X[ff][:, :nf])[:, 1]
        tr = ~te
        if len(set(y[te])) < 2 or len(lw) < 2:
            finish(4, 'too_little_data', 'the latest generation needs both classes and two worlds; collect more worlds')
        held_world = np.isin(uniq, lw)
        p, const_p, p_na = p_all[te], base_all[te], (p_na_all[te] if args.ablation else None)
        model = None  # fit on all rows only once the gate has passed
        base_rate = float(np.average(y, weights=w))
    else:
        held_world = np.array([is_held(k, args.seed, args.holdout) for k in uniq])
        if held_world.all() or not held_world.any():  # tiny runs: hold out the last world so there is a test and a train split
            held_world[:] = False
            held_world[len(uniq) - 1] = True
        held = held_world[inverse]
        tr, te = ~held, held
        if len(set(y[tr])) < 2 or te.sum() == 0 or len(set(y[te])) < 2:
            finish(4, 'too_little_data', 'train split needs both classes and the held-out split needs both too; collect more worlds')
        model = CatBoostClassifier(**params).fit(X[tr], y[tr], sample_weight=wt[tr])
        p = model.predict_proba(X[te])[:, 1]
        p_na = CatBoostClassifier(**params).fit(X[tr][:, :len(names)], y[tr], sample_weight=wt[tr]).predict_proba(X[te][:, :len(names)])[:, 1] if args.ablation else None
        base_rate = float(np.average(y[tr], weights=w[tr]))
        const_p = np.full(te.sum(), base_rate)
    ll = logloss(y[te], p, w[te])
    ll_flat = logloss(y[te], p)
    const_ll = logloss(y[te], const_p, w[te])
    const_flat = logloss(y[te], const_p)
    metrics.update(worlds=int(len(uniq)), held_out_worlds=int(held_world.sum()), train_rows=int(tr.sum()), held_out_rows=int(te.sum()),
                   success_rate_train=base_rate, half_life=args.half_life, balance_worlds=args.balance_worlds, folds=args.folds,
                   held_out_logloss=ll, held_out_logloss_unweighted=ll_flat, const_logloss=const_ll, const_logloss_unweighted=const_flat,
                   held_out_auc=auc(y[te], p))
    if p_na is not None:
        metrics['held_out_auc_no_action'] = auc(y[te], p_na)
        metrics['action_auc_gain'] = metrics['held_out_auc'] - metrics['held_out_auc_no_action']
        print(f'action ablation: AUC with actions {metrics["held_out_auc"]:.4f}, without {metrics["held_out_auc_no_action"]:.4f}, gain {metrics["action_auc_gain"]:+.4f}')
    print(f'rows {len(y)} over {len(gens)} generation(s), worlds {len(uniq)} (held out {int(held_world.sum())}), success rate {base_rate:.3f}')
    print(f'held-out log loss (recency weighted): model {ll:.4f}, constant {const_ll:.4f}; unweighted {ll_flat:.4f} vs {const_flat:.4f}; AUC {metrics["held_out_auc"]:.4f}')

    prev_ll = None
    if args.prev and Path(args.prev).is_file():
        pm = json.loads(Path(args.prev).read_text(encoding='utf-8'))
        if pm.get('echo_schema', {}).get('version') == schema['version']:
            prev_ll = logloss(y[te], predict_json(pm, X[te]), w[te])
            metrics['prev_logloss'] = prev_ll
            print(f'previous model on the same held-out worlds: {prev_ll:.4f}')
        else:
            print('previous model has another schema version: not comparable, gate (b) skipped')

    if ll >= const_ll:
        finish(2, 'fail_constant', 'gate: the model does not beat the constant baseline on held-out worlds; nothing saved')
    if prev_ll is not None and ll >= prev_ll:
        finish(3, 'kept_previous', 'gate: the model does not beat the previous model on held-out worlds; previous model kept')

    final = model if model is not None and not args.refit else CatBoostClassifier(**params).fit(X, y, sample_weight=wt)
    tmp = Path(args.out).with_suffix('.tmp.json')
    final.save_model(str(tmp), format='json')
    doc = json.loads(tmp.read_text(encoding='utf-8'))
    tmp.unlink()
    doc['echo_schema'] = {'version': schema['version'], 'names': names, 'actions': actions}
    Path(args.out).write_text(json.dumps(doc), encoding='utf-8')
    # the exported JSON must reproduce CatBoost's own probabilities (this is also what the Java evaluator is tested against)
    err = float(np.max(np.abs(predict_json(doc, X[te]) - final.predict_proba(X[te])[:, 1])))
    metrics['export_max_abs_error'] = err
    if err > 1e-6:
        finish(1, 'export_mismatch', f'exported JSON differs from catboost predictions by {err:g}')
    finish(0, 'pass_const' if prev_ll is None else 'pass_prev', f'saved {args.out} ({"refit on all rows" if args.refit or args.folds > 1 else "train split"})')


if __name__ == '__main__':
    main()
