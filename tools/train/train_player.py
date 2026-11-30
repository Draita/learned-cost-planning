"""Arena player learner: CatBoostClassifier on logged decisions -> P(good | state bins, action) for every state bin.

Usage: python train_player.py rows.csv model.json   (columns f0..f8 = state bins, a = action name, y = 0/1 outcome)
Output JSON: {"n": rows, "table": [[score per action in Learn.ACT order] per state, f0 most significant]}.
"""
import itertools
import json
import sys

import pandas as pd
from catboost import CatBoostClassifier, Pool

RADIX = [3, 3, 3, 3, 3, 3, 3, 2, 3]
ACT = ["fight", "retreat", "sprint", "block", "eat"]
df = pd.read_csv(sys.argv[1])
F = [f"f{i}" for i in range(len(RADIX))] + ["a"]
states = list(itertools.product(*[range(r) for r in RADIX]))
grid = pd.DataFrame([list(s) + [a] for s in states for a in ACT], columns=F)
if df.y.nunique() < 2:
    p = [float(df.y.mean())] * len(grid)
else:
    m = CatBoostClassifier(iterations=120, depth=4, learning_rate=.12, loss_function="Logloss", verbose=0, thread_count=2, random_seed=0, allow_writing_files=False)
    m.fit(Pool(df[F], df.y, cat_features=["a"]))
    p = m.predict_proba(Pool(grid, cat_features=["a"]))[:, 1].tolist()
table = [p[i * len(ACT):(i + 1) * len(ACT)] for i in range(len(states))]
json.dump({"n": int(len(df)), "table": table}, open(sys.argv[2], "w"))
