import json, sys
for f in sys.argv[1:]:
    r = json.load(open(f)); k = r["kinds"] + ["idle"]; print(f)
    for q in (0, 1): print(" phase", q, {k[i]: (r["mv_stuck"][q][i], r["mv_blocked"][q][i], r["mv_avg"][q][i]) for i, n in enumerate(r["mv_n"][q]) if n > 2000})
