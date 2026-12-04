import json, sys
for f in sys.argv[1:]:
    r = json.load(open(f)); print(f, "rounds", r["rounds"])
    for k in [k for k in ("steps", "alive", "fresh", "dist", "dmin", "pdisp", "pspd", "espd", "near8", "near20", "hits_per_round", "dmg_per_round", "flow_min_s", "flow_inf", "dir_on", "dir_rec", "kill", "esc", "wipe", "timeout") if k in r]: print(f"{k:8s}", r[k])
    if "-k" in sys.argv: pass
