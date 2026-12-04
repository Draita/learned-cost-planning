"""Compare gap_diag runs (BC v2) with the Java BC v2 yardstick (ref288n). usage: simcmp.py a.json [b.json ...]"""
import json, sys
J = dict(kill=.243, escaped=.312, looted=.49, deaths=1.34, dealt=34.5, round_s=108.8, p_dealt=61.4, shots=5.57, **{"hocc_move/w": .07, "hocc_move/r": .29, "hocc_move/q": .30, "hocc_chase": .26, "hocc_throw": .046})   # Java time share = HuntBrain decisions only
ks = list(J) + ["fitness", "decisions"]
print("run".ljust(14) + "".join(k[-9:].rjust(10) for k in ks))
print("java".ljust(14) + "".join((f"{J[k]:.3g}" if k in J else "").rjust(10) for k in ks))
for f in sys.argv[1:]:
    d = json.load(open(f)); print(f.split("/")[-1][:-5][:13].ljust(14) + "".join((f"{d.get(k, d.get(k[1:], float('nan'))):.3g}").rjust(10) for k in ks))
