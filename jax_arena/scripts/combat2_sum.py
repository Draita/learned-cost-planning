import json, glob, os
print("arm kill deaths round_s dealt p_hp_end")
for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "runs", "combat2", "*.json"))):
    r = json.load(open(f)); print(os.path.basename(f)[:-5], *(round(r[k], 3) for k in ("kill", "deaths", "round_s", "dealt", "p_hp_end")))
print("java .243 1.34 109")
