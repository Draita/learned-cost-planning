"""Eureka round-4 ranking from tactics.py outputs (runs/e4_*/tac_g<seed>.json, runs/r4/bc_g<seed>.json). Usage: python scripts/r4_rank.py [--seed 900000] [--glob 'runs/e4_*'] [--md out.md]
PRIMARY = kills per minute of game time (kill rounds / total round time x 60) and median ttk_s (time to kill, kill rounds); kill%, deaths/round, round_s, fitness (100 kill - 10 deaths) +- CI shown.
Guard: fitness >= baseline - 5. Cooperation z (mean over the 7 tactic metrics of (x - mean)/sd across rows, mate_dist inverted) is only the TIEBREAK: sort key = kpm + .05 x z (kpm differences < ~.05 are ties).
Rows: baseline = fit_fast, control = fit_aligned, BC_v2 = reference. Flags: round_s > 15% longer than baseline with kill within 3 points. Greedy 288-round SE ~2.3 fitness: screens cannot resolve < 3 points, rerun top candidates on a 2nd seed (--seed)."""
import argparse, glob, json, os
import numpy as np
M = ["assists_per_kill", "sim_engage", "flank_rate", "escape_block", "ambush_rate", "roles", "mate_dist"]
REF = ("baseline", "control", "BC_v2")
def kpm(r): return 60. * sum(x["kill"] for x in r["_rows"]) / max(sum(x["round_s"] for x in r["_rows"]), 1e-9)
def med_ttk(r):
    v = [x["ttk"] for x in r["_rows"] if x.get("ttk") is not None]; return float(np.median(v)) if v else float("nan")
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", default="900000"); ap.add_argument("--glob", default="runs/e4_*"); ap.add_argument("--md"); a = ap.parse_args()
    rows = {}
    for d in sorted(glob.glob(a.glob)):
        f = os.path.join(d, f"tac_g{a.seed}.json")
        if os.path.exists(f): rows[os.path.basename(d)[3:]] = json.load(open(f))
    f = f"runs/r4/bc_g{a.seed}.json"
    if os.path.exists(f): rows["BC_v2"] = json.load(open(f))
    if "baseline" not in rows: print("no baseline yet"); return
    X = np.array([[rows[k][m]["mean"] for m in M] for k in rows]); mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9; sign = np.array([1, 1, 1, 1, 1, 1, -1.])
    z = np.nanmean((X - mu) / sd * sign, 1); base = rows["baseline"]; bf = np.array([x["fitness"] for x in base["_rows"]]); out = []
    for i, (k, r) in enumerate(rows.items()):
        fr = np.array([x["fitness"] for x in r["_rows"]]); n = min(len(fr), len(bf)); dd = fr[:n] - bf[:n]
        out.append(dict(k=k, r=r, z=z[i], kpm=kpm(r), ttk=med_ttk(r), d=0. if k == "baseline" else dd.mean(), dci=0. if k == "baseline" else 1.96 * dd.std(ddof=1) / np.sqrt(n)))
    s = "| cand | kills/min | med ttk_s | kill% | deaths/rd | round_s | fitness +- CI | d fit vs base | " + " | ".join(M) + " | coop z |\n|" + "---|" * (9 + len(M)) + "\n"
    for o in out:
        r = o["r"]; flag = " (LONGER ROUNDS)" if o["k"] not in REF and r["round_s"]["mean"] > 1.15 * base["round_s"]["mean"] and abs(r["kill"]["mean"] - base["kill"]["mean"]) < .03 else ""
        s += (f"| {o['k']}{flag} | {o['kpm']:.2f} | {o['ttk']:.0f} | {100 * r['kill']['mean']:.1f} | {r['deaths']['mean']:.2f} | {r['round_s']['mean']:.0f} | {r['fitness']['mean']:.1f} +- {r['fitness']['ci']:.1f} | {o['d']:+.1f} +- {o['dci']:.1f} | "
              + " | ".join(f"{r[m]['mean']:.2f}" for m in M) + f" | {o['z']:+.2f} |\n")
    ok = [o for o in out if o["k"] not in REF and o["r"]["fitness"]["mean"] >= base["fitness"]["mean"] - 5]; ok.sort(key=lambda o: -(o["kpm"] + .05 * o["z"]))
    s += "\nTop 3 (fitness >= baseline - 5; by kills/min, coop z tiebreak): " + ", ".join(f"{o['k']} ({o['kpm']:.2f}/min)" for o in ok[:3]) + "\n"
    print(s)
    if a.md: open(a.md, "w").write(s)
if __name__ == "__main__": main()
