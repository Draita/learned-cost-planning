"""Java post-contact timeline from Arena HTML replays (frame = [tick, px, py, pz, ?, player hp, echoes]): hp drops = hits, rises = regen.
Usage: java_hp.py DIR... (globs **/round-*.html). Prints per outcome: first hit, hits, dmg per hit, cadence, span, regen rate, hp trajectory."""
import sys, json, glob, numpy as np
fs = sorted(set(sum([glob.glob(a + "/**/round-*.html", recursive=True) for a in sys.argv[1:]], [])))
R = []
for f in fs:
    s = open(f).read()
    if "const D=" not in s: continue
    i = s.index("const D=") + 8; d, _ = json.JSONDecoder().raw_decode(s[i:]); fr = d["frames"]; t0 = fr[0][0]
    T = np.array([x[0] - t0 for x in fr], float); H = np.array([x[5] for x in fr], float); dh = np.diff(H); dt = np.diff(T)
    hit = np.nonzero(dh < -0.3)[0]; rise = dh > 0
    reg = (dh[rise & (dh < 0.5)] / dt[rise & (dh < 0.5)])
    R.append(dict(o=d["outcome"], len=T[-1], hit_t=T[hit + 1], hit_d=-dh[hit], minhp=H.min(), regen=float(np.sum(dh[rise & (dh < 0.5)]) ), nfr=len(fr), dtm=float(np.median(dt)), reg_rate=reg.mean() if len(reg) else np.nan, hpend=H[-1]))
print(len(R), "rounds; frame dt median", np.median([r["dtm"] for r in R]), "outcomes", {o: sum(r["o"] == o for r in R) for o in set(r["o"] for r in R)})
for nm in ("all", "dead", "escaped", "timeout"):
    k = [r for r in R if nm == "all" or r["o"] == nm]
    if not k: continue
    hd = np.concatenate([r["hit_d"] for r in k]) if any(len(r["hit_d"]) for r in k) else np.array([0.])
    gp = np.concatenate([np.diff(r["hit_t"]) for r in k if len(r["hit_t"]) > 1]) if any(len(r["hit_t"]) > 1 for r in k) else np.array([0.])
    fh = [r["hit_t"][0] for r in k if len(r["hit_t"])]
    sp = [r["hit_t"][-1] - r["hit_t"][0] for r in k if len(r["hit_t"])]
    print("%-8s n=%d len %.0f hit-rounds %.2f firsthit_med %.0f hits %.1f dmg/hit mean %.2f (hp, post-armour) total %.1f | gap med %.0f p25 %.0f p75 %.0f | span %.0f | regen total %.1f rate/tick %.4f | minhp %.1f hpend %.1f" % (
        nm, len(k), np.mean([r["len"] for r in k]), np.mean([len(r["hit_t"]) > 0 for r in k]), np.median(fh) if fh else -1, np.mean([len(r["hit_t"]) for r in k]), hd.mean(), np.mean([r["hit_d"].sum() for r in k]),
        np.median(gp), np.percentile(gp, 25), np.percentile(gp, 75), np.mean(sp) if sp else 0, np.mean([r["regen"] for r in k]), np.nanmean([r["reg_rate"] for r in k]) / max(1, np.median([r["dtm"] for r in k])), np.mean([r["minhp"] for r in k]), np.mean([r["hpend"] for r in k])))
cn = [r for r in R if len(r["hit_t"]) and r["o"] != "dead"]
print("contact but no kill: %.2f; escaped %.2f timeout %.2f" % (len(cn) / len(R), np.mean([r["o"] == "escaped" for r in cn]), np.mean([r["o"] == "timeout" for r in cn])))
b100 = [int(np.sum(r["hit_t"] - r["hit_t"][0] < 100)) for r in R if len(r["hit_t"])]
print("hits within 100 ticks of first hit: %.2f" % np.mean(b100))
