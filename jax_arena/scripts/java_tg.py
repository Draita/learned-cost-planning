"""Per-300-tick-bin stats from Java Arena HTML replays (same measures as timing_diag.py): usage java_tg.py DIR_WITH_round-*.html"""
import sys, json, glob, numpy as np
NB, BIN = 10, 300
S = {k: np.zeros(NB) for k in ("n", "alive", "dist", "dmin", "kill", "esc", "tmo", "pdisp", "pspd", "espd", "near8", "near20", "hit")}; ST = np.zeros((NB, 7)); rounds = 0
for f in sorted(sorted(set(sum([glob.glob(a + "/**/*round-*.html", recursive=True) for a in sys.argv[1:]], [])))):
    s = open(f).read(); i = s.index("const D=") + 8; d, _ = json.JSONDecoder().raw_decode(s[i:]); rounds += 1
    p0 = None; prevp = None; preve = {}; php = None
    for fr in d["frames"]:
        t = fr[0] - d["frames"][0][0]; b = min(int(t // BIN), NB - 1); px, pz = fr[1], fr[3]; es = [e for e in fr[6] if e[6] != 6 and e[5] > 0]
        if p0 is None: p0 = (px, pz)
        S["pdisp"][b] += np.hypot(px - p0[0], pz - p0[1])
        if prevp is not None: S["pspd"][b] += np.hypot(px - prevp[0], pz - prevp[1]) / 2
        prevp = (px, pz)
        sp = [np.hypot(e[1] - preve[e[0]][0], e[3] - preve[e[0]][1]) / 2 for e in es if e[0] in preve]
        if sp: S["espd"][b] += np.mean(sp)
        preve = {e[0]: (e[1], e[3]) for e in es}
        if php is not None and fr[5] < php - 1e-6: S["hit"][b] += 1
        php = fr[5]
        S["n"][b] += 1; S["alive"][b] += len(es)
        if es: ds = [np.hypot(e[1] - px, e[3] - pz) for e in es]; S["dist"][b] += np.mean(ds); S["dmin"][b] += min(ds)
        for e in es: ST[b, int(e[6])] += 1
        S["near8"][b] += sum(np.hypot(e[1] - px, e[3] - pz) < 8 for e in es); S["near20"][b] += sum(np.hypot(e[1] - px, e[3] - pz) < 20 for e in es)
    b = min(int((d["frames"][-1][0] - d["frames"][0][0]) // BIN), NB - 1); o = d["outcome"]; S["kill"][b] += o == "dead"; S["esc"][b] += o == "escaped"; S["tmo"][b] += o == "timeout"
n = np.maximum(S["n"], 1)
print("rounds", rounds)
for k in ("alive", "dist", "dmin", "pdisp", "near8", "near20"): print(f"{k:8s}", (S[k] / n).round(2).tolist())
for k in ("kill", "esc", "tmo", "hit"): print(f"{k:8s}", (S[k] / rounds).round(4).tolist())
for k in ("pspd", "espd"): print(f"{k:8s}", (S[k] / n * 100).round(2).tolist())
print("states", d["states"]); print((ST / np.maximum(ST.sum(1, keepdims=True), 1)).round(2).tolist())
