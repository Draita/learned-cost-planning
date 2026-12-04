"""Java vs JAX decision contexts: chosen kind, offered kinds, and the state / chosen-candidate features that shift most (standardised mean difference).
usage: deccmp.py java_dec.npz jax_dump.npz   (java: scratch jdec.py over build/mappo/eval/ref288n/bc4-v2/exp; jax: gap_diag --dump)"""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), ".."))
from jax_arena import consts as C
J, X = np.load(sys.argv[1]), dict(np.load(sys.argv[2]))
hk = "Hc" if "Hc" in X else "H"   # hunt-only: Java exp files hold HuntBrain decisions (EchoBehaviour known: own clue < CONTACT = Hc; older dumps: H = the pack ever saw the player)
if hk in X: X = {k: v[X[hk]] for k, v in X.items()}
kc = lambda d: {C.KINDS[k]: round(float((d["Kc"] == k).mean()), 3) for k in range(len(C.KINDS)) if (d["Kc"] == k).mean() > .004}
print("chosen java", kc(J)); print("chosen jax ", kc(X))
print("offered java/jax", {C.KINDS[k]: (round(float(J["Off"][:, k].mean()), 2), round(float(X["Off"][:, k].mean()), 2)) for k in range(len(C.KINDS)) if J["Off"][:, k].mean() + X["Off"][:, k].mean() > .02})
def smd(a, b, names, top=12):
    a = np.where(np.isfinite(a), a, np.nan); b = np.where(np.isfinite(b), b, np.nan)
    ma, mb = np.nanmean(a, 0), np.nanmean(b, 0); sd = np.sqrt((np.nanvar(a, 0) + np.nanvar(b, 0)) / 2) + 1e-6
    na, nb = np.isnan(a).mean(0), np.isnan(b).mean(0); d = (mb - ma) / sd
    for i in np.argsort(-np.nan_to_num(np.abs(d)) - np.abs(na - nb))[:top]: print(f"   {names[i]:28s} java {ma[i]:9.3f} jax {mb[i]:9.3f} smd {d[i]:6.2f} nan% {na[i]:.2f}/{nb[i]:.2f}")
print("state S (all decisions):"); smd(J["S"], X["S"], [f"S{i}" for i in range(C.SN)])
for k in ("move/w", "move/r", "move/q", "chase"):
    kk = C.K[k]; print(f"chosen x | {k} (java n {(J['Kc']==kk).sum()}, jax n {(X['Kc']==kk).sum()}):")
    if (J["Kc"] == kk).sum() > 10 and (X["Kc"] == kk).sum() > 10: smd(J["Xc"][J["Kc"] == kk], X["Xc"][X["Kc"] == kk], C.NAMES, 8)
