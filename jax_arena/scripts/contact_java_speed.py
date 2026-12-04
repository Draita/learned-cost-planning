"""Java Echo speed (blocks per 100 ticks) from the contactDump (cols 14,15 = x,z; rows every 20 ticks) by contact age bin and phase. usage: contact_java_speed.py dump.csv"""
import sys, numpy as np
a = np.genfromtxt(sys.argv[1], delimiter=",", dtype=str, invalid_raise=False); a = a[[len(r) >= 16 for r in a]]
key = a[:, 0] + "_" + a[:, 1] + "_" + a[:, 3]; rt = a[:, 2].astype(float); ca = a[:, 7].astype(float); x = a[:, 14].astype(float); z = a[:, 15].astype(float); act = a[:, 4]
o = np.lexsort((rt, key)); key, rt, ca, x, z, act = key[o], rt[o], ca[o], x[o], z[o], act[o]
ok = (key[1:] == key[:-1]) & (rt[1:] - rt[:-1] == 20); sp = np.hypot(x[1:] - x[:-1], z[1:] - z[:-1]) * 5.
b = np.where(ca[1:] < 0, 3, np.searchsorted([100, 600, 1200], ca[1:], side="right")); ph = (rt[1:] >= 900).astype(int)
for p in (0, 1):
    for k in range(4):
        m = ok & (b == k) & (ph == p); print("EL"[p], k, "n", m.sum(), "speed/100t", round(sp[m].mean(), 2), "still<.5:", round((sp[m] < .5).mean(), 2), "p90", round(np.percentile(sp[m], 90), 1))
