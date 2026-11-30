"""Generate paper/README figures. Run from echo_entity/: python tools/figures/make_figures.py"""
import json, re, glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
B = os.path.join(ROOT, "build/brain-train/loop30-20261130")
B3 = os.path.join(ROOT, "build/brain-train/gen3-20261130")
OUT = os.path.join(ROOT, "docs/figures"); os.makedirs(OUT, exist_ok=True)
ACC, GREY, DARK, ORG, GRN = "#1f6fd1", "#9aa0a6", "#222222", "#e07b1a", "#2a9d6f"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e8e8",
    "axes.edgecolor": "#555", "legend.frameon": False, "figure.dpi": 100})
W = 12  # inches at dpi 100 -> 1200 px
def save(fig, name): fig.savefig(os.path.join(OUT, name), dpi=100); plt.close(fig)
def title(fig, t): fig.suptitle(t, x=0.01, ha="left", fontweight="bold")

def rounds(base, g, v): return pd.read_csv(f"{base}/gen-{g:02d}/arena/{v}.rounds.csv")
RUNS = {"loop30": (B, (0, 1)), "gen3": (B3, (0, 1, 2))}
R = {(n, g): pd.concat([rounds(b, g, "plain"), rounds(b, g, "geared")]) for n, (b, gs) in RUNS.items() for g in gs}
S = {n: pd.read_csv(f"{b}/summary.csv") for n, (b, gs) in RUNS.items()}
GC = {0: GREY, 1: ACC, 2: ORG}          # colour = generation
LAB = {0: "gen-00", 1: "gen-01", 2: "gen-02"}
RC = {"loop30": ACC, "gen3": ORG}       # colour = run
RNAME = {"loop30": "loop30 (old player labels)", "gen3": "gen3 (fixed labels, growing rounds)"}

# 1 learning curve: kill % per round index
fig, ax = plt.subplots(1, 2, figsize=(W, 4.8), sharey=True)
for a, (n, (b, gs)) in zip(ax, RUNS.items()):
    for g in gs:
        d = R[(n, g)].groupby("round")["kill"].mean() * 100
        a.plot(d.index, d.values, color=GC[g], lw=.8, alpha=.35)
        a.plot(d.index, d.rolling(3, min_periods=1, center=True).mean(), color=GC[g], lw=2.5, label=LAB[g])
    a.set_title(RNAME[n], loc="left", fontsize=11); a.set_xlabel("round index within generation (mean over worlds; bold = rolling 3)")
    a.set_ylim(0, 100); a.legend(loc="upper right")
ax[0].set_ylabel("Player killed (%)")
title(fig, "Kill rate per round, by generation"); fig.tight_layout(rect=(0, 0, 1, .94)); save(fig, "fig1_learning_curve.png")

# 2 generation comparison from summary.csv
fig, ax = plt.subplots(1, 3, figsize=(W, 4.4))
for a, (col, t) in zip(ax, [("kill_pct", "Player killed (%)"), ("echo_deaths_per_round", "Echo deaths / round"), ("deaths_per_kill", "Echo deaths per kill")]):
    for k, n in enumerate(RUNS):
        d = S[n]; x = d.gen.values + (k - .5) * .38
        a.bar(x, d[col], .36, color=RC[n], label=RNAME[n])
        for xi, v in zip(x, d[col]): a.text(xi, v, f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    a.set_title(t, fontsize=11); a.set_xticks([0, 1, 2]); a.set_xticklabels(["gen-00", "gen-01", "gen-02"]); a.grid(axis="x", visible=False)
    a.set_ylim(0, a.get_ylim()[1] * 1.1)
ax[0].legend(loc="lower left", fontsize=9)
title(fig, "Per-generation outcome (loop30: 192 rounds/gen; gen3: 128 / 256 / 384 rounds)"); fig.tight_layout(rect=(0, 0, 1, .93)); save(fig, "fig2_gen_comparison.png")

# 3 hunter model held-out
fig, ax = plt.subplots(1, 2, figsize=(W, 4.6))
for n in RUNS:
    d = S[n]; ls = "-" if n == "loop30" else "--"; m = "o" if n == "loop30" else "s"
    ax[0].plot(d.gen, d.heldout_logloss, ls, marker=m, color=ACC, lw=2, label=f"{n} CatBoost")
    ax[0].plot(d.gen, d.const_logloss, ls, marker=m, color=GREY, lw=2, label=f"{n} constant")
    ax[0].plot(d.gen, d.prev_logloss, ls, marker=m, color=ORG, lw=2, label=f"{n} previous model")
    ax[1].plot(d.gen, d.heldout_auc, ls, marker=m, color=RC[n], lw=2, label=RNAME[n])
ax[0].set_ylabel("held-out log loss (lower is better)"); ax[0].legend(fontsize=8, ncol=2, loc="lower right")
ax[1].axhline(.5, color=GREY, ls=":", lw=1.5); ax[1].text(2, .505, "chance (0.5)", ha="right", va="bottom", color="#666", fontsize=10)
ax[1].set_ylabel("held-out AUC"); ax[1].set_ylim(.4, .8); ax[1].legend(fontsize=9, loc="lower right")
for a in ax: a.set_xticks([0, 1, 2]); a.set_xlabel("generation"); a.grid(axis="x", visible=False)
title(fig, "Hunt-success model on held-out worlds (solid loop30, dashed gen3)"); fig.tight_layout(rect=(0, 0, 1, .93)); save(fig, "fig3_catboost_heldout.png")

# 6 player model
pm = []
for n, (b, gs) in RUNS.items():
    for g in gs: pm.append((f"{n}\ngen-0{g}", json.load(open(f"{b}/player-model-0{g}.metrics.json")), n))
fig, ax = plt.subplots(1, 2, figsize=(W, 4.6)); x = np.arange(len(pm)); cols = [RC[n] for _, _, n in pm]
ax[0].bar(x, [m["held_out_auc"] for _, m, _ in pm], .6, color=cols)
ax[0].axhline(.5, color=DARK, ls="--", lw=1.3); ax[0].text(len(pm) - .5, .51, "0.5 = chance", ha="right", va="bottom", color="#555", fontsize=10)
for xi, (_, m, _) in zip(x, pm): ax[0].text(xi, m["held_out_auc"], f'{m["held_out_auc"]:.2f}', ha="center", va="bottom", fontsize=10)
ax[0].set_ylim(.4, .95); ax[0].set_ylabel("held-out AUC (higher is better)")
w = .38
ax[1].bar(x - w/2, [m["const_logloss"] for _, m, _ in pm], w, color=GREY, label="constant baseline")
ax[1].bar(x + w/2, [m["held_out_logloss"] for _, m, _ in pm], w, color=cols, label="player model")
for xi, (_, m, _) in zip(x, pm):
    ax[1].text(xi - w/2, m["const_logloss"], f'{m["const_logloss"]:.2f}', ha="center", va="bottom", fontsize=9)
    ax[1].text(xi + w/2, m["held_out_logloss"], f'{m["held_out_logloss"]:.2f}', ha="center", va="bottom", fontsize=9)
ax[1].set_ylabel("held-out log loss (lower is better)"); ax[1].set_ylim(0, 1.05); ax[1].legend(loc="upper right", fontsize=9)
for a in ax: a.set_xticks(x); a.set_xticklabels([l for l, _, _ in pm], fontsize=9); a.grid(axis="x", visible=False)
title(fig, "Player model: old labels (blue) vs within-round advantage labels (orange)"); fig.tight_layout(rect=(0, 0, 1, .93)); save(fig, "fig6_player_model.png")

# 7 collisions A/B
ab = [("Collision ticks", 1000, 489), ("Collisions", 38, 23), ("Player killed (%)", 22, 28), ("Strikes / round", 4.86, 6.52), ("Hits / round", 1.84, 2.52)]
fig, ax = plt.subplots(1, 5, figsize=(W, 4.4))
for a, (t, v0, v1) in zip(ax, ab):
    a.bar([0, 1], [v0, v1], .6, color=[GREY, ACC])
    for i, v in enumerate((v0, v1)): a.text(i, v, f"{v:g}", ha="center", va="bottom", fontsize=10)
    a.set_title(f"{t}\n{100 * (v1 / v0 - 1):+.0f}%", fontsize=11); a.set_xticks([0, 1]); a.set_xticklabels(["no push", "push"]); a.grid(axis="x", visible=False)
    a.set_ylim(0, max(v0, v1) * 1.15)
title(fig, "Standing push (body separation), same 8x8 worlds"); fig.tight_layout(rect=(0, 0, 1, .92)); save(fig, "fig7_collisions.png")

# 8 spawn layouts: port of Arena.place(r) (java.util.Random), 160x160 room, 6 Echoes, nest at centre
class JR:
    def __init__(s, seed): s.s = ((seed & (2**64 - 1)) ^ 0x5DEECE66D) & (2**48 - 1)
    def nx(s, b): s.s = (s.s * 0x5DEECE66D + 0xB) & (2**48 - 1); return s.s >> (48 - b)
    def int(s, n):
        if n & -n == n: return (n * s.nx(31)) >> 31
        while True:
            bits = s.nx(31); v = bits % n
            if bits - v + (n - 1) < 2**31: return v
    def dbl(s): return ((s.nx(26) << 27) + s.nx(27)) * 2.0**-53
RW, SEP, N, SEED = 160, 24, 6, 11
def clamp(x, z): return min(max(x, 2), RW - 2), min(max(z, 2), RW - 2)
def place(kind, r, seed=SEED):
    lr = JR(seed * 0x9E3779B97F4A7C15 + r)
    k0 = ["ring", "groups", "scatter"][lr.int(3)] if kind == "mixed" else kind
    if k0 == "ring": return k0, [clamp(80 + 3 * np.cos(2 * np.pi * i / N), 80 + 3 * np.sin(2 * np.pi * i / N)) for i in range(N)]
    k = 2 + lr.int(2) if k0 == "groups" else N; cs = []
    for t in range(400):
        if len(cs) >= k: break
        v = clamp(lr.dbl() * RW, lr.dbl() * RW); sp = SEP * (1 - t / 400)
        if all(np.hypot(v[0] - o[0], v[1] - o[1]) >= sp for o in cs): cs.append(v)
    out = []
    for i in range(N):
        c = cs[i % len(cs)]
        out.append(clamp(c[0] + lr.dbl() * 6 - 3, c[1] + lr.dbl() * 6 - 3) if k0 == "groups" else c)
    return k0, out
KC = {"ring": ACC, "groups": ORG, "scatter": GRN}
ang = np.random.default_rng(3).uniform(0, 2 * np.pi); player = (80 + 50 * np.cos(ang), 80 + 50 * np.sin(ang))
fig, ax = plt.subplots(1, 4, figsize=(W, 3.7))
for a, kind in zip(ax, ["ring", "groups", "scatter", "mixed"]):
    if kind == "mixed":
        seen = {}
        for r in range(80):
            k0, pts = place("mixed", r); seen.setdefault(k0, pts)
            if len(seen) == 3: break
        sets = list(seen.items())
    else: sets = [place(kind, 0)]
    for k0, pts in sets: a.scatter(*zip(*pts), s=48, color=KC[k0], edgecolor="white", lw=.8, zorder=4, label=k0 if kind == "mixed" else None)
    a.scatter(*player, s=80, marker="s", color=DARK, zorder=5); a.scatter(80, 80, s=130, marker="*", color="#aaa", zorder=2)
    a.set_xlim(0, RW); a.set_ylim(0, RW); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for sp in a.spines.values(): sp.set_visible(True); sp.set_color("#999")
    a.set_title(kind + (" (3 example rounds)" if kind == "mixed" else ""), fontsize=11)
    if kind == "mixed": a.legend(loc="lower left", fontsize=7, framealpha=.9, frameon=True, handletextpad=.2)
ax[0].legend(handles=[Line2D([], [], marker="o", color="w", markerfacecolor=ACC, ms=8, label="Echo"), Line2D([], [], marker="s", color="w", markerfacecolor=DARK, ms=8, label="player"),
    Line2D([], [], marker="*", color="w", markerfacecolor="#aaa", ms=11, label="nest")], loc="lower left", fontsize=7, frameon=True, framealpha=.9, handletextpad=.2)
title(fig, "Echo spawn layouts, 160x160 room, 6 Echoes (approximate port of Arena.place, seed 11)"); fig.tight_layout(rect=(0, 0, 1, .92)); save(fig, "fig8_spawn_layouts.png")

# 5 plan timing (loop30 data, both gens)
fig, ax = plt.subplots(figsize=(W, 4.4))
allr = pd.concat([R[("loop30", 0)].assign(g=0), R[("loop30", 1)].assign(g=1)]); allr = allr[allr.brain_plans > 0].copy()
allr["mspp"] = allr.brain_plan_ms / allr.brain_plans
bins = np.linspace(0, allr.mspp.quantile(.995), 50)
for g in (0, 1): ax.hist(allr[allr.g == g].mspp, bins, color=GC[g], alpha=.65, label=LAB[g])
ax.axvline(8, color=DARK, ls="--", lw=1.5); ax.text(8.3, ax.get_ylim()[1] * .92, "8 ms plan budget", fontsize=11)
ax.set_xlabel("mean ms per plan (one point per round)"); ax.set_ylabel("rounds"); ax.legend(loc="upper right")
ax.set_title(f"Planner cost: median {allr.mspp.median():.1f} ms/plan, {100 * allr.over_8ms.sum() / allr.brain_plans.sum():.0f}% of plans over 8 ms (parallel-load run)",
             loc="left", fontweight="bold", fontsize=12)
fig.tight_layout(); save(fig, "fig5_plan_timing.png")

# 4 replay GIF (recorded Arena round, top-down). No gen3 replay exists; use the newest gen3-era one if found
gen3_rp = sorted(glob.glob(os.path.join(B3, "**/replay/round-*.html"), recursive=True), key=os.path.getmtime)
rp = gen3_rp[-1] if gen3_rp else os.path.join(ROOT, "build/arena-replays/20261129-190733-fighter_replay/round-1.html")
txt = open(rp, encoding="utf-8").read()
D = json.loads(re.search(r"const D=(\{.*?\}),F=D\.frames", txt, re.S).group(1))
F = D["frames"]; h = (np.array(D["map"]).reshape(D["w"], D["d"]) // 5).astype(float)
x0, z0 = D["x0"], D["z0"]
step = max(1, len(F) // 100); idx = list(range(0, len(F), step))   # ~100 frames at 10 fps = 10 s
ids = sorted({int(e[0]) for f in F for e in f[6]})
fig, ax = plt.subplots(figsize=(8, 8 * D["d"] / D["w"] + .5)); fig.set_dpi(75)
ax.imshow(h.T, cmap="Greys", origin="upper", extent=(x0, x0 + D["w"], z0 + D["d"], z0), alpha=.45, vmin=h.min(), vmax=h.max() + 6)
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
trails = {i: ax.plot([], [], color=ACC, lw=1.2, alpha=.45)[0] for i in ids}
pt = ax.plot([], [], color=DARK, lw=1.5, alpha=.7)[0]
ech = ax.scatter([], [], s=60, color=ACC, zorder=5); pl = ax.scatter([], [], s=90, color=DARK, marker="s", zorder=6)
hit = ax.scatter([], [], s=260, facecolors="none", edgecolors="#d33", lw=2, zorder=7)
ttl = ax.text(.01, 1.01, "", transform=ax.transAxes, fontsize=11)
ax.legend(handles=[Line2D([], [], marker="o", color="w", markerfacecolor=ACC, ms=9, label="Echo"),
                   Line2D([], [], marker="s", color="w", markerfacecolor=DARK, ms=9, label="player"),
                   Line2D([], [], marker="o", color="w", markerfacecolor="none", markeredgecolor="#d33", ms=11, label="damage")],
          loc="lower right", fontsize=9, framealpha=.9, frameon=True)
E0 = np.empty((0, 2))
def upd(n):
    k = idx[n]; f = F[k]; hist = F[max(0, k - 40):k + 1]
    for i in ids:
        p = [(e[1], e[3]) for fr in hist for e in fr[6] if int(e[0]) == i and e[6] < 6]
        trails[i].set_data(*zip(*p)) if p else trails[i].set_data([], [])
    pt.set_data([fr[1] for fr in hist], [fr[3] for fr in hist])
    live = [e for e in f[6] if e[6] < 6]
    ech.set_offsets([(e[1], e[3]) for e in live] or E0)
    pl.set_offsets([(f[1], f[3])])
    prev = F[max(0, k - 3)]; pe = {int(e[0]): e[5] for e in prev[6]}
    hs = [(e[1], e[3]) for e in f[6] if int(e[0]) in pe and e[5] < pe[int(e[0])] - .01]
    if f[5] < prev[5] - .01: hs.append((f[1], f[3]))
    hit.set_offsets(hs or E0)
    ttl.set_text(f"t = {f[0] / 20:4.1f} s   Echoes alive: {len(live)}   player hp {f[5]:.0f}   outcome: {D['outcome']}")
    return []
fig.tight_layout()
FuncAnimation(fig, upd, frames=len(idx)).save(os.path.join(OUT, "fig4_replay.gif"), writer=PillowWriter(fps=10))
print("replay", rp, "gif frames", len(idx), "ticks", D["ticks"], "outcome", D["outcome"], "gear", D["gear"])
