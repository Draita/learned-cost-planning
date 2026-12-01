"""Paper/README figures from ONE training run. Run from echo_entity/:
python tools/figures/make_figures.py [--run lcp15] [--out docs/figures] [--no-gif]  (env: FIG_RUN, FIG_OUT)"""
import json, re, glob, os, sys, argparse, shutil
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--run", default=os.environ.get("FIG_RUN", "lcp15"))
ap.add_argument("--out", default=os.environ.get("FIG_OUT", os.path.join(ROOT, "docs/figures")))
ap.add_argument("--no-gif", action="store_true")
A = ap.parse_args()
RUN = A.run; B = os.path.join(ROOT, "build/brain-train", RUN)
OUT = A.out; os.makedirs(OUT, exist_ok=True)
ACC, GREY, DARK, ORG, GRN = "#1f6fd1", "#9aa0a6", "#222222", "#e07b1a", "#2a9d6f"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e8e8",
    "axes.edgecolor": "#555", "legend.frameon": False, "figure.dpi": 100})
W = 12  # inches at dpi 100 -> 1200 px
def save(fig, name): fig.savefig(os.path.join(OUT, name), dpi=100); plt.close(fig)
def title(fig, t): fig.suptitle(t, x=0.01, ha="left", fontweight="bold")

S = pd.read_csv(f"{B}/summary.csv")
for c in S.columns:
    if c not in ("model", "gate", "p_model", "p_gate"): S[c] = pd.to_numeric(S[c], errors="coerce")
GENS = [int(g) for g in S.gen]; NG = len(GENS); X = np.arange(NG)
def rounds(g, v):
    p = f"{B}/gen-{g:02d}/arena/{v}.rounds.csv"
    return pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 0 else None
def gen_rounds(g):
    ds = [d for d in (rounds(g, "plain"), rounds(g, "geared")) if d is not None]
    return pd.concat(ds) if ds else None
R = {g: gen_rounds(g) for g in GENS}
SUB = f"({RUN}, {NG} generation{'s' if NG != 1 else ''})"
cmap = plt.get_cmap("viridis")
def gcol(g): return cmap(g / max(GENS[-1], 1) * .9)
def xt(a):
    a.set_xticks(GENS if NG <= 16 else GENS[::max(1, NG // 12)]); a.set_xlabel("generation")
def bar_lbl(a, xs, vs, fmt="{:.2f}", fs=8):
    for xi, v in zip(xs, vs):
        if pd.notna(v): a.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=fs)

# 1 learning curve: kill % per round index
fig, ax = plt.subplots(figsize=(W, 4.8))
shown = [g for g in GENS if R[g] is not None]
if NG > 6: shown = sorted(set(shown[::3]) | {shown[-1]})
for g in shown:
    d = R[g].groupby("round")["kill"].mean() * 100
    ax.plot(d.index, d.values, color=gcol(g), lw=.8, alpha=.3)
    ax.plot(d.index, d.rolling(3, min_periods=1, center=True).mean(), color=gcol(g), lw=2.2, label=f"gen-{g:02d}")
ax.set_xlabel("round index (mean over worlds; bold = rolling 3)"); ax.set_ylabel("Player killed (%)"); ax.set_ylim(0, 100)
if NG > 6:
    sm = cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, GENS[-1] / .9)); fig.colorbar(sm, ax=ax, label="generation")
else: ax.legend(loc="upper right")
title(fig, f"Kill rate per round, by generation {SUB}"); fig.tight_layout(rect=(0, 0, 1, .94)); save(fig, "fig1_learning_curve.png")

# 2 generation comparison from summary.csv
fig, ax = plt.subplots(1, 3, figsize=(W, 4.4))
for a, (col, t) in zip(ax, [("kill_pct", "Player killed (%)"), ("echo_deaths_per_round", "Echo deaths / round"), ("deaths_per_kill", "Echo deaths per kill")]):
    a.bar(X, S[col], .7 if NG > 8 else .5, color=ACC)
    if NG <= 12: bar_lbl(a, X, S[col], "{:.2f}" if S[col].max() < 10 else "{:.0f}")
    a.set_title(t, fontsize=11); a.set_xticks(X); a.set_xticklabels(GENS); a.set_xlabel("generation"); a.grid(axis="x", visible=False)
    a.set_ylim(0, (S[col].max() if S[col].notna().any() else 1) * 1.15)
title(fig, f"Per-generation outcome {SUB}"); fig.tight_layout(rect=(0, 0, 1, .93)); save(fig, "fig2_gen_comparison.png")

# 3 hunter model held-out (summary.csv; gate-fail rows may lack metrics -> gaps)
fig, ax = plt.subplots(1, 2, figsize=(W, 4.6)); mk = dict(marker="o", lw=2)
ax[0].plot(S.gen, S.heldout_logloss, color=ACC, label="CatBoost", **mk)
ax[0].plot(S.gen, S.const_logloss, color=GREY, label="constant", **mk)
ax[0].plot(S.gen, S.prev_logloss, color=ORG, label="previous model", **mk)
ax[1].plot(S.gen, S.heldout_auc, color=ACC, **mk)
ax[0].set_ylabel("held-out log loss (lower is better)"); ax[0].legend(fontsize=9, loc="upper right"); ax[0].set_ylim(bottom=0)
ax[1].axhline(.5, color=GREY, ls=":", lw=1.5); ax[1].text(GENS[-1], .505, "chance (0.5)", ha="right", va="bottom", color="#666", fontsize=10)
ax[1].set_ylabel("held-out AUC"); ax[1].set_ylim(.4, .95)
for a in ax: xt(a); a.grid(axis="x", visible=False)
title(fig, f"Hunt-success model on held-out worlds {SUB}"); fig.tight_layout(rect=(0, 0, 1, .93)); save(fig, "fig3_catboost_heldout.png")

# 6 player model
fig, ax = plt.subplots(1, 2, figsize=(W, 4.6))
ax[0].plot(S.gen, S.p_heldout_auc, color=ORG, **mk)
ax[0].axhline(.5, color=DARK, ls="--", lw=1.3); ax[0].text(GENS[-1], .51, "0.5 = chance", ha="right", va="bottom", color="#555", fontsize=10)
ax[0].set_ylim(.4, .95); ax[0].set_ylabel("held-out AUC (higher is better)")
ax[1].plot(S.gen, S.p_const_logloss, color=GREY, label="constant baseline", **mk)
ax[1].plot(S.gen, S.p_heldout_logloss, color=ORG, label="player model", **mk)
ax[1].plot(S.gen, S.p_prev_logloss, color=ACC, label="previous model", **mk)
ax[1].set_ylabel("held-out log loss (lower is better)"); ax[1].set_ylim(bottom=0); ax[1].legend(loc="upper right", fontsize=9)
for a in ax: xt(a); a.grid(axis="x", visible=False)
title(fig, f"Player model on held-out worlds {SUB}"); fig.tight_layout(rect=(0, 0, 1, .93)); save(fig, "fig6_player_model.png")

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


# 5 plan timing (needs per-round planner columns)
try:
    parts = [R[g].assign(g=g) for g in GENS if R[g] is not None and "brain_plans" in R[g]]
    allr = pd.concat(parts); allr = allr[allr.brain_plans > 0].copy()
    allr["mspp"] = allr.brain_plan_ms / allr.brain_plans
    fig, ax = plt.subplots(figsize=(W, 4.4))
    bins = np.linspace(0, allr.mspp.quantile(.995), 50)
    pick = sorted(set(GENS[::max(1, NG // 4)]) | {GENS[-1]})
    for g in pick: ax.hist(allr[allr.g == g].mspp, bins, color=gcol(g), alpha=.55, label=f"gen-{g:02d}")
    ax.axvline(8, color=DARK, ls="--", lw=1.5); ax.text(8.3, ax.get_ylim()[1] * .92, "8 ms plan budget", fontsize=11)
    ax.set_xlabel("mean ms per plan (one point per round)"); ax.set_ylabel("rounds"); ax.legend(loc="upper right")
    ax.set_title(f"Planner cost: median {allr.mspp.median():.1f} ms/plan, {100 * allr.over_8ms.sum() / allr.brain_plans.sum():.0f}% of plans over 8 ms {SUB}",
                 loc="left", fontweight="bold", fontsize=12)
    fig.tight_layout(); save(fig, "fig5_plan_timing.png")
except Exception as e: plt.close("all"); print("skip fig5:", repr(e))

# 4 replay GIF + fig9 terrain/slice (the Arena viewer's own canvas rendering, see replay_gif.py)
try:
    rp = os.path.join(B, "final/showcase/replay/round-0.html")
    if not os.path.exists(rp):
        c = sorted(glob.glob(f"{B}/gen-*/showcase/replay/round-0.html")); rp = c[-1] if c else None
    if rp is None: print("skip fig4/fig9: no replay html")
    else:
        if A.no_gif: print("skip fig4 gif (--no-gif)")
        else:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from replay_gif import make as replay_make
            print("replay", rp, replay_make(rp, os.path.join(OUT, "fig4_replay.gif")))
        for k in ("terrain", "slice"):
            src = rp.replace(".html", "-" + k + ".png")
            if os.path.exists(src): shutil.copy(src, os.path.join(OUT, "fig9_" + k + ".png")); print("fig9", k, src)
except Exception as e: print("skip fig4/fig9:", repr(e))

# 10 action ablation
def mj(name, g):
    p = f"{B}/{name}-{g:02d}.metrics.json"
    return json.load(open(p)) if os.path.exists(p) else {}
fig, ax = plt.subplots(1, 2, figsize=(W, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
for lab, name, c, col in [("hunter", "model", ACC, "heldout_auc"), ("player", "player-model", ORG, "p_heldout_auc")]:
    ms = [mj(name, g) for g in GENS]
    ax[0].plot(GENS, S[col], color=c, marker="o", lw=2, label=f"{lab}, all columns")
    ax[0].plot(GENS, [m.get("held_out_auc_no_action", np.nan) for m in ms], color=c, marker="s", ls="--", lw=2, alpha=.6, label=f"{lab}, no action columns")
ax[0].axhline(.5, color=GREY, ls=":"); ax[0].set_ylim(.4, 1); ax[0].set_ylabel("held-out AUC"); ax[0].legend(fontsize=8, loc="lower right", ncol=2); xt(ax[0]); ax[0].grid(axis="x", visible=False)
ax[1].plot(GENS, S.action_auc_gain, color=ACC, marker="o", lw=2, label="hunter"); ax[1].plot(GENS, S.p_action_auc_gain, color=ORG, marker="o", lw=2, label="player")
ax[1].axhline(0, color=GREY, lw=1); ax[1].set_ylabel("AUC gain from action columns"); ax[1].legend(fontsize=9); xt(ax[1]); ax[1].grid(axis="x", visible=False)
title(fig, f"Action-column ablation {SUB}"); fig.tight_layout(rect=(0, 0, 1, .93)); save(fig, "fig10_action_ablation.png")

# 11 player outcomes
fig, ax = plt.subplots(figsize=(W, 4.4))
for col, lab, c in [("loot_pct", "looted", GRN), ("escape_pct", "escaped", ACC), ("kill_pct", "killed", ORG)]:
    ax.plot(S.gen, S[col], color=c, marker="o", lw=2, label=lab)
xt(ax); ax.set_ylabel("rounds (%)"); ax.set_ylim(bottom=0); ax.legend(); ax.grid(axis="x", visible=False)
title(fig, f"Player outcomes per generation {SUB}"); fig.tight_layout(rect=(0, 0, 1, .93)); save(fig, "fig11_player_outcomes.png")
