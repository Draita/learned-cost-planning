"""Animate every generation's showcase round on one seed side by side: docs/figures/fig4b_generations_<seed>.gif.
Usage: python tools/figures/showcase_grid_gif.py docs/replays 4242"""
import sys, os, glob, re, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; from matplotlib.animation import FuncAnimation, PillowWriter
sys.path.insert(0, os.path.dirname(__file__)); from showcase_compare import load, terrain, COL
src, seed = sys.argv[1], sys.argv[2]; STEP = 30
files = sorted(glob.glob(f"{src}/*-seed{seed}.html"), key=lambda f: ("final" in f, f))
runs = [(re.sub(r"-seed\d+\.html", "", os.path.basename(f)).replace("gen-", "gen "), load(f)) for f in files]
cols = 4; rows = -(-len(runs) // cols)
fig, axs = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.35 * rows)); axs = axs.ravel()
for ax in axs[len(runs):]: ax.axis("off")
art = []
for ax, (lab, D) in zip(axs, runs):
    ax.imshow(terrain(D), origin="lower", extent=(D["x0"], D["x0"] + D["w"], D["z0"], D["z0"] + D["d"])); ax.set_xticks([]); ax.set_yticks([])
    F = D["frames"]; t0 = F[0][0]; T = np.array([f[0] - t0 for f in F]); P = np.array([(f[1], f[3]) for f in F])
    trail, = ax.plot([], [], color="#1f6fd1", lw=1); me, = ax.plot([], [], "o", color="#1f6fd1", ms=5, mec="white", mew=.6)
    ech, = ax.plot([], [], "o", color="#e07b1a", ms=4, mec="black", mew=.4); end, = ax.plot([], [], "X", ms=9, mec="white", mew=.8)
    title = ax.set_title(lab, fontsize=8); art.append((lab, D, T, P, trail, me, ech, end, title))
tmax = max(a[2][-1] for a in art)
def step(k):
    t = k * STEP
    for lab, D, T, P, trail, me, ech, end, title in art:
        i = int(np.searchsorted(T, t, side="right") - 1); f = D["frames"][i]
        trail.set_data(P[:i + 1, 0], P[:i + 1, 1]); me.set_data([f[1]], [f[3]])
        E = [e for e in f[6] if D["states"][int(e[6])] != "dead"]; ech.set_data([e[1] for e in E], [e[3] for e in E])
        done = t >= T[-1]
        if done: end.set_data([P[-1, 0]], [P[-1, 1]]); end.set_color(COL.get(D["outcome"], "k"))
        title.set_text(f"{lab}: {D['outcome']} @ {int(T[-1])}" if done else f"{lab}  t={int(T[i])}")
    fig.suptitle(f"Showcase seed {seed}, every generation at once (blue = player, orange = Echoes)", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, .97))
out = f"docs/figures/fig4b_generations_{seed}.gif"
FuncAnimation(fig, step, frames=int(tmax // STEP) + 8).save(out, writer=PillowWriter(fps=10), dpi=72)
print(out, os.path.getsize(out) // 1024, "KB")
