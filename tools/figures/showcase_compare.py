"""Same-seed showcase comparison across generations: one fixed world per showcase seed, replayed with each generation's models.
usage (from echo_entity/): python tools/figures/showcase_compare.py build/brain-train/<run> [--cols 6]
Out: docs/figures/fig12_showcase_grid.png (top-down tracks: rows = seeds, columns = generations), fig13_showcase_outcomes.png, and a markdown table on stdout."""
import sys, os, re, json, glob, math, argparse
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "docs/figures")
COL = {"dead": "#c0392b", "escaped": "#2a9d6f", "timeout": "#9aa0a6"}
TERR = {0: (.62, .62, .6), 1: (.45, .33, .2), 2: (.36, .58, .3), 3: (.35, .55, .85), 4: (.55, .7, .4)}

def load(html):
    h = open(html, encoding="utf-8").read(); i = re.search(r"const D\s*=\s*", h).end()
    return json.JSONDecoder().raw_decode(h, i)[0]

def stats(D):
    F = D["frames"]; st = D["states"]; still = n = 0
    for a, b in zip(F, F[1:]):
        for e in b[6]:
            q = next((q for q in a[6] if q[0] == e[0]), None)
            if q is None or st[int(e[6])] == "dead": continue
            n += 1; still += math.hypot(e[1] - q[1], e[3] - q[3]) < .05
    return dict(outcome=D["outcome"], ticks=F[-1][0] - F[0][0], hp=F[-1][5], still=100 * still / max(n, 1))

def terrain(D):
    w, d, M = D["w"], D["d"], np.array(D["map"]); hgt = M // 5; t = M % 5
    k = np.clip((hgt - hgt.min()) / 12, 0, 1)
    img = np.array([TERR[int(v)] for v in t]) * (.7 + .3 * k)[:, None]
    return img.reshape(w, d, 3).transpose(1, 0, 2)  # map index = x*d+z -> rows z, cols x

def draw(ax, D, label):
    ax.imshow(terrain(D), origin="lower", extent=(D["x0"], D["x0"] + D["w"], D["z0"], D["z0"] + D["d"]))
    F = D["frames"]; ids = sorted({e[0] for f in F for e in f[6]})
    for i in ids:
        tr = np.array([(e[1], e[3]) for f in F for e in f[6] if e[0] == i])
        if len(tr): ax.plot(tr[:, 0], tr[:, 1], color="#e07b1a", lw=.6, alpha=.75)
    p = np.array([(f[1], f[3]) for f in F]); ax.plot(p[:, 0], p[:, 1], color="#1f6fd1", lw=1.4)
    ax.plot(*p[0], "o", color="#1f6fd1", ms=4); ax.plot(*p[-1], "X", color=COL.get(D["outcome"], "k"), ms=8, mec="white", mew=.8)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(label, fontsize=9)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--cols", type=int, default=6); a = ap.parse_args()
    run = os.path.abspath(a.run)
    gens = sorted(glob.glob(os.path.join(run, "gen-*")))
    names = sorted({os.path.basename(p) for g in gens + [os.path.join(run, "final")] for p in glob.glob(os.path.join(g, "showcase*")) if os.path.isdir(p)})
    seeds = {n: json.load(open(glob.glob(os.path.join(run, "gen-*", n, "showcase.json"))[0]))["seed0"] for n in names}
    rows = {}  # seed name -> [(label, D, stats)]
    for n in names:
        for g in gens + [os.path.join(run, "final")]:
            f = os.path.join(g, n, "replay", "round-0.html")
            if os.path.exists(f):
                D = load(f); lab = "final" if g.endswith("final") else "gen " + os.path.basename(g)[4:].lstrip("0").rjust(1, "0")
                rows.setdefault(n, []).append((lab, D, stats(D)))
    print("| seed | " + " | ".join(l for l, _, _ in rows[names[0]]) + " |\n|---|" + "---|" * len(rows[names[0]]))
    for n in names: print(f"| {seeds[n]} | " + " | ".join(f"{s['outcome']} {s['ticks']}" for _, _, s in rows[n]) + " |")
    # grid: evenly spaced generations, always the first and the final
    k = len(rows[names[0]]); pick = sorted(set(np.linspace(0, k - 1, min(a.cols, k)).round().astype(int)))
    fig, axs = plt.subplots(len(names), len(pick), figsize=(2.6 * len(pick), 2.7 * len(names)), squeeze=False)
    for r, n in enumerate(names):
        for c, j in enumerate(pick):
            if j >= len(rows[n]): axs[r][c].axis("off"); continue
            lab, D, s = rows[n][j]; draw(axs[r][c], D, f"{lab}: {s['outcome']} @ {s['ticks']}")
        axs[r][0].set_ylabel(f"seed {seeds[n]}", fontsize=10)
    fig.suptitle("Same world, each generation's models (blue = player, orange = Echoes, X = end)", x=.01, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig12_showcase_grid.png"), dpi=90); plt.close(fig)
    # outcome per generation per seed
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for r, n in enumerate(names):
        xs = list(range(len(rows[n]))); ys = [s["ticks"] for _, _, s in rows[n]]
        ax.plot(xs, ys, color="#bbb", lw=1, zorder=1)
        ax.scatter(xs, ys, c=[COL.get(s["outcome"], "k") for _, _, s in rows[n]], s=46, zorder=2, marker="osD^v"[r % 5], label=f"seed {seeds[n]}", edgecolors="white")
    ax.set_xticks(range(k)); ax.set_xticklabels([l.replace("gen ", "") for l, _, _ in rows[names[0]]]); ax.set_xlabel("generation"); ax.set_ylabel("round length (ticks)")
    ax.set_title("Showcase rounds: red = killed, green = escaped, grey = time-out", loc="left", fontsize=11); ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig13_showcase_outcomes.png"), dpi=100); plt.close(fig)

if __name__ == "__main__": main()
