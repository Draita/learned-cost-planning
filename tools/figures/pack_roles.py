"""Do distinct pack roles (flanker / blocker / striker) emerge from learned pack features? Per generation of a train-loop run.
usage (from echo_entity/): python tools/figures/pack_roles.py [build/brain-train/lcp15]
Out: docs/figures/fig14_pack_roles.png + markdown on stdout.
Measures
 J  journal specialisation: per world and 1000-tick window, mean pairwise Jensen-Shannon divergence between the action mixes of echoes
    (attack/chase/ambush/shadow/watch/move/throw/signal/...), minus a shuffled baseline (action labels permuted across the window's rows,
    per-echo row counts kept). >0 = echoes in the same pack play different roles more than chance.
 G  replay geometry: frames with >=2 engaged echoes (hunt/flank/ambush/attack) within 24 blocks of the player: share with an opposite-side pair
    (bearing gap >= 120 deg = flank), and mean role mix (share of engaged echo-frames in flank/ambush/attack).
 R  rounds.csv pack counters: flank_hits and simultaneous strikes per round."""
import sys, os, re, json, glob, math, csv, random, collections
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WIN, MINROWS, NSHUF = 1000, 8, 20

def jsd(p, q):
    m = (p + q) / 2
    def kl(a, b): s = a > 0; return float((a[s] * np.log2(a[s] / b[s])).sum())
    return (kl(p, m) + kl(q, m)) / 2

def journal(path):
    rows = []
    for l in open(path, encoding="utf-8", errors="ignore"):
        if '"kind"' not in l: continue
        try: d = json.loads(l)
        except ValueError: continue
        k = d.get("kind", "")
        if "actor" in d: rows.append((d["tick"] // WIN, d["actor"], "signal" if k.startswith("signal") else k.split("/")[0]))
    return rows

def spec(rows, rng):
    """(observed, baseline) mean pairwise JSD per window with >=2 echoes of >=MINROWS rows."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for w, a, k in rows: by[w][a].append(k)
    kinds = sorted({k for _, _, k in rows}); ix = {k: i for i, k in enumerate(kinds)}
    def mean_pair(groups):
        v = []
        for g in groups:
            h = np.bincount([ix[k] for k in g], minlength=len(kinds)).astype(float); v.append(h / h.sum())
        return float(np.mean([jsd(v[i], v[j]) for i in range(len(v)) for j in range(i + 1, len(v))]))
    obs, base = [], []
    for w, acts in by.items():
        g = [v for v in acts.values() if len(v) >= MINROWS]
        if len(g) < 2: continue
        obs.append(mean_pair(g)); flat = [k for v in g for k in v]; sizes = [len(v) for v in g]; b = []
        for _ in range(NSHUF):
            rng.shuffle(flat); o = 0; sp = []
            for s in sizes: sp.append(flat[o:o + s]); o += s
            b.append(mean_pair(sp))
        base.append(np.mean(b))
    return obs, base

def load(html):
    h = open(html, encoding="utf-8").read(); i = re.search(r"const D\s*=\s*", h).end()
    return json.JSONDecoder().raw_decode(h, i)[0]

def geometry(D):
    st = D["states"]; ENG = {"hunt", "flank", "ambush", "attack"}; frames = opp = 0; mix = collections.Counter()
    for f in D["frames"]:
        px, pz = f[1], f[3]; eng = []
        for e in f[6]:
            s = st[int(e[6])]
            if s in ENG and math.hypot(e[1] - px, e[3] - pz) <= 24: eng.append((math.atan2(e[3] - pz, e[1] - px), s))
        for _, s in eng: mix[s] += 1
        if len(eng) >= 2:
            frames += 1; ang = [a for a, _ in eng]
            gap = max(abs((x - y + math.pi) % (2 * math.pi) - math.pi) for x in ang for y in ang)
            opp += gap >= math.radians(120)
    n = sum(mix.values()) or 1
    return dict(frames=frames, opp=opp, mix={k: mix[k] / n for k in ("flank", "ambush", "attack")})

def main():
    run = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build/brain-train/lcp15")); rng = random.Random(1)
    gens = sorted(p for p in glob.glob(os.path.join(run, "gen-*")) if os.path.isdir(p)); R = []
    for g in gens:
        o, b = [], []
        for j in glob.glob(os.path.join(g, "*-*", "echo-moa-hunter.csv")):
            if "showcase" in j: continue
            a, c = spec(journal(j), rng); o += a; b += c
        gm = dict(frames=0, opp=0, mix=collections.Counter(), n=0)
        for h in glob.glob(os.path.join(g, "showcase*", "replay", "round-0.html")):
            r = geometry(load(h)); gm["frames"] += r["frames"]; gm["opp"] += r["opp"]; gm["n"] += 1
            for k, v in r["mix"].items(): gm["mix"][k] += v
        fl = sim = n = 0
        for c in glob.glob(os.path.join(g, "arena", "*.rounds.csv")):
            for r in csv.DictReader(open(c)): fl += float(r["flank_hits"]); sim += float(r["simultaneous"]); n += 1
        R.append(dict(g=int(os.path.basename(g)[4:]), obs=np.mean(o) if o else np.nan, base=np.mean(b) if b else np.nan, nwin=len(o),
                      opp=100 * gm["opp"] / gm["frames"] if gm["frames"] else np.nan, mix={k: gm["mix"][k] / max(gm["n"], 1) for k in ("flank", "ambush", "attack")},
                      flank=fl / max(n, 1), sim=sim / max(n, 1)))
    x = [r["g"] for r in R]; ex = [r["obs"] - r["base"] for r in R]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(x, [r["obs"] for r in R], "o-", color="#e07b1a", label="observed"); ax[0].plot(x, [r["base"] for r in R], "s--", color="#999", label="shuffled")
    ax[0].set_title("Within-pack action divergence (JSD)", fontsize=10, loc="left"); ax[0].legend(fontsize=8)
    ax[1].plot(x, [r["opp"] for r in R], "o-", color="#1f6fd1"); ax[1].set_title("Frames with opposite-side pair (%)", fontsize=10, loc="left")
    ax2 = ax[1].twinx(); ax2.plot(x, [r["flank"] for r in R], "^-", color="#2a9d6f"); ax2.set_ylabel("flank hits / round", color="#2a9d6f", fontsize=8)
    for k, c in zip(("flank", "ambush", "attack"), ("#2a9d6f", "#9b59b6", "#c0392b")): ax[2].plot(x, [r["mix"][k] for r in R], "o-", color=c, label=k)
    ax[2].set_title("Engaged echo-frames per role state (showcases)", fontsize=10, loc="left"); ax[2].legend(fontsize=8)
    for a in ax: a.set_xlabel("generation")
    fig.tight_layout(); out = os.path.join(ROOT, "docs/figures/fig14_pack_roles.png"); fig.savefig(out, dpi=100)
    print("| gen | JSD obs | JSD shuf | excess | windows | opp-pair % | flank hits/rd | simult/rd | flank/ambush/attack share |\n|---|---|---|---|---|---|---|---|---|")
    for r, e in zip(R, ex): print(f"| {r['g']} | {r['obs']:.3f} | {r['base']:.3f} | {e:+.3f} | {r['nwin']} | {r['opp']:.1f} | {r['flank']:.2f} | {r['sim']:.2f} | " + "/".join(f"{r['mix'][k]:.2f}" for k in ("flank", "ambush", "attack")) + " |")
    h = len(x) // 2
    e1, e2 = np.nanmean(ex[:h]), np.nanmean(ex[h:]); o1, o2 = np.nanmean([r["opp"] for r in R[:h]]), np.nanmean([r["opp"] for r in R[h:]])
    f1, f2 = np.mean([r["flank"] for r in R[:h]]), np.mean([r["flank"] for r in R[h:]]); sl = np.polyfit(x, [e if e == e else 0 for e in ex], 1)[0]
    print(f"\nexcess JSD first half {e1:+.3f} -> second half {e2:+.3f} (slope {sl:+.4f}/gen); opposite-pair {o1:.1f}% -> {o2:.1f}%; flank hits/round {f1:.2f} -> {f2:.2f}")
    up = sum([e2 > e1 * 1.2, o2 > o1 * 1.15, f2 > f1 * 1.15])
    print("verdict:", ("EMERGING (" if up >= 2 else "NOT CLEARLY EMERGING (") + str(up) + "/3 indicators rise)", "- blocker role not measured: replays carry no exit position.")
    print("figure:", out)

main()
