"""Hunt-strategy contextual bandit: which online learner should drive Territory's strategy choice (GOAP cost = prior x factor).

Encounter = up to 2 attempts (a failed strategy is excluded on the retry, like Territory's failure discount).
Context x = [members, threat, target health, retry, cover, aggression, player cue]; the player style is hidden, switches every
SWITCH encounters and the player counters strategies used often against him (EMA of usage). Train styles tune nothing but are
reported separately from unseen test styles. Usage: python bandit_env.py [encounters] [seeds] [learners,...]
"""
import os, sys, time, math, numpy as np
from multiprocessing import Pool

A = ["surround", "ambush", "pressure", "chase"]
D, SWITCH, COUNTER = 8, int(os.environ.get("SWITCH", 250)), float(os.environ.get("COUNTER", 2.0))  # phi = 1 + 7 features

def prior(a, x):  # Territory.prior, verbatim
    m, th, h = x[0], x[1], x[2]
    p = [.2 + .6 * m - .1 * th, .5 - .3 * th, .35 + .25 * h + .1 * m, .25 + .5 * (1 - h) - .2 * th][a]
    return min(1, max(.05, p))

def styles(seed, n=3):
    r = np.random.default_rng(seed)
    common = np.array([[-1.2, 2.0, -.6, 0, -.3, .2, .5, 0],     # surround: needs members
                       [-.4, 0, -1.2, 0, -.3, 1.5, 0, 0],       # ambush: needs cover
                       [-.6, .6, 0, .9, -.3, 0, .6, 0],         # pressure: strong vs healthy target
                       [-.5, 0, -.5, -1.2, -.3, -.4, .3, 0]])   # chase: weak target
    out = []
    for _ in range(n):
        d = r.normal(0, 1.0, (4, D)); d[:, 7] = r.normal(0, 2.0, 4)  # the cue column only matters per style
        W, cue = common + d, r.uniform(.1, .9)
        X = np.column_stack([np.ones(2000), r.uniform(size=(2000, 3)) * [1, 1, 1], np.zeros(2000), r.uniform(size=2000), r.uniform(.3, 1, 2000), np.full(2000, cue)])
        lo, hi = -6, 6
        for _ in range(30):  # bias so that the best strategy works 60% of the time on average (comparable difficulty per style)
            b = (lo + hi) / 2; best = (1 / (1 + np.exp(-(X @ W.T + b)))).max(1).mean(); lo, hi = (b, hi) if best < .6 else (lo, b)
        W[:, 0] += b
        out.append((W, cue))  # (weights, cue mean)
    return out

class World:
    def __init__(self, seed, sty):
        self.r, self.sty, self.use, self.t = np.random.default_rng(seed), sty, np.zeros(4), 0
    def context(self):
        r, (_, cue) = self.r, self.sty[(self.t // SWITCH) % len(self.sty)]
        return np.array([r.uniform(), r.uniform(), r.uniform(), 0, r.uniform(), r.uniform(.3, 1), np.clip(cue + r.normal(0, .15), 0, 1)])
    def probs(self, x):
        W, _ = self.sty[(self.t // SWITCH) % len(self.sty)]
        z = W @ np.concatenate(([1], x)) - COUNTER * self.use
        return 1 / (1 + np.exp(-z))
    def act(self, x, a):
        p = self.probs(x); self.use *= .95; self.use[a] += .05
        return int(self.r.uniform() < p[a]), p

phi = lambda x: np.concatenate(([1], x))

# ---------------- learners: choose(x, allowed) -> arm, update(x, a, r); episode(): new encounter ----------------
class Static:
    def __init__(s, r): pass
    def score(s, x, a): return prior(a, x)
    def choose(s, x, ok): return max(ok, key=lambda a: s.score(x, a))
    def update(s, x, a, y): pass
    def episode(s): pass

class EpsGreedy(Static):
    def __init__(s, r, eps=.1, lr=.1): s.r, s.eps, s.lr, s.w = r, eps, lr, np.zeros((4, D))
    def choose(s, x, ok):
        if s.r.uniform() < s.eps: return ok[s.r.integers(len(ok))]
        f = phi(x); return max(ok, key=lambda a: s.w[a] @ f)
    def update(s, x, a, y):
        f = phi(x); p = 1 / (1 + math.exp(-s.w[a] @ f)); s.w[a] += s.lr * (y - p) * f

class LinUCB(Static):
    def __init__(s, r, alpha=.5, gamma=1.0): s.alpha, s.g, s.Ai, s.b = alpha, gamma, [np.eye(D) for _ in A], np.zeros((4, D))
    def choose(s, x, ok):
        f = phi(x); return max(ok, key=lambda a: (s.Ai[a] @ s.b[a]) @ f + s.alpha * math.sqrt(f @ s.Ai[a] @ f))
    def update(s, x, a, y):
        f = phi(x)
        if s.g < 1:  # discounted: rebuild from A (rare dims keep the ridge)
            Am = np.linalg.inv(s.Ai[a]) * s.g + (1 - s.g) * np.eye(D) + np.outer(f, f); s.Ai[a] = np.linalg.inv(Am); s.b[a] = s.b[a] * s.g + y * f
        else:
            Af = s.Ai[a] @ f; s.Ai[a] -= np.outer(Af, Af) / (1 + f @ Af); s.b[a] += y * f

def bucket(x): return (x[0] > .5) * 1 + (x[1] > .5) * 2 + (x[2] > .5) * 4 + (x[4] > .5) * 8 + (x[6] > .5) * 16

class BetaTS(Static):
    def __init__(s, r, gamma=.98): s.r, s.g, s.ab = r, gamma, np.ones((32, 4, 2))
    def sample(s, x, a): return s.r.beta(*s.ab[bucket(x), a])
    def choose(s, x, ok): return max(ok, key=lambda a: s.sample(x, a))
    def update(s, x, a, y):
        c = s.ab[bucket(x), a]; c[:] = 1 + s.g * (c - 1); c[1 - y] += 1

class LinTS(Static):
    def __init__(s, r, v=.4, gamma=1.0): s.r, s.v, s.g, s.A, s.b = r, v, gamma, [np.eye(D) for _ in A], np.zeros((4, D))
    def sample(s, x, a):
        Ai = np.linalg.inv(s.A[a]); return s.r.multivariate_normal(Ai @ s.b[a], s.v ** 2 * Ai) @ phi(x)
    def choose(s, x, ok): return max(ok, key=lambda a: s.sample(x, a))
    def update(s, x, a, y):
        f = phi(x); s.A[a] = s.g * s.A[a] + (1 - s.g) * np.eye(D) + np.outer(f, f); s.b[a] = s.g * s.b[a] + y * f

class LaplaceTS(Static):
    """Bayesian logistic regression per arm, online Laplace (one Newton step per outcome, Chapelle & Li 2011), forgetting gamma."""
    def __init__(s, r, gamma=.99, ts=True, q0=1.0, ucb=0.0): s.r, s.g, s.ts, s.q0, s.ucb, s.m, s.P = r, gamma, ts, q0, ucb, np.zeros((4, D)), [np.eye(D) * q0 for _ in A]
    def sample(s, x, a):
        f = phi(x)
        if not s.ts and not s.ucb: return s.m[a] @ f
        cov = np.linalg.inv(s.P[a]); return s.m[a] @ f + (s.ucb if s.ucb else s.r.normal()) * math.sqrt(f @ cov @ f)  # sample the logit along f (cheap)
    def choose(s, x, ok): return max(ok, key=lambda a: s.sample(x, a))
    def update(s, x, a, y):
        f = phi(x); s.P[a] = s.g * s.P[a] + (1 - s.g) * s.q0 * np.eye(D)
        p = 1 / (1 + math.exp(-s.m[a] @ f)); s.P[a] += p * (1 - p) * np.outer(f, f)
        s.m[a] += np.linalg.solve(s.P[a], (y - p) * f)

class QLearn(Static):
    """Tabular over (bucket, attempt, last failed arm); gamma 1 within the 2-attempt hunt; SARSA when sarsa=True."""
    def __init__(s, r, eps=.1, lr=.15, sarsa=False): s.r, s.eps, s.lr, s.sarsa, s.Q, s.prev, s.last = r, eps, lr, sarsa, {}, None, -1
    def st(s, x): return (bucket(x), int(x[3] > 0), s.last)
    def q(s, k, a): return s.Q.get((k, a), .5)
    def choose(s, x, ok):
        k = s.st(x); a = ok[s.r.integers(len(ok))] if s.r.uniform() < s.eps else max(ok, key=lambda b: s.q(k, b))
        if s.prev is not None:  # previous attempt failed: bootstrap from this state
            pk, pa, ok0 = s.prev; nxt = s.q(k, a) if s.sarsa else max(s.q(k, b) for b in ok)
            s.Q[(pk, pa)] = s.q(pk, pa) + s.lr * (nxt - s.q(pk, pa))
        s.cur = (k, a); return a
    def update(s, x, a, y):
        k = s.cur[0]
        if y or x[3] > 0: s.Q[(k, a)] = s.q(k, a) + s.lr * (y - s.q(k, a)); s.prev = None
        else: s.prev, s.last = (k, a, None), a
    def episode(s): s.prev, s.last = None, -1

class Moa(Static):
    """MoaCost proxy: river ARF(5 trees) on (action, x) -> worked, composed like Territory: prior x factor, factor in .5..1.5."""
    def __init__(s, r, k=20):
        from river.forest import ARFClassifier
        s.f, s.k, s.seen, s.good, s.bk = ARFClassifier(n_models=5, seed=int(r.integers(1 << 30))), k, np.zeros(4), np.zeros(4), {}
    def row(s, x, a): return {**{f"x{i}": float(v) for i, v in enumerate(x)}, **{f"a{j}": float(j == a) for j in range(4)}}
    def factor(s, x, a):
        n = s.seen[a]
        if n == 0: return 1
        w = n / (n + s.k); pr = s.f.predict_proba_one(s.row(x, a)); raw = pr.get(1, s.good[a] / n) if pr else s.good[a] / n
        g = (s.good.sum() + 1) / (s.seen.sum() + 2); b = s.bk.get(bucket(x) % 8, [0, 0]); usual = (b[1] + s.k * g) / (b[0] + s.k)
        return min(1.5, max(.5, 1 + w * (raw - usual)))
    def score(s, x, a): return prior(a, x) * s.factor(x, a)
    def update(s, x, a, y):
        s.f.learn_one(s.row(x, a), y); s.seen[a] += 1; s.good[a] += y; b = s.bk.setdefault(bucket(x) % 8, [0, 0]); b[0] += 1; b[1] += y

class ViaFactor(Static):
    """Any sampling learner behind MoaCost's interface: score = prior x clamp(sample / mean sample, lo, hi)."""
    def __init__(s, r, inner, lo=.5, hi=1.5): s.i, s.lo, s.hi = inner, lo, hi
    def p(s, x, a):
        v = s.i.sample(x, a); return 1 / (1 + math.exp(-v)) if isinstance(s.i, LaplaceTS) else v
    def choose(s, x, ok):
        ps = {a: s.p(x, a) for a in range(4)}; usual = sum(ps.values()) / 4 + 1e-6
        return max(ok, key=lambda a: prior(a, x) * min(s.hi, max(s.lo, ps[a] / usual)))
    def update(s, x, a, y): s.i.update(x, a, y)

L = {
    "static": Static, "eps": EpsGreedy, "linucb": LinUCB, "linucb_d": lambda r: LinUCB(r, gamma=.99),
    "betats": BetaTS, "lints": LinTS, "lints_d": lambda r: LinTS(r, gamma=.99), "laplace": LaplaceTS,
    "laplace_nf": lambda r: LaplaceTS(r, gamma=1.0), "laplace_greedy": lambda r: LaplaceTS(r, ts=False),
    "laplace_ucb": lambda r: LaplaceTS(r, ts=False, ucb=.5), "laplace_g_f15": lambda r: ViaFactor(r, LaplaceTS(r, ts=False)),
    "laplace_ucb_f15": lambda r: ViaFactor(r, LaplaceTS(r, ts=False, ucb=.5)), "laplace_g98": lambda r: LaplaceTS(r, ts=False, gamma=.98),
    "qlearn": QLearn, "sarsa": lambda r: QLearn(r, sarsa=True), "moa": Moa,
    "laplace_f15": lambda r: ViaFactor(r, LaplaceTS(r)), "laplace_f4": lambda r: ViaFactor(r, LaplaceTS(r), .25, 4),
    "betats_f15": lambda r: ViaFactor(r, BetaTS(r)), "betats_f4": lambda r: ViaFactor(r, BetaTS(r), .25, 4),
}

def run(args):
    name, seed, split, n = args
    sty = styles(7 if split == "train" else 99)
    w, r = World(seed, sty), np.random.default_rng(seed + 1000)
    lr = L[name](r); succ, regret, cost = np.zeros(n), np.zeros(n), 0.0
    for t in range(n):
        w.t = t; lr.episode(); x = w.context(); ok = list(range(4))
        for att in range(2):
            t0 = time.perf_counter(); a = lr.choose(x, ok); cost += time.perf_counter() - t0
            y, p = w.act(x, a); regret[t] += max(p[b] for b in ok) - p[a]
            t0 = time.perf_counter(); lr.update(x, a, y); cost += time.perf_counter() - t0
            if y: succ[t] = 1; break
            ok = [b for b in ok if b != a]; x = x.copy(); x[3] = 1; x[1] = min(1, x[1] + .15)
    return name, split, seed, succ, regret, cost / n * 1e6

def summary(rows, n):
    import collections
    g = collections.defaultdict(list)
    for name, split, seed, s, rg, c in rows: g[(name, split)].append((s, rg, c))
    sw = [k for k in range(SWITCH, n, SWITCH)]
    print(f"{'learner':16}{'split':6}{'succ@50':>8}{'@200':>7}{'@1000':>7}{'last200':>8}{'regret':>8}{'+-se':>6}{'swReg50':>8}{'us/enc':>8}")
    for (name, split), v in sorted(g.items(), key=lambda kv: (kv[0][1], -np.mean([x[0][-200:].mean() for x in kv[1]]))):
        S = np.array([x[0] for x in v]); R = np.array([x[1] for x in v])
        at = lambda k: S[:, :min(k, n)].mean()
        post = np.mean([R[:, k:k + 50].sum(1).mean() for k in sw]) if sw else float("nan")
        print(f"{name:16}{split:6}{at(50):8.3f}{at(200):7.3f}{at(1000):7.3f}{S[:, -200:].mean():8.3f}{R.sum(1).mean():8.1f}{R.sum(1).std() / math.sqrt(len(R)):6.1f}{post:8.1f}{np.mean([x[2] for x in v]):8.0f}")

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else list(L)
    jobs = [(nm, sd, sp, n) for nm in names for sp in ("train", "test") for sd in range(seeds)]
    with Pool() as p: rows = p.map(run, jobs, chunksize=1)
    summary(rows, n)
