package lastnative.learn;

import static org.junit.jupiter.api.Assertions.*;

import lastnative.echo.Territory;
import lastnative.goap.MoaCost;
import java.lang.reflect.Method;
import java.util.*;
import java.util.function.Supplier;
import org.junit.jupiter.api.Test;

/**
 * A/B of the advisor behind Territory's hunt-strategy choice, with Territory's own rule: argmax min(1, prior x factor x .5^failures),
 * features (members, threat, health, failures, aggression). Hidden player style (a fresh one per seed = unseen), switching every
 * SWITCH encounters, and a player who counters strategies used often against him. A defeat is followed by one retry with the
 * failed strategy discounted (failures 2, near) and threat raised, as Territory does after recovery.
 */
class StrategyAbTest {
    static final List<String> S = Territory.STRATEGIES;
    static final int N = 1000, SWITCH = 250, SEEDS = 10;
    static final Method PRIOR;
    static {
        try { PRIOR = Territory.class.getDeclaredMethod("prior", String.class, double[].class); PRIOR.setAccessible(true); }
        catch (NoSuchMethodException e) { throw new IllegalStateException(e); }
    }
    static double prior(String g, double[] x) { try { return (double) PRIOR.invoke(null, g, x); } catch (Exception e) { throw new IllegalStateException(e); } }

    /** success, retry success after a defeat, regret, post-switch success (50 encounters), ns per decision+learn. */
    record Score(double success, double retry, double regret, double postSwitch, double ns) {}

    static double[][][] styles(Random r) {
        double[][] common = {{-1.2, 2.0, -.6, 0, -.3, .2}, {-.4, 0, -1.2, 0, -.3, .4}, {-.6, .6, 0, .9, -.3, 0}, {-.5, 0, -.5, -1.2, -.3, -.4}};
        double[][][] out = new double[3][4][6];
        for (double[][] w : out) {
            for (int a = 0; a < 4; a++) for (int j = 0; j < 6; j++) w[a][j] = common[a][j] + r.nextGaussian();
            double lo = -6, hi = 6;
            Random c = new Random(1);
            double[][] xs = new double[1000][];
            for (int i = 0; i < xs.length; i++) xs[i] = new double[] {c.nextDouble(), c.nextDouble(), c.nextDouble(), 0, .3 + .7 * c.nextDouble()};
            for (int it = 0; it < 30; it++) { // bias: the best strategy works 60% of the time on average
                double b = (lo + hi) / 2, best = 0;
                for (double[] x : xs) { double mx = 0; for (int a = 0; a < 4; a++) mx = Math.max(mx, sig(z(w[a], x) + b)); best += mx / xs.length; }
                if (best < .6) lo = b; else hi = b;
            }
            for (int a = 0; a < 4; a++) w[a][0] += (lo + hi) / 2;
        }
        return out;
    }

    static double sig(double v) { return 1 / (1 + Math.exp(-v)); }
    static double z(double[] w, double[] x) { double s = w[0]; for (int j = 0; j < 5; j++) s += w[j + 1] * x[j]; return s; }

    static Score run(Supplier<Advisor> make, long seed) {
        Random r = new Random(seed);
        double[][][] sty = styles(new Random(seed * 31 + 7));
        double[] use = new double[4];
        Advisor adv = make.get();
        int wins = 0, retries = 0, retryWins = 0, post = 0, postN = 0;
        double regret = 0;
        long ns = 0, decisions = 0;
        for (int t = 0; t < N; t++) {
            double[][] w = sty[(t / SWITCH) % sty.length];
            double[] base = {r.nextDouble(), r.nextDouble(), r.nextDouble(), 0, .3 + .7 * r.nextDouble()};
            int failed = -1;
            boolean won = false;
            for (int attempt = 0; attempt < 2 && !won; attempt++) {
                double[][] xs = new double[4][];
                double[] p = new double[4];
                long t0 = System.nanoTime();
                int g = -1;
                double bestScore = -1;
                for (int a = 0; a < 4; a++) {
                    xs[a] = base.clone();
                    if (attempt == 1) xs[a][1] = Math.min(1, base[1] + .15);
                    int f = a == failed ? 2 : 0;
                    xs[a][3] = Math.min(1, f / 3.0);
                    double score = Math.min(1, prior(S.get(a), xs[a]) * adv.factor(S.get(a), xs[a]) * Math.pow(.5, f));
                    if (score > bestScore) { bestScore = score; g = a; }
                }
                ns += System.nanoTime() - t0;
                for (int a = 0; a < 4; a++) p[a] = sig(z(w[a], xs[a]) - 2 * use[a]);
                regret += Arrays.stream(p).max().orElseThrow() - p[g];
                won = r.nextDouble() < p[g];
                for (int a = 0; a < 4; a++) use[a] *= .95;
                use[g] += .05;
                t0 = System.nanoTime();
                adv.learn(S.get(g), xs[g], won);
                ns += System.nanoTime() - t0;
                decisions++;
                if (attempt == 1) { retries++; if (won) retryWins++; }
                failed = g;
            }
            if (won) wins++;
            if (t >= SWITCH && t % SWITCH < 50) { postN++; if (won) post++; }
        }
        return new Score(wins / (double) N, retryWins / (double) retries, regret, post / (double) postN, ns / (double) decisions);
    }

    static Score mean(Supplier<Advisor> make) {
        double[] s = new double[5];
        for (long seed = 1; seed <= SEEDS; seed++) {
            Score x = run(make, seed);
            double[] v = {x.success(), x.retry(), x.regret(), x.postSwitch(), x.ns()};
            for (int i = 0; i < 5; i++) s[i] += v[i] / SEEDS;
        }
        return new Score(s[0], s[1], s[2], s[3], s[4]);
    }

    @Test void bayesLogitBeatsMoaCostOnStrategyChoice() {
        Map<String, Supplier<Advisor>> arms = new LinkedHashMap<>();
        arms.put("static prior", () -> new Advisor() { public double factor(String a, double[] x) { return 1; } public void learn(String a, double[] x, boolean w) {} });
        arms.put("MoaCost (ARF)", () -> Advisor.of(new MoaCost(null, S, Territory.FEATURES)));
        arms.put("BayesLogit", () -> new BayesLogit(null, S, Territory.FEATURES));
        arms.put("BayesLogit .25..4", () -> { var b = new BayesLogit(null, S, Territory.FEATURES); b.lo = .25; b.hi = 4; return b; });
        Map<String, Score> res = new LinkedHashMap<>();
        System.out.println("| advisor | hunt success | retry success after defeat | regret (sum, 1000 enc) | success 50 enc after style switch | us per decision |");
        System.out.println("|---|---|---|---|---|---|");
        arms.forEach((k, v) -> {
            Score s = mean(v);
            res.put(k, s);
            System.out.printf(Locale.ROOT, "| %s | %.3f | %.3f | %.1f | %.3f | %.1f |%n", k, s.success(), s.retry(), s.regret(), s.postSwitch(), s.ns() / 1000);
        });
        assertTrue(res.get("BayesLogit").regret() < res.get("MoaCost (ARF)").regret());
        assertTrue(res.get("BayesLogit").success() >= res.get("MoaCost (ARF)").success() - .01);
    }
}
