package lastnative.learn;

import com.google.gson.*;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;

/**
 * Online Bayesian logistic regression per action (Laplace approximation, one Newton step per outcome, Chapelle and Li 2011) with
 * forgetting, so the estimate follows a player who changes style. Greedy posterior mean: the best of the online learners in
 * tools/learn/bandit_env.py (docs/echoes-experiments.md, "Online learners").
 * <p>factor = p(action) / mean p over all actions, clamped to lo..hi: exactly 1 with no data, so it drops in where MoaCost.factor was.
 * <p>Journal: the rows MoaCost writes (JSON v2, or the older "action,0|1,x..."), so both learners can share one file. The last
 * REPLAY rows are replayed on open; a file over twice that is cut to its tail. log may be null: learn in memory only.
 */
public final class BayesLogit implements Advisor {
    static final int REPLAY = 5000;
    private static final ExecutorService WRITER = Executors.newSingleThreadExecutor(r -> { Thread t = new Thread(r, "bayes-journal"); t.setDaemon(true); return t; });

    /** Forgetting per outcome of the same action, prior precision, factor clamp. */
    public final double gamma, prior;
    public double lo = .5, hi = 1.5;
    private final List<String> actions;
    private final int d;
    private final double[][] m;
    private final double[][][] P;
    private final int[] n;
    private final Path log;
    private long seq;

    public BayesLogit(Path log, List<String> actions, int features) { this(log, actions, features, .99, 1); }

    public BayesLogit(Path log, List<String> actions, int features, double gamma, double prior) {
        this.log = log; this.actions = List.copyOf(actions); this.d = features + 1; this.gamma = gamma; this.prior = prior;
        m = new double[actions.size()][d]; P = new double[actions.size()][d][d]; n = new int[actions.size()];
        for (double[][] p : P) for (int i = 0; i < d; i++) p[i][i] = prior;
        replay();
    }

    /** Waits until every queued journal write is on disk. */
    public static void flush() {
        try { WRITER.submit(() -> {}).get(); } catch (Exception e) { throw new IllegalStateException(e); }
    }

    /** Posterior-mean probability that the action works here; .5 for an unknown action or wrong width. */
    public synchronized double p(String action, double[] x) {
        int a = actions.indexOf(action);
        return a < 0 || x.length != d - 1 ? .5 : sig(dot(m[a], phi(x)));
    }

    @Override public synchronized double factor(String action, double[] x) {
        int a = actions.indexOf(action);
        if (a < 0 || x.length != d - 1) return 1;
        double[] f = phi(x);
        double usual = 0;
        for (double[] w : m) usual += sig(dot(w, f));
        return Math.max(lo, Math.min(hi, sig(dot(m[a], f)) * actions.size() / usual));
    }

    @Override public synchronized void learn(String action, double[] x, boolean worked) {
        int a = actions.indexOf(action);
        if (a < 0 || x.length != d - 1) return;
        update(a, phi(x), worked ? 1 : 0);
        if (log != null) append(row(action, x, worked));
    }

    public synchronized int outcomes() { return Arrays.stream(n).sum(); }

    private void update(int a, double[] f, int y) {
        double[][] p = P[a];
        for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) p[i][j] = gamma * p[i][j] + (i == j ? (1 - gamma) * prior : 0);
        double q = sig(dot(m[a], f)), w = q * (1 - q);
        for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) p[i][j] += w * f[i] * f[j];
        double[] g = new double[d];
        for (int i = 0; i < d; i++) g[i] = (y - q) * f[i];
        double[] step = solve(p, g);
        for (int i = 0; i < d; i++) m[a][i] += step[i];
        n[a]++;
    }

    private double[] phi(double[] x) {
        double[] f = new double[d];
        f[0] = 1;
        for (int i = 0; i < x.length; i++) f[i + 1] = Double.isFinite(x[i]) ? x[i] : 0; // unknown = no evidence
        return f;
    }

    private static double sig(double z) { return 1 / (1 + Math.exp(-z)); }
    private static double dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }

    /** Gaussian elimination with partial pivoting on a copy (P is symmetric positive definite, d <= ~20). */
    static double[] solve(double[][] A, double[] b) {
        int k = b.length;
        double[][] M = new double[k][];
        for (int i = 0; i < k; i++) { M[i] = Arrays.copyOf(A[i], k + 1); M[i][k] = b[i]; }
        for (int c = 0; c < k; c++) {
            int piv = c;
            for (int r = c + 1; r < k; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
            double[] t = M[c]; M[c] = M[piv]; M[piv] = t;
            for (int r = c + 1; r < k; r++) { double s = M[r][c] / M[c][c]; for (int j = c; j <= k; j++) M[r][j] -= s * M[c][j]; }
        }
        double[] x = new double[k];
        for (int r = k - 1; r >= 0; r--) { double s = M[r][k]; for (int j = r + 1; j < k; j++) s -= M[r][j] * x[j]; x[r] = s / M[r][r]; }
        return x;
    }

    private String row(String action, double[] x, boolean worked) {
        JsonObject j = new JsonObject();
        j.addProperty("v", 2); j.addProperty("seq", ++seq); j.addProperty("id", 0); j.addProperty("tick", 0); j.addProperty("kind", action);
        JsonArray v = new JsonArray();
        for (double e : x) v.add(Double.isFinite(e) ? new JsonPrimitive(e) : JsonNull.INSTANCE);
        j.add("x", v);
        j.addProperty("result", worked ? "SUCCESS" : "FAILURE"); j.addProperty("out", 0);
        return j.toString();
    }

    private void append(String line) {
        WRITER.execute(() -> {
            try {
                if (log.getParent() != null) Files.createDirectories(log.getParent());
                Files.writeString(log, line + "\n", StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            } catch (IOException e) { warn("journal write failed", e); }
        });
    }

    private void replay() {
        if (log == null || !Files.isRegularFile(log)) return;
        flush();
        List<String> all;
        try { all = Files.readAllLines(log, StandardCharsets.ISO_8859_1); } catch (IOException e) { warn("journal unreadable", e); return; }
        List<String> tail = all.subList(Math.max(0, all.size() - REPLAY), all.size());
        for (String line : tail) parse(line);
        if (all.size() > 2 * REPLAY) {
            try { Files.write(log, tail, StandardCharsets.ISO_8859_1); } catch (IOException e) { warn("journal trim failed", e); }
        }
    }

    /** Learns one journal row; anything unreadable, untrained (censored, cancelled, deaths) or of another width is skipped. */
    private void parse(String line) {
        try {
            String kind; boolean worked; double[] x = new double[d - 1];
            if (line.startsWith("{")) {
                JsonObject j = JsonParser.parseString(line).getAsJsonObject();
                if (j.has("seq")) seq = Math.max(seq, j.get("seq").getAsLong());
                if (!j.has("kind") || !j.has("result")) return;
                String r = j.get("result").getAsString();
                if (!r.equals("SUCCESS") && !r.equals("FAILURE")) return;
                JsonArray v = j.getAsJsonArray("x");
                if (v.size() > x.length) return;
                Arrays.fill(x, Double.NaN);
                for (int i = 0; i < v.size(); i++) if (!v.get(i).isJsonNull()) x[i] = v.get(i).getAsDouble();
                kind = j.get("kind").getAsString(); worked = r.equals("SUCCESS");
            } else {
                String[] part = line.split(",");
                if (part.length < 2 || part.length > x.length + 2 || !part[1].matches("[01]")) return;
                Arrays.fill(x, Double.NaN);
                for (int i = 2; i < part.length; i++) x[i - 2] = Double.parseDouble(part[i]);
                kind = part[0]; worked = part[1].equals("1");
            }
            int a = actions.indexOf(kind);
            if (a >= 0) update(a, phi(x), worked ? 1 : 0);
        } catch (RuntimeException e) { /* bad row: skipped */ }
    }

    private static void warn(String what, Exception e) { System.getLogger(BayesLogit.class.getName()).log(System.Logger.Level.WARNING, what, e); }
}
