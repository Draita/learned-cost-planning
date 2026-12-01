package lastnative.learn;

import com.google.gson.*;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import lastnative.goap.HuntModel;
import lastnative.goap.HuntSchema;
import lastnative.goap.MoaCost;

/**
 * The hunter's advice when -Decho.advisor=catboost: a CatBoost model (long-term brain, trained offline on all Arena data, tools/train/train_echo_catboost.py)
 * plus a small live correction per action that adapts to this player.
 * <p>p(action, x) = sigmoid(logit(pBase) + w[action] . phi(x)), phi = bias and a few situation features; w starts at 0 (prior mean), so with no data the advice
 * is the model's. w is learnt by one Newton step per outcome (Bayesian logistic regression on the residual, as BayesLogit but with logit(pBase) as offset)
 * with forgetting gamma per outcome of the same action.
 * <p>factor = p(action) / mean p over all actions at the same x, clamped lo..hi, like BayesLogit and MoaCost.
 * <p>Journal (optional): the MoaCost row format {kind, x, result}; the last REPLAY rows are replayed on open, a file over twice that is cut. The model is not stored in it,
 * so a newer model simply replays the same outcomes against its own base.
 */
public final class HuntAdvice implements Advisor {
    public static final String PROPERTY = "echo.advisor";
    public static final String MODEL_FILE = "echo-hunt-catboost.json", JOURNAL = "echo-hunt-corr.csv";
    static final int REPLAY = 2000;
    /** Correction inputs: HuntSchema column indexes (dist/60 with unseen = 1, the rest as is, NaN = 0). */
    static final int[] PHI = {0, 3, 4, 5, 8, 9, 10};
    private static final ExecutorService WRITER = Executors.newSingleThreadExecutor(r -> { Thread t = new Thread(r, "hunt-advice-journal"); t.setDaemon(true); return t; });

    static { Runtime.getRuntime().addShutdownHook(new Thread(HuntAdvice::flush)); }

    public double gamma = .99, prior = 2, lo = lastnative.goap.MoaCost.LO, hi = lastnative.goap.MoaCost.HI;
    private final HuntModel model;
    private final List<String> actions;
    private final int width, d;
    /** Correction inputs of a schema vector (bias first); the hunter's is phi(double[]), another schema passes its own. */
    private final java.util.function.Function<double[], double[]> phiFn;
    private final double[][] w;
    private final double[][][] P;
    private final int[] n;
    private final Path log;
    private final Map<Key, double[]> base = new LinkedHashMap<>(256, .75f, true) {
        @Override protected boolean removeEldestEntry(Map.Entry<Key, double[]> e) { return size() > 256; }
    };

    private record Key(double[] x) {
        @Override public boolean equals(Object o) { return o instanceof Key k && Arrays.equals(x, k.x); }
        @Override public int hashCode() { return Arrays.hashCode(x); }
    }

    public HuntAdvice(HuntModel model, Path log) { this(model, log, HuntSchema.ACTIONS, HuntSchema.NAMES.size(), HuntAdvice::phi, PHI.length + 1); }

    /** The same advice over another schema (the Arena player's): its action list, vector width and correction inputs (phiFn returns phiLen values, bias first). */
    public HuntAdvice(HuntModel model, Path log, List<String> actions, int width, java.util.function.Function<double[], double[]> phiFn, int phiLen) {
        if (!model.isSchema()) throw new IllegalArgumentException("not a schema model");
        this.actions = actions; this.width = width; this.phiFn = phiFn; this.d = phiLen;
        n = new int[actions.size()]; w = new double[actions.size()][d]; P = new double[actions.size()][d][d];
        this.model = model; this.log = log;
        for (double[][] p : P) for (int i = 0; i < d; i++) p[i][i] = prior;
        replay();
    }

    /** true when -Decho.advisor=catboost (or env ECHO_ADVISOR); default "moa" keeps the MoaCost behaviour. */
    public static boolean enabled() { return "catboost".equalsIgnoreCase(System.getProperty(PROPERTY, System.getenv("ECHO_ADVISOR"))); }

    /**
     * Makes hunter advise through the model when the mode is on and modelFile exists and loads; otherwise leaves it on MoaCost.
     * A missing or unusable model is exactly the old behaviour. Returns the advice or null.
     */
    public static HuntAdvice attach(MoaCost hunter, Path modelFile, Path journal) {
        if (!enabled() || modelFile == null || !Files.isRegularFile(modelFile)) return null;
        try { return attach(hunter, Files.readString(modelFile), journal); }
        catch (IOException e) { return unusable(modelFile.toString(), e); }
    }

    /** Same with the model's JSON text (the mod reads it from the jar); null/blank = no model. */
    public static HuntAdvice attach(MoaCost hunter, String modelJson, Path journal) {
        if (!enabled() || modelJson == null || modelJson.isBlank()) return null;
        try {
            HuntAdvice a = new HuntAdvice(HuntModel.parse(modelJson), journal);
            hunter.advice = a;
            return a;
        } catch (RuntimeException e) { return unusable("model json", e); }
    }

    private static HuntAdvice unusable(String what, Exception e) {
        System.getLogger(HuntAdvice.class.getName()).log(System.Logger.Level.WARNING, "hunt model unusable, staying on MoaCost: " + what, e);
        return null;
    }

    public static void flush() {
        try { WRITER.submit(() -> {}).get(); } catch (Exception e) { throw new IllegalStateException(e); }
    }

    /** The model alone (no correction). */
    public double base(String action, double[] x) { return model.p(action, x); }

    /** Model plus correction. */
    @Override public synchronized double p(String action, double[] x) {
        int a = actions.indexOf(action);
        if (a < 0) return .5;
        double[] v = fit(x);
        return sig(logit(baseAll(v)[a]) + dot(w[a], phiFn.apply(v)));
    }

    @Override public synchronized double factor(String action, double[] x) {
        int a = actions.indexOf(action);
        if (a < 0) return 1;
        double[] v = fit(x), f = phiFn.apply(v), b = baseAll(v);
        double usual = 0, mine = 0;
        for (int k = 0; k < b.length; k++) { double q = sig(logit(b[k]) + dot(w[k], f)); usual += q; if (k == a) mine = q; }
        return Math.max(lo, Math.min(hi, mine * b.length / usual));
    }

    private List<Map.Entry<String, double[]>> poolSeen;
    private double poolUsual;

    /** Each action at its own vector: usual = mean over the pool of p(kind, x_kind) (one pool = one planner think: its mean is worked out once). */
    @Override public synchronized double factor(String action, double[] x, List<Map.Entry<String, double[]>> pool) {
        int a = actions.indexOf(action);
        if (a < 0) return 1;
        if (pool != poolSeen) {
            double sum = 0; int m = 0;
            for (var e : pool) { if (actions.indexOf(e.getKey()) >= 0) { sum += p(e.getKey(), e.getValue()); m++; } }
            poolUsual = m == 0 ? .5 : sum / m; poolSeen = pool;
        }
        return Math.max(lo, Math.min(hi, p(action, x) / Math.max(1e-6, poolUsual)));
    }

    @Override public synchronized void learn(String action, double[] x, boolean worked) {
        int a = actions.indexOf(action);
        if (a < 0) return;
        update(a, fit(x), worked ? 1 : 0);
        if (log != null) append(row(action, x, worked));
    }

    public synchronized int outcomes() { return Arrays.stream(n).sum(); }

    /** The learnt offset weights of action (bias first), for tests and logs. */
    public synchronized double[] weights(String action) { return w[actions.indexOf(action)].clone(); }

    private double[] baseAll(double[] v) {
        return base.computeIfAbsent(new Key(v.clone()), k -> {
            double[] b = model.rawAll(v);
            for (int i = 0; i < b.length; i++) b[i] = Math.max(1e-6, Math.min(1 - 1e-6, sig(b[i])));
            return b;
        });
    }

    private void update(int a, double[] v, int y) {
        double[] f = phiFn.apply(v);
        double o = logit(baseAll(v)[a]);
        double[][] p = P[a];
        for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) p[i][j] = gamma * p[i][j] + (i == j ? (1 - gamma) * prior : 0);
        double q = sig(o + dot(w[a], f)), h = q * (1 - q);
        for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) p[i][j] += h * f[i] * f[j];
        double[] g = new double[d];
        for (int i = 0; i < d; i++) g[i] = (y - q) * f[i];
        double[] step = BayesLogit.solve(p, g);
        for (int i = 0; i < d; i++) w[a][i] += step[i];
        n[a]++;
    }

    private double[] fit(double[] x) {
        if (x.length != width) throw new IllegalArgumentException("expected " + width + " features, got " + x.length);
        return x;
    }

    private static double[] phi(double[] v) {
        double[] f = new double[PHI.length + 1];
        f[0] = 1;
        for (int i = 0; i < PHI.length; i++) {
            double e = v[PHI[i]];
            f[i + 1] = PHI[i] == 0 ? (Double.isNaN(e) || e >= 99 ? 1 : Math.min(e, 60) / 60) : Double.isFinite(e) ? e : 0;
        }
        return f;
    }

    private static double sig(double z) { return 1 / (1 + Math.exp(-z)); }
    private static double logit(double p) { return Math.log(p / (1 - p)); }
    private static double dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }

    private String row(String action, double[] x, boolean worked) { return lastnative.agent.AgentBrain.row(2, action, x, worked).toString(); }

    private void append(String line) {
        WRITER.execute(() -> {
            try {
                if (log.getParent() != null) Files.createDirectories(log.getParent());
                Files.writeString(log, line + "\n", StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            } catch (IOException e) { System.getLogger(HuntAdvice.class.getName()).log(System.Logger.Level.WARNING, "correction journal write failed", e); }
        });
    }

    private void replay() {
        if (log == null || !Files.isRegularFile(log)) return;
        flush();
        List<String> all;
        try { all = Files.readAllLines(log, StandardCharsets.ISO_8859_1); } catch (IOException e) { return; }
        List<String> tail = all.subList(Math.max(0, all.size() - REPLAY), all.size());
        for (String line : tail) {
            try {
                JsonObject j = JsonParser.parseString(line).getAsJsonObject();
                String r = j.get("result").getAsString();
                int a = actions.indexOf(j.get("kind").getAsString());
                if (a < 0 || !(r.equals("SUCCESS") || r.equals("FAILURE"))) continue;
                JsonArray v = j.getAsJsonArray("x");
                double[] x = new double[v.size()];
                for (int i = 0; i < x.length; i++) x[i] = v.get(i).isJsonNull() ? Double.NaN : v.get(i).getAsDouble();
                update(a, fit(x), r.equals("SUCCESS") ? 1 : 0);
            } catch (RuntimeException e) { /* bad row: skipped */ }
        }
        if (all.size() > 2 * REPLAY) try { Files.write(log, tail, StandardCharsets.ISO_8859_1); } catch (IOException e) { /* keep the long file */ }
    }
}
