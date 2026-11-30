package lastnative.arena;

import com.google.gson.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.Semaphore;

/**
 * Self-improving player brain. Rows (state bin, action, good/bad) are logged by Player; every `retrainEvery` rounds the table is rebuilt:
 * catboost = tools/train/train_player.py fits a CatBoostClassifier on all rows and writes P(good | state, action) for every state bin
 * (JSON feature->score table that Java reads at the next round start); java = smoothed tabular mean with a coarse-state backoff.
 */
final class Learn {
    static final String[] ACT = {"fight", "retreat", "sprint", "block", "eat"};
    /** hp, nearest dist, crowd, stamina, cooldown, recent damage, foods, dark, kills: bins per feature. */
    static final int[] RADIX = {3, 3, 3, 3, 3, 3, 3, 2, 3};
    static final int NS = Arrays.stream(RADIX).reduce(1, (a, b) -> a * b);
    static final Semaphore PY = new Semaphore(2);

    final String mode;
    final Path dir;
    private int[] st = new int[1 << 12]; private byte[] ac = new byte[1 << 12], ys = new byte[1 << 12];
    int n, version;
    float[][] table;
    boolean fallback;
    /** Frozen: Player acts greedily and logs nothing. */
    boolean frozen;

    Learn(String mode, Path dir) { this.mode = mode; this.dir = dir; }

    /** Deep copy of the learned state (rows, table, version); restore() puts it back. */
    record Snap(int[] st, byte[] ac, byte[] ys, int n, int version, float[][] table, boolean fallback) {}
    Snap snapshot() { float[][] t = null; if (table != null) { t = new float[table.length][]; for (int i = 0; i < t.length; i++) t[i] = table[i].clone(); } return new Snap(st.clone(), ac.clone(), ys.clone(), n, version, t, fallback); }
    void restore(Snap s) { st = s.st().clone(); ac = s.ac().clone(); ys = s.ys().clone(); n = s.n(); version = s.version(); fallback = s.fallback(); table = null; if (s.table() != null) { table = new float[s.table().length][]; for (int i = 0; i < table.length; i++) table[i] = s.table()[i].clone(); } }

    static int[] decode(int s) { int[] b = new int[RADIX.length]; for (int i = RADIX.length - 1; i >= 0; i--) { b[i] = s % RADIX[i]; s /= RADIX[i]; } return b; }

    void log(int state, int act, boolean good) {
        if (frozen) return;
        if (n == st.length) { st = Arrays.copyOf(st, n * 2); ac = Arrays.copyOf(ac, n * 2); ys = Arrays.copyOf(ys, n * 2); }
        st[n] = state; ac[n] = (byte) act; ys[n++] = (byte) (good ? 1 : 0);
    }

    /** Argmax of the table, or -1 while there is no model. */
    int best(int state) {
        if (table == null) return -1;
        int b = 0;
        for (int a = 1; a < ACT.length; a++) if (table[state][a] > table[state][b]) b = a;
        return b;
    }

    void retrain() {
        if (mode.equals("catboost") && !fallback) try { catboost(); return; } catch (Exception e) { fallback = true; System.err.println("catboost retrain failed, using java learner: " + e); }
        tabular();
    }

    private void tabular() {
        double[][] g = new double[NS][ACT.length], c = new double[NS][ACT.length], cg = new double[9 * ACT.length][1], cc = new double[9 * ACT.length][1];
        double[] ag = new double[ACT.length], ac2 = new double[ACT.length];
        for (int i = 0; i < n; i++) {
            int[] b = decode(st[i]); int co = (b[1] * 3 + b[2]);
            g[st[i]][ac[i]] += ys[i]; c[st[i]][ac[i]]++;
            cg[co * ACT.length + ac[i]][0] += ys[i]; cc[co * ACT.length + ac[i]][0]++;
            ag[ac[i]] += ys[i]; ac2[ac[i]]++;
        }
        table = new float[NS][ACT.length];
        for (int s = 0; s < NS; s++) {
            int[] b = decode(s); int co = b[1] * 3 + b[2];
            for (int a = 0; a < ACT.length; a++) {
                double glob = (ag[a] + 1) / (ac2[a] + 2);
                double coarse = (cg[co * ACT.length + a][0] + 4 * glob) / (cc[co * ACT.length + a][0] + 4);
                table[s][a] = (float) ((g[s][a] + 4 * coarse) / (c[s][a] + 4));
            }
        }
        version++;
    }

    private void catboost() throws Exception {
        Files.createDirectories(dir);
        Path in = dir.resolve("rows.csv"), out = dir.resolve("model.json");
        StringBuilder b = new StringBuilder("f0,f1,f2,f3,f4,f5,f6,f7,f8,a,y\n");
        for (int i = Math.max(0, n - 80000); i < n; i++) { for (int v : decode(st[i])) b.append(v).append(','); b.append(ACT[ac[i]]).append(',').append(ys[i]).append('\n'); }
        Files.writeString(in, b);
        String py = System.getProperty("arena.python", "python");
        PY.acquire();
        try {
            var p = new ProcessBuilder(py, Path.of("tools/train/train_player.py").toAbsolutePath().toString(), in.toString(), out.toString()).redirectErrorStream(true).start();
            String log = new String(p.getInputStream().readAllBytes());
            if (p.waitFor() != 0) throw new IllegalStateException(log);
        } finally { PY.release(); }
        float[][] t = new float[NS][];
        var arr = JsonParser.parseString(Files.readString(out)).getAsJsonObject().getAsJsonArray("table");
        for (int s = 0; s < NS; s++) { t[s] = new float[ACT.length]; for (int a = 0; a < ACT.length; a++) t[s][a] = arr.get(s).getAsJsonArray().get(a).getAsFloat(); }
        table = t; version++;
    }
}
