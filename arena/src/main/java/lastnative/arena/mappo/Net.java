package lastnative.arena.mappo;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import lastnative.goap.HuntBrain;
import lastnative.goap.HuntSchema;

/**
 * The MAPPO actor: one small MLP scores each candidate action (tanh hidden layers, one logit out), a softmax over the offered candidates picks.
 * Same forward pass and input transform as tools/mappo/net.py; a parity test (MappoNetTest) keeps them equal.
 * Weights file: {"layers":[{"w":[[out x in]],"b":[out]}, ...]}.
 */
public final class Net {
    /** Shared observation width (MappoGlue.obs), critic state width (MappoGlue.critic, training only), candidate feature width, action kinds. */
    public static final int SN = 37, CN = 48, KINDS = HuntBrain.KINDS.size();
    public static final int XN = HuntSchema.NAMES.size();
    /** Actor input: t(S), t(x), NaN flags of x, kind one-hot. */
    public static final int IN = SN + 2 * XN + KINDS;

    private final double[][][] w; // layer, out, in
    private final double[][] b;

    private Net(double[][][] w, double[][] b) { this.w = w; this.b = b; }

    /** Signed log compression (NaN = 0): one fixed scale-free transform for every input, no learned statistics. */
    public static double t(double v) { return Double.isNaN(v) ? 0 : Math.signum(v) * Math.log1p(Math.abs(v)); }

    /** Values go through float32 first: the experience files and the trainer hold float32. */
    public static double f(double v) { return (float) v; }

    public static double[] input(double[] s, double[] x, int kind) {
        double[] in = new double[IN];
        int k = 0;
        for (double v : s) in[k++] = t(f(v));
        for (double v : x) in[k++] = t(f(v));
        for (double v : x) in[k++] = Double.isNaN(v) ? 1 : 0;
        in[k + kind] = 1;
        return in;
    }

    public static Net load(Path file) throws IOException {
        JsonArray ls = JsonParser.parseString(Files.readString(file)).getAsJsonObject().getAsJsonArray("layers");
        double[][][] w = new double[ls.size()][][]; double[][] b = new double[ls.size()][];
        for (int l = 0; l < w.length; l++) {
            JsonObject o = ls.get(l).getAsJsonObject();
            JsonArray rows = o.getAsJsonArray("w");
            w[l] = new double[rows.size()][];
            for (int i = 0; i < rows.size(); i++) w[l][i] = row(rows.get(i).getAsJsonArray());
            b[l] = row(o.getAsJsonArray("b"));
        }
        if (w[0][0].length != IN) throw new IllegalStateException("mappo weights expect " + w[0][0].length + " inputs, code builds " + IN + " (schema changed?)");
        return new Net(w, b);
    }

    private static double[] row(JsonArray a) { double[] r = new double[a.size()]; for (int i = 0; i < r.length; i++) r[i] = a.get(i).getAsDouble(); return r; }

    public double logit(double[] in) {
        double[] h = in;
        for (int l = 0; l < w.length; l++) {
            double[] o = new double[w[l].length];
            for (int i = 0; i < o.length; i++) {
                double s = b[l][i];
                double[] r = w[l][i];
                for (int j = 0; j < r.length; j++) s += r[j] * h[j];
                o[i] = l < w.length - 1 ? Math.tanh(s) : s;
            }
            h = o;
        }
        return h[0];
    }

    /** Softmax over the candidates' logits. */
    public double[] probs(double[] s, double[][] x, int[] kinds) {
        double[] z = new double[x.length];
        double m = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < z.length; i++) { z[i] = logit(input(s, x[i], kinds[i])); m = Math.max(m, z[i]); }
        double sum = 0;
        for (int i = 0; i < z.length; i++) { z[i] = Math.exp(z[i] - m); sum += z[i]; }
        for (int i = 0; i < z.length; i++) z[i] /= sum;
        return z;
    }
}
