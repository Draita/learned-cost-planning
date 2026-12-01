package lastnative.goap;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Evaluates a CatBoost JSON model (oblivious trees, Logloss, float features only) over the hunt feature vector.
 * Feature order is NAMES and must match tools/train/train_hunt_catboost.py. Leaf index: split d sets bit d when x > border.
 */
public final class HuntModel {
    public static final List<String> NAMES = List.of("dist", "height", "seconds_since_seen", "stared", "hidden", "exposure",
        "spooked", "ambush", "above", "fleeing", "own_health", "action", "gait");
    /**
     * Action kinds in the order the "action" feature encodes them; new kinds go at the end. The action is categorical: besides the
     * NAMES columns a model may split on column NAMES.size() + i, which is 1 when the action is ACTIONS.get(i), else 0.
     */
    public static final List<String> ACTIONS = List.of("move/q", "move/w", "wait", "freeze", "attack", "chase", "ambush", "shadow", "move/r", "follow", "watch", "signalA", "signalB", "throw", "break", "climb", "feint", "signalC", "signalD", "signalE", "signalF");
    private static final int ACTION = NAMES.indexOf("action");
    /** Gait feature: 0 for non-moving actions, 1 quiet, 2 walk, 3 run. */
    public static double gait(String kind) { return kind.equals("move/q") ? 1 : kind.equals("move/w") ? 2 : kind.equals("move/r") ? 3 : 0; }
    public static double action(String kind) { return ACTIONS.indexOf(kind); }

    private record Tree(int[] feature, double[] border, double[] leaves) {}

    private final List<Tree> trees;
    private final double scale, bias;
    /** Schema models (trainer tools/train/train_echo_catboost.py): HuntSchema.NAMES columns then one 0/1 column per HuntSchema.ACTIONS; null = the old 13-feature layout. */
    private final boolean schema;
    private final boolean[] nanHigh; // per column: a NaN counts as above every border (CatBoost nan_value_treatment AsTrue)
    /** Schema width (feature columns before the action columns) and the action list: the hunter's HuntSchema, or another schema (the Arena player's) via parse(json, version, width, actions). */
    private final int width;
    private final List<String> actions;

    private HuntModel(List<Tree> trees, double scale, double bias, boolean schema, boolean[] nanHigh, int width, List<String> actions) {
        this.trees = trees; this.scale = scale; this.bias = bias; this.schema = schema; this.nanHigh = nanHigh; this.width = width; this.actions = actions;
        int n = trees.size(), total = 0;
        depthOf = new int[n]; splitOff = new int[n + 1]; leafOff = new int[n];
        int leaves = 0;
        for (int t = 0; t < n; t++) { depthOf[t] = trees.get(t).feature().length; splitOff[t] = total; total += depthOf[t]; leafOff[t] = leaves; leaves += trees.get(t).leaves().length; }
        splitOff[n] = total;
        flatFeature = new int[total]; flatBorder = new float[total]; flatLeaf = new double[leaves];
        for (int t = 0; t < n; t++) {
            Tree tr = trees.get(t);
            for (int d = 0; d < depthOf[t]; d++) { flatFeature[splitOff[t] + d] = tr.feature()[d]; flatBorder[splitOff[t] + d] = (float) tr.border()[d]; }
            System.arraycopy(tr.leaves(), 0, flatLeaf, leafOff[t], tr.leaves().length);
        }
    }

    // flattened trees for rawAll: split features/borders (float32, as CatBoost compares) and leaves in primitive arrays
    private final int[] depthOf, splitOff, leafOff, flatFeature;
    private final float[] flatBorder;
    private final double[] flatLeaf;

    /** raw(action, x) of every action of this model's action list, in one pass over the trees (same numbers as raw per action). */
    public double[] rawAll(double[] x) {
        if (!schema) throw new IllegalStateException("not a schema model");
        int w = width, na = actions.size();
        double[] v = x.length == w ? x : Arrays.copyOf(x, w);
        for (int i = x.length; i < w; i++) v[i] = Double.NaN;
        double[] raw = new double[na];
        Arrays.fill(raw, bias);
        int[] idx = new int[na];
        for (int t = 0; t < depthOf.length; t++) {
            int base = 0, off = splitOff[t];
            boolean act = false;
            for (int d = 0; d < depthOf[t]; d++) {
                int f = flatFeature[off + d];
                if (f >= w) { act = true; if (0 > flatBorder[off + d]) base |= 1 << d; }
                else if (Double.isNaN(v[f]) ? nanHigh[f] : (float) v[f] > flatBorder[off + d]) base |= 1 << d;
            }
            int lo = leafOff[t];
            if (!act) { double leaf = scale * flatLeaf[lo + base]; for (int a = 0; a < na; a++) raw[a] += leaf; continue; }
            for (int a = 0; a < na; a++) {
                int index = base;
                for (int d = 0; d < depthOf[t]; d++) {
                    int f = flatFeature[off + d];
                    if (f - w == a) index = 1 > flatBorder[off + d] ? index | 1 << d : index & ~(1 << d);
                }
                raw[a] += scale * flatLeaf[lo + index];
            }
        }
        return raw;
    }

    /** True for a model on the HuntSchema vector (use p(action, x)); false for the old layout (use p(x)). */
    public boolean isSchema() { return schema; }

    public static HuntModel load(Path file) throws IOException { return parse(Files.readString(file)); }

    public static HuntModel parse(String json) { return parse(json, HuntSchema.VERSION, HuntSchema.NAMES.size(), HuntSchema.ACTIONS, false); }

    /** A schema model of another schema (width feature columns, then one 0/1 column per action); the model must carry a matching echo_schema. */
    public static HuntModel parse(String json, int version, int width, List<String> actions) { return parse(json, version, width, actions, true); }

    private static HuntModel parse(String json, int version, int width, List<String> actions, boolean required) {
        JsonObject root = JsonParser.parseString(json).getAsJsonObject();
        boolean schema = root.has("echo_schema");
        if (required && !schema) throw new IllegalArgumentException("model has no echo_schema");
        if (schema && root.getAsJsonObject("echo_schema").get("version").getAsInt() != version)
            throw new IllegalArgumentException("model schema version " + root.getAsJsonObject("echo_schema").get("version") + " != " + version);
        if (schema) {
            JsonObject es = root.getAsJsonObject("echo_schema");
            if (es.getAsJsonArray("names").size() != width || es.getAsJsonArray("actions").size() != actions.size())
                throw new IllegalArgumentException("model schema shape differs from the expected one");
        }
        int columns = schema ? width + actions.size() : NAMES.size() + ACTIONS.size();
        boolean[] nanHigh = new boolean[columns];
        if (root.has("features_info") && root.getAsJsonObject("features_info").has("float_features"))
            for (JsonElement e : root.getAsJsonObject("features_info").getAsJsonArray("float_features")) {
                JsonObject f = e.getAsJsonObject();
                int i = f.has("flat_feature_index") ? f.get("flat_feature_index").getAsInt() : f.get("feature_index").getAsInt();
                if (i >= 0 && i < columns && f.has("nan_value_treatment")) nanHigh[i] = f.get("nan_value_treatment").getAsString().equals("AsTrue");
            }
        List<Tree> trees = new ArrayList<>();
        for (JsonElement t : root.getAsJsonArray("oblivious_trees")) {
            JsonObject tree = t.getAsJsonObject();
            JsonArray splits = tree.getAsJsonArray("splits");
            int[] feature = new int[splits.size()];
            double[] border = new double[splits.size()];
            for (int d = 0; d < splits.size(); d++) {
                JsonObject split = splits.get(d).getAsJsonObject();
                String type = split.has("split_type") ? split.get("split_type").getAsString() : "FloatFeature";
                if (!type.equals("FloatFeature")) throw new IllegalArgumentException("unsupported split type " + type);
                feature[d] = split.get("float_feature_index").getAsInt();
                if (feature[d] < 0 || feature[d] >= columns) throw new IllegalArgumentException("feature index out of range: " + feature[d]);
                border[d] = split.get("border").getAsDouble();
            }
            JsonArray values = tree.getAsJsonArray("leaf_values");
            if (values.size() != 1 << feature.length) throw new IllegalArgumentException("leaf count does not match depth");
            double[] leaves = new double[values.size()];
            for (int i = 0; i < leaves.length; i++) leaves[i] = values.get(i).getAsDouble();
            trees.add(new Tree(feature, border, leaves));
        }
        JsonArray sb = root.getAsJsonArray("scale_and_bias");
        double scale = sb.get(0).getAsDouble();
        JsonElement b = sb.get(1);
        double bias = b.isJsonArray() ? b.getAsJsonArray().get(0).getAsDouble() : b.getAsDouble();
        return new HuntModel(trees, scale, bias, schema, nanHigh, width, actions);
    }

    /** Probability of the positive class (damage to the player within the window). x.length must be NAMES.size(). */
    public double p(double[] x) {
        if (schema) throw new IllegalStateException("schema model: use p(action, x)");
        if (x.length != NAMES.size()) throw new IllegalArgumentException("expected " + NAMES.size() + " features");
        double raw = bias;
        for (Tree tree : trees) {
            int index = 0;
            for (int d = 0; d < tree.feature().length; d++) {
                int f = tree.feature()[d];
                double v = f < x.length ? x[f] : x[ACTION] == f - x.length ? 1 : 0;
                if (v > tree.border()[d]) index |= 1 << d;
            }
            raw += scale * tree.leaves()[index];
        }
        return 1 / (1 + Math.exp(-raw));
    }

    /**
     * Schema models: probability that action works for the MoaCost feature vector x (x.length = the schema width, NaN = unknown).
     * An action outside HuntSchema.ACTIONS gets no action column set.
     */
    public double p(String action, double[] x) { return sig(raw(action, x)); }

    public double raw(String action, double[] x) {
        if (!schema) throw new IllegalStateException("not a schema model");
        if (x.length != width) throw new IllegalArgumentException("expected " + width + " features, got " + x.length);
        double[] v = x;
        int a = actions.indexOf(action), w = v.length;
        double raw = bias;
        for (Tree tree : trees) {
            int index = 0;
            for (int d = 0; d < tree.feature().length; d++) {
                int f = tree.feature()[d];
                boolean above = f < w ? (Double.isNaN(v[f]) ? nanHigh[f] : (float) v[f] > (float) tree.border()[d]) : (f - w == a ? 1 : 0) > (float) tree.border()[d]; // CatBoost compares float32
                if (above) index |= 1 << d;
            }
            raw += scale * tree.leaves()[index];
        }
        return raw;
    }

    private static double sig(double z) { return 1 / (1 + Math.exp(-z)); }
}
