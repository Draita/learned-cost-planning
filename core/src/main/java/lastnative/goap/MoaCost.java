package lastnative.goap;

import com.google.gson.*;
import com.yahoo.labs.samoa.instances.*;
import moa.classifiers.meta.AdaptiveRandomForest;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;

/**
 * MOA (online learning) as advisor to GOAP agents: "does this action work in this situation?". The planner stays GOAP; the answer
 * only scales its chances or costs. One instance may be shared by many agents (all methods are synchronized, it holds no agent state).
 * <p>Advice: weight w = n/(n+k) (or a hard gate at MIN outcomes), uplift against the shrunk success rate of all actions in the same
 * context, scaled by influence and clamped. It falls silent while its rolling log loss is no better than a per-action rate table.
 * <p>Journal: one JSON row per outcome, appended by a single writer thread. The learner covers a declared window: the previous
 * segment (name.1) plus the active file; at REPLAY rows the active file becomes name.1 and the learner is rebuilt from it, so a
 * reopened journal gives the same learner. Bad rows are skipped. MOA is GPL-3.0.
 */
public final class MoaCost {
    static final int MIN = 20, REPLAY = 5000, WINDOW = 200, SEEN = 20_000;
    /** Clamp of the advised cost factor; -Decho.factorRange=lo,hi (default .5,1.5) for the architecture test. */
    public static final double LO = range(0), HI = range(1);
    private static double range(int i) { return Double.parseDouble(System.getProperty("echo.factorRange", ".5,1.5").split(",")[i].trim()); }

    /** TIMEOUT: the attempt was still open when the round or hunt ended unresolved (no hit, no death): a stalemate, not a trained label here (the offline trainer weighs it). */
    public enum Result { SUCCESS, FAILURE, RETREAT_CHOSEN, DIRECTOR_INTERRUPT, CANCELLED, CENSORED, TIMEOUT, ALT }
    /** Feature slot whose value is journaled as the row's "stall" (seconds since the pack last hurt the player); -1 = none. Set by HuntBrain.moaFor. */
    public int stallSlot = -1;
    /** OFF reads and writes nothing; COLD archives the journal and learns from empty; LEARN replays and learns; FREEZE replays and never writes. */
    public enum Learning { OFF, COLD, LEARN, FREEZE }
    /** One decision, fixed at commit time. x may hold NaN for unknown values; deadline is the tick it is censored or scored. */
    public record Attempt(UUID actor, UUID target, long id, long tick, String kind, double[] x, double p, double propensity, int modelRev, long deadline) {}
    /** evidence: who the result was observed on, null when none. Only SUCCESS and FAILURE train. */
    public record Outcome(long attemptId, Result result, long tick, UUID evidence) {}
    /** Per action: trained rows, of which worked, censored rows, other untrained results. */
    public record Arm(int support, int worked, int censored, int other) {}
    /** Prequential scores over the last n trained rows, advisor against the per-action rate table. */
    public record Stats(int n, double brier, double logLoss, double rateBrier, double rateLogLoss, boolean fallback, int modelRev, Map<String, Arm> arms) {}

    /** death: "target|side" for a death row (not training), else null. */
    private record Row(String kind, double[] x, Result result, long tick, String json, String death) {
        Row(String kind, double[] x, Result result, long tick, String json) { this(kind, x, result, tick, json, null); }
    }

    private static final ExecutorService WRITER = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "moa-journal");
        t.setDaemon(true);
        return t;
    });
    static { Runtime.getRuntime().addShutdownHook(new Thread(MoaCost::flush)); }

    /** Open appenders, writer thread only: one open per file, not per row (per-row open/close cost ~2 min at JVM exit). LRU-capped. */
    private static final Map<Path, java.io.Writer> OPEN = new LinkedHashMap<>(16, .75f, true) {
        @Override protected boolean removeEldestEntry(Map.Entry<Path, java.io.Writer> e) {
            if (size() <= 64) return false;
            try { e.getValue().close(); } catch (IOException x) { warn("journal close failed", x); }
            return true;
        }
    };
    private static synchronized void write(Path f, String line) throws IOException {
        Path k = f.toAbsolutePath().normalize();
        java.io.Writer w = OPEN.get(k);
        if (w == null) {
            if (k.getParent() != null) Files.createDirectories(k.getParent());
            OPEN.put(k, w = Files.newBufferedWriter(k, StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND));
        }
        w.write(line); w.write('\n');
    }
    private static synchronized void close(Path f) throws IOException { java.io.Writer w = OPEN.remove(f.toAbsolutePath().normalize()); if (w != null) w.close(); }

    private static synchronized void closeAll() { for (java.io.Writer w : OPEN.values()) try { w.close(); } catch (IOException x) { warn("journal close failed", x); } OPEN.clear(); }
    /** Waits until every queued journal write is on disk; closes the open appenders so files can be moved or read after. */
    public static void flush() {
        try { WRITER.submit(MoaCost::closeAll).get(); }
        catch (InterruptedException e) { Thread.currentThread().interrupt(); }
        catch (ExecutionException e) { throw new IllegalStateException(e); }
    }

    /** Replaces the file in one step: a temp file next to it, then an atomic move. */
    static void writeAtomic(Path file, String text) throws IOException {
        Path dir = file.toAbsolutePath().getParent();
        Files.createDirectories(dir);
        Path tmp = Files.createTempFile(dir, file.getFileName().toString(), ".tmp");
        try {
            Files.writeString(tmp, text, StandardCharsets.UTF_8);
            try { Files.move(tmp, file, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING); }
            catch (AtomicMoveNotSupportedException e) { Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING); }
        } finally {
            Files.deleteIfExists(tmp);
        }
    }

    /** Gate advice at MIN outcomes instead of weighting by n/(n+k). */
    public boolean hardGate;
    /** Hunter advice by CatBoost + live correction (lastnative.learn.HuntAdvice, -Decho.advisor=catboost): when set it replaces p and factor and learns the live outcomes. ARF keeps learning underneath. */
    public volatile lastnative.learn.Advisor advice;
    /** The adaptive random forest (MOA ARF), off by default: no training and no prediction, every learner prices by its action's success rate (and the
     *  hunter by the CatBoost advice when attached). Kept in the code: -Dmoa.arf=true turns it back on and replays the journals into it. */
    public static boolean ARF = Boolean.getBoolean("moa.arf");
    public double k = 20, influence = 1;

    private final List<String> actions;
    private final int features;
    private final int[] context;
    private final InstancesHeader header;
    private final Path log;
    private final String run = UUID.randomUUID().toString().substring(0, 8);
    private Learning mode;
    private boolean loaded, fallback;
    private long seq, lastId, clock; // clock: the latest tick a brain reported (advance), stamped on events so the trainer can line kills up with attempts
    private int segment, modelRev;

    private AdaptiveRandomForest forest;
    private int[] seen, good, censored, other;
    private final Map<String, int[]> buckets = new HashMap<>(); // context -> {trained, worked}
    private final Map<String, Integer> deaths = new HashMap<>(); // "target|side" -> count
    private final Map<String, Double> hurt = new HashMap<>(); // target -> team damage dealt (offsets deaths)
    private final ArrayDeque<double[]> window = new ArrayDeque<>(); // {brier, log loss, rate brier, rate log loss}
    private final ArrayDeque<Row> window5000 = new ArrayDeque<>(); // the active segment, for the rebuild
    private final ArrayDeque<Row> queue = new ArrayDeque<>();
    private final LinkedHashSet<String> keys = new LinkedHashSet<>();

    public MoaCost(Path log, List<String> actions, int features) { this(log, actions, features, Learning.LEARN); }

    /** log may be null: learn in memory only. features = how many situation numbers each outcome carries. */
    public MoaCost(Path log, List<String> actions, int features, Learning mode) {
        this.log = log; this.actions = List.copyOf(actions); this.features = features; this.mode = mode;
        // hunter layout: (retired), ambush, above, fleeing say which kind of moment this is
        context = features >= HuntPlanner.SITUATION ? new int[] {6, 7, 8, 9} : new int[0];
        ArrayList<Attribute> fields = new ArrayList<>();
        fields.add(new Attribute("action", this.actions));
        for (int i = 0; i < features; i++) fields.add(new Attribute("x" + i));
        fields.add(new Attribute("worked", List.of("no", "yes")));
        header = new InstancesHeader(new Instances("moacost", fields, 0));
        header.setClassIndex(features + 1);
        clear();
        if (mode == Learning.COLD) reset();
        else if (mode != Learning.OFF) replay();
    }

    public synchronized Learning mode() { return mode; }

    public synchronized void mode(Learning next) {
        mode = next;
        if (next == Learning.COLD) reset();
        else if (next != Learning.OFF && !loaded) replay();
    }

    /** Forgets everything learned. When writing is allowed the journal is renamed aside, not deleted. */
    public synchronized void reset() {
        clear();
        keys.clear(); queue.clear();
        loaded = true;
        if (log == null || mode == Learning.OFF || mode == Learning.FREEZE) return;
        flush();
        String stamp = ".reset-" + System.currentTimeMillis() + "-" + run;
        List<Path> all = new ArrayList<>(List.of(previous(), log));
        for (int n = 2; Files.exists(segment(n)); n++) all.add(segment(n));
        for (Path p : all) {
            try { if (Files.isRegularFile(p)) Files.move(p, p.resolveSibling(p.getFileName() + stamp)); }
            catch (IOException e) { warn("could not set the journal aside", e); }
        }
    }

    /** Unique per journal, also across restarts. */
    public synchronized long nextId() { return ++lastId; }

    /** One immediate outcome without a decision record (director, bot). Unknown actions are ignored. */
    public synchronized void learn(String action, double[] x, boolean worked) { learn(action, x, worked, null, 0); }

    /** Same, journalled with who learned it and when. */
    public synchronized void learn(String action, double[] x, boolean worked, UUID actor, long tick) {
        if (!writable() || !actions.contains(action) || x.length != features) return;
        commit();
        store(row(actor, null, 0, tick, action, x, p(action, x), 1, modelRev, worked ? Result.SUCCESS : Result.FAILURE, tick, null, null));
    }

    /**
     * The result of an attempt. It is stored and learned at the next tick boundary (advance), so every agent deciding in the same
     * tick sees the same model. False when ignored: not learning, unknown kind, wrong width, or (actor, attempt) already resolved.
     */
    public synchronized boolean resolve(Attempt a, Outcome o, String configHash) {
        if (!writable() || a.id() != o.attemptId() || !actions.contains(a.kind()) || a.x().length != features) return false;
        if (!remember(a.actor(), a.id())) return false;
        queue.add(row(a.actor(), a.target(), a.id(), a.tick(), a.kind(), a.x(), a.p(), a.propensity(), a.modelRev(), o.result(), o.tick(), o.evidence(), configHash));
        return true;
    }

    private long altRows = -1; // only the writer thread touches it
    static final int ALT_ROWS = REPLAY;
    /**
     * An alternative the planner did not pick at a decision: one row with the executed attempt's id and tick, result ALT, written to <journal>-alt.csv
     * only (own rotation: the file is cut to the newest segment .1 every ALT_ROWS rows). Never read or learned here: it is for the offline trainer, and
     * keeping it out of the main journal keeps that file's 5000-row window as long as before.
     */
    public synchronized void alt(Attempt a, String configHash) {
        if (log == null || !writable() || !actions.contains(a.kind()) || a.x().length != features) return;
        long keep = seq;
        Row r = row(a.actor(), a.target(), a.id(), a.tick(), a.kind(), a.x(), a.p(), a.propensity(), a.modelRev(), Result.ALT, a.tick(), null, configHash);
        seq = keep;
        Path file = log.resolveSibling(log.getFileName().toString().replaceFirst("[.]csv$", "") + "-alt.csv");
        WRITER.execute(() -> {
            try {
                if (altRows < 0) altRows = Files.isRegularFile(file) ? lines(file).size() : 0;
                if (altRows >= ALT_ROWS) { close(file); Files.move(file, file.resolveSibling(file.getFileName() + ".1"), StandardCopyOption.REPLACE_EXISTING); altRows = 0; }
                write(file, r.json());
                altRows++;
            } catch (IOException e) { warn("alt journal write failed", e); }
        });
    }

    /** One death against target on an approach side (front, side, behind): journalled like any row, so it outlives the actor. */
    public synchronized void death(UUID target, String side) { event(target + "|" + side); }

    /** Team damage to target by any Echo ("+target|hp"); a kill ("!target") clears that player's deaths: the cost paid off. */
    public synchronized void hurt(UUID target, double amount, boolean killed) {
        if (target != null) event(killed ? "!" + target : "+" + target + "|" + amount);
    }

    private void event(String key) {
        if (!writable()) return;
        JsonObject j = new JsonObject();
        j.addProperty("v", 2);
        j.addProperty("seq", ++seq);
        j.addProperty("death", key);
        j.addProperty("run", run);
        j.addProperty("tick", clock);
        store(new Row(null, null, null, 0, j.toString(), key));
    }

    /** HP of team damage that cancels one death; deaths never weigh more than MAX_DEATHS per side (no permanent cowardice). */
    static final double HURT_PER_DEATH = 8;
    static final int MAX_DEATHS = 2;

    public synchronized int deaths(UUID target, String side) {
        if (mode == Learning.OFF) return 0;
        int credit = (int) (hurt.getOrDefault(String.valueOf(target), 0.0) / HURT_PER_DEATH);
        return Math.min(MAX_DEATHS, Math.max(0, deaths.getOrDefault(target + "|" + side, 0) - credit));
    }

    /** Tick boundary: applies the outcomes of earlier ticks. */
    public synchronized void advance(long now) {
        clock = Math.max(clock, now);
        while (!queue.isEmpty() && queue.peek().tick() != now) store(queue.poll());
    }

    /** Applies everything still waiting (shutdown). */
    public synchronized void commit() {
        while (!queue.isEmpty()) store(queue.poll());
    }

    /** Probability the action works here, shrunk towards .5 with little data; .5 whenever the advisor is silent. */
    public synchronized double p(String action, double[] x) {
        if (advice != null && mode != Learning.OFF) return advice.p(action, x);
        int a = actions.indexOf(action);
        if (a < 0 || x.length != features || silent()) return .5;
        return shrunk(a, x, weight(seen[a]));
    }

    /** Share of this action's outcomes that worked; .5 while it has fewer than MIN outcomes. */
    public synchronized double rate(String action) {
        int a = actions.indexOf(action);
        return a < 0 || seen[a] < MIN ? .5 : good[a] / (double) seen[a];
    }

    /** Uplift over the usual success here: exactly 1 = no change (no data, no influence, fallback), within .5 .. 1.5. */
    public synchronized double factor(String action, double[] x) {
        if (advice != null && mode != Learning.OFF) return Math.max(LO, Math.min(HI, advice.factor(action, x) * kindRatio(actions.indexOf(action))));
        int a = actions.indexOf(action);
        if (a < 0 || x.length != features || silent()) return 1;
        double w = weight(seen[a]);
        if (w == 0) return 1;
        int all = Arrays.stream(seen).sum(), worked = Arrays.stream(good).sum();
        double global = (worked + 1.0) / (all + 2.0);
        int[] b = context.length == 0 ? new int[] {all, worked} : buckets.getOrDefault(bucket(x), new int[2]);
        double usual = (b[1] + k * global) / (b[0] + k);
        double step = Math.min(1, Math.max(0, influence)) * w * (raw(a, x) - usual);
        return Math.max(LO, Math.min(HI, 1 + step));
    }

    /** As factor(action, x), each pool action scored at its own vector (the advice only; without it the one-vector factor stands). */
    public synchronized double factor(String action, double[] x, List<Map.Entry<String, double[]>> pool) {
        if (advice != null && mode != Learning.OFF) return Math.max(LO, Math.min(HI, advice.factor(action, x, pool) * kindRatio(actions.indexOf(action))));
        return factor(action, x);
    }

    /** The action's own success rate over the overall rate, shrunk to 1 with few outcomes: the advice barely separates actions (its action AUC gain
     *  was .003), so an action that keeps failing here (waits at 76%) is punished by its own record on top of the advice. */
    private double kindRatio(int a) {
        if (a < 0) return 1;
        int all = Arrays.stream(seen).sum(), worked = Arrays.stream(good).sum();
        if (all == 0) return 1;
        double global = (worked + 1.0) / (all + 2.0);
        return (good[a] + k * global) / (seen[a] + k) / global;
    }

    public synchronized int outcomes() { return Arrays.stream(seen).sum(); }

    /** For the dashboard. */
    public synchronized Stats stats() {
        double[] sum = totals();
        int n = window.size();
        double d = Math.max(1, n);
        Map<String, Arm> arms = new LinkedHashMap<>();
        for (int a = 0; a < actions.size(); a++)
            if (seen[a] + censored[a] + other[a] > 0) arms.put(actions.get(a), new Arm(seen[a], good[a], censored[a], other[a]));
        return new Stats(n, sum[0] / d, sum[1] / d, sum[2] / d, sum[3] / d, fallback, modelRev, arms);
    }

    /** Research only: false shows the raw model even after it lost to the rate table (the fallback). */
    boolean guard = true;
    private boolean silent() { return mode == Learning.OFF || influence <= 0 || guard && fallback; }
    private boolean writable() { return mode == Learning.LEARN || mode == Learning.COLD; }
    private double weight(int n) { return hardGate ? n >= MIN ? 1 : 0 : n == 0 ? 0 : n / (n + k); }
    private double shrunk(int a, double[] x, double w) { return w == 0 ? .5 : .5 + w * (raw(a, x) - .5); }

    private double raw(int a, double[] x) {
        if (seen[a] == 0) return .5;
        if (!ARF) return (good[a] + 1.0) / (seen[a] + 2.0); // forest off: the action's own success rate
        double[] votes = forest.getVotesForInstance(instance(a, x));
        double no = votes.length > 0 ? votes[0] : 0, yes = votes.length > 1 ? votes[1] : 0;
        return no + yes > 0 ? yes / (no + yes) : good[a] / (double) seen[a];
    }

    private String bucket(double[] x) {
        StringBuilder b = new StringBuilder();
        for (int i : context) b.append(x[i]).append(',');
        return b.toString();
    }

    private Instance instance(int a, double[] x) {
        DenseInstance i = new DenseInstance(features + 2);
        i.setDataset(header);
        i.setValue(0, a);
        for (int f = 0; f < features; f++) i.setValue(f + 1, x[f]); // NaN is MOA's missing value
        return i;
    }

    private void clear() {
        clearLearner();
        window5000.clear();
        segment = 0;
    }

    private void clearLearner() {
        forest = new AdaptiveRandomForest();
        forest.ensembleSizeOption.setValue(5);
        forest.numberOfJobsOption.setValue(1);
        forest.setModelContext(header);
        forest.prepareForUse();
        seen = new int[actions.size()];
        good = new int[actions.size()];
        censored = new int[actions.size()];
        other = new int[actions.size()];
        buckets.clear();
        deaths.clear();
        hurt.clear();
        window.clear();
        fallback = false;
        modelRev = 0;
    }

    /** Scores the model on the row before it learns from it, then trains (success and failure only). */
    private void apply(Row r) {
        if (r.death() != null) {
            String k = r.death();
            if (k.startsWith("+")) { int i = k.lastIndexOf('|'); hurt.merge(k.substring(1, i), Double.parseDouble(k.substring(i + 1)), Double::sum); }
            else if (k.startsWith("!")) { String t = k.substring(1); deaths.keySet().removeIf(x -> x.startsWith(t + "|")); hurt.remove(t); }
            else deaths.merge(k, 1, Integer::sum);
            return;
        }
        int a = actions.indexOf(r.kind());
        if (r.result() == Result.CENSORED) { censored[a]++; return; }
        if (r.result() != Result.SUCCESS && r.result() != Result.FAILURE) { other[a]++; return; }
        int y = r.result() == Result.SUCCESS ? 1 : 0;
        if (!ARF || advice != null && mode != Learning.OFF) { // forest off, or the advice prices every action: the forest would learn for nothing (~0.75 ms a row, in the tick). The row stays in the journal, so turning it back on rebuilds the forest from it at load
            seen[a]++; good[a] += y;
            int[] b = buckets.computeIfAbsent(bucket(r.x()), key -> new int[2]);
            b[0]++; b[1] += y;
            modelRev++;
            return;
        }
        double model = shrunk(a, r.x(), seen[a] / (seen[a] + 20.0)), table = (good[a] + 1.0) / (seen[a] + 2.0);
        window.add(new double[] {(model - y) * (model - y), logLoss(model, y), (table - y) * (table - y), logLoss(table, y)});
        if (window.size() > WINDOW) window.poll();
        double[] sum = totals();
        fallback = window.size() >= WINDOW && sum[1] >= sum[3];
        Instance i = instance(a, r.x());
        i.setClassValue(y);
        forest.trainOnInstance(i);
        seen[a]++;
        good[a] += y;
        int[] b = buckets.computeIfAbsent(bucket(r.x()), key -> new int[2]);
        b[0]++;
        b[1] += y;
        modelRev++;
    }

    private double[] totals() {
        double[] sum = new double[4];
        for (double[] row : window) for (int i = 0; i < 4; i++) sum[i] += row[i];
        return sum;
    }

    private static double logLoss(double p, int y) {
        double q = Math.min(1 - 1e-6, Math.max(1e-6, p));
        return -Math.log(y == 1 ? q : 1 - q);
    }

    /** Applies and appends one row; at REPLAY rows the segment is closed and the learner rebuilt from it. */
    private void store(Row r) {
        lastnative.agent.AgentBrain.settle(advice, r.kind(), r.x(), r.result());
        apply(r);
        window5000.add(r);
        append(r.json());
        if (++segment < REPLAY) return;
        if (log != null) WRITER.execute(() -> {
            try { rotate(); }
            catch (IOException e) { warn("journal rotation failed", e); }
        });
        List<Row> closed = new ArrayList<>(window5000);
        clear();
        closed.forEach(this::apply);
    }

    private void append(String line) {
        if (log == null) return;
        WRITER.execute(() -> {
            try {
                write(log, line);
            } catch (IOException e) {
                warn("journal write failed", e); // a lost line only means this outcome is not replayed later
            }
        });
    }

    private Row row(UUID actor, UUID target, long id, long tick, String kind, double[] x, double p, double propensity, int rev,
                    Result result, long out, UUID evidence, String configHash) {
        JsonObject j = new JsonObject();
        j.addProperty("v", 2);
        j.addProperty("seq", ++seq);
        j.addProperty("run", run);
        if (actor != null) j.addProperty("actor", actor.toString());
        if (target != null) j.addProperty("target", target.toString());
        j.addProperty("id", id);
        j.addProperty("tick", tick);
        j.addProperty("kind", kind);
        JsonArray values = new JsonArray();
        for (double v : x) values.add(Double.isFinite(v) ? new JsonPrimitive(v) : JsonNull.INSTANCE);
        j.add("x", values);
        j.addProperty("p", p);
        j.addProperty("prop", propensity);
        j.addProperty("rev", rev);
        j.addProperty("result", result.name());
        j.addProperty("out", out);
        if (stallSlot >= 0 && stallSlot < x.length && Double.isFinite(x[stallSlot])) j.addProperty("stall", x[stallSlot]);
        if (evidence != null) j.addProperty("evidence", evidence.toString());
        if (configHash != null) j.addProperty("cfg", configHash);
        return new Row(kind, x.clone(), result, out, j.toString());
    }

    /** A journal line, or a line of the older "action,0|1,x..." form; null when unreadable. Missing trailing features are unknown. */
    private Row parse(String line) {
        try {
            double[] x = new double[features];
            Arrays.fill(x, Double.NaN);
            if (!line.startsWith("{")) {
                String[] part = line.split(",");
                if (!actions.contains(part[0]) || part.length < 2 || part.length > features + 2 || !part[1].matches("[01]")) return null;
                for (int i = 2; i < part.length; i++) x[i - 2] = Double.parseDouble(part[i]);
                return new Row(part[0], x, part[1].equals("1") ? Result.SUCCESS : Result.FAILURE, 0, line);
            }
            JsonObject j = JsonParser.parseString(line).getAsJsonObject();
            if (j.has("death")) {
                seq = Math.max(seq, j.get("seq").getAsLong());
                return new Row(null, null, null, 0, line, j.get("death").getAsString());
            }
            String kind = j.get("kind").getAsString();
            JsonArray values = j.getAsJsonArray("x");
            if (j.get("v").getAsInt() != 2 || !actions.contains(kind) || values.size() > features) return null;
            for (int i = 0; i < values.size(); i++) if (!values.get(i).isJsonNull()) x[i] = values.get(i).getAsDouble();
            Row r = new Row(kind, x, Result.valueOf(j.get("result").getAsString()), j.get("out").getAsLong(), line);
            long id = j.get("id").getAsLong();
            lastId = Math.max(lastId, id);
            seq = Math.max(seq, j.get("seq").getAsLong());
            if (j.has("actor") && !remember(UUID.fromString(j.get("actor").getAsString()), id)) return null;
            return r;
        } catch (RuntimeException e) {
            return null;
        }
    }

    private boolean remember(UUID actor, long id) {
        if (!keys.add(actor + ":" + id)) return false;
        if (keys.size() > SEEN) keys.removeFirst();
        return true;
    }

    private Path previous() { return segment(1); }
    /** Closed segment n: .1 is the newest (replayed on load), older ones move up to .2, .3, ... and are kept for offline training. */
    private Path segment(int n) { return log.resolveSibling(log.getFileName() + "." + n); }

    /** Closes the active journal as segment .1; the old .1 moves to the first free numbered slot, so no closed segment is ever overwritten. */
    private void rotate() throws IOException {
        close(log);
        Path prev = previous();
        if (Files.isRegularFile(prev)) {
            int n = 2;
            while (Files.exists(segment(n))) n++;
            Files.move(prev, segment(n));
        }
        try { Files.move(log, prev, StandardCopyOption.ATOMIC_MOVE); }
        catch (AtomicMoveNotSupportedException e) { Files.move(log, prev); }
    }

    private void replay() {
        loaded = true;
        if (log == null) return;
        flush();
        clear();
        keys.clear();
        List<String> active = lines(log);
        boolean oversize = active.size() > REPLAY; // a journal from before rotation
        if (oversize && writable()) {
            try { rotate(); }
            catch (IOException e) { warn("journal rotation failed", e); }
        }
        if (!oversize) tail(lines(previous())).forEach(line -> { Row r = parse(line); if (r != null) apply(r); });
        for (String line : tail(active)) {
            Row r = parse(line);
            if (r == null) continue;
            apply(r);
            if (!oversize) { window5000.add(r); segment++; }
        }
        // a line cut short by a crash must not swallow the next one
        if (writable() && !oversize) {
            try {
                if (Files.isRegularFile(log) && Files.size(log) > 0 && !Files.readString(log, StandardCharsets.ISO_8859_1).endsWith("\n")) append("");
            } catch (IOException e) { warn("journal check failed", e); }
        }
    }

    private static List<String> tail(List<String> lines) { return lines.subList(Math.max(0, lines.size() - REPLAY), lines.size()); }

    /** ISO-8859-1 so that no byte sequence can make the read fail; the journal itself is ASCII. */
    private static List<String> lines(Path file) {
        try { return Files.isRegularFile(file) ? Files.readAllLines(file, StandardCharsets.ISO_8859_1) : List.of(); }
        catch (IOException e) { warn("journal unreadable", e); return List.of(); }
    }

    private static void warn(String what, Exception e) { System.getLogger(MoaCost.class.getName()).log(System.Logger.Level.WARNING, what, e); }
}
