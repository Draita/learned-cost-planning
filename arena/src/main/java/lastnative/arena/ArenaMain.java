package lastnative.arena;

import com.google.gson.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;

/**
 * Batch runner: variants x seeds in parallel threads, one JSONL row per episode, summary table on stdout.
 * Usage: ArenaMain sweep.json [outDir]. JSON: {"base":{...ArenaConfig...}, "variants":{"name":{overrides}}, "seeds":200, "seed0":1, "threads":0, "only":"name"}.
 */
public final class ArenaMain {
    static final Gson OUT = new GsonBuilder().serializeNulls().create();

    /** Where `--record N` writes (set by main; replays of the first N seeds of each variant). */
    static Path replays = Path.of("build/arena-replays", "sweep-" + java.time.LocalDateTime.now().format(java.time.format.DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")));

    public static void main(String[] argv) throws Exception {
        List<String> args = new ArrayList<>();
        int rec = -1;
        for (int i = 0; i < argv.length; i++) if (argv[i].equals("--record")) rec = Integer.parseInt(argv[++i]); else args.add(argv[i]);
        JsonObject spec = JsonParser.parseString(Files.readString(Path.of(args.size() > 0 ? args.get(0) : "configs/arena/sweep.json"))).getAsJsonObject();
        Path out = Path.of(args.size() > 1 ? args.get(1) : "build/arena");
        String only = System.getProperty("arena.only", spec.has("only") ? spec.get("only").getAsString() : null);
        int seeds = Integer.getInteger("arena.seeds", spec.has("seeds") ? spec.get("seeds").getAsInt() : 20);
        long seed0 = spec.has("seed0") ? spec.get("seed0").getAsLong() : 1;
        int threads = spec.has("threads") && spec.get("threads").getAsInt() > 0 ? spec.get("threads").getAsInt() : Runtime.getRuntime().availableProcessors();
        Map<String, ArenaConfig> variants = new LinkedHashMap<>();
        JsonObject base = spec.has("base") ? spec.getAsJsonObject("base") : new JsonObject();
        if (rec >= 0) base.addProperty("record", rec);
        for (var e : spec.getAsJsonObject("variants").entrySet())
            if (only == null || only.equals(e.getKey())) variants.put(e.getKey(), ArenaConfig.of(base, e.getValue().getAsJsonObject(), e.getKey()));
        long t0 = System.nanoTime();
        Map<String, List<Map<String, Object>>> rows = sweep(variants, seeds, seed0, threads);
        Files.createDirectories(out);
        for (var e : rows.entrySet()) {
            StringBuilder b = new StringBuilder();
            for (var r : e.getValue()) b.append(OUT.toJson(r)).append('\n');
            Files.writeString(out.resolve(e.getKey() + ".jsonl"), b);
        }
        String table = summary(rows);
        Files.writeString(out.resolve("summary.md"), table);
        System.out.println(table);
        if (variants.values().stream().anyMatch(c -> c.record > 0)) System.out.println("replays -> " + replays.toAbsolutePath());
        System.out.printf(Locale.ROOT, "arena: %d variants x %d seeds in %.1f s -> %s%n", variants.size(), seeds, (System.nanoTime() - t0) / 1e9, out.toAbsolutePath());
    }

    /** Deterministic per (variant, seed); persist variants run their seeds in order on one shared Learners. */
    public static Map<String, List<Map<String, Object>>> sweep(Map<String, ArenaConfig> variants, int seeds, long seed0, int threads) throws Exception {
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        // JIT warm-up (discarded) so the first variant's cpu_ns is not inflated
        List<Future<?>> warm = new ArrayList<>();
        for (var v : variants.values()) for (int i = 0; i < Math.max(4, 16 / variants.size()); i++) { long s = -1 - i; warm.add(pool.submit(() -> new Arena(v.withSeed(s), null).run())); }
        for (var w : warm) w.get();
        Map<String, List<Future<List<Map<String, Object>>>>> fut = new LinkedHashMap<>();
        for (var v : variants.entrySet()) {
            List<Future<List<Map<String, Object>>>> fs = new ArrayList<>();
            if (v.getValue().persist) fs.add(pool.submit(() -> {
                var shared = new Arena.Learners(v.getValue());
                List<Map<String, Object>> l = new ArrayList<>();
                for (int s = 0; s < seeds; s++) l.add(new Arena(v.getValue().withSeed(seed0 + s), shared).run());
                return l;
            }));
            else for (int s = 0; s < seeds; s++) { long seed = seed0 + s; int idx = s; fs.add(pool.submit(() -> List.of(episode(v.getValue().withSeed(seed), idx, v.getKey())))); }
            fut.put(v.getKey(), fs);
        }
        Map<String, List<Map<String, Object>>> out = new LinkedHashMap<>();
        for (var e : fut.entrySet()) { List<Map<String, Object>> l = new ArrayList<>(); for (var f : e.getValue()) l.addAll(f.get()); out.put(e.getKey(), l); }
        pool.shutdown();
        return out;
    }

    /** One episode; the first `record` seeds of a variant are replayed (round = seed index). */
    static Map<String, Object> episode(ArenaConfig c, int idx, String variant) {
        Arena a = new Arena(c, null);
        if (idx >= c.record) return a.run();
        Replay rp = new Replay(replays, variant + "-");
        a.rec = rp;
        var row = a.run();
        rp.end(a, idx, ((Number) row.get("player_dead")).intValue() > 0 ? "dead" : "alive");
        return row;
    }

    static double mean(List<Map<String, Object>> rows, String k) {
        return rows.stream().map(r -> r.get(k)).filter(Objects::nonNull).mapToDouble(o -> ((Number) o).doubleValue()).average().orElse(Double.NaN);
    }

    @SuppressWarnings("unchecked")
    static String summary(Map<String, List<Map<String, Object>>> rows) {
        String[] cols = {"variant", "n", "kill%", "ttk_med", "deaths", "dealt", "taken", "strikes", "hits", "simul", "back%", "arr_spread", "ang_spread", "gap", "hunt_mean", "hunt_max", "vetoes", "msgs_s", "us/tick"};
        StringBuilder b = new StringBuilder("| " + String.join(" | ", cols) + " |\n|" + "---|".repeat(cols.length) + "\n");
        for (var e : rows.entrySet()) {
            var l = e.getValue();
            double[] ttk = l.stream().mapToDouble(r -> ((Number) r.get("ttk")).doubleValue()).filter(x -> x >= 0).sorted().toArray();
            double msgs = l.stream().mapToDouble(r -> ((Number) ((Map<String, Object>) r.get("msgs")).get("s")).doubleValue()).average().orElse(0);
            Object[] v = {e.getKey(), l.size(), 100 * mean(l, "player_dead"), ttk.length == 0 ? Double.NaN : ttk[ttk.length / 2], mean(l, "deaths"), mean(l, "dealt"), mean(l, "taken"),
                mean(l, "strikes"), mean(l, "hits"), mean(l, "simultaneous"), 100 * mean(l, "back_hit_rate"), mean(l, "arrival_spread"), mean(l, "angular_spread"),
                mean(l, "longest_gap"), mean(l, "hunting_mean"), mean(l, "hunting_max"), mean(l, "vetoes"), msgs, 1000 * mean(l, "mspt")};
            b.append("|");
            for (Object o : v) b.append(' ').append(o instanceof Double d ? (Double.isNaN(d) ? "-" : String.format(Locale.ROOT, Math.abs(d) >= 100 ? "%.0f" : "%.2f", d)) : o).append(" |");
            b.append('\n');
        }
        return b.toString();
    }
}
