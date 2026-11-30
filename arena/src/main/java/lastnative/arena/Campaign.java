package lastnative.arena;

import com.google.gson.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;

/**
 * Continuous mode: per (variant, seed) one world, `rounds` player lives back to back (Echoes, Memory and learners carry over).
 * Usage: Campaign campaign.json [outDir]. Same JSON as ArenaMain plus "rounds" (default 50; also settable per variant).
 * Writes <out>/<variant>.rounds.csv (every round of every seed) and <out>/<variant>.curve.csv (mean over seeds per round).
 */
public final class Campaign {
    record Result(List<Map<String, Object>> rows, Arena arena) {}

    public static void main(String[] argv) throws Exception {
        List<String> args = new ArrayList<>();
        int rec = -1;
        for (int i = 0; i < argv.length; i++) if (argv[i].equals("--record")) rec = Integer.parseInt(argv[++i]); else args.add(argv[i]);
        Path cfgFile = Path.of(args.size() > 0 ? args.get(0) : "configs/arena/campaign.json");
        JsonObject spec = JsonParser.parseString(Files.readString(cfgFile)).getAsJsonObject();
        Path out = Path.of(args.size() > 1 ? args.get(1) : "build/arena/campaign");
        System.setProperty("arena.out", out.toString());
        String only = System.getProperty("arena.only", spec.has("only") ? spec.get("only").getAsString() : null);
        int seeds = Integer.getInteger("arena.seeds", spec.has("seeds") ? spec.get("seeds").getAsInt() : 10);
        long seed0 = spec.has("seed0") ? spec.get("seed0").getAsLong() : 1;
        int threads = spec.has("threads") && spec.get("threads").getAsInt() > 0 ? spec.get("threads").getAsInt() : Runtime.getRuntime().availableProcessors();
        JsonObject base = spec.has("base") ? spec.getAsJsonObject("base") : new JsonObject();
        if (rec >= 0) base.addProperty("record", rec);
        Map<String, ArenaConfig> variants = new LinkedHashMap<>();
        Map<String, long[]> range = new HashMap<>(); // per-variant "seeds"/"seed0" (calibration: one fixed seed + a distribution)
        for (var e : spec.getAsJsonObject("variants").entrySet()) if (only == null || only.equals(e.getKey())) {
            JsonObject v = e.getValue().getAsJsonObject().deepCopy();
            range.put(e.getKey(), new long[] {v.has("seed0") ? v.remove("seed0").getAsLong() : seed0, v.has("seeds") ? v.remove("seeds").getAsInt() : seeds});
            variants.put(e.getKey(), ArenaConfig.of(base, v, e.getKey()));
        }
        String runId = java.time.LocalDateTime.now().format(java.time.format.DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")) + "-" + cfgFile.getFileName().toString().replaceAll("[.]json$", "");
        Path replays = Path.of("build/arena-replays", runId);
        Files.createDirectories(out);
        long t0 = System.nanoTime();
        total = variants.values().stream().mapToInt(c -> c.rounds).sum() * (long) seeds; done.set(0); started = t0;
        ExecutorService pool = Executors.newFixedThreadPool(threads, r -> { Thread t = new Thread(r); t.setDaemon(true); return t; }); // a crashed world ends the run, it does not hang it
        Map<String, List<Future<Result>>> fut = new LinkedHashMap<>();
        for (var v : variants.entrySet()) {
            List<Future<Result>> fs = new ArrayList<>();
            long[] r = range.get(v.getKey());
            for (int s = 0; s < r[1]; s++) {
                long seed = r[0] + s; boolean first = s == 0;
                fs.add(pool.submit(() -> run(v.getValue().withSeed(seed), first && v.getValue().record > 0 ? new Replay(replays, variants.size() > 1 ? v.getKey() + "-" : "") : null)));
            }
            fut.put(v.getKey(), fs);
        }
        Map<String, List<Map<String, Object>>> rows = new LinkedHashMap<>();
        Map<String, List<Arena>> arenas = new LinkedHashMap<>();
        for (var e : fut.entrySet()) {
            List<Map<String, Object>> all = new ArrayList<>();
            List<Arena> as = new ArrayList<>();
            for (var f : e.getValue()) { Result res = f.get(); all.addAll(res.rows); as.add(res.arena); }
            rows.put(e.getKey(), all); arenas.put(e.getKey(), as);
            Files.writeString(out.resolve(e.getKey() + ".rounds.csv"), csv(all, false));
            Files.writeString(out.resolve(e.getKey() + ".curve.csv"), csv(all, true));
        }
        pool.shutdown();
        Path brain = BrainExport.write(runId, variants, rows, arenas, seed0, seeds);
        System.out.printf(Locale.ROOT, "campaign: %d variants x %d seeds x %d rounds in %.1f s -> %s%nbrain bundle -> %s%n", variants.size(), seeds, variants.values().iterator().next().rounds, (System.nanoTime() - t0) / 1e9, out.toAbsolutePath(), brain.toAbsolutePath());
        if (variants.values().stream().anyMatch(c -> c.playerV2)) System.out.println("player planner: " + PlayerGoap.psReport());
        if (variants.values().stream().anyMatch(c -> c.record > 0)) System.out.println("replays -> " + replays.toAbsolutePath());
    }

    static Result run(ArenaConfig c, Replay rp) {
        List<Map<String, Object>> rows = new ArrayList<>();
        Arena a = new Arena(c, null);
        if (rp != null) a.rec = rp;
        a.runRounds(c.rounds, row -> {
            int r = ((Number) row.get("round")).intValue();
            if (rp != null) { rp.end(a, r, String.valueOf(row.get("outcome"))); if (r + 1 >= c.record) a.rec = null; }
            rows.add(row);
            progress();
        });
        return new Result(rows, a);
    }

    // ---- progress bar: one line per 5% of the campaign's rounds (all variants and seeds), with an ETA ----
    private static final java.util.concurrent.atomic.AtomicLong done = new java.util.concurrent.atomic.AtomicLong();
    private static volatile long total = 1, started;
    private static void progress() {
        long d = done.incrementAndGet(), step = Math.max(1, total / 20);
        if (d % step != 0 && d != total) return;
        int w = 30, f = (int) (w * d / Math.max(1, total));
        double el = (System.nanoTime() - started) / 1e9, eta = d > 0 ? el * (total - d) / d : 0;
        System.out.printf(Locale.ROOT, "progress [%s%s] %3d%%  %d/%d rounds  %.0fs elapsed, ~%.0fs left%n", "#".repeat(f), "-".repeat(w - f), 100 * d / Math.max(1, total), d, total, el, eta);
    }

    /** Raw rows, or the mean over seeds per round (numeric columns). */
    /** A cell with a comma or quote (a map or list printed in it) is quoted, so the columns stay aligned. */
    static String cell(Object v) { String t = String.valueOf(v); return t.contains(",") || t.contains("\"") ? "\"" + t.replace("\"", "\"\"") + "\"" : t; }

    static String csv(List<Map<String, Object>> rows, boolean curve) {
        List<String> cols = new ArrayList<>(rows.get(0).keySet());
        StringBuilder b = new StringBuilder(String.join(",", cols)).append('\n');
        if (!curve) { for (var r : rows) { for (String k : cols) b.append(cell(r.get(k))).append(k.equals(cols.get(cols.size() - 1)) ? "\n" : ","); } return b.toString(); }
        TreeMap<Integer, List<Map<String, Object>>> by = new TreeMap<>();
        for (var r : rows) by.computeIfAbsent(((Number) r.get("round")).intValue(), k -> new ArrayList<>()).add(r);
        for (var e : by.entrySet()) {
            for (String k : cols) {
                Object f = e.getValue().get(0).get(k);
                if (k.equals("outcome")) b.append(e.getValue().size());
                else if (f instanceof Number) b.append(String.format(Locale.ROOT, "%.4f", e.getValue().stream().mapToDouble(r -> r.get(k) == null ? 0 : ((Number) r.get(k)).doubleValue()).average().orElse(0)));
                else b.append(cell(f));
                b.append(k.equals(cols.get(cols.size() - 1)) ? "\n" : ",");
            }
        }
        return b.toString();
    }
}
