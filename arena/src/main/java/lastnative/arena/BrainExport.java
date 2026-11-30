package lastnative.arena;

import com.google.gson.*;
import java.nio.file.*;
import java.time.Instant;
import java.util.*;
import java.util.regex.*;

/** Writes the trained-brain bundle of a Campaign run (schema: docs/research/arena-v3.md, "Brain bundle"). Read-only on the learners; no Nav/path weights. */
final class BrainExport {
    static final Gson G = new GsonBuilder().serializeSpecialFloatingPointValues().create();

    /** rows/arenas per variant, all seeds. Returns the bundle file. */
    static Path write(String runId, Map<String, ArenaConfig> cfgs, Map<String, List<Map<String, Object>>> rows, Map<String, List<Arena>> arenas, long seed0, int seeds) throws java.io.IOException {
        JsonObject b = new JsonObject();
        b.addProperty("schemaVersion", 1);
        b.addProperty("runId", runId);
        b.add("seeds", G.toJsonTree(new long[] {seed0, seed0 + seeds - 1}));
        b.addProperty("arenaVersion", "v3");
        b.addProperty("date", Instant.now().toString());
        b.add("variants", G.toJsonTree(cfgs.keySet()));
        JsonObject eval = new JsonObject(), moa = new JsonObject();
        for (var e : rows.entrySet()) {
            var l = e.getValue();
            JsonObject v = new JsonObject();
            v.addProperty("deathPct", pct(l, "kill"));
            v.addProperty("lootPct", pct(l, "looted"));
            v.addProperty("escapePct", pct(l, "fled"));
            v.addProperty("echoKillsPerRound", mean(l, "p_kills"));
            v.addProperty("echoDeathsPerRound", mean(l, "deaths"));
            v.addProperty("rounds", l.size());
            eval.add(e.getKey(), v);
            for (var n : List.of("talk", "territory", "hunter")) moa.add(e.getKey() + "/" + n, table(arenas.get(e.getKey()), n));
        }
        b.add("eval", eval);
        b.add("moa", moa);
        ArenaConfig first = cfgs.values().iterator().next();
        b.add("coop", coop(first));
        JsonObject gear = new JsonObject();
        try {
            gear.addProperty("gear", (String) ArenaConfig.class.getField("gear").get(first));
            gear.addProperty("gearPower", (Double) ArenaConfig.class.getField("gearPower").get(first));
            for (String cn : List.of("lastnative.arena.Gear", "lastnative.arena.Player", "lastnative.arena.PlayerGoap"))
                try { gear.add("tiers", G.toJsonTree(Class.forName(cn).getDeclaredField("TIERS").get(null))); break; } catch (ReflectiveOperationException | RuntimeException ignored) { }
            b.add("gear", gear);
        } catch (ReflectiveOperationException | RuntimeException ignored) { }
        Path dir = Path.of(System.getProperty("arena.brains", "build/brains"));
        Files.createDirectories(dir);
        Path f = dir.resolve(runId + ".json");
        Files.writeString(f, G.toJson(b));
        JsonObject ptr = new JsonObject();
        ptr.addProperty("latest", f.getFileName().toString());
        ptr.addProperty("runId", runId);
        ptr.addProperty("date", b.get("date").getAsString());
        Files.writeString(dir.resolve("latest.json"), G.toJson(ptr));
        return f;
    }

    static double mean(List<Map<String, Object>> l, String k) {
        return Math.round(1000 * l.stream().map(r -> r.get(k)).filter(Objects::nonNull).mapToDouble(o -> ((Number) o).doubleValue()).average().orElse(0)) / 1000.0;
    }
    static double pct(List<Map<String, Object>> l, String k) { return Math.round(1000 * 100 * mean(l, k)) / 1000.0; }

    /** Sum of the learner's per-action arms over every seed of the variant, plus the outcome count. */
    static JsonObject table(List<Arena> as, String name) {
        Map<String, int[]> arms = new TreeMap<>();
        int outcomes = 0;
        for (Arena a : as) {
            var m = switch (name) { case "talk" -> a.learners.talk; case "territory" -> a.learners.territoryMoa; default -> a.learners.hunter; };
            outcomes += m.outcomes();
            m.stats().arms().forEach((k, v) -> { int[] s = arms.computeIfAbsent(k, x -> new int[4]); s[0] += v.support(); s[1] += v.worked(); s[2] += v.censored(); s[3] += v.other(); });
        }
        JsonObject o = new JsonObject(), t = new JsonObject();
        arms.forEach((k, s) -> {
            JsonObject r = new JsonObject();
            r.addProperty("support", s[0]); r.addProperty("worked", s[1]); r.addProperty("censored", s[2]); r.addProperty("other", s[3]);
            r.addProperty("rate", s[0] == 0 ? .5 : Math.round(1000.0 * s[1] / s[0]) / 1000.0);
            t.add(k, r);
        });
        o.addProperty("outcomes", outcomes);
        o.add("arms", t);
        return o;
    }

    /** Values of every ArenaConfig field in the `// ---- coop ----` block: static String[] COOP_FIELDS if the config declares one, else the block in the source. */
    static JsonObject coop(ArenaConfig c) {
        List<String> names = new ArrayList<>();
        try { names.addAll(Arrays.asList((String[]) ArenaConfig.class.getField("COOP_FIELDS").get(null))); } catch (ReflectiveOperationException | RuntimeException e) {
            try {
                String src = Files.readString(Path.of("arena/src/main/java/lastnative/arena/ArenaConfig.java"));
                int i = src.indexOf("// ---- coop ----");
                if (i >= 0) {
                    int j = src.indexOf("// ----", i + 10);
                    Matcher m = Pattern.compile("public\\s+(?:final\\s+)?[\\w<>,\\[\\] ]+?\\s+([\\w\\s,=.\"'-]+);").matcher(src.substring(i, j < 0 ? src.length() : j));
                    while (m.find()) for (String part : m.group(1).split(",")) { String n = part.split("=")[0].trim(); if (n.matches("\\w+")) names.add(n); }
                }
            } catch (java.io.IOException ignored) { }
        }
        JsonObject o = new JsonObject();
        for (String n : names) try { o.add(n, G.toJsonTree(ArenaConfig.class.getField(n).get(c))); } catch (ReflectiveOperationException | RuntimeException ignored) { }
        return o;
    }
}
