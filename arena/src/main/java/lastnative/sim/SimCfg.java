package lastnative.sim;

import com.google.gson.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/** Typed access to config/optimization/scenarios.json (classpath /last_native_config/optimization/scenarios.json or a file). Missing keys fail loudly: the sim has no built-in defaults. */
public final class SimCfg {
    public static final String RESOURCE = "/last_native_config/optimization/scenarios.json";
    public final JsonObject root;
    private SimCfg(JsonObject root) { this.root = root; }

    public static SimCfg load() {
        try (Reader r = new InputStreamReader(Objects.requireNonNull(SimCfg.class.getResourceAsStream(RESOURCE), RESOURCE), StandardCharsets.UTF_8)) { return new SimCfg(JsonParser.parseReader(r).getAsJsonObject()); }
        catch (IOException e) { throw new UncheckedIOException(e); }
    }
    public static SimCfg load(Path file) throws IOException { return new SimCfg(JsonParser.parseString(Files.readString(file)).getAsJsonObject()); }

    /** Dotted path lookup, e.g. "body.gravity". */
    public JsonElement get(String path) {
        JsonElement e = root;
        for (String k : path.split("\\.")) {
            if (!e.isJsonObject() || !e.getAsJsonObject().has(k)) throw new IllegalArgumentException("scenarios.json missing key " + path);
            e = e.getAsJsonObject().get(k);
        }
        return e;
    }
    public boolean has(String path) { try { get(path); return true; } catch (IllegalArgumentException e) { return false; } }
    private final java.util.concurrent.ConcurrentHashMap<String, Double> cache = new java.util.concurrent.ConcurrentHashMap<>();
    public double num(String path) { return cache.computeIfAbsent(path, p -> get(p).getAsDouble()); }
    public int integer(String path) { return (int) Math.round(num(path)); }
    public String str(String path) { return get(path).getAsString(); }
    public JsonObject obj(String path) { return get(path).getAsJsonObject(); }
    public List<String> strings(String path) { List<String> o = new ArrayList<>(); get(path).getAsJsonArray().forEach(x -> o.add(x.getAsString())); return o; }
    public double[] range(String path) { JsonArray a = get(path).getAsJsonArray(); return new double[]{a.get(0).getAsDouble(), a.get(1).getAsDouble()}; }
    public double[] nums(String path) { JsonArray a = get(path).getAsJsonArray(); double[] o = new double[a.size()]; for (int i = 0; i < o.length; i++) o[i] = a.get(i).getAsDouble(); return o; }
    public Set<String> keys(String path) { return new LinkedHashSet<>(obj(path).keySet()); }
}
