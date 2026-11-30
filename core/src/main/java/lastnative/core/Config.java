package lastnative.core;

import com.google.gson.*;
import java.io.*;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/** All values live in last-native/config/*.json. Params (the typed fields) is generated from those files at build time; never put a tunable in Java. */
public class Config extends Params {
    private static final JsonObject DEFAULTS = new JsonObject();
    private static final JsonObject SPACE = resource("optimization/search_space").getAsJsonObject("parameters");
    static { for (String g : GROUPS) DEFAULTS.add(g, resource(g)); }

    public Config() { merge(DEFAULTS); }

    private static JsonObject resource(String name) {
        try (Reader r = new InputStreamReader(Objects.requireNonNull(Config.class.getResourceAsStream("/last_native_config/" + name + ".json"), name), StandardCharsets.UTF_8)) {
            return JsonParser.parseReader(r).getAsJsonObject();
        } catch (IOException e) { throw new UncheckedIOException(e); }
    }
    public static List<Field> params() { return Arrays.stream(Params.class.getFields()).filter(f -> f.isAnnotationPresent(G.class)).toList(); }

    /** Accepts {"group":{"name":v}}, {"group.name":v}, {"group.map.KEY":v}, {"group.array.0":v} or bare {"name":v}. Unknown keys fail. */
    public Config merge(JsonObject o) {
        for (var e : o.entrySet()) {
            if (GROUPS.contains(e.getKey()) && e.getValue().isJsonObject()) e.getValue().getAsJsonObject().entrySet().forEach(x -> set(e.getKey() + "." + x.getKey(), x.getValue()));
            else if (!e.getKey().equals("version")) set(e.getKey(), e.getValue());
        }
        return this;
    }
    @SuppressWarnings("unchecked")
    private void set(String key, JsonElement v) {
        String[] k = key.split("\\.", 3); String name = k.length == 1 ? k[0] : k[1];
        try {
            Field f = Params.class.getField(name);
            if (k.length > 1 && !f.getAnnotation(G.class).value().equals(k[0])) throw new NoSuchFieldException(key);
            if (k.length < 3) {
                Object val = Organism.GSON.fromJson(v, f.getGenericType());
                if (val instanceof Map<?, ?> m && f.get(this) instanceof Map<?, ?> old) { Map<Object, Object> all = new LinkedHashMap<>(old); all.putAll(m); val = all; }
                f.set(this, val);
            } else if (f.get(this) instanceof double[] a) a[Integer.parseInt(k[2])] = v.getAsDouble();
            else ((Map<String, Object>) f.get(this)).put(k[2], v.getAsDouble());
        } catch (ReflectiveOperationException | RuntimeException e) { throw new IllegalArgumentException("bad config key " + key + " = " + v, e); }
    }
    /** Numeric leaves as group.name[.KEY] -> value. */
    public Map<String, Double> flat() {
        Map<String, Double> out = new LinkedHashMap<>();
        for (Field f : params()) try {
            String n = f.getAnnotation(G.class).value() + "." + f.getName();
            switch (f.get(this)) {
                case Double d -> out.put(n, d);
                case double[] a -> { for (int i = 0; i < a.length; i++) out.put(n + "." + i, a[i]); }
                case Map<?, ?> m -> m.forEach((x, y) -> { if (y instanceof Number d) out.put(n + "." + x, d.doubleValue()); });
                case null, default -> { }
            }
        } catch (IllegalAccessException e) { throw new IllegalStateException(e); }
        return out;
    }
    /** Empty = valid. Bounds come from search_space.json; a map or array leaf may use its parent's entry. */
    public List<String> problems() {
        List<String> out = new ArrayList<>();
        flat().forEach((k, v) -> {
            JsonObject p = SPACE.getAsJsonObject(SPACE.has(k) || k.split("\\.").length < 3 ? k : k.substring(0, k.indexOf('.', k.indexOf('.') + 1)));
            if (p == null) out.add(k + " has no bounds in search_space.json");
            else if (!(v >= p.get("lo").getAsDouble() && v <= p.get("hi").getAsDouble())) out.add(k + "=" + v + " outside " + p);
        });
        return out;
    }
    private Config checked() {
        List<String> p = problems();
        if (!p.isEmpty()) throw new IllegalArgumentException(String.join("; ", p));
        return this;
    }
    public static Config parse(String json) {
        JsonElement e = JsonParser.parseString(json);
        return (e.isJsonObject() ? new Config().merge(e.getAsJsonObject()) : new Config()).checked();
    }
    /** A file of overrides, or a directory of group.json files; whatever is missing keeps its default. */
    public static Config load(Path p) throws IOException {
        if (!Files.isDirectory(p)) return parse(Files.readString(p));
        JsonObject all = new JsonObject();
        for (String g : GROUPS) if (Files.exists(p.resolve(g + ".json"))) all.add(g, JsonParser.parseString(Files.readString(p.resolve(g + ".json"))));
        return new Config().merge(all).checked();
    }
    public void write(Path dir) throws IOException {
        Files.createDirectories(dir);
        Gson g = new GsonBuilder().setPrettyPrinting().create();
        JsonObject all = tree();
        for (String n : GROUPS) Files.writeString(dir.resolve(n + ".json"), g.toJson(all.get(n)));
    }
    /** {"group":{"name":value}} */
    public JsonObject tree() {
        JsonObject all = new JsonObject();
        GROUPS.forEach(g -> all.add(g, new JsonObject()));
        for (Field f : params()) try { all.getAsJsonObject(f.getAnnotation(G.class).value()).add(f.getName(), Organism.GSON.toJsonTree(f.get(this))); }
        catch (IllegalAccessException e) { throw new IllegalStateException(e); }
        return all;
    }
    public String hash() { return "2-" + Integer.toHexString(tree().toString().hashCode()); }

    public double speed(Api.Mode m) {
        return switch (m) { case SNEAK -> sneakSpeed; case CRAWL -> crawlSpeed; case WALK -> walkSpeed; case RUN -> runSpeed; case CLIMB_SLOW -> climbSlowSpeed;
            case CLIMB_FAST -> climbFastSpeed; case HURRIED_CRAWL -> hurriedCrawlSpeed; default -> 0; };
    }
    /** Locomotion source level; hard zero for silent modes. */
    public double noise(Api.Mode m) {
        if (m.silent) return 0;
        return switch (m) { case WALK -> walkNoise; case RUN -> runNoise; case CLIMB_FAST -> climbFastNoise; case HURRIED_CRAWL -> hurriedCrawlNoise; default -> 0; };
    }
}
