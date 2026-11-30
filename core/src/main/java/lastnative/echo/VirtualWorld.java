package lastnative.echo;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import lastnative.core.Api.Vec;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.function.BiFunction;

/**
 * The authoritative registry: exactly one of body or virtual record is live per ID, a (dimension, region) index,
 * a priority tick budget, tombstones and one JSON file per region.
 */
public final class VirtualWorld {
    public static final double REGION = 256, ACTIVATE = 96, DEACTIVATE = 128, URGENT = 256;
    public static final long CADENCE = 100;
    static final int WORK_PER_RECORD = 64;
    /** Save file bucket: 32x32 chunks (512 blocks) per dimension. */
    static final double BUCKET = 512;

    public record Viewer(String dim, Vec pos) {}
    private record Due(long tick, UUID id) {}
    private record Saved(List<Virtual> records) {}

    private final Map<UUID, Virtual> records = new HashMap<>();
    /** id -> activation tick */
    private final Map<UUID, Long> live = new HashMap<>();
    private final Set<UUID> dead = new LinkedHashSet<>();
    private final Map<String, Set<UUID>> index = new HashMap<>();
    private final Map<UUID, Long> dueAt = new HashMap<>();
    private final TreeSet<Due> due = new TreeSet<>(Comparator.comparingLong(Due::tick).thenComparing(Due::id));
    private final VirtualSim.Terrain terrain;
    /** Save buckets changed since the last save/load; only these are rewritten. */
    private final Set<String> dirty = new HashSet<>();
    /** Directory the buckets on disk match, or null. */
    private Path saved;

    public VirtualWorld(VirtualSim.Terrain terrain) { this.terrain = terrain; }

    public VirtualSim.Terrain terrain() { return terrain; }
    /** The record of an ID; for a live one it is the last synced snapshot. */
    public Virtual get(UUID id) { return records.get(id); }
    public boolean isLive(UUID id) { return live.containsKey(id); }
    public boolean isDead(UUID id) { return dead.contains(id); }
    public int size() { return records.size(); }
    /** No attack on the activation tick. */
    public boolean mayAttack(UUID id, long now) { Long since = live.get(id); return since != null && now > since; }

    private static String region(Virtual v) {
        return v.dim() + "|" + (int) Math.floor(v.pos().x() / REGION) + "|" + (int) Math.floor(v.pos().z() / REGION);
    }

    private static String bucket(Virtual v) {
        return v.dim() + "|" + (int) Math.floor(v.pos().x() / BUCKET) + "|" + (int) Math.floor(v.pos().z() / BUCKET);
    }

    private static String fileName(String bucket) {
        return "region_" + bucket.replaceAll("[^A-Za-z0-9-]", "_") + ".json";
    }

    /** Spawn: false for an ID that already exists or has died. */
    public boolean add(Virtual v) {
        if (records.containsKey(v.id()) || dead.contains(v.id())) return false;
        put(v, v.lastSimTick());
        return true;
    }

    private void put(Virtual v, long nextDue) {
        unindex(v.id());
        dirty.add(bucket(v));
        records.put(v.id(), v);
        index.computeIfAbsent(region(v), k -> new LinkedHashSet<>()).add(v.id());
        if (!live.containsKey(v.id())) { dueAt.put(v.id(), nextDue); due.add(new Due(nextDue, v.id())); }
    }

    private void unindex(UUID id) {
        Virtual old = records.get(id);
        if (old != null) {
            dirty.add(bucket(old));
            Set<UUID> set = index.get(region(old));
            if (set != null) { set.remove(id); if (set.isEmpty()) index.remove(region(old)); }
        }
        Long d = dueAt.remove(id);
        if (d != null) due.remove(new Due(d, id));
    }

    public void kill(UUID id) {
        unindex(id);
        records.remove(id);
        live.remove(id);
        dead.add(id);
    }

    public void objective(UUID id, Explore.Objective o) {
        Virtual v = records.get(id);
        if (v != null && !live.containsKey(id)) put(v.withObjective(o), v.lastSimTick());
    }

    public List<Virtual> nearby(String dim, Vec pos, double radius) {
        List<Virtual> out = new ArrayList<>();
        for (int i = (int) Math.floor((pos.x() - radius) / REGION); i <= (int) Math.floor((pos.x() + radius) / REGION); i++)
            for (int j = (int) Math.floor((pos.z() - radius) / REGION); j <= (int) Math.floor((pos.z() + radius) / REGION); j++)
                for (UUID id : index.getOrDefault(dim + "|" + i + "|" + j, Set.of())) {
                    Virtual v = records.get(id);
                    if (Math.hypot(v.pos().x() - pos.x(), v.pos().z() - pos.z()) <= radius) out.add(v);
                }
        return out;
    }

    /**
     * Hands the record to a body. legal gets (route position, posError) and returns an unseen standable position, or null when
     * the region is not entity-ticking or nothing fits; then the record stays virtual and the caller retries later.
     */
    public Optional<Virtual> activate(UUID id, long now, BiFunction<Vec, Float, Vec> legal) {
        Virtual v = records.get(id);
        if (v == null || live.containsKey(id)) return Optional.empty();
        v = VirtualSim.advance(v, now, terrain, WORK_PER_RECORD * 16).state();
        put(v, v.lastSimTick() + CADENCE);
        if (v.lastSimTick() < now) return Optional.empty();
        Vec at = legal.apply(v.pos(), v.posError());
        if (at == null || Math.hypot(at.x() - v.pos().x(), at.z() - v.pos().z()) > Math.max(4, v.posError())) return Optional.empty();
        Virtual body = new Virtual(v.id(), v.dim(), at, 0, v.health(), v.activity(), v.objective(), v.plan(), v.stepStarted(), now,
            v.memory(), v.rngState(), v.open());
        unindex(id);
        live.put(id, now);
        put(body, now);
        return Optional.of(body);
    }

    /** Keeps a live Echo's snapshot current (position, health, plan) so a save never loses it. */
    public void sync(Virtual body) { if (live.containsKey(body.id())) put(body, body.lastSimTick()); }

    /** Writes the body's state first; the caller then removes the body. body.lastSimTick must be the current tick. */
    public void deactivate(Virtual body) {
        if (live.remove(body.id()) != null) put(body, body.lastSimTick());
    }

    /**
     * Advances due records within maxWork units: a quarter goes to the oldest (no starvation), then records near a viewer,
     * then the oldest again. Returns the work used.
     */
    public int tick(long now, List<Viewer> viewers, int maxWork) {
        int used = oldest(now, maxWork / 4);
        for (Viewer p : viewers) for (Virtual v : nearby(p.dim(), p.pos(), URGENT)) {
            if (used >= maxWork) return used;
            if (!live.containsKey(v.id()) && v.lastSimTick() < now) used += run(v, now, maxWork - used);
        }
        return used + oldest(now, maxWork - used);
    }

    private int oldest(long now, int budget) {
        int used = 0;
        while (used < budget && !due.isEmpty() && due.first().tick() <= now)
            used += run(records.get(due.first().id()), now, budget - used);
        return used;
    }

    private int run(Virtual v, long now, int budget) {
        var r = VirtualSim.advance(v, now, terrain, Math.min(budget, WORK_PER_RECORD));
        Virtual n = r.state();
        put(n, n.lastSimTick() < now ? now : now + CADENCE); // behind: stays in line for the next tick
        return Math.max(1, r.work());
    }

    /** Ticks the most overdue record is past due. */
    public long lag(long now) { return due.isEmpty() ? 0 : Math.max(0, now - due.first().tick()); }

    /** Rewrites only dirty buckets (all of them when dir differs from the last save/load), then tombstones and terrain. */
    public void save(Path dir) throws IOException {
        Files.createDirectories(dir);
        Path abs = dir.toAbsolutePath().normalize();
        boolean full = !abs.equals(saved);
        Map<String, List<Virtual>> buckets = new HashMap<>();
        for (Virtual v : records.values()) buckets.computeIfAbsent(bucket(v), k -> new ArrayList<>()).add(v);
        Gson gson = new com.google.gson.GsonBuilder().serializeSpecialFloatingPointValues().create(); // a NaN must never crash the server tick
        Set<String> keep = new HashSet<>();
        for (var e : buckets.entrySet()) {
            Path file = dir.resolve(fileName(e.getKey()));
            keep.add(file.getFileName().toString());
            if (full || dirty.contains(e.getKey()) || !Files.exists(file))
                write(file, gson.toJson(new Saved(e.getValue())));
        }
        write(dir.resolve("dead.json"), gson.toJson(dead.stream().map(UUID::toString).toList()));
        write(dir.resolve("terrain.json"), gson.toJson(terrain.entries()));
        try (var files = Files.newDirectoryStream(dir, "region_*.json")) {
            for (Path f : files) if (!keep.contains(f.getFileName().toString())) Files.delete(f);
        }
        dirty.clear();
        saved = abs;
    }

    private static void write(Path file, String text) throws IOException {
        Path tmp = file.resolveSibling(file.getFileName() + ".tmp");
        Files.writeString(tmp, text, StandardCharsets.UTF_8);
        Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
    }

    /** Everything loads as virtual; a missing directory gives an empty world. A broken file throws. */
    public static VirtualWorld load(Path dir) throws IOException {
        Gson gson = new Gson();
        VirtualWorld w = new VirtualWorld(new VirtualSim.Terrain());
        if (!Files.isDirectory(dir)) return w;
        try {
            Path t = dir.resolve("terrain.json"), d = dir.resolve("dead.json");
            if (Files.exists(t)) for (var e : gson.fromJson(Files.readString(t), JsonObject.class).entrySet())
                w.terrain.entries().put(e.getKey(), e.getValue().getAsFloat());
            if (Files.exists(d)) for (String s : gson.fromJson(Files.readString(d), String[].class)) w.dead.add(UUID.fromString(s));
            try (var files = Files.newDirectoryStream(dir, "region_*.json")) {
                for (Path f : files) for (Virtual v : gson.fromJson(Files.readString(f), Saved.class).records()) w.add(v);
            }
        } catch (RuntimeException e) {
            throw new IOException("broken virtual world in " + dir + ": " + e.getMessage(), e);
        }
        w.dirty.clear();
        w.saved = dir.toAbsolutePath().normalize();
        return w;
    }
}
