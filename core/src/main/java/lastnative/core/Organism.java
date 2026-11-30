package lastnative.core;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import lastnative.core.Api.*;
import java.util.*;

/** The one logical organism: plain persistent state. The Minecraft entity is only its body. Saved as one JSON string. */
public class Organism {
    public static final Gson GSON = new GsonBuilder().serializeSpecialFloatingPointValues().create();
    public int version = 1;
    public String id = UUID.randomUUID().toString();
    public boolean alive = true, placed = false;
    /** eco = lent by the population simulation; lead = owns the world-level memory file. */
    public boolean eco, lead;
    public String dim = "minecraft:overworld";
    public Vec pos = Vec.ZERO, home = Vec.ZERO;
    public double health = 400, maxHealth = 400;
    public long tick, deathTick = -1, rng = 42, lastHurt = -1_000_000;
    public Vec deathPos;
    public String deathCause;
    public Act act = Act.WAIT;
    public Map<Drive, Double> drives = new EnumMap<>(Drive.class);
    public List<Event> history = new ArrayList<>();         // bounded to 200
    public List<String> inventory = new ArrayList<>();      // MC layer: serialized stolen stacks

    public double d(Drive k) { return drives.getOrDefault(k, 0.0); }
    public void d(Drive k, double v) { drives.put(k, Api.clamp(v)); }
    public double hp() { return health / Math.max(1, maxHealth); }
    /** Deterministic persisted splitmix64 in [0,1). All core randomness goes through here. */
    public double rand() {
        long z = (rng += 0x9E3779B97F4A7C15L);
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L; z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return ((z ^ (z >>> 31)) >>> 11) * 0x1.0p-53;
    }
    /** Own random stream from the id, set once: the default seed would make every Echo roll the same dice. */
    public void ownStream() { if (rng == 42) { UUID u = UUID.fromString(id); rng = u.getMostSignificantBits() ^ u.getLeastSignificantBits(); } }
    public void event(Event e) { history.add(e); if (history.size() > 200) history.remove(0); }
    /** Terminal. Idempotent; nothing in core ever sets alive back to true. */
    public void die(String cause) {
        if (!alive) return;
        alive = false; health = 0; deathTick = tick; deathPos = pos; deathCause = cause;
        event(new Event(EventKind.DIED, tick, pos, null, 1));
    }
    public String save() { return GSON.toJson(this); }
    public static Organism load(String s) { return GSON.fromJson(s, Organism.class); }
}
