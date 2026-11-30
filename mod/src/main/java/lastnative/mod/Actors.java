package lastnative.mod;

import java.util.*;
import java.util.function.Consumer;
import lastnative.core.Config;
import lastnative.core.Organism;
import lastnative.echo.EchoConfig;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.core.BlockPos;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.Difficulty;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.BlockHitResult;

/**
 * Registry of every Echo, keyed by organism id: one Overseer (state, body, world view, feeds) per living one, tombstones for
 * the dead. All actors share one tick clock. Main thread only.
 */
public final class Actors {
    public static final String OVERWORLD = "minecraft:overworld";

    /** enabled = kill switch, ecology = population simulation (both from config/echo_entity.json). */
    public static final class Switches {
        public boolean enabled = true, ecology = true;
        public int maxActors = 12;
    }

    public final MinecraftServer server;
    public final Config c;
    public final Switches switches = new Switches();
    /** The last good config/echo_entity.json; null until one loads (built-in defaults then apply). */
    public EchoConfig config;
    final OrganismData data;
    private final Map<String, Overseer> live = new LinkedHashMap<>();
    private long clock;
    /** Called once when an actor dies in the world. */
    public Consumer<Overseer> onDeath = a -> {};

    Actors(MinecraftServer server) {
        this.server = server;
        c = Overseer.loadConfig();
        String report = reload();
        if (report.startsWith("echoreload=error")) LastNative.LOG.error(report);
        data = server.overworld().getDataStorage().computeIfAbsent(OrganismData.factory(), OrganismData.KEY);
        for (Organism o : data.all.values()) clock = Math.max(clock, o.tick);
        for (Organism o : data.all.values()) if (o.alive) { Overseer a = new Overseer(this, o); a.restored = o.placed; live.put(o.id, a); }
        // a world without the ecology keeps the single organism it always had; death is terminal, so never a second one
        if (data.all.isEmpty() && !switches.ecology) add(new Organism());
        LastNative.LOG.info("The Last Native: {} living, {} dead", live.size(), data.all.size() - live.size());
    }

    /** Reads config/echo_entity.json again (written with defaults when missing). A bad file keeps the values in force. */
    public String reload() {
        try {
            EchoConfig next = EchoConfig.load(FabricLoader.getInstance().getConfigDir().resolve("echo_entity.json"));
            config = next;
            switches.enabled = next.enabled;
            switches.ecology = next.ecology;
            return "echoreload=ok enabled=" + next.enabled + ",ecology=" + next.ecology + ",averageColonySize=" + next.averageColonySize
                + ",maxColonySize=" + next.maxColonySize + ",aggression=" + next.aggression + ",ecologyScale=" + next.ecologyScale;
        } catch (Exception e) { return "echoreload=error " + e.getMessage(); }
    }

    public long clock() { return clock; }
    public boolean peaceful() { return server.getWorldData().getDifficulty() == Difficulty.PEACEFUL; }
    /** Living actors in creation order. */
    public Collection<Overseer> all() { return Collections.unmodifiableCollection(live.values()); }
    public Overseer get(String id) { return live.get(id); }
    public boolean has(Overseer a) { return a != null && live.get(a.o.id) == a; }
    /** Every organism ever registered, dead ones included. */
    public Collection<Organism> records() { return Collections.unmodifiableCollection(data.all.values()); }

    /** Registers a new organism. Null when the id already exists (a dead id never returns) or the cap is reached. */
    public Overseer add(Organism o) {
        if (data.all.containsKey(o.id) || live.size() >= switches.maxActors) return null;
        o.ownStream();
        o.maxHealth = c.health;
        if (!o.placed) o.health = c.health;
        o.tick = clock;
        Overseer a = new Overseer(this, o);
        data.all.put(o.id, o);
        live.put(o.id, a);
        data.setDirty();
        return a;
    }

    /** Terminal removal without a body death (admin or simulation): tombstoned. */
    public void retire(Overseer a, String cause) {
        discard(a);
        a.o.die(cause);
        bury(a);
    }

    /** Hands an actor back to the simulation: no tombstone, the record leaves this registry. */
    public void release(Overseer a) {
        discard(a);
        live.remove(a.o.id);
        data.all.remove(a.o.id);
        data.setDirty();
    }

    private void discard(Overseer a) {
        OrganismEntity body = a.body;
        a.body = null;
        if (body != null) { a.o.pos = Overseer.vec(body.position()); a.o.health = body.getHealth(); body.discard(); }
    }

    void bury(Overseer a) {
        live.remove(a.o.id);
        a.o.history.clear();
        a.o.inventory.clear();
        data.setDirty();
        server.overworld().getDataStorage().save();
    }

    void tick() {
        clock++;
        if (!switches.enabled) { for (Overseer a : live.values()) if (a.body != null) { a.sync(a.body); discard(a); } return; }
        for (Overseer a : List.copyOf(live.values())) a.tick();
        if (clock % (long) c.saveInterval == 0) data.setDirty();
    }

    void onBreak(ServerPlayer p, BlockPos bp, BlockState s) { for (Overseer a : live.values()) a.onBreak(p, bp, s); }
    void onUse(ServerPlayer p, Overseer.InteractionHandRef hand, BlockHitResult hit) { for (Overseer a : live.values()) a.onUse(p, hand, hit); }
    void onAttack(ServerPlayer p) { for (Overseer a : live.values()) a.onAttack(p); }
    void onUnload(Entity e) { for (Overseer a : live.values()) a.onUnload(e); }
    void shutdown() {
        for (Overseer a : live.values()) if (a.body != null) a.sync(a.body);
        data.setDirty();
    }
}
