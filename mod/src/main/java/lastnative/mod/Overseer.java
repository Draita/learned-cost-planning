package lastnative.mod;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import lastnative.core.Api.*;
import lastnative.core.Api.SoundType;
import lastnative.core.Config;
import lastnative.core.Organism;
import lastnative.nav.Exposure;
import lastnative.nav.Nav;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.tags.ItemTags;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.item.*;
import net.minecraft.world.level.block.*;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.Vec3;

/** Server-side state of one actor (see Actors): its organism, truth about players, sound and change feeds, materialisation. Main thread only. */
public final class Overseer {
    public static final Path CONFIG_DIR = FabricLoader.getInstance().getConfigDir().resolve("echo_entity");

    private static final class Track { Vec pos; Vec vel = Vec.ZERO; boolean ground; double stride, fall; long lastBreak = -9999, lastPlace = -9999, lastAttack = -9999; } // const: never-happened sentinels
    private record Pend(BlockPos a, BlockPos b, Block block, UUID player, long tick) {}
    public record InteractionHandRef(net.minecraft.world.InteractionHand hand) {}

    public final MinecraftServer server;
    public final Actors actors;
    public final Organism o;
    public final Config c;
    public McWorld wv;
    public OrganismEntity body;
    public final List<Sound> sounds = new ArrayList<>();
    public final List<BlockChange> changes = new ArrayList<>();
    public List<PlayerTruth> players = List.of();
    public final Map<String, ServerPlayer> byId = new HashMap<>();
    public boolean auto = true;
    /** Loaded from the save with a position: the first materialisation uses that spot. */
    boolean restored;
    private final Map<UUID, Track> tracks = new HashMap<>();
    private final List<Pend> pending = new ArrayList<>();
    private long snd;

    Overseer(Actors actors, Organism o) {
        this.actors = actors; this.server = actors.server; this.c = actors.c; this.o = o;
        o.maxHealth = c.health; o.health = Math.min(o.health, o.maxHealth);
    }

    /** config/echo_entity/<group>.json, written with defaults when absent. */
    static Config loadConfig() {
        try {
            if (!Files.isDirectory(CONFIG_DIR)) new Config().write(CONFIG_DIR);
            return Config.load(CONFIG_DIR);
        } catch (IOException | RuntimeException e) { LastNative.LOG.error("echo_entity config invalid, using defaults: {}", e.getMessage()); }
        return new Config();
    }

    // ---- helpers ----
    public static Vec vec(Vec3 v) { return new Vec(v.x, v.y, v.z); }
    public static Vec3 v3(Vec v) { return new Vec3(v.x(), v.y(), v.z()); }
    public static BlockPos pos(Vec v) { return BlockPos.containing(v.x(), v.y(), v.z()); }
    public ServerLevel level() { return server.getLevel(ResourceKey.create(Registries.DIMENSION, ResourceLocation.parse(o.dim))); }
    public boolean owns(Entity e) { return e == body; }
    /** The view of the actor's level, created on first use. */
    public McWorld world(ServerLevel lv) {
        if (wv == null || wv.lv != lv) wv = new McWorld(lv, this);
        return wv;
    }
    public ServerPlayer player(String id) { return id == null ? null : byId.get(id); }
    public List<Sound> takeSounds(long after) { return sounds.stream().filter(s -> s.id() > after).toList(); }
    public long lastSoundId() { return snd; }
    public List<BlockChange> takeChanges() { List<BlockChange> r = List.copyOf(changes); changes.clear(); return r; }

    // ---- player-derived events ----
    private void addSound(SoundType t, Vec at, double strength, String mat, double dur, ServerPlayer p) {
        sounds.add(new Sound(++snd, t, at, o.tick, strength, mat, dur, p.getStringUUID()));
        if (sounds.size() > c.soundLimit) sounds.remove(0);
    }
    private void change(BlockPos bp, String m, boolean placed, ServerPlayer p) {
        BlockChange b = new BlockChange(Vec.cell(bp.getX(), bp.getY(), bp.getZ()), m, placed, p.getStringUUID());
        if (wv != null) wv.terrainChanged();
        changes.add(b);
        if (changes.size() > c.changeLimit) changes.remove(0);
    }
    private double str(String k) { return c.playerSoundStrength.get(k); }
    private double dur(String k) { return c.playerSoundDuration.get(k); }
    private boolean relevant(ServerPlayer p) { return o.alive && o.placed && p.serverLevel() == level(); }
    private Track track(ServerPlayer p) { return tracks.computeIfAbsent(p.getUUID(), k -> new Track()); }
    private static String key(Block b) { return BuiltInRegistries.BLOCK.getKey(b).getPath(); }

    public void onBreak(ServerPlayer p, BlockPos bp, BlockState s) {
        if (!relevant(p)) return;
        addSound(SoundType.BREAK, Vec.cell(bp.getX(), bp.getY(), bp.getZ()), str("BREAK"), key(s.getBlock()), dur("BREAK"), p);
        change(bp, key(s.getBlock()), false, p);
        track(p).lastBreak = o.tick;
    }
    public void onUse(ServerPlayer p, InteractionHandRef hand, BlockHitResult hit) {
        if (!relevant(p)) return;
        BlockPos bp = hit.getBlockPos();
        BlockState s = p.serverLevel().getBlockState(bp);
        Block b = s.getBlock();
        if (!p.isShiftKeyDown() && (b instanceof DoorBlock || b instanceof TrapDoorBlock || b instanceof FenceGateBlock || b instanceof ChestBlock || b instanceof BarrelBlock || b instanceof ShulkerBoxBlock))
            addSound(SoundType.DOOR, Vec.cell(bp.getX(), bp.getY(), bp.getZ()), str("DOOR"), key(b), dur("DOOR"), p);
        else if (p.getItemInHand(hand.hand()).getItem() instanceof BlockItem bi)
            pending.add(new Pend(bp.relative(hit.getDirection()), bp, bi.getBlock(), p.getUUID(), o.tick));
    }
    public void onAttack(ServerPlayer p) {
        if (!relevant(p)) return;
        addSound(SoundType.COMBAT, vec(p.position()), str("COMBAT"), "", dur("COMBAT"), p);
        track(p).lastAttack = o.tick;
    }

    // ---- main tick ----
    public void tick() {
        if (!o.alive) return;
        ServerLevel lv = level();
        if (lv == null) return;
        if (wv == null || wv.lv != lv) wv = new McWorld(lv, this);
        if (o.tick % (long) c.worldCacheInterval == 0) wv.clear();
        buildPlayers(lv);
        checkPlacements(lv);
        if (!o.placed) {
            if (players.isEmpty()) return;
            PlayerTruth pt = players.get(0);
            double a = o.rand() * Math.PI * 2, d = c.placeMinDistance + o.rand() * c.placeSpread;
            o.pos = new Vec(pt.pos().x() + Math.cos(a) * d, pt.pos().y(), pt.pos().z() + Math.sin(a) * d);
            o.home = o.pos; o.placed = true; o.dim = lv.dimension().location().toString();
            actors.data.setDirty(); server.overworld().getDataStorage().save();
        }
        o.tick = actors.clock();
        sounds.removeIf(s -> o.tick - s.tick() > c.soundRetention);
        if (body == null && auto && o.tick % 20 == 0) materialise(lv);
    }

    private void buildPlayers(ServerLevel lv) {
        List<PlayerTruth> out = new ArrayList<>();
        byId.clear();
        for (ServerPlayer p : lv.players()) {
            if (!p.isAlive() || p.isSpectator()) continue;
            Track t = track(p);
            Vec pos = vec(p.position());
            Vec vel = t.pos == null ? Vec.ZERO : pos.sub(t.pos);
            footsteps(p, t, pos, vel);
            t.pos = pos; t.vel = vel; t.ground = p.onGround();
            if (!p.onGround()) t.fall = p.fallDistance;
            boolean fly = p.getAbilities().flying || p.isFallFlying();
            double viewRange = 16.0 * Math.min(p.requestedViewDistance(), server.getPlayerList().getViewDistance()); // const: chunk width
            out.add(new PlayerTruth(p.getStringUUID(), pos, vel, vec(p.getLookAngle()), activity(p, t, pos, vel), armed(p), p.isSleeping(), p.isShiftKeyDown(), fly, vec(p.getEyePosition()), viewRange, lv.dimension().location().toString()));
            byId.put(p.getStringUUID(), p);
        }
        players = out;
        tracks.keySet().removeIf(k -> lv.getPlayerByUUID(k) == null);
    }

    private static boolean armed(ServerPlayer p) {
        for (ItemStack s : List.of(p.getMainHandItem(), p.getOffhandItem()))
            if (s.is(ItemTags.SWORDS) || s.is(ItemTags.AXES) || s.getItem() instanceof BowItem || s.getItem() instanceof CrossbowItem || s.getItem() instanceof TridentItem) return true;
        return false;
    }

    private void footsteps(ServerPlayer p, Track t, Vec pos, Vec vel) {
        if (t.pos == null) return;
        if (p.onGround() && !t.ground && t.fall > c.playerLandMinFall) {
            addSound(SoundType.LAND, pos, Math.min(1, c.playerLandBase + t.fall * c.playerLandPerBlock), below(p, pos), dur("LAND"), p);
            t.fall = 0;
        }
        if (!p.onGround() || p.isShiftKeyDown() || p.getAbilities().flying) return;
        t.stride += Math.hypot(vel.x(), vel.z());
        if (t.stride >= (p.isSprinting() ? c.playerStrideSprint : c.playerStrideWalk)) {
            t.stride = 0;
            addSound(SoundType.STEP, pos, str(p.isSprinting() ? "STEP_RUN" : "STEP_WALK"), below(p, pos), dur("STEP"), p);
        }
    }
    private static String below(ServerPlayer p, Vec pos) { return key(p.serverLevel().getBlockState(BlockPos.containing(pos.x(), pos.y() - .2, pos.z())).getBlock()); } // const: probe just below the feet

    private Activity activity(ServerPlayer p, Track t, Vec pos, Vec vel) {
        if (p.isSleeping()) return Activity.SLEEP;
        if (o.tick - t.lastAttack < c.fightWindow) return Activity.FIGHT;
        if (o.tick - t.lastBreak < c.mineWindow) return Activity.MINE;
        if (o.tick - t.lastPlace < c.buildWindow) return Activity.BUILD;
        double sp = Math.hypot(vel.x(), vel.z());
        if (sp < c.stillSpeed) return Activity.STILL;
        Vec to = o.pos.sub(pos), horiz = new Vec(to.x(), 0, to.z());
        double dist = horiz.len(), radial = horiz.norm().dot(vel);
        if (dist < c.pursueDistance && sp > c.activeSpeed && radial > c.pursueRadial * sp) return Activity.PURSUE;
        if (dist < c.approachDistance && radial > c.approachRadial * sp) return Activity.APPROACH;
        if (dist < c.approachDistance && radial < -c.approachRadial * sp) return Activity.AVOID;
        Vec home = vec(Vec3.atCenterOf(p.serverLevel().getSharedSpawnPos())).sub(pos), h = new Vec(home.x(), 0, home.z());
        if (sp > c.homeMinSpeed && h.len() > c.homeNearDistance && h.norm().dot(vel) > c.homeRadial * sp) return Activity.RETURN_HOME;
        if (sp > c.homeMinSpeed && h.len() < c.homeFarDistance && h.norm().dot(vel) < -c.homeRadial * sp) return Activity.LEAVE_HOME;
        return sp > c.activeSpeed ? Activity.TRAVEL : Activity.EXPLORE;
    }

    private void checkPlacements(ServerLevel lv) {
        for (Pend q : pending) {
            if (o.tick - q.tick() < 1) continue;
            ServerPlayer p = (ServerPlayer) lv.getPlayerByUUID(q.player());
            BlockPos at = lv.getBlockState(q.a()).is(q.block()) ? q.a() : lv.getBlockState(q.b()).is(q.block()) ? q.b() : null;
            if (p == null || at == null) continue;
            addSound(SoundType.PLACE, Vec.cell(at.getX(), at.getY(), at.getZ()), str("PLACE"), key(q.block()), dur("PLACE"), p);
            change(at, key(q.block()), true, p);
            track(p).lastPlace = o.tick;
        }
        pending.removeIf(q -> o.tick - q.tick() >= 1);
    }

    // ---- body lifecycle ----
    private void materialise(ServerLevel lv) {
        if (!o.placed || players.isEmpty()) return;
        BlockPos bp = pos(o.pos);
        double sim = server.getPlayerList().getSimulationDistance() * 16.0; // const: blocks per chunk
        if (!lv.isPositionEntityTicking(bp)) return;
        if (players.stream().noneMatch(p -> Math.hypot(p.pos().x() - o.pos.x(), p.pos().z() - o.pos.z()) <= sim)) return;
        Vec spot = restored && Nav.walkable(wv, o.pos.bx(), o.pos.by(), o.pos.bz(), (int) c.bodyCells) ? o.pos : findSpot(lv);
        restored = false;
        if (spot == null) return;
        spawnAt(lv, spot);
    }

    /** The one place a body is created. */
    public OrganismEntity spawnAt(ServerLevel lv, Vec spot) {
        OrganismEntity e = LastNative.ORGANISM.create(lv);
        if (e == null) return null;
        e.moveTo(spot.x(), spot.y(), spot.z(), (float) (o.rand() * 360), 0);
        body = e;
        e.bind(this);
        if (!lv.addFreshEntity(e)) { body = null; return null; }
        if (wv == null || wv.lv != lv) wv = new McWorld(lv, this);
        return e;
    }

    private Vec findSpot(ServerLevel lv) { return findSpot(lv, o.pos, c.materialiseRadius); }

    /** A loaded, standable spot within radius of near that no player can see; null when none. Never loads a chunk. */
    public Vec findSpot(ServerLevel lv, Vec near, double radius) {
        if (wv == null || wv.lv != lv) wv = new McWorld(lv, this);
        buildPlayers(lv);
        int cells = (int) c.bodyCells, up = (int) c.groundUp, down = (int) c.groundDown;
        int tries = (int) c.spawnAttempts, sUp = (int) c.spawnSearchUp, depth = (int) c.spawnSearchDepth;
        for (int i = 0; i < tries; i++) {
            double a = o.rand() * Math.PI * 2, r = Math.sqrt(o.rand()) * radius;
            int x = (int) Math.floor(near.x() + Math.cos(a) * r), z = (int) Math.floor(near.z() + Math.sin(a) * r);
            if (lv.getChunkSource().getChunkNow(x >> 4, z >> 4) == null) continue; // const: chunk shift
            int top = lv.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, x, z);
            int y0 = (int) Math.min(top, near.y() + sUp);
            for (int y = y0; y > y0 - depth; y--) {
                if (!Nav.walkable(wv, x, y, z, cells)) continue;
                Vec s = Vec.cell(x, y, z);
                if (Math.hypot(s.x() - near.x(), s.z() - near.z()) <= radius && hidden(s)) return s;
                break;
            }
        }
        return null;
    }
    private boolean hidden(Vec s) {
        for (PlayerTruth p : players) {
            double d = p.pos().dist(s);
            if (d < c.spawnMinPlayerDistance) return false;
            if (p.eye().dist(s) <= p.visibleRange(c) && Exposure.shown(wv, s, Mode.WALK.height, OrganismEntity.DEF.bodyWidth, p.eye(), null, 0, c) > 0) return false;
        }
        return true;
    }

    public void onUnload(Entity e) {
        if (e != body) return;
        sync(body);
        body = null;
        actors.data.setDirty();
    }
    /** Copy authoritative body state into the logical organism. */
    public void sync(OrganismEntity e) {
        o.pos = vec(e.position()); o.health = e.getHealth(); o.maxHealth = e.getMaxHealth();
    }
    public void onDeath(OrganismEntity e, String cause) {
        sync(e);
        o.die(cause);
        LastNative.LOG.info("The Last Native {} died at {} ({})", o.id, o.pos, cause);
        actors.bury(this);
        actors.onDeath.accept(this);
    }
}
