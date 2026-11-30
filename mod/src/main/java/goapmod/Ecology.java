package goapmod;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import lastnative.core.Api.Vec;
import lastnative.core.Organism;
import lastnative.echo.EchoConfig;
import lastnative.echo.Explore;
import lastnative.echo.Fact;
import lastnative.echo.FactStore;
import lastnative.echo.Population;
import lastnative.echo.SpotChooser;
import lastnative.echo.Territory;
import lastnative.echo.Virtual;
import lastnative.echo.VirtualSim;
import lastnative.echo.VirtualWorld;
import lastnative.mod.Actors;
import lastnative.mod.OrganismEntity;
import lastnative.mod.Overseer;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;

/**
 * The population around the players. Each member is either a virtual record or one physical actor with the same id, never both.
 * Virtual time is overworld game time; an actor's time is the registry clock. Never loads or generates a chunk. Server thread only.
 */
final class Ecology {
    static final double SEED_RADIUS = 384;
    static final long SEED_EVERY = 100, HANDOFF_EVERY = 20, ADVANCE_EVERY = 1200, TERRITORY_EVERY = 100; // every 5 s (was 1 s, for speed): hunt orders react within 5 s; colony plans keep Territory.PLAN_EVERY
    /** Time a player must spend in one region (10 minutes) before it counts as a base. */
    static final long SETTLED = 12000;

    private final Session s;
    private final Actors actors;
    private final Path dir;
    private final Population pop;
    private final VirtualWorld world;
    private final Territory territory = new Territory(false);
    /** Knowledge and objective waiting for the new actor's mind. */
    private final Map<String, Virtual> arriving = new HashMap<>();
    /** /echo at: the test harness wants its one creature only. */
    boolean suspended;
    private final Map<Population.Key, Territory.HuntOrder> hunts = new HashMap<>();
    private long ticks;
    /** Ticks players spent per region "x,z". */
    private final Map<String, Long> dwell = new HashMap<>();

    Ecology(Session s, Actors actors) throws IOException {
        this.s = s;
        this.actors = actors;
        dir = s.worldFile("echo-ecology");
        Path file = dir.resolve("population.json");
        pop = Files.exists(file) ? Population.fromJson(Files.readString(file))
            : new Population(s.server.overworld().getSeed(), Population.Rules.DEFAULT, now());
        territory.advisor(new lastnative.learn.Advisor() { // Bayesian strategy learner, gated by /echo mode
            public double factor(String a, double[] x) { return s.territoryMoa.mode() == lastnative.goap.MoaCost.Learning.OFF ? 1 : s.territoryBayes.factor(a, x); }
            public void learn(String a, double[] x, boolean w) { var md = s.territoryMoa.mode(); if (md == lastnative.goap.MoaCost.Learning.LEARN || md == lastnative.goap.MoaCost.Learning.COLD) s.territoryBayes.learn(a, x, w); }
        });
        if (actors.config != null) configure(actors.config);
        world = VirtualWorld.load(dir.resolve("virtual"));
        Path places = dir.resolve("bases.json");
        if (Files.exists(places)) new Gson().fromJson(Files.readString(places), JsonObject.class).entrySet()
            .forEach(e -> dwell.put(e.getKey(), e.getValue().getAsLong()));
        reconcile();
    }

    /** Live: rules first, the colony tunables depend on the region size. */
    void configure(EchoConfig c) {
        pop.rules(c.rules());
        c.apply(pop);
    }

    private long now() { return s.server.overworld().getGameTime(); }

    /** After a restart or crash: deaths stay deaths, everybody living starts virtual. */
    private void reconcile() {
        for (Organism o : List.copyOf(actors.records())) {
            UUID id = UUID.fromString(o.id);
            if (!o.alive) { if (world.get(id) != null) bury(id); continue; }
            if (!o.eco) continue;
            Overseer a = actors.get(o.id);
            if (world.get(id) == null && !world.isDead(id)) world.add(Virtual.fresh(id, o.dim, o.pos, now()));
            if (a != null) store(a);
        }
        for (var cell : pop.cells()) for (var member : List.copyOf(cell.members())) {
            if (world.isDead(member.id())) pop.die(member.id(), now());
            else if (world.get(member.id()) == null) world.add(fresh(member.id(), cell.key()));
        }
    }

    private Virtual fresh(UUID id, Population.Key region) {
        double size = pop.rules().regionSize();
        var r = new Random(id.getMostSignificantBits() ^ id.getLeastSignificantBits());
        return Virtual.fresh(id, Actors.OVERWORLD, new Vec((region.x() + r.nextDouble()) * size, 64, (region.z() + r.nextDouble()) * size), now());
    }

    private void apply(List<Population.Event> events) {
        for (var e : events) switch (e.what()) {
            case SEEDED, BIRTH -> world.add(fresh(e.id(), e.region()));
            case DEATH, FAILED -> {
                Overseer a = actors.get(e.id().toString());
                if (a != null) actors.retire(a, "ecology");
                world.kill(e.id());
            }
            case DEPART -> pop.travelling().stream().filter(g -> g.members().stream().anyMatch(m -> m.id().equals(e.id()))).findFirst().ifPresent(g -> {
                double size = pop.rules().regionSize();
                give(e.id(), new Explore.Objective(g.why(), new Vec((g.to().x() + .5) * size, 64, (g.to().z() + .5) * size), .8, g.arrives() + Territory.OBJECTIVE_TTL));
            });
            case ARRIVE -> { }
        }
    }

    private void give(UUID id, Explore.Objective o) {
        if (!world.isLive(id)) { world.objective(id, o); return; }
        for (Mind m : s.minds()) if (m.behaviour.uid.equals(id)) m.behaviour.objective = shift(o, actors.clock() - now());
    }

    private static Explore.Objective shift(Explore.Objective o, long by) {
        return o == null ? null : new Explore.Objective(o.kind(), o.target(), o.priority(), o.expiry() + by);
    }

    private static Fact shift(Fact f, long by) {
        return new Fact(f.origin(), f.observer(), f.sender(), f.kind(), f.subject(), f.at(), f.dim(), f.seenTick() + by, f.confidence(), f.radius(),
            f.expiry() + by, f.source(), f.due() > 0 ? f.due() + by : 0);
    }

    /** The new mind of an activated member takes over what the record knew. */
    void restore(Mind m) {
        Virtual v = arriving.remove(m.ov.o.id);
        if (v == null) return;
        long by = actors.clock() - now();
        for (Fact f : v.memory().all()) m.behaviour.facts.add(shift(f, by), actors.clock());
        copyKin(v.memory().kin(), m.behaviour.facts.kin(), by);
        m.behaviour.objective = shift(v.objective(), by);
    }

    /** Kin knowledge is carried across the virtual handoff (a fresh FactStore starts empty); confidence restarts from the sighting. */
    private static void copyKin(lastnative.echo.Kin from, lastnative.echo.Kin to, long by) {
        for (var e : from.all()) {
            if (e.at() == null) continue;
            to.observe(e.id(), e.territory(), e.at(), e.dim(), e.health(), e.activity(), e.seen() + by);
            for (int i = 0; i < e.sent(); i++) to.sentTo(e.id());
            for (int i = 0; i < e.helped(); i++) to.coop(e.id(), true);
            for (int i = 0; i < e.failed(); i++) to.coop(e.id(), false);
        }
    }

    /** The record as the body is now. */
    private Virtual snapshot(Overseer a) {
        UUID id = UUID.fromString(a.o.id);
        Virtual v = world.get(id);
        OrganismEntity body = a.body;
        if (body != null) a.sync(body);
        FactStore memory = v.memory();
        Explore.Objective objective = v.objective();
        long by = now() - actors.clock();
        for (Mind m : s.minds()) if (m.ov == a) {
            memory = new FactStore(id);
            for (Fact f : m.behaviour.facts.all()) memory.add(shift(f, by), now());
            copyKin(m.behaviour.facts.kin(), memory.kin(), by);
            objective = shift(m.behaviour.objective, by);
        }
        float health = (float) Math.max(1, Math.min(Virtual.MAX_HEALTH, a.o.health / actors.c.health * Virtual.MAX_HEALTH));
        return new Virtual(id, v.dim(), a.o.pos, 0, health, v.activity(), objective, List.of(), now(), now(), memory, a.o.rng, v.open());
    }

    /** /echo spawn: a live Echo becomes a real colony member of its home region (counts toward capacity, breeds, defends, hunts). */
    void adopt(Overseer a) {
        if (suspended || a.o.home == null) return;
        UUID id = UUID.fromString(a.o.id);
        var events = new ArrayList<Population.Event>();
        pop.adopt(keyAt(a.o.home), id, now(), events);
        world.add(Virtual.fresh(id, a.o.dim, a.o.home, now()));
        a.o.eco = true;
        a.auto = false;
        world.activate(id, now(), (pos, error) -> a.o.pos);
    }

    /** Physical to virtual: the record is written first, then the actor leaves the registry. */
    private void store(Overseer a) {
        UUID id = UUID.fromString(a.o.id);
        // after a restart the record is not live: it already holds the state synced before the shutdown
        if (world.isLive(id)) world.deactivate(snapshot(a));
        actors.release(a);
    }

    /** Virtual to physical, only on a loaded, ticking, unseen spot; otherwise the record stays virtual. */
    private void embody(ServerLevel lv, Virtual v) {
        if (!lv.isPositionEntityTicking(Overseer.pos(new Vec(v.pos().x(), 64, v.pos().z())))) return;
        var o = new Organism();
        o.id = v.id().toString();
        o.eco = true;
        o.placed = true;
        o.dim = Actors.OVERWORLD;
        o.pos = o.home = v.pos();
        o.rng = v.rngState();
        o.health = v.health() / Virtual.MAX_HEALTH * actors.c.health;
        Overseer a = actors.add(o);
        if (a == null) return;
        a.auto = false;
        // searched from the sky so the surface is found whatever height the route was recorded at
        var body = world.activate(v.id(), now(), (pos, error) -> {
            Vec top = new Vec(pos.x(), lv.getMaxBuildHeight(), pos.z());
            Vec spot = a.findSpot(lv, top, Math.max(4, error));
            return spot != null ? spot : fallbackSpot(lv, pos, Math.max(4, error), v.id().getLeastSignificantBits() ^ ticks);
        });
        if (body.isPresent()) {
            o.pos = o.home = body.get().pos();
            if (a.spawnAt(lv, o.pos) != null) { arriving.put(o.id, body.get()); return; }
            world.deactivate(body.get());
        }
        actors.release(a);
    }

    /** Open ground has no spot out of every line of sight: take one behind the players' view cone or behind terrain (see SpotChooser). */
    private Vec fallbackSpot(ServerLevel lv, Vec near, double radius, long seed) {
        var players = lv.players().stream().filter(p -> !p.isSpectator()).toList();
        if (players.isEmpty()) return null;
        var viewers = players.stream().map(p -> { var e = p.getEyePosition(); var l = p.getLookAngle();
            return new SpotChooser.Viewer(e.x, e.y, e.z, l.x, l.y, l.z); }).toList();
        var rng = new Random(seed);
        var cands = new ArrayList<SpotChooser.Candidate>();
        var spots = new ArrayList<Vec>();
        for (int i = 0; i < 32; i++) {
            double a = rng.nextDouble() * Math.PI * 2, r = Math.sqrt(rng.nextDouble()) * radius;
            int x = (int) Math.floor(near.x() + Math.cos(a) * r), z = (int) Math.floor(near.z() + Math.sin(a) * r);
            if (lv.getChunkSource().getChunkNow(x >> 4, z >> 4) == null) continue;
            int y = lv.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, x, z);
            var at = new BlockPos(x, y, z);
            if (!lv.getBlockState(at.below()).blocksMotion() || !lv.getBlockState(at).getCollisionShape(lv, at).isEmpty()
                || !lv.getBlockState(at.above()).getCollisionShape(lv, at.above()).isEmpty() || !lv.getFluidState(at).isEmpty()) continue;
            var head = new Vec3(x + .5, y + 1.5, z + .5);
            boolean hidden = true;
            for (var p : players) if (lv.clip(new ClipContext(p.getEyePosition(), head, ClipContext.Block.VISUAL, ClipContext.Fluid.NONE, p)).getType() == HitResult.Type.MISS) hidden = false;
            cands.add(new SpotChooser.Candidate(x + .5, y, z + .5, lv.getMaxLocalRawBrightness(at), hidden));
            spots.add(Vec.cell(x, y, z));
        }
        int best = SpotChooser.best(cands, viewers);
        return best < 0 ? null : spots.get(best);
    }

    private static String place(Population.Key k) { return k.x() + "," + k.z(); }

    /** Where players live: where they respawn, and where they have spent a long time. */
    private Set<Population.Key> bases(List<ServerPlayer> players) {
        Set<Population.Key> out = new LinkedHashSet<>();
        for (var p : players) {
            var bed = p.getRespawnPosition();
            if (bed != null && p.getRespawnDimension() == Level.OVERWORLD) out.add(pop.keyAt(bed.getX(), bed.getZ()));
        }
        dwell.forEach((k, t) -> {
            String[] xz = k.split(",");
            if (t >= SETTLED) out.add(new Population.Key(Integer.parseInt(xz[0]), Integer.parseInt(xz[1])));
        });
        return out;
    }

    /** The nearest colony with adults to spare may send a scout towards each known base (its own chance and interval rules). */
    private void expeditions(List<ServerPlayer> players, long now) {
        List<Population.Event> events = new ArrayList<>();
        double size = pop.rules().regionSize();
        for (var to : bases(players)) {
            var from = pop.cells().stream().filter(c -> !c.key().equals(to) && pop.adults(c, now) >= 3)
                .min(Comparator.comparingDouble(c -> c.key().blocks(to, size))).orElse(null);
            if (from != null) pop.expedition(UUID.nameUUIDFromBytes(place(to).getBytes(StandardCharsets.UTF_8)), from.key(), to, now, events);
        }
        apply(events);
    }

    private double nearest(List<ServerPlayer> players, Vec at) {
        return players.stream().mapToDouble(p -> Math.hypot(p.getX() - at.x(), p.getZ() - at.z())).min().orElse(Double.MAX_VALUE);
    }

    private long physical() { return actors.all().stream().filter(a -> a.o.eco).count(); }

    void tick() {
        if (suspended || !actors.switches.enabled) return;
        ticks++;
        long now = now();
        ServerLevel lv = s.server.overworld();
        List<ServerPlayer> players = lv.players().stream().filter(p -> !p.isSpectator()).toList(); // a dead player still anchors the colony: it respawns here
        if (ticks % SEED_EVERY == 1) for (var p : players) {
            apply(pop.around(p.getX(), p.getZ(), SEED_RADIUS, now));
            dwell.merge(place(pop.keyAt(p.getX(), p.getZ())), SEED_EVERY, Long::sum);
        }
        if (ticks % ADVANCE_EVERY == 0) expeditions(players, now);
        if (ticks % HANDOFF_EVERY == 0) {
            for (Overseer a : List.copyOf(actors.all())) {
                if (!a.o.eco) continue;
                OrganismEntity body = a.body;
                if (body == null || nearest(players, Overseer.vec(body.position())) > VirtualWorld.DEACTIVATE) store(a);
                else if (ticks % SEED_EVERY == 0 && world.isLive(UUID.fromString(a.o.id))) world.sync(snapshot(a));
            }
            // one per pass, and half the actor slots stay free for /echo spawn
            if (physical() < actors.switches.maxActors / 2) players.stream()
                .flatMap(p -> world.nearby(Actors.OVERWORLD, Overseer.vec(p.position()), VirtualWorld.ACTIVATE).stream())
                .filter(v -> !world.isLive(v.id())).skip(ticks / HANDOFF_EVERY % 4).findFirst().ifPresent(v -> embody(lv, v));
        }
        if (ticks % ADVANCE_EVERY == 0)
            apply(pop.advance(now, k -> players.stream().anyMatch(p -> pop.keyAt(p.getX(), p.getZ()).equals(k)), 4));
        if (ticks % SEED_EVERY == 50) presence();
        if (ticks % TERRITORY_EVERY == 0) {
            List<Population.Event> events = new ArrayList<>();
            var homes = bases(players);
            for (var c : pop.cells()) territory.knownBase(c.key(), homes.contains(c.key()));
            var step = territory.step(pop, now, k -> pop.cell(k) == null ? 0 : Math.min(1, pop.resistance(pop.cell(k), now) / 4), events, source());
            for (var issued : step.issued()) {
                var cell = pop.cell(issued.region());
                if (cell != null) for (var member : cell.members()) give(member.id(), issued.objective());
            }
            long clock = actors.clock();
            double size = pop.rules().regionSize();
            for (var h : step.hunts()) { // each Echo gets its job; the order comes again with strike = true when the pack goes in
                hunts.put(h.region(), h);
                long expiry = h.expiry() + clock - now();
                for (var e : h.roles().entrySet()) {
                    if (!world.isLive(e.getKey())) { world.objective(e.getKey(), new Explore.Objective("hunt", e.getValue().spot(), .9, h.expiry())); continue; }
                    for (Mind m : s.minds()) if (m.behaviour.uid.equals(e.getKey())) m.behaviour.role(e.getValue(), h.target(), h.at(), h.strike(), expiry, clock);
                }
            }
            for (var o : step.out()) s.say(o, new Vec((o.fromTerritory().x() + .5) * size, 64, (o.fromTerritory().z() + .5) * size), clock);
            apply(events);
        }
        world.tick(now, players.stream().map(p -> new VirtualWorld.Viewer(Actors.OVERWORLD, Overseer.vec(p.position()))).toList(), 256);
    }

    /** Territory presence feedback from the Echoes' own fresh player facts only (never live player positions). */
    private void presence() {
        long clock = actors.clock();
        Map<Population.Key, List<Mind>> in = new HashMap<>();
        for (Mind m : s.minds()) if (m.body() != null) in.computeIfAbsent(home(m), k -> new ArrayList<>()).add(m);
        for (var c : pop.cells()) {
            var seen = in.getOrDefault(c.key(), List.of()).stream().flatMap(m -> m.behaviour.facts.all().stream())
                .filter(f -> f.kind().equals("player") && f.expiry() > clock && clock - f.seenTick() < 1200).max(Comparator.comparingLong(Fact::seenTick));
            territory.observe(c.key(), seen.map(f -> keyAt(f.at())).orElse(null), in.containsKey(c.key()), now());
        }
    }

    /** An Echo of this region hit a player. */
    void injured(Vec at) { territory.injured(keyAt(at), now()); }

    /** terr:in/out/stay/secure. */
    String territoryStats() { return territory.stats(); }

    /** Territorial aggression 0..1 where this Echo stands; .35 is the neutral default. */
    double aggression(Vec at) { return territory.aggression(keyAt(at), now()); }

    /** The Echo's home region (its territory); the body's place only when it has no home. */
    Population.Key home(Mind m) { return keyAt(m.ov.o.home != null ? m.ov.o.home : Overseer.vec(m.body().position())); }

    Population.Key keyAt(Vec at) { return pop.keyAt(at.x(), at.z()); }
    /** U.reward2: a player standing in any Echo colony's region (a nest of kin, not only this Echo's own territory). */
    boolean colonyAt(Vec at) { var c = pop.cell(keyAt(at)); return c != null && c.size() > 0; }

    /** What the territories know: players their members remember, and the members' last known state. Never live world state. */
    private Territory.Source source() {
        return new Territory.Source() {
            @Override public Territory.Sighting target(Population.Key k) {
                long clock = actors.clock();
                return members(k).isEmpty() ? null : s.minds().stream().filter(m -> m.body() != null && k.equals(home(m)))
                    .flatMap(m -> m.behaviour.facts.all().stream()).filter(f -> f.kind().equals("player") && f.expiry() > clock && clock - f.seenTick() < 1200)
                    .max(Comparator.comparingLong(Fact::seenTick)).map(f -> new Territory.Sighting(f.subject(), f.at(), 20)).orElse(null);
            }
            @Override public List<Territory.Known> members(Population.Key k) {
                return s.minds().stream().filter(m -> m.body() != null && k.equals(home(m)))
                    .map(m -> new Territory.Known(m.behaviour.uid, Overseer.vec(m.body().position()), m.body().getHealth() / m.body().getMaxHealth())).toList();
            }
            /** Terrain only (static, like spawn spots): share of feet/chest/head rays clear from the remembered player's eye; 0 when unloaded. */
            @Override public double exposed(Vec spot, Vec player) {
                ServerLevel lv = s.server.overworld();
                int x = (int) Math.floor(spot.x()), z = (int) Math.floor(spot.z());
                if (lv.getChunkSource().getChunkNow(x >> 4, z >> 4) == null) return 0;
                int y = lv.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, x, z);
                var eye = new Vec3(player.x(), player.y() + 1.62, player.z());
                int clear = 0;
                for (double h : new double[] {.3, 1, 1.7}) if (lv.clip(new ClipContext(eye, new Vec3(x + .5, y + h, z + .5), ClipContext.Block.VISUAL, ClipContext.Fluid.NONE,
                    net.minecraft.world.phys.shapes.CollisionContext.empty())).getType() == HitResult.Type.MISS) clear++;
                return clear / 3.0;
            }
        };
    }

    /** Observation only (research trace): the region's live collective hunt strategy and its score ("surround:0.43"), empty when none. */
    String strategyOf(Population.Key k, long clock) {
        var h = k == null ? null : territory.hunt(k);
        return h == null || h.expiry() <= now() ? "" : h.strategy() + (h.strike() ? "" : "(gathering)") + ":" + String.format(java.util.Locale.ROOT, "%.2f", territory.score(k));
    }

    /** The player went down: the killer's running hunt (or the one where it fell) wins. */
    void won(UUID killer, Vec at) { territory.won(keyAt(at), killer, at, now()); }

    /** A hunter asks its territory to regroup. */
    void regroup(UUID echo) { territory.regroup(echo, now()); }

    private void bury(UUID id) {
        world.kill(id);
        pop.die(id, now());
    }

    /** A server death is terminal in the population too. */
    void died(Overseer a) {
        territory.died(UUID.fromString(a.o.id), a.o.pos, now()); // any hunter counts, spawned or not; one death no longer ends the hunt
        if (!a.o.eco) return;
        bury(UUID.fromString(a.o.id));
        save();
    }

    /** Everybody back to virtual; nothing more happens this session. */
    void suspend() {
        for (Overseer a : List.copyOf(actors.all())) if (a.o.eco) store(a);
        suspended = true;
    }

    void save() {
        try {
            world.save(dir.resolve("virtual"));
            Files.writeString(dir.resolve("population.json"), pop.toJson());
            Files.writeString(dir.resolve("bases.json"), new com.google.gson.GsonBuilder().serializeSpecialFloatingPointValues().create().toJson(dwell));
        } catch (IOException e) { GoapMod.LOG.warn("echo ecology not saved: {}", e.getMessage()); }
    }

    void close() {
        for (Overseer a : actors.all()) if (a.o.eco && world.isLive(UUID.fromString(a.o.id))) world.sync(snapshot(a));
        save();
    }

    int records() { return world.size(); }
    int regions() { return pop.cells().size(); }
}
