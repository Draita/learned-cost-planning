package goapmod;

import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.*;
import lastnative.core.Api.Vec;
import lastnative.core.Api.WorldView;
import lastnative.core.Organism;
import lastnative.echo.Comms;
import lastnative.echo.Population;
import lastnative.echo.Pressure;
import lastnative.echo.Signal;
import lastnative.echo.Talk;
import lastnative.echo.Territory;
import lastnative.goap.DirectorHunt;
import lastnative.goap.HuntBrain;
import lastnative.goap.HuntLog;
import lastnative.goap.HuntModel;
import lastnative.goap.Memory;
import lastnative.goap.MoaCost;
import lastnative.goap.Spatial;
import lastnative.goap.Tune;
import lastnative.mod.Actors;
import lastnative.mod.LastNative;
import lastnative.mod.OrganismEntity;
import lastnative.mod.Overseer;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.level.storage.LevelResource;
import playerpredictor.FabricPredictor;
import playerpredictor.PlayerPredictor;
import playerpredictor.Predictor2;

/** Everything the Echoes share (mode, learners, predictor, hunt log) and the /echo operations over them. Server thread only. */
final class Session {
    enum Ctl { BLIND, DIRECTOR, BOTH }

    static final PlayerPredictor.Learned NONE = new PlayerPredictor.Learned(List.of(), Map.of());

    final MinecraftServer server;
    Ctl mode = Ctl.BOTH;
    private boolean debug, off;
    HuntLog huntLog;
    HuntModel huntModel;
    /** Per-player hunt budget and the one message dispatcher, shared by all Echoes. */
    final Pressure pressure = new Pressure(Pressure.Limits.DEFAULT);
    final Comms comms;
    final Metrics metrics;
    /** Null until the first tick, or when switched off in echo_entity.json. */
    Ecology ecology;
    private boolean ecologyTried;
    /** The lead Echo's memory, kept in the world file and inherited by /echo at replacements. */
    final Memory world = new Memory();
    private final Map<String, Mind> minds = new LinkedHashMap<>();
    /** All Echoes' hunt planning per server tick: 10 ms, each search capped at 8 ms (lag fix 2026-11-29: replans stacked to 2-11 s stalls). */
    final lastnative.goap.PlanBudget planBudget = new lastnative.goap.PlanBudget(10_000_000L);
    static { lastnative.goap.HuntPlanner.NANOS = 8_000_000L; }

    /** The original ranks the places the creature acts on by default; ECHO_PREDICTOR=2 switches it on (it always learns). */
    private final Predictor2 predictor2;
    private final boolean usePredictor2 = "2".equals(System.getenv("ECHO_PREDICTOR"));
    /** MOA online learners (hunter, director, player bot) shared by all Echoes; logs in ECHO_MOA_DIR or the world folder. */
    final lastnative.goap.MoaCost hunterMoa, directorMoa, botMoa, talkMoa, territoryMoa, breakOffMoa;
    /** Territory strategy learner (won the A/B vs MoaCost, docs/echoes-experiments.md); territoryMoa keeps the mode switch. */
    lastnative.learn.BayesLogit territoryBayes;
    private Path bayesFile;
    /** Shared communication chooser (one MoaCost for all Echoes) and the sent message -> Talk out id map for usefulness labels. */
    final Talk talk;
    private final lastnative.echo.Outbox outbox;
    private UUID learner; // Predictor 2 learns one player: the first one seen in survival
    /** Research trace (observation only): null = off. Signals sent/received since each Echo's last row. */
    lastnative.echo.ResearchTrace research;
    private final Map<UUID, List<String>> sigOut = new HashMap<>(), sigIn = new HashMap<>();

    Session(MinecraftServer server) {
        this.server = server;
        metrics = new Metrics(this);
        comms = new Comms(server.overworld().getSeed());
        try { world.load(worldFile(Memory.FILE)); } catch (IOException e) { GoapMod.LOG.warn("goap memory not loaded: {}", e.getMessage()); }
        String dir = System.getenv("ECHO_MOA_DIR");
        Path moa = dir != null && !dir.isBlank() ? Path.of(dir) : server.getWorldPath(LevelResource.ROOT);
        seedBrain(moa);
        hunterMoa =HuntBrain.moaFor(moa.resolve("echo-moa-hunter.csv"));
        // the mod advises through CatBoost by default (falls back to MoaCost without a usable model); -Decho.advisor=moa turns it off
        if (System.getProperty(lastnative.learn.HuntAdvice.PROPERTY) == null && System.getenv("ECHO_ADVISOR") == null) System.setProperty(lastnative.learn.HuntAdvice.PROPERTY, "catboost");
        if (lastnative.learn.HuntAdvice.enabled()) {
            // -Decho.advisor=catboost: the hunter advises through the CatBoost model (config/echo_entity/brain/, else the jar) plus a per-world live correction
            String json = null;
            try {
                Path f = net.fabricmc.loader.api.FabricLoader.getInstance().getConfigDir().resolve("echo_entity").resolve("brain").resolve(lastnative.learn.HuntAdvice.MODEL_FILE);
                if (Files.isRegularFile(f)) json = Files.readString(f);
                else try (var in = Session.class.getResourceAsStream("/echo_brain/" + lastnative.learn.HuntAdvice.MODEL_FILE)) { if (in != null) json = new String(in.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8); }
            } catch (IOException e) { GoapMod.LOG.warn("echo hunt model not read: {}", e.getMessage()); }
            GoapMod.LOG.info("echo hunter advisor: {}", lastnative.learn.HuntAdvice.attach(hunterMoa, json, moa.resolve(lastnative.learn.HuntAdvice.JOURNAL)) != null ? "catboost + live correction" : "no usable model, MoaCost");
        }
        directorMoa = DirectorHunt.moaFor(moa.resolve("echo-moa-director.csv"));
        botMoa = lastnative.goap.NpcGoap.moaFor(moa.resolve("echo-moa-bot.csv"));
        talkMoa = Talk.model(moa.resolve("echo-moa-talk.csv"), hunterMoa.mode());
        territoryMoa = new MoaCost(moa.resolve("echo-moa-territory.csv"), Territory.STRATEGIES, Territory.FEATURES, hunterMoa.mode());
        breakOffMoa = new MoaCost(moa.resolve("echo-moa-breakoff.csv"), lastnative.echo.BreakOff.ARMS, lastnative.echo.BreakOff.FEATURES, hunterMoa.mode());
        bayesFile = moa.resolve("echo-bayes-territory.csv");
        territoryBayes = new lastnative.learn.BayesLogit(bayesFile, Territory.STRATEGIES, Territory.FEATURES);
        talk = new Talk(talkMoa);
        outbox = new lastnative.echo.Outbox(comms, talk);
        String log = System.getenv("ECHO_PREDICTOR2_LOG");
        if ("1".equals(System.getenv("TRACE")) || "1".equals(System.getProperty("TRACE"))) traceAll(true);
        predictor2 = new Predictor2(log != null && !log.isBlank() ? Path.of(log) : server.getWorldPath(LevelResource.ROOT).resolve("goap-predictor2.jsonl"));
    }

    /** Learner journals a trained brain may hold (the active file and its previous segment, see MoaCost). */
    static final String[] BRAIN = {"echo-moa-hunter.csv", "echo-moa-talk.csv", "echo-moa-territory.csv", "echo-moa-breakoff.csv", "echo-bayes-territory.csv"};

    /**
     * A world without learning of its own starts from the installed brain: config/echo_entity/brain/ (the Arena's journals, copied
     * there by hand or by the install script), else the brain bundled in the jar (/echo_brain/). A world that already has a
     * journal keeps it; nothing is ever overwritten.
     */
    private static void seedBrain(Path moa) {
        Path brain = net.fabricmc.loader.api.FabricLoader.getInstance().getConfigDir().resolve("echo_entity").resolve("brain");
        for (String name : BRAIN) {
            Path to = moa.resolve(name);
            if (Files.exists(to) || Files.exists(to.resolveSibling(name + ".1"))) continue;
            try {
                int n = 0;
                String from = brain.toString();
                for (String f : new String[] {name + ".1", name}) {
                    Path p = brain.resolve(f);
                    if (Files.isRegularFile(p)) { Files.createDirectories(moa); Files.copy(p, moa.resolve(f)); n++; }
                }
                if (n == 0) for (String f : new String[] {name + ".1", name}) try (var in = Session.class.getResourceAsStream("/echo_brain/" + f)) {
                    if (in != null) { Files.createDirectories(moa); Files.copy(in, moa.resolve(f)); n++; from = "the jar"; }
                }
                if (n > 0) GoapMod.LOG.info("echo brain: {} seeded from {}", name, from);
            } catch (IOException e) { GoapMod.LOG.warn("echo brain: {} not seeded: {}", name, e.getMessage()); }
        }
    }

    /** /echo trace all [on|off]: <world>/echo_entity/research_trace.csv (append, 50 MB cap). */
    String traceAll(boolean on) {
        if (on && research == null) research = new lastnative.echo.ResearchTrace(worldFile("echo_entity/research_trace.csv"));
        else if (!on && research != null) { research.close(); research = null; }
        sigOut.clear(); sigIn.clear();
        return "echotrace all " + (on ? "on " + research.file() : "off");
    }
    void traceOut(UUID echo, String signal) { if (research != null) sigOut.computeIfAbsent(echo, k -> new ArrayList<>()).add(signal); }
    void traceIn(UUID echo, String signal) { if (research != null) sigIn.computeIfAbsent(echo, k -> new ArrayList<>()).add(signal); }
    String drainOut(UUID echo) { var l = sigOut.remove(echo); return l == null ? "" : String.join("|", l); }
    String drainIn(UUID echo) { var l = sigIn.remove(echo); return l == null ? "" : String.join("|", l); }

    Path worldFile(String name) { return server.getWorldPath(LevelResource.ROOT).resolve(name); }

    /** Server thread, every 10 ticks: Predictor 2 learns from the original predictor's samples (survival only, not setup teleports). */
    private void learn() {
        for (ServerPlayer sp : server.getPlayerList().getPlayers()) {
            if (!sp.gameMode.isSurvival() || learner != null && !learner.equals(sp.getUUID())) continue;
            FabricPredictor.view(sp).ifPresent(v -> { learner = sp.getUUID(); predictor2.offer(v, sp); });
        }
    }

    PlayerPredictor.View view(ServerPlayer sp) {
        var v = FabricPredictor.view(sp).orElse(null);
        return v != null && usePredictor2 && sp.getUUID().equals(learner) ? predictor2.merge(v) : v;
    }

    Collection<Mind> minds() { return minds.values(); }

    /** MOA learning switch for all three learners; blind|director|both is a separate setting. */
    String learning(MoaCost.Learning next) {
        for (var m : List.of(hunterMoa, directorMoa, botMoa, talkMoa, territoryMoa, breakOffMoa)) m.mode(next);
        return "learning " + next.name().toLowerCase(Locale.ROOT);
    }

    /** Forgets what was learned: journals are set aside (learn and cold) and every memory is cleared. */
    String resetLearning() {
        for (var m : List.of(hunterMoa, directorMoa, botMoa, talkMoa, territoryMoa, breakOffMoa)) m.reset();
        lastnative.learn.BayesLogit.flush();
        try { java.nio.file.Files.deleteIfExists(bayesFile); } catch (java.io.IOException ignored) { }
        territoryBayes = new lastnative.learn.BayesLogit(bayesFile, Territory.STRATEGIES, Territory.FEATURES);
        memory("reset");
        rebuild();
        return "learning reset";
    }

    // ---- actors ----

    /** One Mind per living actor; the first living one is the lead when none is. */
    private void sync() {
        Actors actors = LastNative.ACTORS;
        if (actors == null) return;
        actors.onDeath = this::died;
        minds.values().removeIf(m -> { if (actors.has(m.ov)) return false; m.save(); m.behaviour.end(); return true; });
        // ecology members come and go, so they never lead: the world memory stays with a resident Echo
        boolean led = actors.all().stream().anyMatch(a -> a.o.lead);
        for (Overseer a : actors.all()) {
            if (!led && !a.o.eco) { a.o.lead = true; led = true; minds.remove(a.o.id); }
            if (!minds.containsKey(a.o.id)) {
                Mind m = new Mind(this, a);
                minds.put(a.o.id, m);
                if (ecology != null) ecology.restore(m);
            }
        }
    }

    /** Death is terminal for the memory too: a dead lead's memory is archived under its id and the world file starts empty. */
    private void died(Overseer a) {
        metrics.deaths++;
        if (ecology != null) ecology.died(a);
        Mind m = minds.remove(a.o.id);
        if (m == null) return;
        m.behaviour.end();
        m.save();
        if (m.memory != world) return;
        try {
            Files.move(worldFile(Memory.FILE), m.file(), StandardCopyOption.REPLACE_EXISTING);
            world.clear();
        } catch (IOException e) { GoapMod.LOG.warn("goap memory not archived: {}", e.getMessage()); }
    }

    /** The bodied Echo closest to this player (any bodied one without a player); null when none. */
    private Mind primary(ServerPlayer p) {
        sync();
        var bodied = minds.values().stream().filter(m -> m.body() != null);
        return p == null ? bodied.findFirst().orElse(null)
            : bodied.min(Comparator.comparingDouble(m -> m.body().level() == p.serverLevel() ? m.body().distanceToSqr(p) : Double.MAX_VALUE)).orElse(null);
    }

    Mind logged() { return minds.values().stream().filter(m -> m.body() != null).findFirst().orElse(null); }

    /** Why nothing can be spawned here, or null. */
    private String refusal(ServerPlayer p) {
        Actors actors = LastNative.ACTORS;
        if (actors == null || p == null) return "no server state or not a player";
        if (!actors.switches.enabled) return "echo disabled";
        if (!p.serverLevel().dimension().location().toString().equals(Actors.OVERWORLD)) return "echo: overworld only";
        return null;
    }

    /** Gives a living, bodiless actor a body at spot. */
    private boolean embody(Overseer a, ServerPlayer p, Vec spot) {
        a.o.placed = true; a.o.pos = spot; a.o.dim = Actors.OVERWORLD;
        return a.spawnAt(p.serverLevel(), spot) != null;
    }

    /** A new organism for this player; null at the cap. */
    private Overseer create(ServerPlayer p, double side) {
        Actors actors = LastNative.ACTORS;
        var o = new Organism();
        o.lead = actors.all().stream().noneMatch(a -> a.o.lead);
        o.dim = Actors.OVERWORLD;
        Overseer a = actors.add(o);
        if (a == null) return null;
        Vec spot = spot(p, a.world(p.serverLevel()), side);
        o.home = spot;
        if (embody(a, p, spot)) return a;
        actors.release(a); // never lived: not a death
        return null;
    }

    /** Spawn 1: an Echo already here is kept; else a living bodiless one is brought here; else a new one. Never revives. */
    String summon(ServerPlayer p) {
        String no = refusal(p);
        if (no != null) return no;
        sync();
        if (minds.values().stream().noneMatch(m -> m.body() != null && !m.ov.o.eco)) {
            Overseer idle = LastNative.ACTORS.all().stream().filter(a -> a.body == null && !a.o.eco).findFirst().orElse(null);
            if (idle == null) { if (create(p, 0) == null) return "spawn failed"; }
            else if (!embody(idle, p, spot(p, idle.world(p.serverLevel()), 0))) return "spawn failed";
        }
        return start();
    }

    /** n brand new Echoes in a row in front of the player. */
    String spawn(ServerPlayer p, int n) {
        String no = refusal(p);
        if (no != null) return no;
        sync();
        List<String> ids = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            Overseer a = create(p, (i % 2 == 0 ? 1 : -1) * 3 * ((i + 1) / 2));
            if (a == null) break;
            if (ecology != null) ecology.adopt(a);
            ids.add(a.o.id.substring(0, 8));
        }
        sync();
        if (!ids.isEmpty()) start();
        return "echospawn=" + ids.size() + "/" + n + " ids=" + String.join(",", ids) + " live=" + LastNative.ACTORS.all().size();
    }

    /** Debug: summon if needed and hand the creature one sighting of this player, so a hunt starts without being seen first. */
    String hunt(ServerPlayer p) {
        String out = summon(p);
        if (!out.startsWith("started")) return out;
        Mind m = primary(p);
        if (m == null) return out;
        m.tipOff = p.getStringUUID();
        m.behaviour.forced = true;
        return "hunt started: the creature now knows where you are (once)";
    }

    /** Test harness: a brand new creature at an exact spot with fresh drives; every other Echo is removed for good. */
    String at(ServerPlayer p, double x, double y, double z) {
        Actors actors = LastNative.ACTORS;
        if (actors == null || p == null) return "goapat=wait";
        if (!actors.switches.enabled || !p.serverLevel().dimension().location().toString().equals(Actors.OVERWORLD)) return "goapat=failed";
        if (ecology != null) ecology.suspend();
        ecologyTried = true;
        sync();
        for (Overseer a : List.copyOf(actors.all())) {
            Mind m = minds.remove(a.o.id);
            if (m != null) { m.save(); m.behaviour.end(); }
            actors.retire(a, "replaced by /echo at");
        }
        var o = new Organism();
        o.pos = o.home = new Vec(x, y, z); o.placed = true; o.lead = true;
        o.dim = Actors.OVERWORLD;
        Overseer a = actors.add(o);
        if (a == null) return "goapat=failed";
        a.auto = false;
        a.world(p.serverLevel());
        if (a.spawnAt(p.serverLevel(), o.pos) == null) return "goapat=failed";
        sync();
        minds.get(o.id).tipOff = p.getStringUUID();
        minds.get(o.id).behaviour.forced = true;
        start();
        return "goapat=ok";
    }

    /** Test harness: one machine readable line. */
    String probe(ServerPlayer p) {
        Mind m = primary(p);
        if (m == null || p == null || m.creature == null || m.ov.wv == null) return "goapprobe=none";
        var ov = m.ov;
        Vec b = Overseer.vec(ov.body.position()), eye = Overseer.vec(p.getEyePosition()), head = Overseer.vec(ov.body.getEyePosition());
        boolean sight = ov.wv.visualClear(eye, head);
        boolean facing = Overseer.vec(p.getLookAngle()).norm().dot(head.sub(eye).norm()) >= .5;
        // last field: 1 when the player faces the body and any part of it (feet, middle, head, both sides) is in line of sight
        boolean los = facing && eye.dist(b) <= ov.c.sightRange && Spatial.seen(ov.wv, eye, b);
        var plan = m.creature.plan();
        // trailing fields, after the original nine: ground posture flips and climbs dropped within 20 ticks of starting
        return String.format(Locale.ROOT, "goapprobe=%.2f %.2f %.2f %d %d %s %s %.1f %d %d %d", b.x(), b.y(), b.z(), sight ? 1 : 0, sight && facing ? 1 : 0,
            plan == null ? "none" : plan.goal().name(), m.issued == null ? "none" : m.issued.mode().name(), p.getHealth(), los ? 1 : 0,
            ov.body.postureFlips(), ov.body.earlyClimbAborts());
    }

    String start() {
        if (primary(null) == null) return "no body, use summon";
        off = false;
        for (Mind m : minds.values()) if (m.body() != null) m.active = true;
        return "started, mode " + mode.name().toLowerCase(Locale.ROOT);
    }

    /** The old brain never takes over: a stopped creature just stands still. */
    String stop() {
        off = true;
        for (Mind m : minds.values()) { m.active = false; m.hold("goap: stopped"); }
        return "stopped: the creature stands still until /echo start";
    }

    String here(ServerPlayer p) {
        Mind m = primary(p);
        if (m == null || m.ov.wv == null || p == null) return "need a body, a player and a loaded world";
        Vec spot = spot(p, m.ov.wv, 0);
        m.body().moveTo(spot.x(), spot.y(), spot.z(), p.getYRot(), 0);
        m.ov.o.pos = spot;
        return "body moved in front of you";
    }

    String debug() { debug = !debug; return "debug " + (debug ? "on" : "off"); }

    private void rebuild() {
        for (Mind m : minds.values()) {
            m.zero();
            if (m.body() != null && m.ov.wv != null) m.build();
        }
    }

    String reset() {
        sync();
        rebuild();
        return "scorecard zeroed, creature and director rebuilt";
    }

    String mode(Ctl m) {
        if (m != mode) for (Mind mind : minds.values()) mind.zero();
        mode = m;
        return "mode " + m.name().toLowerCase(Locale.ROOT);
    }

    String status(ServerPlayer p) {
        Mind m = primary(p);
        if (m == null || m.creature == null) return "no creature yet: summon first";
        return m.status() + "\necho " + m.id() + ", live " + minds.size();
    }

    // ---- learners, memory, hunt log ----

    String moaLine() { return "goapmoa=hunter:" + hunterMoa.outcomes() + ",director:" + directorMoa.outcomes() + ",bot:" + botMoa.outcomes(); }

    /** goap memory [save|load|reset|on|off], applied to every Echo: one machine readable goapmemory= line (the lead's). */
    String memory(String cmd) {
        sync();
        Map<Memory, Path> all = new LinkedHashMap<>();
        all.put(world, worldFile(Memory.FILE));
        for (Mind m : minds.values()) if (m.memory != world) all.put(m.memory, m.file());
        String note = "";
        for (var e : all.entrySet()) try {
            Memory mem = e.getKey();
            switch (cmd) {
                case "save" -> { mem.save(e.getValue()); note = " saved"; }
                case "load" -> { mem.load(e.getValue()); note = " loaded"; }
                case "reset" -> { mem.clear(); note = " reset"; }
                case "forgetplaces" -> { mem.forgetPlaces(); note = " forgotplaces"; }
                case "on", "off" -> mem.on(cmd.equals("on"));
                default -> { }
            }
        } catch (IOException ex) { return world.line() + " failed " + ex.getMessage(); }
        return world.line() + note;
    }

    private void saveMemories() {
        try { world.save(worldFile(Memory.FILE)); } catch (IOException e) { GoapMod.LOG.warn("goap memory not saved: {}", e.getMessage()); }
        for (Mind m : minds.values()) if (m.memory != world) m.save();
    }

    /** Hunt logging: "off" closes the log, any other word is the JSONL path to append decisions to. */
    String record(String path) {
        try {
            if (huntLog != null) huntLog.close();
            huntLog = path.equals("off") ? null : new HuntLog(Path.of(path));
            attach();
            return "goaprec=ok";
        } catch (IOException e) {
            huntLog = null;
            attach();
            return "goaprec=failed " + e.getMessage();
        }
    }

    /** Starts a labelled episode in the open log. Reloads the model file so a new modelWeight takes effect here. */
    String episode(String scenario, String id) {
        huntModel = loadModel();
        attach();
        String model = "model=" + (huntModel == null ? "none" : "loaded");
        if (huntLog == null) return "goapepisode=nolog " + model;
        huntLog.episode(scenario, id);
        return "goapepisode=ok " + model;
    }

    void close() {
        for (Mind m : minds.values()) m.endHunt(); // the hunt ends unresolved: open attempts are journaled TIMEOUT before the journals commit
        if (research != null) { research.close(); research = null; }
        if (huntLog != null) huntLog.close();
        huntLog = null;
        saveMemories();
        if (ecology != null) ecology.close();
        predictor2.close();
        for (var m : List.of(hunterMoa, directorMoa, botMoa, talkMoa, territoryMoa, breakOffMoa)) m.commit();
        lastnative.learn.BayesLogit.flush();
        lastnative.goap.MoaCost.flush();
        lastnative.learn.HuntAdvice.flush();
    }

    private void attach() { for (Mind m : minds.values()) m.attach(); }

    /**
     * The learned hunt model, read only when modelWeight is non-zero. Path: ECHO_HUNT_MODEL if set (the CraftGround
     * container), else echo-hunt-model.json in the mod config dir. Missing or broken file = no model, with a warning.
     */
    private static HuntModel loadModel() {
        if (Tune.of("modelWeight") == 0) return null;
        String env = System.getenv("ECHO_HUNT_MODEL");
        Path f = env != null && !env.isBlank() ? Path.of(env) : FabricLoader.getInstance().getConfigDir().resolve("echo-hunt-model.json");
        try {
            return HuntModel.load(f);
        } catch (IOException | RuntimeException e) {
            GoapMod.LOG.warn("goap hunt model not loaded from {}: {}", f, e.getMessage());
            return null;
        }
    }

    /** Every bodied Echo as a message listener. */
    List<Comms.Listener> listeners() {
        return minds.values().stream().filter(m -> m.body() != null)
            .map(m -> listener(m)).toList();
    }

    Comms.Listener listener(Mind m) {
        Vec pos = Overseer.vec(m.body().position());
        return new Comms.Listener(m.behaviour.uid, m.ov.o.dim, pos, ecology == null ? null : ecology.home(m));
    }

    /** Membership is the home region, not where the body happens to stand. */
    Population.Key territory(Mind m) { return ecology == null ? null : ecology.home(m); }

    Population.Key territory(Vec pos) { return ecology == null ? null : ecology.keyAt(pos); }

    /** Sends a Talk choice or any message; remembers which Talk out it was so a receiver's response can label it useful. */
    Comms.Sent say(Mind m, Talk.Out o, long now) {
        var sent = outbox.say(m.behaviour.uid, o, territory(Overseer.vec(m.body().position())), listener(m), listeners(), now);
        if (sent.audible()) traceOut(m.behaviour.uid, o.signal().name());
        return sent;
    }

    /** A receiver consumed and acted on this message: the Talk choice behind it worked. */
    void useful(UUID msgId) { outbox.useful(msgId); }

    /** A territory-level signal (Territory.Out) is sent by the territory itself, from the middle of its region. */
    void say(Territory.Out o, Vec centre, long now) {
        UUID from = UUID.nameUUIDFromBytes(("territory:" + o.fromTerritory()).getBytes(java.nio.charset.StandardCharsets.UTF_8));
        var terr = o.signal().scope == Signal.Scope.INTER ? o.toTerritory() : o.fromTerritory();
        var ls = listeners();
        final Vec c0 = centre;
        // the nearest member of the sending territory speaks for it, so every member of the territory hears it, not only those near the centre
        var near = ls.stream().filter(l -> Objects.equals(l.territory(), o.fromTerritory())).min(Comparator.comparingDouble(l -> l.pos().dist(c0))).orElse(null);
        if (near != null) { from = near.id(); centre = near.pos(); }
        comms.send(Comms.Msg.of(from, o.signal(), o.payload(), terr, now), near != null ? near : new Comms.Listener(from, Actors.OVERWORLD, centre, o.fromTerritory()), ls, now);
    }

    // ---- server damage events ----

    private int lastKill = -1, lastKillAt = -1;

    /** A hit is what the server applied between an Echo and a player; falls and other damage never count. */
    void damaged(LivingEntity victim, DamageSource source, float amount, boolean killed) {
        // the killing blow arrives twice (actuallyHurt at 0 hp, then AFTER_DEATH): count it once, or a death is learned twice
        if (killed) { if (victim.getId() == lastKill && victim.tickCount == lastKillAt) return; lastKill = victim.getId(); lastKillAt = victim.tickCount; }
        if (killed && victim instanceof ServerPlayer && LastNative.ACTORS != null) {
            pressure.playerDown(victim.getUUID(), LastNative.ACTORS.clock());
            if (ecology != null && source.getEntity() instanceof OrganismEntity k) ecology.won(k.getUUID(), Overseer.vec(k.position()));
        }
        if (victim instanceof ServerPlayer && source.getEntity() instanceof OrganismEntity e) {
            if (ecology != null) ecology.injured(Overseer.vec(e.position()));
            for (Mind m : minds.values()) {
                if (m.ov.body == e) { m.hit(victim.getStringUUID(), amount, killed); metrics.dealt += amount; }
                else if (m.creature != null) m.creature.allyLanded(victim.getStringUUID()); // team credit
            }
            if (hunterMoa != null) hunterMoa.hurt(victim.getUUID(), amount, killed); // damage offsets deaths; a kill clears them
        } else if (victim instanceof OrganismEntity e && source.getEntity() instanceof ServerPlayer) {
            for (Mind m : minds.values()) if (m.ov.body == e) { m.hurtByPlayer(amount); metrics.taken += amount; if (killed) { m.creature.died(source.getEntity().getStringUUID()); m.behaviour.died(); } }
        }
    }

    // ---- tick ----

    void tick() {
        int t = server.getTickCount();
        if (t % 10 == 0) learn();
        ecology();
        sync();
        // Peaceful or the kill switch: nobody may start or keep a hunt
        Actors actors = LastNative.ACTORS;
        if (actors != null) {
            Pressure.Limits l = actors.config == null ? Pressure.Limits.DEFAULT : actors.config.limits();
            pressure.limits(actors.peaceful() || !actors.switches.enabled ? new Pressure.Limits(l.perPlayer(), 0, l.warning(), l.recovery(), l.quiet()) : l);
        }
        for (Mind m : List.copyOf(minds.values())) {
            if (!off && m.body() != null) m.active = true; // every creature is GOAP driven
            if (m.active) m.control();
        }
        if (t % 5 == 0 && actors != null) comms.tick(actors.clock(), listeners());
        metrics.tick(t);
        if (t % 10 == 0) {
            Mind m = primary(null);
            if (debug && m != null) m.draw();
            GoapMod.json = snapshot(m).toString();
        }
        if (t % 1200 == 0) { saveMemories(); if (ecology != null) ecology.save(); } // every 60 s
    }

    /** Applies config/echo_entity.json live; a parse error is reported and the old values stay. */
    String reload() {
        Actors actors = LastNative.ACTORS;
        if (actors == null) return "echoreload=error no server state";
        String out = actors.reload();
        if (out.startsWith("echoreload=ok") && ecology != null) ecology.configure(actors.config);
        return out;
    }

    private void ecology() {
        Actors actors = LastNative.ACTORS;
        if (actors == null) return;
        boolean wanted = actors.switches.enabled && actors.switches.ecology;
        if (ecology != null && !wanted) { // switched off by /echo reload: everybody back to virtual, state kept on disk
            ecology.suspend();
            ecology.close();
            ecology = null;
            ecologyTried = false;
        }
        if (!ecologyTried && wanted) {
            ecologyTried = true;
            try { ecology = new Ecology(this, actors); }
            catch (IOException | RuntimeException e) { GoapMod.LOG.error("echo ecology off, state not readable: {}", e.getMessage()); }
        }
        if (ecology != null) ecology.tick();
    }

    /** Built here on the server thread, read by the HTTP thread as a string. */
    private JsonObject snapshot(Mind m) {
        var j = new JsonObject();
        j.addProperty("mode", mode.name().toLowerCase(Locale.ROOT));
        j.addProperty("debug", debug);
        j.addProperty("live", minds.size());
        if (m != null) m.snapshot(j);
        else j.addProperty("active", false);
        j.add("echoes", metrics.json());
        return j;
    }

    /** Ground-level spot 8 blocks in front of the player (side blocks to the right), scanning down from the player's feet. */
    private static Vec spot(ServerPlayer p, WorldView w, double side) {
        Vec f = Overseer.vec(p.getLookAngle()), ahead = new Vec(f.x(), 0, f.z()).norm();
        Vec base = Overseer.vec(p.position()).add(ahead.mul(8)).add(new Vec(-ahead.z(), 0, ahead.x()).mul(side));
        int x = base.bx(), z = base.bz(), y0 = (int) Math.floor(p.getY());
        for (int y = y0 + 2; y >= y0 - 8; y--) if (w.solid(x, y - 1, z) && !w.solid(x, y, z) && !w.solid(x, y + 1, z)) return Vec.cell(x, y, z);
        return Vec.cell(x, y0, z);
    }
}
