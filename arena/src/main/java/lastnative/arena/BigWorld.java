package lastnative.arena;

import com.google.gson.*;
import java.io.*;
import java.nio.file.*;
import java.nio.file.Path;
import java.util.*;
import java.util.stream.*;
import lastnative.core.Api.*;
import lastnative.creature.Perception;
import lastnative.echo.*;
import lastnative.learn.Advisor;

/**
 * Big-world session (docs/research/arena-big.md): one world up to 2048^2 x 32, Echoes and players only, up to 216000 ticks. Near a player the real Arena bodies run
 * (Arena.tick ported here: percepts, comms, brains, strikes). Everywhere else the Echoes are exactly what goapmod.Ecology leaves them: Population cells + VirtualWorld
 * records advanced by VirtualSim; Territory.step runs over all cells on the embodied minds' own facts; bodies and records hand over every 20 ticks (activate 96, deactivate 128).
 * Usage: BigWorld config.json [outDir]   (keys = ArenaConfig, big* block).
 */
public final class BigWorld {
    static final String DIM = Echo.DIM;
    static final double ACT = VirtualWorld.ACTIVATE, DEACT = VirtualWorld.DEACTIVATE;
    static final String[] MODES = {"wander", "travel", "base", "mine", "fight"};

    /** Per-player script state. */
    static final class G { Vec last; int still; String mode = "travel"; int sub, tier, dug, deaths, kills; long until, respawnAt = -1; Vec dest; PlayerBase.Base base; final long[] ticks = new long[MODES.length]; }

    final ArenaConfig c; final Arena a; final Room room; final Population pop; final Territory terr = new Territory(false);
    final VirtualSim.Terrain cost = new VirtualSim.Terrain(); final VirtualWorld world = new VirtualWorld(cost);
    final Random rng; final Path out;
    final List<Population.Key> grid = new ArrayList<>(); final Map<Population.Key, Integer> gi = new HashMap<>();
    final Map<Population.Key, Territory.HuntOrder> hunts = new HashMap<>(); final Map<Population.Key, Long> dwell = new HashMap<>();
    final List<G> gs = new ArrayList<>(); final Map<String, Long> n = new TreeMap<>(); final Map<UUID, String> why = new HashMap<>(); final Map<UUID, Echo.Move> ignore = null;
    final Map<UUID, String> lastAct = new HashMap<>(); final BitSet costed = new BitSet(); final Set<Population.Key> everOcc = new HashSet<>(), prevOcc = new HashSet<>();
    final List<Object[]> opts = new ArrayList<>(); final Map<String, Double> jitter = new LinkedHashMap<>();
    final StringBuilder series = new StringBuilder(), frames = new StringBuilder(), cellsJs = new StringBuilder(), virtJs = new StringBuilder();
    BufferedWriter log; long logN, farNs, nearNs, brainNs, nowT; int lastChunk = -1;
    final Gson gson = new Gson();

    BigWorld(ArenaConfig c, Path out) throws IOException {
        this.c = c; this.out = out; rng = new Random(c.seed * 0x9E3779B97F4A7C15L + 99);
        int size = c.bigSize, x0 = 256 - size / 2;
        c.width = c.depth = size; c.terrain = "biomes"; c.pillars = 0; c.walls = 0; c.dark = 0; c.echoes = 0; c.player = "wander"; c.spawn = "ring";
        for (int kz = Math.floorDiv(x0, 512); kz <= Math.floorDiv(x0 + size - 1, 512); kz++) for (int kx = Math.floorDiv(x0, 512); kx <= Math.floorDiv(x0 + size - 1, 512); kx++) grid.add(new Population.Key(kx, kz));
        grid.sort(Comparator.comparingInt(k -> k.x() == 0 && k.z() == 0 ? 0 : 1)); // cell 0 = Arena.key (the region of Room.centre)
        for (int i = 0; i < grid.size(); i++) gi.put(grid.get(i), i);
        c.territories = grid.size();
        Room.NESTS = grid.stream().map(k -> {
            double lx = Math.max(x0 + 24, k.x() * 512.0), hx = Math.min(x0 + size - 24, (k.x() + 1) * 512.0), lz = Math.max(x0 + 24, k.z() * 512.0), hz = Math.min(x0 + size - 24, (k.z() + 1) * 512.0);
            return new Vec(Math.floor((lx + hx) / 2) + .5, Room.FLOOR, Math.floor((lz + hz) / 2) + .5);
        }).toArray(Vec[]::new);
        if (c.bigJitter > 0) jitterConfig();
        if (!c.bigBundle.isEmpty()) bundle();
        a = new Arena(c, null);
        Room.NESTS = null;
        room = a.room; pop = a.pop;
        if (c.bigJitter > 0) jitterCfg();
        for (int i = 0; i < grid.size(); i++) a.keys[i] = grid.get(i);
        a.players.clear();
        long t0 = System.nanoTime(); rivers(); caves(); n.put("terrain_extra_ms", (System.nanoTime() - t0) / 1_000_000);
        Population.inWorld = gi::containsKey;
        advisor();
        if (!c.bigLog.isEmpty()) log = Files.newBufferedWriter(Path.of(c.bigLog));
        seed();
        for (int i = 0; i < c.players; i++) { gs.add(new G()); gs.get(i).mode = "wander"; a.players.add(newPlayer(i, null)); next(i, 0); }
    }

    // ================= setup =================
    /** Arena-side constants only (ArenaConfig stats and perception pace); the Config part is jittered after the Arena exists. */
    private void jitterConfig() {
        Random r = new Random(c.seed * 7919 + 13);
        for (String f : new String[] {"playerWalk", "playerSprint", "playerDamage", "playerReach", "playerHealth"}) try {
            var fl = ArenaConfig.class.getField(f); double k = 1 + c.bigJitter * (2 * r.nextDouble() - 1); fl.setDouble(c, fl.getDouble(c) * k); jitter.put(f, k);
        } catch (ReflectiveOperationException e) { throw new IllegalStateException(e); }
        double k = 1 + c.bigJitter * (2 * r.nextDouble() - 1); c.perceiveEvery = Math.max(1, (int) Math.round(c.perceiveEvery * k)); jitter.put("perceiveEvery", k);
    }

    private void jitterCfg() {
        Random r = new Random(c.seed * 104729 + 5);
        for (String f : new String[] {"sightRange", "hearThreshold", "followRange", "walkSpeed", "runSpeed", "gravity", "jumpVelocity", "health", "damage", "reach", "attackWindup", "attackRecovery"}) try {
            var fl = a.cfg.getClass().getField(f); if (fl.getType() != double.class) continue;
            double k = 1 + c.bigJitter * (2 * r.nextDouble() - 1); fl.setDouble(a.cfg, fl.getDouble(a.cfg) * k); jitter.put(f, k);
        } catch (NoSuchFieldException e) { jitter.put(f + "?missing", 0.0); } catch (IllegalAccessException e) { throw new IllegalStateException(e); }
    }

    /** Start from learned state: the journal CSVs of an earlier real-brain run (-Darena.moaDir=<dir> of that run is the source) are copied where Learners will load them. */
    private void bundle() throws IOException {
        String dir = System.getProperty("arena.moaDir");
        if (dir == null || !c.brain.equals("real")) throw new IllegalArgumentException("bigBundle needs brain=real and -Darena.moaDir=<journal root>");
        Path to = Path.of(dir, c.variant + "-" + c.seed); Files.createDirectories(to);
        try (var s = Files.list(Path.of(c.bigBundle))) { for (Path p : s.filter(p -> p.toString().endsWith(".csv")).toList()) Files.copy(p, to.resolve(p.getFileName()), StandardCopyOption.REPLACE_EXISTING); }
    }

    /** The Territory advisor of Arena (bayes gated by the mode, or moa) behind a wrapper that books every query and outcome for the decision log. */
    private void advisor() {
        if (c.strategy.equals("off") || c.strategy.equals("fixed") || c.strategy.equals("random") || c.strategy.equals("first")) return;
        boolean learn = !c.learning.equals("off");
        Advisor base = c.strategy.equals("moa") ? Advisor.of(a.learners.territoryMoa) : new Advisor() {
            public double factor(String s, double[] x) { return learn ? a.learners.bayes.factor(s, x) : 1; }
            public void learn(String s, double[] x, boolean w) { if (c.learning.equals("learn") || c.learning.equals("cold")) a.learners.bayes.learn(s, x, w); }
        };
        terr.advisor(new Advisor() {
            public double factor(String s, double[] x) { double f = base.factor(s, x); opts.add(new Object[] {s, x.clone(), f}); inc("advisor_queries"); return f; }
            public void learn(String s, double[] x, boolean w) { base.learn(s, x, w); inc(w ? "advisor_won" : "advisor_lost"); jlog(Map.of("k", "out", "t", nowT, "scope", "territory", "s", s, "x", x, "won", w)); }
        });
    }

    private Vec spot(Population.Key k) {
        int x0 = room.x0, size = room.w;
        double lx = Math.max(x0 + 8, k.x() * 512.0), hx = Math.min(x0 + size - 8, (k.x() + 1) * 512.0), lz = Math.max(x0 + 8, k.z() * 512.0), hz = Math.min(x0 + size - 8, (k.z() + 1) * 512.0);
        return room.clampIn(new Vec(lx + rng.nextDouble() * Math.max(1, hx - lx), Room.FLOOR, lz + rng.nextDouble() * Math.max(1, hz - lz)));
    }

    private Virtual fresh(UUID id, Population.Key k) {
        var r = new Random(id.getMostSignificantBits() ^ id.getLeastSignificantBits());
        Vec nest = room.nests[gi.getOrDefault(k, 0)]; // same placement rule as Ecology.fresh, then onto standable ground
        double s = pop.rules().regionSize();
        return Virtual.fresh(id, DIM, room.clampIn(new Vec((k.x() + r.nextDouble()) * s, Room.FLOOR, (k.z() + r.nextDouble()) * s)), 0);
    }

    private void seed() {
        List<Integer> idx = IntStream.range(0, grid.size()).boxed().collect(Collectors.toList());
        Collections.shuffle(idx, rng);
        for (int ti : idx.subList(0, Math.min(c.bigTerr, idx.size()))) {
            var k = grid.get(ti); List<Population.Event> ev = new ArrayList<>();
            for (int i = 0; i < c.bigEchoes; i++) { UUID id = new UUID(rng.nextLong(), rng.nextLong()); pop.adopt(k, id, 0, ev); world.add(fresh(id, k)); }
        }
        n.put("seeded_cells", (long) pop.cells().size());
    }

    // ---- extra terrain: rivers (V valleys, 2 deep water) and caves (3-high tunnels at y 59, open at both ends) ----
    private int col(int x, int z) { return (x - room.x0) * room.d + z - room.z0; }
    private boolean in(int x, int z) { return x > room.x0 + 3 && z > room.z0 + 3 && x < room.x0 + room.w - 4 && z < room.z0 + room.d - 4; }
    private void roofOf(int x, int z) {
        int c = col(x, z); room.roof[c] = Room.Y0 - 1;
        for (int y = Room.Y0 + Room.H - 1; y >= Room.Y0; y--) { byte t = room.at(x, y, z); if (t == Room.STONE || t == Room.LOG || t == Room.DOOR) { room.roof[c] = y; break; } }
    }
    private void lower(int x, int z, int ng) {
        int c = col(x, z), og = room.gh[c]; if (ng >= og) return;
        for (int y = ng; y < og + 12; y++) room.set(x, y, z, Room.AIR);
        room.gh[c] = ng; room.roof[c] = ng - 1;
    }

    private void rivers() {
        int w = room.w, d = room.d, got = 0;
        for (int tries = 0; got < c.bigRivers && tries < c.bigRivers * 12; tries++) {
            boolean ax = rng.nextBoolean(); double ph = rng.nextDouble() * 6.28, amp = 20 + rng.nextInt(40), off = 80 + rng.nextDouble() * Math.max(1, (ax ? d : w) - 160);
            List<int[]> pts = new ArrayList<>(); boolean ok = true;
            for (int s = 8; s < (ax ? w : d) - 8 && ok; s += 2) {
                double lat = off + amp * Math.sin(s * .011 + ph) + 14 * Math.sin(s * .043 + 2 * ph);
                int px = (int) (ax ? s : lat), pz = (int) (ax ? lat : s);
                if (px < 8 || pz < 8 || px >= w - 8 || pz >= d - 8) { ok = false; break; }
                for (Vec nn : room.nests) if (Math.hypot(px + room.x0 + .5 - nn.x(), pz + room.z0 + .5 - nn.z()) < 44) ok = false;
                pts.add(new int[] {px + room.x0, pz + room.z0});
            }
            if (!ok || pts.isEmpty()) continue;
            int wd = 3 + rng.nextInt(3), R = wd / 2 + 10; got++;
            for (int[] p : pts) for (int dx = -R; dx <= R; dx++) for (int dz = -R; dz <= R; dz++) {
                int x = p[0] + dx, z = p[1] + dz; if (!in(x, z)) continue;
                double dist = Math.hypot(dx, dz), core = wd / 2.0;
                lower(x, z, Room.FLOOR - 2 + (int) Math.ceil(Math.max(0, dist - core)));
                if (dist <= core) for (int y = room.gh[col(x, z)]; y < Room.FLOOR; y++) room.set(x, y, z, Room.WATER);
            }
        }
        n.put("rivers", (long) got);
    }

    private void caves() {
        int got = 0;
        for (int tries = 0; got < c.bigCaves && tries < c.bigCaves * 30; tries++) {
            int sx = room.x0 + 12 + rng.nextInt(room.w - 24), sz = room.z0 + 12 + rng.nextInt(room.d - 24), len = 36 + rng.nextInt(30);
            if (room.gh[col(sx, sz)] < Room.FLOOR + 3) continue;
            double hd = rng.nextDouble() * 6.28, px = sx + .5, pz = sz + .5; List<int[]> path = new ArrayList<>(); boolean ok = true;
            for (int i = 0; i <= len && ok; i++) {
                int x = (int) Math.floor(px), z = (int) Math.floor(pz);
                if (!in(x - 2, z - 2) || !in(x + 2, z + 2) || room.gh[col(x, z)] < Room.FLOOR - 1 || room.at(x, room.gh[col(x, z)] - 1, z) != Room.STONE) { ok = false; break; }
                for (Vec nn : room.nests) if (Math.hypot(x - nn.x(), z - nn.z()) < 20) ok = false;
                path.add(new int[] {x, z}); hd += (rng.nextDouble() - .5) * .35; px += Math.cos(hd); pz += Math.sin(hd);
            }
            if (!ok) continue;
            got++; Set<Long> touched = new HashSet<>();
            for (int i = 0; i < path.size(); i++) {
                int[] p = path.get(i), cp = p; int f = Math.max(59, room.gh[col(cp[0], cp[1])] - Math.min(i, path.size() - 1 - i));
                for (int dx = -1; dx <= 1; dx++) for (int dz = -1; dz <= 1; dz++) {
                    int x = p[0] + dx, z = p[1] + dz, og = room.gh[col(x, z)]; if (og <= f) continue;
                    boolean open = f + 3 > og; // trench: no roof left
                    for (int y = f; y < (open ? og + 12 : f + 3); y++) room.set(x, y, z, Room.AIR);
                    if (open) room.gh[col(x, z)] = f;
                    touched.add(((long) x << 32) ^ (z & 0xffffffffL));
                }
            }
            for (long t : touched) roofOf((int) (t >> 32), (int) t);
        }
        n.put("caves", (long) got);
    }

    // ================= players =================
    private Player newPlayer(int i, UUID keep) {
        G g = gs.get(i); Vec at = keep != null && g.base != null ? g.base.bedPos() : dry(null);
        Player p = new Player(a, keep != null ? keep : new UUID(rng.nextLong(), rng.nextLong()), at, rng.nextDouble() * 360);
        setTier(p, g.tier);
        return p;
    }

    /** A random standable dry spot with a clear 3x3x3 body space (not inside trees or cliffs); near `around` when given. */
    private Vec dry(Vec around) {
        for (int k = 0; k < 200; k++) {
            Vec v = around != null ? room.clampIn(around.add(rng.nextDouble() * 40 - 20, 0, rng.nextDouble() * 40 - 20)) : room.clampIn(new Vec(room.x0 + 120 + rng.nextDouble() * (room.w - 240), Room.FLOOR, room.z0 + 120 + rng.nextDouble() * (room.d - 240)));
            int x = v.bx(), z = v.bz(), y = room.gh[col(x, z)]; boolean ok = y >= Room.FLOOR - 1;
            for (int dx = -1; dx <= 1 && ok; dx++) for (int dz = -1; dz <= 1 && ok; dz++) for (int dy = 0; dy < 3 && ok; dy++) ok = !room.solid(x + dx, y + dy, z + dz) && !room.liquid(x + dx, y + dy, z + dz);
            if (ok) return new Vec(x + .5, y, z + .5);
        }
        return room.centre;
    }

    private void setTier(Player p, int t) {
        String keep = c.gear; c.gear = Player.TIERS[t].name(); var g = Player.gear(c, 0); c.gear = keep;
        p.dmg0 = g.dmg(); p.armor = g.armor(); p.tough = g.tough(); p.shieldOn = g.shield(); p.apples = g.apples(); p.kbRes = g.kb(); p.tier = g.name();
    }

    /** Ends the current script phase. cycle: travel -> fight -> (base if hurt) -> mine (+1 gear tier) -> travel. A fixed bigPlay repeats its own mode. */
    private void next(int i, long now) {
        G g = gs.get(i); Player p = i < a.players.size() ? a.players.get(i) : null;
        String from = g.mode, to = !c.bigPlay.equals("cycle") ? c.bigPlay : switch (from) {
            case "travel" -> "fight"; case "fight" -> p != null && p.hp < .6 * c.playerHealth ? "base" : "mine"; case "base" -> "mine"; default -> "travel"; };
        if (from.equals("mine") && c.bigPlay.equals("cycle") && g.tier < Player.TIERS.length - 1) { g.tier++; if (p != null) setTier(p, g.tier); }
        g.mode = to; g.sub = 0; g.dest = null;
        g.until = now + switch (to) { case "travel" -> 14000; case "fight" -> 4500; case "base" -> 1800; case "mine" -> 2400; default -> 6000; };
        jlog(Map.of("k", "player", "t", now, "i", i, "mode", to, "tier", g.tier, "hp", p == null ? 0 : Math.round(p.hp)));
    }

    private Vec far() {
        for (int k = 0; k < 30; k++) { Vec v = room.clampIn(new Vec(room.x0 + 40 + rng.nextDouble() * (room.w - 80), Room.FLOOR, room.z0 + 40 + rng.nextDouble() * (room.d - 80))); if (room.gy(v) >= Room.FLOOR - 1) return v; }
        return room.centre;
    }

    /** Nearest occupied cell's nest (the fight target), or null. */
    private Vec colony(Vec from) {
        return pop.cells().stream().filter(x -> x.size() > 0 && gi.containsKey(x.key())).map(x -> room.nests[gi.get(x.key())]).min(Comparator.comparingDouble(v -> Echo.flat(v, from))).orElse(null);
    }

    /** Walk legs of <= 48 blocks towards dest (Room A* is capped at 40000 nodes). True when there. */
    private boolean walk(Player p, Vec dest) {
        if (Echo.flat(p.pos, dest) < 6) return true;
        if (p.way.isEmpty()) {
            double dx = dest.x() - p.pos.x(), dz = dest.z() - p.pos.z(), l = Math.hypot(dx, dz), s = Math.min(48, l);
            var w = room.path(p.pos, new Vec(p.pos.x() + dx / l * s, Room.FLOOR, p.pos.z() + dz / l * s));
            if (w.isEmpty()) { n.merge("blocked_legs", 1L, Long::sum); return true; } // no way: give the leg up, the caller re-picks
            p.way.addAll(w);
        }
        a.c.player = "wander";
        return false;
    }

    /** Sets this tick's behaviour for player i (mode machine); the Player policy then runs in tick(). */
    private void policy(int i, long now) {
        Player p = a.players.get(i); G g = gs.get(i);
        if (now % 200 == 0) p.food = 20;
        g.ticks[Arrays.asList(MODES).indexOf(g.mode)]++;
        if (now >= g.until) next(i, now);
        if (g.last != null && Echo.flat(g.last, p.pos) < .5 && !p.way.isEmpty()) g.still++; else { g.still = 0; g.last = p.pos; }
        if (g.still == 100) { p.way.clear(); g.dest = null; inc("stuck_repath"); }
        if (g.still >= 300) { p.ph.tp(dry(p.pos)); p.pos = p.ph.pos(); g.still = 0; p.way.clear(); inc("stuck_tp"); }
        a.c.player = "idle";
        switch (g.mode) {
            case "wander" -> a.c.player = "wander";
            case "travel" -> { if (g.dest == null || walk(p, g.dest)) { if (g.dest != null && c.bigPlay.equals("cycle")) { next(i, now); return; } g.dest = far(); p.way.clear(); } }
            case "fight" -> {
                if (g.sub == 0) { if (g.dest == null) g.dest = colony(p.pos); if (g.dest == null || walk(p, g.dest)) { g.sub = 1; g.until = Math.min(g.until, now + 3000); p.way.clear(); } }
                else a.c.player = "fighter";
            }
            case "base" -> {
                if (g.base == null || Echo.flat(g.base.centre(), p.pos) > 120 && g.sub == 0) { // build here (dry ground only)
                    if (room.gy(p.pos) >= Room.FLOOR - 1 && !room.liquid(p.pos.bx(), p.pos.by(), p.pos.bz())) {
                        g.base = new PlayerBase.Base(p.pos.bx(), p.pos.bz(), room.gy(p.pos)); g.base.apply(room); n.merge("bases_built", 1L, Long::sum);
                    } else { g.dest = far(); walk(p, g.dest); }
                } else if (g.sub == 0) { if (walk(p, g.base.doorOut()) || Echo.flat(p.pos, g.base.doorOut()) < 4) { p.ph.tp(g.base.bedPos()); p.pos = p.ph.pos(); g.base.setDoor(room, true); g.sub = 1; p.way.clear(); } }
                if (g.sub == 1 && p.hp >= .95 * c.playerHealth && now >= g.until - 600) { g.base.setDoor(room, false); next(i, now); }
            }
            case "mine" -> mine(p, g, now);
            default -> { }
        }
    }

    private void mine(Player p, G g, long now) {
        if (!p.way.isEmpty()) { a.c.player = "wander"; return; }
        if (now % 30 != 0) return;
        Vec dir = p.look(); int px = p.pos.bx(), py = p.pos.by(), pz = p.pos.bz();
        int dx = Math.abs(dir.x()) > Math.abs(dir.z()) ? (int) Math.signum(dir.x()) : 0, dz = dx == 0 ? (int) Math.signum(dir.z()) : 0;
        int nx = px + dx, nz = pz + dz, ny = py > 60 && g.dug % 3 != 2 ? py - 1 : py;
        if (!room.solid(nx, ny - 1, nz) && !room.solid(nx, ny - 1, nz) || room.liquid(nx, ny, nz) || nx <= room.x0 + 2 || nz <= room.z0 + 2 || nx >= room.x0 + room.w - 3 || nz >= room.z0 + room.d - 3) { p.yaw += 90; return; }
        for (int y = ny; y < ny + 3; y++) if (room.solid(nx, y, nz)) room.set(nx, y, nz, Room.AIR);
        p.way.add(new Vec(nx + .5, ny, nz + .5)); g.dug++; p.swung = true; n.merge("blocks_mined", 1L, Long::sum);
        a.c.player = "wander";
    }

    private void respawn(int i, long now) {
        G g = gs.get(i); Player old = a.players.get(i);
        if (g.tier > 0 && rng.nextBoolean()) g.tier--; // the death drops part of the gear
        a.players.set(i, newPlayer(i, old.uid)); g.respawnAt = -1; g.dest = null; g.sub = 0;
        if (g.mode.equals("fight") || g.mode.equals("base")) { g.mode = "travel"; g.until = now + 4000; }
    }

    // ================= Ecology-equivalent far field =================
    private Population.Key keyAt(Vec v) { return pop.keyAt(v.x(), v.z()); }
    private Population.Key home(Echo e) { return keyAt(e.home); }
    private List<Player> anchors() { return a.players.stream().filter(p -> !p.absent).toList(); }
    private double nearest(List<Player> ps, Vec at) { return ps.stream().mapToDouble(p -> Echo.flat(p.pos, at)).min().orElse(1e9); }
    private Echo body(UUID id) { for (Echo e : a.echoes) if (e.hp > 0 && e.uid.equals(id)) return e; return null; }
    private void inc(String k) { n.merge(k, 1L, Long::sum); }

    private void give(UUID id, Explore.Objective o) { Echo e = body(id); if (e != null) e.objective = o; else world.objective(id, o); }

    private void retire(Echo e) { e.hp = 0; a.echoes.remove(e); lastAct.remove(e.uid); }

    private void apply(List<Population.Event> events, long now) {
        for (var e : events) {
            if (e.what() != Population.What.SEEDED) inc("ev_" + e.what().name().toLowerCase(Locale.ROOT));
            switch (e.what()) {
                case SEEDED, BIRTH -> world.add(fresh(e.id(), e.region()));
                case DEATH, FAILED -> { Echo b = body(e.id()); if (b != null) retire(b); world.kill(e.id()); }
                case DEPART -> pop.travelling().stream().filter(g -> g.members().stream().anyMatch(m -> m.id().equals(e.id()))).findFirst().ifPresent(g -> {
                    double s = pop.rules().regionSize(); why.put(e.id(), g.why()); inc("depart_" + g.why());
                    give(e.id(), new Explore.Objective(g.why(), new Vec((g.to().x() + .5) * s, 64, (g.to().z() + .5) * s), .8, g.arrives() + Territory.OBJECTIVE_TTL));
                    jlog(Map.of("k", "move", "t", now, "why", g.why(), "from", g.from().x() + "," + g.from().z(), "to", g.to().x() + "," + g.to().z(), "n", g.members().size()));
                });
                case ARRIVE -> { String w = why.remove(e.id()); if (w != null) inc("arrive_" + w); }
            }
            if (e.what() != Population.What.SEEDED && e.what() != Population.What.ARRIVE) jlog(Map.of("k", "pop", "t", now, "what", e.what().name(), "cell", e.region().x() + "," + e.region().z()));
        }
    }

    private Set<Population.Key> bases() {
        Set<Population.Key> o = new LinkedHashSet<>();
        for (G g : gs) if (g.base != null) o.add(pop.keyAt(g.base.cx, g.base.cz));
        dwell.forEach((k, t) -> { if (t >= 12000) o.add(k); });
        return o;
    }

    private void expeditions(long now) {
        List<Population.Event> ev = new ArrayList<>(); double size = pop.rules().regionSize();
        for (var to : bases()) {
            var from = pop.cells().stream().filter(x -> !x.key().equals(to) && pop.adults(x, now) >= 3).min(Comparator.comparingDouble(x -> x.key().blocks(to, size))).orElse(null);
            if (from != null) pop.expedition(UUID.nameUUIDFromBytes((to.x() + "," + to.z()).getBytes(java.nio.charset.StandardCharsets.UTF_8)), from.key(), to, now, ev);
        }
        apply(ev, now);
    }

    private void copyKin(Kin from, Kin to) {
        for (var e : from.all()) {
            if (e.at() == null) continue;
            to.observe(e.id(), e.territory(), e.at(), e.dim(), e.health(), e.activity(), e.seen());
            for (int i = 0; i < e.sent(); i++) to.sentTo(e.id());
            for (int i = 0; i < e.helped(); i++) to.coop(e.id(), true);
            for (int i = 0; i < e.failed(); i++) to.coop(e.id(), false);
        }
    }

    private Virtual snapshot(Echo e, long now) {
        Virtual v = world.get(e.uid); FactStore m = new FactStore(e.uid);
        for (Fact f : e.facts.all()) m.add(f, now);
        copyKin(e.facts.kin(), m.kin());
        return new Virtual(e.uid, v.dim(), e.pos, 0, (float) Math.max(1, Math.min(Virtual.MAX_HEALTH, e.hp01() * Virtual.MAX_HEALTH)), v.activity(), e.objective, List.of(), now, now, m, v.rngState(), v.open());
    }

    /** Ecology.embody: the record becomes one body on a standable, unseen spot near where the route left it. */
    private void embody(Virtual v, long now, List<Player> ps) {
        Population.Key home = null;
        for (var cell : pop.cells()) for (var m : cell.members()) if (m.id().equals(v.id())) home = cell.key();
        if (home == null) { world.kill(v.id()); return; }
        var body = world.activate(v.id(), now, (pos, err) -> {
            Vec at = room.clampIn(new Vec(pos.x(), Room.FLOOR, pos.z()));
            for (Player p : ps) if (Echo.flat(p.pos, at) < 64 && room.visualClear(p.truth().eye(), at.add(0, 1.6, 0))) return null; // not in anybody's view
            return at;
        });
        if (body.isEmpty()) { inc("embody_deferred"); return; }
        Virtual b = body.get(); Echo e = new Echo(a, v.id(), b.pos(), b.pos(), now, gi.getOrDefault(home, 0));
        e.hp = b.health() / Virtual.MAX_HEALTH * a.eHealth();
        for (Fact f : b.memory().all()) e.facts.add(f, now);
        copyKin(b.memory().kin(), e.facts.kin());
        e.objective = b.objective();
        a.echoes.add(e); inc("embodied_total");
    }

    private void handoff(long now, List<Player> ps) {
        for (Echo e : List.copyOf(a.echoes)) {
            if (e.hp <= 0) continue;
            if (nearest(ps, e.pos) > DEACT) { e.resolveAttack(false); world.deactivate(snapshot(e, now)); a.echoes.remove(e); lastAct.remove(e.uid); inc("virtualised"); }
            else if (now % 100 == 0 && world.isLive(e.uid)) world.sync(snapshot(e, now));
        }
        if (a.echoes.size() < c.bigBodies) ps.stream().flatMap(p -> world.nearby(DIM, p.pos, ACT).stream()).filter(v -> !world.isLive(v.id())).skip(now / 20 % 4).findFirst().ifPresent(v -> embody(v, now, ps));
    }

    private Territory.Source source(long now, List<Player> ps) {
        return new Territory.Source() {
            @Override public Territory.Sighting target(Population.Key k) {
                return members(k).isEmpty() ? null : a.echoes.stream().filter(e -> e.hp > 0 && k.equals(home(e))).flatMap(e -> e.facts.all().stream())
                    .filter(f -> f.kind().equals("player") && f.expiry() > now && now - f.seenTick() < 1200).max(Comparator.comparingLong(Fact::seenTick)).map(f -> new Territory.Sighting(f.subject(), f.at(), 20)).orElse(null);
            }
            @Override public List<Territory.Known> members(Population.Key k) {
                return a.echoes.stream().filter(e -> e.hp > 0 && k.equals(home(e))).map(e -> new Territory.Known(e.uid, e.pos, e.hp01())).toList();
            }
            /** Terrain only, as in the mod: share of feet/chest/head rays clear from the remembered player's eye; 0 where no chunk is loaded (no player within 160). */
            @Override public double exposed(Vec spot, Vec player) {
                if (nearest(ps, spot) > 160) return 0;
                int x = (int) Math.floor(spot.x()), z = (int) Math.floor(spot.z()), clear = 0; double gy = room.gy(spot);
                Vec eye = new Vec(player.x(), player.y() + 1.62, player.z());
                for (double h : new double[] {.3, 1, 1.7}) if (room.visualClear(eye, new Vec(x + .5, gy + h, z + .5))) clear++;
                return clear / 3.0;
            }
        };
    }

    private void presence(long now) {
        for (var cell : pop.cells()) {
            List<Echo> in = a.echoes.stream().filter(e -> e.hp > 0 && cell.key().equals(home(e))).toList();
            var seen = in.stream().flatMap(e -> e.facts.all().stream()).filter(f -> f.kind().equals("player") && f.expiry() > now && now - f.seenTick() < 1200).max(Comparator.comparingLong(Fact::seenTick));
            terr.observe(cell.key(), seen.map(f -> pop.keyAt(f.at().x(), f.at().z())).orElse(null), !in.isEmpty(), now);
        }
    }

    private void territoryStep(long now, List<Player> ps) {
        List<Population.Event> ev = new ArrayList<>(); var homes = bases();
        for (var cell : pop.cells()) terr.knownBase(cell.key(), homes.contains(cell.key()));
        opts.clear();
        var step = terr.step(pop, now, k -> pop.cell(k) == null ? 0 : Math.min(1, pop.resistance(pop.cell(k), now) / 4), ev, source(now, ps));
        for (var is : step.issued()) { var cell = pop.cell(is.region()); if (cell != null) for (var m : cell.members()) give(m.id(), is.objective()); }
        for (var h : step.hunts()) {
            var before = hunts.put(h.region(), h);
            if (before == null || before.expiry() != h.expiry()) {
                inc("hunt_" + h.strategy());
                if (log != null) jlog(Map.of("k", "dec", "t", now, "scope", "territory", "cell", h.region().x() + "," + h.region().z(), "choice", h.strategy(), "score", Math.round(terr.score(h.region()) * 1000) / 1000.0,
                    "participants", h.participants().size(), "strike", h.strike(), "options", opts.stream().map(o -> Map.of("s", o[0], "x", o[1], "f", o[2])).toList()));
            }
            for (var r : h.roles().entrySet()) {
                Echo e = body(r.getKey());
                if (e == null) world.objective(r.getKey(), new Explore.Objective("hunt", r.getValue().spot(), .9, h.expiry()));
                else e.role(r.getValue(), h.target(), h.at(), h.strike(), h.expiry(), now);
            }
        }
        for (var o : step.out()) {
            inc("sig_" + o.signal().name());
            Vec centre = room.nests[gi.getOrDefault(o.fromTerritory(), 0)];
            Echo near = a.echoes.stream().filter(e -> e.hp > 0 && o.fromTerritory().equals(home(e))).min(Comparator.comparingDouble(e -> Echo.flat(e.pos, centre))).orElse(null);
            if (near != null && a.commsOn()) a.send(Comms.Msg.of(near.uid, o.signal(), o.payload(), o.signal().scope == Signal.Scope.INTER ? o.toTerritory() : o.fromTerritory(), now), near, now);
        }
        apply(ev, now);
    }

    /** The mod records movement cost per 16-block column from loaded chunks only: here the chunks within 160 of a player. */
    private void loadChunks(List<Player> ps) {
        int cw = room.w / 16;
        for (Player p : ps) {
            int pc = (p.pos.bz() - room.z0) / 16 * cw + (p.pos.bx() - room.x0) / 16;
            if (ps.size() == 1 && pc == lastChunk) return;
            lastChunk = pc;
            for (int cz = Math.max(0, (p.pos.bz() - room.z0 - 160) / 16); cz <= Math.min(cw - 1, (p.pos.bz() - room.z0 + 160) / 16); cz++)
                for (int cx = Math.max(0, (p.pos.bx() - room.x0 - 160) / 16); cx <= Math.min(cw - 1, (p.pos.bx() - room.x0 + 160) / 16); cx++) {
                    double x = room.x0 + cx * 16 + 8, z = room.z0 + cz * 16 + 8;
                    if (Math.hypot(x - p.pos.x(), z - p.pos.z()) > 160 || costed.get(cz * cw + cx)) continue;
                    costed.set(cz * cw + cx); cost.record(DIM, x, z, chunkCost(cx, cz));
                }
        }
    }

    private float chunkCost(int cx, int cz) {
        int water = 0, min = 999, max = -1, trees = 0;
        for (int dz = 0; dz < 16; dz += 2) for (int dx = 0; dx < 16; dx += 2) {
            int x = room.x0 + cx * 16 + dx, z = room.z0 + cz * 16 + dz, g = room.gh[col(x, z)];
            if (room.at(x, g, z) == Room.WATER || room.at(x, g - 1, z) == Room.WATER) water++;
            if (room.at(x, g, z) == Room.LOG) trees++;
            min = Math.min(min, g); max = Math.max(max, g);
        }
        return water > 32 ? -1f : (float) Math.min(4, 1 + (max - min) / 4.0 * .5 + Math.min(2, trees * 4 / 8.0) * .5);
    }

    // ================= embodied part (Arena.tick, ported) =================
    private void hitEcho(Player p, Echo e, long now) {
        double dmg = p.hitDamage > 0 ? p.hitDamage : c.playerDamage;
        e.hp -= dmg; e.damageIn = dmg; e.attackerIn = p.id; e.stress = Math.min(1, e.stress + a.cfg.aggressionParams.getOrDefault("kStress", .35));
        a.m.taken += dmg; p.dealtW += dmg; a.kinDown[e.terr] = now; e.hurtT = 10;
        if (p.kb > 0) { knock(e, p.pos, p.kb); p.kb = 0; }
        if (e.hp <= 0) { p.killsW++; p.kills++; if (a.real) e.creature.died(p.id); died(e, now, "player"); }
        for (Echo s : p.sweep) {
            if (s.hp <= 0) continue;
            s.hp -= 1; s.damageIn += 1; s.attackerIn = p.id; s.hurtT = 10; a.m.taken += 1; p.dealtW += 1; a.kinDown[s.terr] = now;
            if (s.hp <= 0) { p.killsW++; p.kills++; if (a.real) s.creature.died(p.id); died(s, now, "player"); }
        }
    }

    private void knock(Echo e, Vec from, double blocks) {
        if (a.real) { e.ph.knock(e.pos.x() - from.x(), e.pos.z() - from.z(), blocks * 2 / 3 * (1 - a.cfg.knockbackResistance)); if (c.kbCancel && e.windup > 0) e.windup = 0; return; }
        Vec dir = new Vec(e.pos.x() - from.x(), 0, e.pos.z() - from.z()).norm();
        for (double k = blocks; k > 0; k -= .25) { Vec nn = e.pos.add(dir.x() * Math.min(.25, k), 0, dir.z() * Math.min(.25, k)); if (room.free(nn)) e.pos = nn; else break; }
        if (c.kbCancel && e.windup > 0) e.windup = 0;
    }

    /** Ecology.died + bury: the Territory hears about it, the population and the record end. */
    private void died(Echo e, long now, String by) {
        e.hp = 0; a.m.deaths++; e.end(now); e.resolveAttack(false);
        terr.died(e.uid, e.pos, now); pop.die(e.uid, now); world.kill(e.uid); a.kinDown[e.terr] = now; inc("echo_deaths_" + by);
    }

    private void strike(Echo e, Player p, long now) {
        a.m.strikes++;
        double ap = p.hurt(a.eDamage(), now, e.pos);
        if (a.real && ap > 0) { e.creature.landed(p.id); for (Echo o : a.echoes) if (o != e && o.hp > 0) o.creature.allyLanded(p.id); a.hunter.hurt(p.uid, ap, p.dead); }
        if (ap > 0) { p.knock(e.pos, .4); a.m.hits++; a.m.dealt += ap; terr.injured(home(e), now); e.resolveAttack(true); }
    }

    private void near(long now) {
        long t0 = System.nanoTime();
        a.hunter.advance(now);
        for (int i = 0; i < a.players.size(); i++) {
            Player p = a.players.get(i); G g = gs.get(i);
            if (p.dead) {
                if (g.respawnAt < 0) { g.respawnAt = now + 100; g.deaths++; inc("player_deaths"); a.pressure.playerDown(p.uid, now); terr.won(keyAt(p.pos), null, p.pos, now); jlog(Map.of("k", "player", "t", now, "i", i, "mode", "dead", "tier", g.tier)); }
                if (now >= g.respawnAt) respawn(i, now);
                continue;
            }
            policy(i, now);
            Echo hit = p.tick(now);
            if (g.mode.equals("mine") && now % 30 == 0 && !p.way.isEmpty()) p.swung = true; // digging is audible
            if (hit != null && hit.hp > 0) hitEcho(p, hit, now);
        }
        List<Player> alive = a.players.stream().filter(p -> !p.dead).toList();
        List<PlayerTruth> truths = alive.stream().map(Player::truth).toList();
        List<Sound> sounds = new ArrayList<>();
        for (Player p : alive) if (p.moving) sounds.add(new Sound(now, SoundType.STEP, p.pos, now, p.sprint ? .55 : .25, null, 4, p.id));
        for (Player p : alive) if (p.swung) sounds.add(new Sound(now, SoundType.COMBAT, p.pos, now, .6, null, 8, p.id));
        int k = 0;
        for (Echo e : a.echoes) {
            if (e.hp <= 0) continue;
            if (e.percept == null || (now + k++) % c.perceiveEvery == 0 || e.damageIn > 0) { e.o.tick = now; e.o.pos = e.pos; e.percept = Perception.sense(now, e.body(), truths, sounds, List.of(), List.of(), 0, null, room, e.o, a.cfg); }
        }
        if (a.commsOn() && !a.echoes.isEmpty()) a.comms.tick(now, a.listeners(a.echoes.get(0)));
        long tb = System.nanoTime();
        for (Echo e : List.copyOf(a.echoes)) if (e.hp > 0) { e.control(now); if (log != null && e.activity.name().equals(lastAct.put(e.uid, e.activity.name())) == false) jlog(Map.of("k", "echo", "t", now, "id", e.uid.toString().substring(0, 8), "terr", e.terr, "to", e.activity.name(), "goal", e.goal, "step", e.step)); }
        brainNs += System.nanoTime() - tb;
        for (Echo e : List.copyOf(a.echoes)) {
            if (e.hp <= 0) continue;
            boolean st = e.move(now);
            if (e.hp <= 0) { a.m.fallDeaths++; died(e, now, "fall"); continue; }
            Player p = a.real && st ? e.struck : a.nearestPlayer(e);
            if (p == null) continue;
            if (st && (a.real || Echo.flat(e.pos, p.pos) <= a.eReach() + a.cfg.hitReachSlack && room.visualClear(e.body().eye(), p.truth().eye()))) strike(e, p, now);
        }
        for (Echo e : a.echoes) if (e.attackAt >= 0 && now - e.attackAt > 200) e.resolveAttack(false);
        a.echoes.removeIf(e -> e.hp <= 0);
        nearNs += System.nanoTime() - t0;
    }

    // ================= the session =================
    void tick(long now) {
        nowT = now;
        long t0 = System.nanoTime();
        List<Player> ps = anchors();
        if (now % 20 == 0) loadChunks(ps);
        if (now % 100 == 1) for (Player p : ps) { apply(pop.around(p.pos.x(), p.pos.z(), 384, now), now); dwell.merge(keyAt(p.pos), 100L, Long::sum); }
        if (now % 1200 == 0) expeditions(now);
        if (now % 20 == 0) handoff(now, ps);
        if (now % 1200 == 0) apply(pop.advance(now, k -> ps.stream().anyMatch(p -> keyAt(p.pos).equals(k)), 4), now);
        if (now % 100 == 50) presence(now);
        if (now % 20 == 0) territoryStep(now, ps);
        world.tick(now, ps.stream().map(p -> new VirtualWorld.Viewer(DIM, p.pos)).toList(), 256);
        farNs += System.nanoTime() - t0;
        near(now);
    }

    private void series(long now, long wallNs) {
        Map<String, Object> r = new LinkedHashMap<>();
        var occ = pop.cells().stream().filter(x -> x.size() > 0).map(Population.Cell::key).collect(Collectors.toSet());
        double area = 0, total = (double) room.w * room.d; int collapsed = 0, newly = 0;
        for (var k : occ) { area += (Math.min(room.x0 + room.w, (k.x() + 1) * 512.0) - Math.max(room.x0, k.x() * 512.0)) * (Math.min(room.z0 + room.d, (k.z() + 1) * 512.0) - Math.max(room.z0, k.z() * 512.0)); if (everOcc.add(k)) newly++; }
        for (var k : prevOcc) if (!occ.contains(k)) collapsed++;
        prevOcc.clear(); prevOcc.addAll(occ);
        n.merge("collapses", (long) collapsed, Long::sum); n.merge("new_cells", (long) newly, Long::sum);
        r.put("t", now); r.put("hour", Math.round(now / 720.0) / 100.0); r.put("territories", occ.size()); r.put("area_frac", Math.round(area / total * 1e4) / 1e4); r.put("cells_ever", everOcc.size());
        r.put("echoes", pop.total()); r.put("travelling", pop.travelling().size()); r.put("records", world.size()); r.put("embodied", a.echoes.size()); r.put("lag", world.lag(now));
        r.put("collapses_total", n.getOrDefault("collapses", 0L)); r.put("encounters", a.m.detections); r.put("player_hits_taken", a.m.hits); r.put("echo_kills", a.m.deaths - a.m.fallDeaths);
        List<Object> pl = new ArrayList<>();
        for (int i = 0; i < gs.size(); i++) { Player p = a.players.get(i); G g = gs.get(i); pl.add(Map.of("hp", Math.round(p.hp), "mode", g.mode, "tier", g.tier, "deaths", g.deaths, "kills", p.kills, "x", p.pos.bx(), "z", p.pos.bz())); }
        r.put("players", pl); r.put("counts", new TreeMap<>(n)); r.put("terr_idle", new TreeMap<>(terr.idle)); r.put("terr_stats", terr.stats());
        r.put("cpu_ms", Map.of("far", farNs / 1_000_000, "near", nearNs / 1_000_000, "brain", brainNs / 1_000_000)); r.put("wall_s", Math.round(wallNs / 1e8) / 10.0);
        series.append(gson.toJson(r)).append('\n');
    }

    private void jlog(Map<String, Object> m) {
        if (log == null || logN >= c.bigLogMax) return;
        try { log.write(gson.toJson(m)); log.newLine(); logN++; } catch (IOException e) { throw new UncheckedIOException(e); }
    }

    // ---- replay ----
    private void frame(long now) {
        StringBuilder b = new StringBuilder("[").append(now).append(",[");
        for (int i = 0; i < gs.size(); i++) { Player p = a.players.get(i); b.append(i > 0 ? "," : "").append(p.pos.bx()).append(',').append(p.pos.bz()).append(',').append(p.dead ? -1 : (int) Math.round(p.hp)).append(',').append(Arrays.asList(MODES).indexOf(gs.get(i).mode)); }
        b.append("],[");
        boolean first = true;
        for (Echo e : a.echoes) { if (e.hp <= 0) continue; if (!first) b.append(','); first = false; b.append(e.pos.bx()).append(',').append(e.pos.bz()).append(',').append(e.activity.ordinal()); }
        frames.append(frames.length() > 0 ? ",\n" : "").append(b).append("]]");
        if (now % 200 == 0) {
            StringBuilder cs = new StringBuilder("[").append(now);
            for (var k : grid) { var cell = pop.cell(k); cs.append(',').append(cell == null ? -1 : cell.size()); }
            cellsJs.append(cellsJs.length() > 0 ? ",\n" : "").append(cs).append(']');
            StringBuilder vs = new StringBuilder("[").append(now).append(",[");
            boolean f2 = true;
            for (var cell : pop.cells()) for (var m : cell.members()) { var v = world.get(m.id()); if (v == null) continue; if (!f2) vs.append(','); f2 = false; vs.append((int) v.pos().x()).append(',').append((int) v.pos().z()); }
            virtJs.append(virtJs.length() > 0 ? ",\n" : "").append(vs).append("]]");
        }
    }

    private String terrainPng() throws IOException {
        int px = 512; var img = new java.awt.image.BufferedImage(px, px, java.awt.image.BufferedImage.TYPE_INT_RGB); int s = room.w / px;
        for (int j = 0; j < px; j++) for (int i = 0; i < px; i++) {
            int x = room.x0 + i * s + s / 2, z = room.z0 + j * s + s / 2, g = room.gh[col(x, z)]; boolean wet = room.at(x, Math.min(g, Room.FLOOR - 1), z) == Room.WATER || room.at(x, g, z) == Room.WATER;
            boolean tree = room.at(x, g + 1, z) == Room.LOG || room.at(x, g + 3, z) == Room.LEAVES, cave = room.at(x, g - 1, z) != Room.STONE && !wet && g >= Room.FLOOR - 1 && room.at(x, g - 1, z) == Room.AIR;
            int v = Math.max(0, Math.min(255, 120 + (g - Room.FLOOR) * 8));
            img.setRGB(i, j, wet ? 0x2a5f9e : tree ? 0x2f6d37 : (v << 8 | v / 2 << 16 | 40));
        }
        var bo = new ByteArrayOutputStream(); javax.imageio.ImageIO.write(img, "png", bo);
        return "data:image/png;base64," + Base64.getEncoder().encodeToString(bo.toByteArray());
    }

    private void writeReplay() throws IOException {
        String html = """
<!doctype html><meta charset=utf-8><title>Echoes big world</title><body style="margin:0;background:#111;color:#ddd;font:12px sans-serif">
<canvas id=cv style="position:absolute;left:0;top:0;width:100vw;height:calc(100vh - 34px)"></canvas>
<div style="position:absolute;bottom:0;left:0;right:0;height:34px;background:#222;padding:4px"><button id=pl>play</button> <input id=sl type=range min=0 value=0 style="width:55vw"> <span id=tx></span> wheel=zoom, drag=pan</div>
<script>
const W=%d,X0=%d,CELL=%d,IMG=new Image();IMG.src="%s";
const GRID=%s,FR=[%s],CS=[%s],VR=[%s];
const MODES=["wander","travel","base","mine","fight"],MC=["#ccc","#6cf","#fc6","#c9f","#f55"],AC=["#8c8","#fc6","#f66","#c6f","#6cf","#aaa","#fa6","#6fa","#999"];
const cv=document.getElementById('cv'),cx=cv.getContext('2d'),sl=document.getElementById('sl'),tx=document.getElementById('tx');
let zoom=1,ox=0,oy=0,i=0,play=false;sl.max=FR.length-1;
function fit(){cv.width=cv.clientWidth;cv.height=cv.clientHeight;zoom=Math.min(cv.width,cv.height)/W;ox=0;oy=0;draw()}
function S(x,z){return[(x-X0)*zoom+ox,(z-X0)*zoom+oy]}
function draw(){cx.fillStyle='#111';cx.fillRect(0,0,cv.width,cv.height);const[a,b]=S(X0,X0);cx.drawImage(IMG,a,b,W*zoom,W*zoom);
const f=FR[i],t=f[0];let ci=0;while(ci+1<CS.length&&CS[ci+1][0]<=t)ci++;const cs=CS[ci];
GRID.forEach((k,j)=>{const n=cs[j+1];const x0=Math.max(X0,k[0]*CELL),z0=Math.max(X0,k[1]*CELL),x1=Math.min(X0+W,(k[0]+1)*CELL),z1=Math.min(X0+W,(k[1]+1)*CELL);const[p,q]=S(x0,z0);
if(n>0){cx.fillStyle='hsla('+((k[0]*67+k[1]*131)%%360)+',80%%,50%%,'+Math.min(.45,.12+n*.04)+')';cx.fillRect(p,q,(x1-x0)*zoom,(z1-z0)*zoom)}
cx.strokeStyle=n>0?'#fff':'#444';cx.lineWidth=n>0?2:1;cx.strokeRect(p,q,(x1-x0)*zoom,(z1-z0)*zoom);if(n>0){cx.fillStyle='#fff';cx.fillText(n,p+4,q+12)}});
const vs=VR[ci][1];cx.fillStyle='#ffd';for(let j=0;j<vs.length;j+=2){const[p,q]=S(vs[j],vs[j+1]);cx.fillRect(p-1,q-1,2,2)}
const e=f[2];for(let j=0;j<e.length;j+=3){const[p,q]=S(e[j],e[j+1]);cx.fillStyle=AC[e[j+2]%%AC.length];cx.beginPath();cx.arc(p,q,3,0,7);cx.fill()}
const pl=f[1];for(let j=0;j<pl.length;j+=4){const[p,q]=S(pl[j],pl[j+1]);cx.fillStyle=pl[j+2]<0?'#000':MC[pl[j+3]];cx.strokeStyle='#fff';cx.beginPath();cx.arc(p,q,6,0,7);cx.fill();cx.stroke();cx.fillStyle='#fff';cx.fillText('P'+(j/4)+' '+MODES[pl[j+3]]+' hp'+pl[j+2],p+8,q)}
tx.textContent='t='+t+' ('+(t/72000).toFixed(2)+' h)  echoes drawn: bodies '+(e.length/3)+', records '+(vs.length/2);sl.value=i}
sl.oninput=()=>{i=+sl.value;draw()};document.getElementById('pl').onclick=()=>{play=!play};
setInterval(()=>{if(play&&i<FR.length-1){i++;draw()}},50);
cv.onwheel=e=>{e.preventDefault();const z=e.deltaY<0?1.25:.8,mx=e.offsetX,my=e.offsetY;ox=mx-(mx-ox)*z;oy=my-(my-oy)*z;zoom*=z;draw()};
let dr=null;cv.onmousedown=e=>dr=[e.offsetX-ox,e.offsetY-oy];onmouseup=()=>dr=null;cv.onmousemove=e=>{if(dr){ox=e.offsetX-dr[0];oy=e.offsetY-dr[1];draw()}};
IMG.onload=fit;onresize=fit;
</script>
""".formatted(room.w, room.x0, 512, terrainPng(), gson.toJson(grid.stream().map(k -> new int[] {k.x(), k.z()}).toList()), frames, cellsJs, virtJs);
        Files.writeString(Path.of(c.bigReplay), html);
    }

    Map<String, Object> run() throws IOException {
        long t0 = System.nanoTime();
        boolean rep = !c.bigReplay.isEmpty();
        for (long now = 1; now <= c.ticks; now++) {
            tick(now);
            if (rep && now % 20 == 0) frame(now);
            if (now % c.bigEvery == 0) series(now, System.nanoTime() - t0);
        }
        long wall = System.nanoTime() - t0;
        if (log != null) log.close();
        if (rep) writeReplay();
        Map<String, Object> s = new LinkedHashMap<>();
        s.put("variant", c.variant); s.put("seed", c.seed); s.put("ticks", c.ticks); s.put("hours", c.ticks / 72000.0); s.put("size", c.bigSize); s.put("brain", c.brain); s.put("play", c.bigPlay);
        s.put("grid_cells", grid.size()); s.put("seeded_territories", c.bigTerr); s.put("players", c.players); s.put("jitter", jitter);
        s.put("wall_s", Math.round(wall / 1e8) / 10.0); s.put("wall_s_per_game_hour", Math.round(wall / 1e9 / (c.ticks / 72000.0) * 10) / 10.0);
        s.put("cpu_s", Map.of("far_field", Math.round(farNs / 1e8) / 10.0, "near_sim", Math.round(nearNs / 1e8) / 10.0, "echo_brain", Math.round(brainNs / 1e8) / 10.0));
        var occ = pop.cells().stream().filter(x -> x.size() > 0).count();
        s.put("final", Map.of("territories", occ, "cells_ever", everOcc.size(), "echoes", pop.total(), "records", world.size(), "travelling", pop.travelling().size()));
        List<Object> pl = new ArrayList<>();
        for (int i = 0; i < gs.size(); i++) { G g = gs.get(i); Player p = a.players.get(i); Map<String, Long> tm = new LinkedHashMap<>(); for (int m = 0; m < MODES.length; m++) tm.put(MODES[m], g.ticks[m]); pl.add(Map.of("deaths", g.deaths, "kills", p.kills, "tier", g.tier, "ticks_in_mode", tm)); }
        s.put("players_end", pl); s.put("counts", new TreeMap<>(n)); s.put("encounters", a.m.detections); s.put("player_hits_taken", a.m.hits);
        s.put("terr_stats", terr.stats()); s.put("terr_idle", new TreeMap<>(terr.idle)); s.put("log_lines", logN);
        Files.writeString(out.resolve("series.jsonl"), series);
        Files.writeString(out.resolve("summary.json"), new GsonBuilder().setPrettyPrinting().create().toJson(s));
        return s;
    }

    public static void main(String[] args) throws Exception {
        Path cfg = Path.of(args.length > 0 ? args[0] : "configs/arena/big-smoke.json"), out = Path.of(args.length > 1 ? args[1] : "build/arena/big");
        JsonObject o = JsonParser.parseString(Files.readString(cfg)).getAsJsonObject();
        ArenaConfig c = ArenaConfig.of(new JsonObject(), o, cfg.getFileName().toString().replaceAll("[.]json$", ""));
        Files.createDirectories(out); System.setProperty("arena.out", out.toString());
        var inWorld = Population.inWorld;
        try {
            var s = new BigWorld(c, out).run();
            System.out.println(new GsonBuilder().setPrettyPrinting().create().toJson(s));
        } finally { Population.inWorld = inWorld; }
    }
}
