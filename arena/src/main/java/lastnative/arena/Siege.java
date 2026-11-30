package lastnative.arena;

import com.google.gson.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import lastnative.core.Api.Vec;
import lastnative.echo.*;

/**
 * Territory expansion blocked by a player base, and territories that cooperate to remove it (docs/research/arena-coop.md).
 * Arena-side layer, one per Arena when ArenaConfig.siege is set (tokens: detect offer rally tactics war). It acts only through what
 * the mod already has: Echo.role (Territory.Role gather/guard/press), Explore.Objective "expand", Echo.helper. No block breaking, no truth reads
 * except base geometry (PlayerBase.bases = the walls an Echo would see; see "detect") and the owner uuid (PLAYER_BASE.TARGET).
 * Episode = one base player, one nest-0 territory, T-1 neighbours; Siege.episode runs its own loop (Arena.tick is package-visible).
 */
final class Siege {
    static final Map<Arena, Siege> M = Collections.synchronizedMap(new WeakHashMap<>());
    static Siege of(Arena a) { return a.c.siege.isBlank() ? null : M.computeIfAbsent(a, Siege::new); }

    enum Ph { PRE, SCOUT, SIEGE, SETTLE }
    static final double INIT_TRUST = .6, IN_PLACE = 6, ARRIVE = 9, SEEN = 20, NEAR = 30;

    final Arena a;
    final ArenaConfig c;
    final Set<String> on = new HashSet<>();
    Ph ph = Ph.PRE;
    PlayerBase.Base base;
    Vec bc;
    Vec[] area;
    double[] score;
    int target;
    final List<Echo> party = new ArrayList<>(), helpers = new ArrayList<>();
    final Map<Echo, Object[]> given = new IdentityHashMap<>();
    final Set<Echo> everSquad = Collections.newSetFromMap(new IdentityHashMap<>()), arrivedH = Collections.newSetFromMap(new IdentityHashMap<>()), deadH = Collections.newSetFromMap(new IdentityHashMap<>());
    final Map<Echo, Long> arr = new IdentityHashMap<>();
    final double[] trust;
    final int[] sent, waveDead;
    long tReady = -1, tDetect = -1, tDecide = -1, tKill = -1, tEsc = -1, siegeAt = -1, strikeAt = -1, waveAt, sawAt = -9999, lastAsk = -9999, settledAt = -1, outTicks, firstOut = -1;
    int nWant, good, fails, waves, offers, acks, refusals, asks, inPosAtStrike, squadAtStrike, maxSquad;
    boolean struck, warCalled;
    String decision = "none";
    Vec lastSight;

    Siege(Arena a) {
        this.a = a; c = a.c;
        for (String t : c.siege.split("[,+\\s]+")) if (!t.isBlank()) on.add(t);
        trust = new double[a.T]; Arrays.fill(trust, INIT_TRUST);
        sent = new int[a.T]; waveDead = new int[a.T];
    }

    boolean on(String t) { return on.contains(t); }
    Player pl() { return a.players.get(0); }
    PlayerBase bb() { return pl().gp == null ? null : pl().gp.bb; }

    void init() {
        var l = PlayerBase.bases(a);
        if (l.isEmpty()) { ph = null; return; }
        base = l.get(0); bc = base.centre();
        Vec n0 = a.room.nests[0];
        double r = Math.max(30, Echo.flat(n0, bc)), th = Math.atan2(bc.z() - n0.z(), bc.x() - n0.x());
        area = new Vec[3]; area[0] = bc;
        for (int i = 1; i < 3; i++) area[i] = a.room.clampIn(n0.add(Math.cos(th + (i == 1 ? 1 : -1) * 2.094) * r, 0, Math.sin(th + (i == 1 ? 1 : -1) * 2.094) * r));
        score = new double[] {1, c.siegeAlt, c.siegeAlt * .8};
    }

    // ---------------------------------------------------------------- per tick (hook: Arena.tick, before the brains)

    void tick(long now) {
        if (now == 1) init();
        if (ph == null) return;
        Player p = pl();
        var bb = bb();
        if (bb != null && !p.dead && bb.st != PlayerBase.St.HOME && bb.st != PlayerBase.St.ABSENT) { outTicks++; if (firstOut < 0) firstOut = now; }
        if (p.dead && tKill < 0) { tKill = now; killed(now); }
        if (p.escaped && tEsc < 0) { tEsc = now; if (ph == Ph.SIEGE) { release(); ph = Ph.SETTLE; trustEnd(false); } }
        if (now % 5 != 0) return;
        if (now % 20 == 0) step(now);
    }

    boolean finished(long now) {
        if (ph == null) return false;
        if (a.live(0) == 0) return true;
        Player p = pl();
        if (p.dead) return settledAt >= 0 || now - tKill >= c.siegeSettleN;
        if (p.escaped) return target != 0 ? settledAt >= 0 || now - Math.max(tEsc, tDecide) >= c.siegeSettleN : now - tEsc >= 200;
        return false;
    }

    List<Echo> live(int t) { List<Echo> l = new ArrayList<>(); for (Echo e : a.echoes) if (e.hp > 0 && e.terr == t && !e.helper) l.add(e); return l; }

    void step(long now) {
        List<Echo> l0 = live(0);
        switch (ph) {
            case PRE -> {
                if (now < c.siegeStart) return;
                nWant = on("detect") ? 1 : Math.max(1, l0.size() / 3);
                tReady = now; ph = on("detect") ? Ph.SCOUT : Ph.SETTLE; target = 0;
                fill(now);
            }
            case SCOUT -> {
                fill(now);
                if (detected()) { tDetect = now; decide(now, l0); }
            }
            case SIEGE -> siege(now);
            case SETTLE -> { fill(now); settle(now); }
        }
    }

    /** "detect": an Echo near the structure and able to see it (daylight 20 blocks, dark 12). Gap: the mod has no PLAYER_BASE sender; this stands in for an Echo noticing a built structure. */
    boolean detected() {
        for (Echo e : a.echoes) if (e.hp > 0 && e.terr == 0 && Echo.flat(e.pos, bc) <= (a.room.isDark(bc) ? 12 : SEEN)) return true;
        return false;
    }

    void decide(long now, List<Echo> l0) {
        int alt = score[1] >= score[2] ? 1 : 2;
        boolean worth = score[0] - score[alt] >= c.siegeWorth && l0.size() >= c.siegeKeep + 2;
        tDecide = now;
        if (worth) { decision = "siege"; ph = Ph.SIEGE; return; }
        decision = "else"; target = alt; nWant = Math.max(1, l0.size() / 3); party.clear(); ph = Ph.SETTLE; fill(now);
    }

    /** The expansion party: nWant Echoes of territory 0 walk to the area and hold there (Role gather). */
    void fill(long now) {
        party.removeIf(e -> e.hp <= 0);
        var pool = live(0); pool.removeIf(party::contains); pool.sort(Comparator.comparingDouble(e -> Echo.flat(e.pos, area[target])));
        while (party.size() < nWant && !pool.isEmpty()) party.add(pool.remove(0));
        for (Echo e : party) give(e, "gather", area[target], false, area[target], now); // a held job: a plain "expand" objective loses to hunts and exploring
    }

    boolean held(int k) { Player p = pl(); return k == 0 && !p.dead && !p.absent && Echo.flat(bc, area[0]) < c.siegeAreaR; }

    void settle(long now) {
        int in = 0; for (Echo e : party) if (Echo.flat(e.pos, area[target]) < ARRIVE) in++;
        good = party.size() >= nWant && in == party.size() ? good + 1 : 0;
        if (good >= 5 && settledAt < 0 && !held(target)) settledAt = now;
    }

    void killed(long now) {
        if (ph == Ph.SIEGE) { release(); trustEnd(true); ph = Ph.SETTLE; target = 0; nWant = Math.max(1, live(0).size() / 3); party.clear(); }
        else if (ph == Ph.SCOUT && tDetect < 0) { ph = Ph.SETTLE; target = 0; }
    }

    // ---------------------------------------------------------------- the siege

    UUID prey() { return pl().uid; }

    /** Hand a job to an Echo once: role() resets the walk, so only when kind, spot or strike changed or the job expired. */
    void give(Echo e, String move, Vec spot, boolean strike, Vec at, long now) {
        Object[] g = given.get(e);
        boolean same = g != null && g[0].equals(move) && ((Vec) g[1]).dist(spot) < 4 && (Boolean) g[2] == strike && e.objective != null && e.objective == g[3] && e.objective.expiry() > now + 150;
        if (same) return;
        e.role(new Territory.Role(move, spot, null), prey(), at, strike, now + 600, now);
        given.put(e, new Object[] {move, spot, strike, e.objective});
    }

    void release() {
        for (Echo e : everSquad) { if (e.hp > 0) { e.objective = null; if (e.helper) e.helper = false; } }
        helpers.clear(); given.clear(); everSquad.clear();
    }

    List<Echo> squad(long now) {
        var own = live(0); own.sort(Comparator.comparingDouble(e -> Echo.flat(e.pos, bc)));
        List<Echo> sq = new ArrayList<>(own.subList(0, Math.max(0, own.size() - c.siegeKeep)));
        for (Echo h : helpers) { if (h.hp <= 0) { if (deadH.add(h)) waveDead[h.terr]++; } else sq.add(h); }
        for (Echo e : own) if (!sq.contains(e) && everSquad.contains(e)) { e.objective = null; given.remove(e); everSquad.remove(e); }
        everSquad.addAll(sq);
        sq.sort(Comparator.comparing(e -> e.uid));
        return sq;
    }

    void siege(long now) {
        if (siegeAt < 0) { siegeAt = now; waveAt = now; for (Echo e : party) e.objective = null; party.clear(); }
        List<Echo> sq = squad(now);
        maxSquad = Math.max(maxSquad, sq.size());
        if (on("offer")) ask(now, sq.size());
        Echo seer = null;
        for (Echo e : sq) if (e.seenAge(now) <= 40 && e.lastSeen() != null && !base.contains(e.lastSeen().pos())) { seer = e; break; }
        if (seer != null) { sawAt = now; lastSight = seer.lastSeen().pos(); }
        // wave bookkeeping: patience elapsed with no kill = a failed hunt; WAR_CALL after siegeWar of them
        if (now - waveAt >= c.siegePatience) {
            fails++; waves++; waveAt = now; trustWave();
            if (!on("tactics")) struck = false;
            if (on("war") && fails >= c.siegeWar) warCalled = true;
        }
        int m = sq.size();
        Vec door = base.doorOut();
        // ring spots: tactics keeps the arc in front of the door free (the two guards cover it)
        boolean tact = on("tactics");
        int guards = tact ? Math.min(2, m) : 0, ringN = Math.max(1, m - guards);
        Vec[] spot = new Vec[m];
        for (int i = 0; i < m; i++) {
            if (i < guards) spot[i] = door.add(i == 0 ? -9 : 9, 0, 6);
            else { double ang = Math.PI / 2 + .6 + (2 * Math.PI - 1.2) * (i - guards) / ringN; spot[i] = a.room.clampIn(bc.add(Math.cos(ang) * c.siegeHold, 0, Math.sin(ang) * c.siegeHold)); }
        }
        int inPos = 0; for (int i = 0; i < m; i++) if (Echo.flat(sq.get(i).pos, spot[i]) < IN_PLACE) inPos++;
        boolean outside = now - sawAt <= 200;
        if (!struck && (!on("rally") || inPos >= Math.min(c.siegeRally, m) && m > 0 || now - waveAt >= c.siegeHoldMax || outside && tact)) {
            struck = true; if (strikeAt < 0) { strikeAt = now; inPosAtStrike = inPos; squadAtStrike = m; }
        }
        for (int i = 0; i < m; i++) {
            Echo e = sq.get(i);
            if (!struck) give(e, i < guards ? "guard" : "gather", spot[i], false, door, now);
            else if (!tact) give(e, "press", door, true, door, now);
            else if (outside && lastSight != null) {
                if (i < guards) give(e, "guard", door, false, door, now);
                else give(e, "press", lastSight, true, lastSight, now);
            } else give(e, i < guards ? "guard" : "gather", spot[i], false, door, now); // back to the ring: out of earshot, the player comes out (lure by absence), then ambush
        }
        if (strikeAt >= 0) for (Echo e : sq) if (!arr.containsKey(e) && now >= strikeAt && Echo.flat(e.pos, door) < ARRIVE) arr.put(e, now);
        for (Echo h : helpers) if (h.hp > 0 && Echo.flat(h.pos, bc) < NEAR) arrivedH.add(h);
    }

    /** HELP (asker) -> ALLY_OFFER (donor) -> ALLY_ACK (asker). Arena-side; messages cost 0.25 ticks per block. */
    void ask(long now, int have) {
        if (now - lastAsk < 400) return;
        int want = (warCalled ? 2 * c.siegeRally : c.siegeRally) - have - (int) helpers.stream().filter(h -> h.hp > 0).count();
        if (want <= 0) return;
        lastAsk = now; asks++;
        Integer[] js = new Integer[a.T - 1]; for (int j = 1; j < a.T; j++) js[j - 1] = j;
        Arrays.sort(js, Comparator.comparingDouble(j -> a.room.nests[j].dist(a.room.nests[0])));
        for (int j : js) {
            double d = a.room.nests[j].dist(a.room.nests[0]);
            if (d > c.helpRange || want <= 0) continue;
            List<Echo> free = new ArrayList<>();
            for (Echo e : a.echoes) if (e.hp > 0 && e.terr == j && !e.helper && e.activity != lastnative.echo.Activity.HUNT && e.hp01() > .5) free.add(e);
            int cap = warCalled ? (int) Math.ceil(a.popCap() / 2.0) : 2, k = Math.min(Math.min(cap, free.size() - c.siegeKeep), want);
            if (k <= 0 || trust[j] < c.siegeTrust) { refusals++; continue; }
            offers++; acks++; want -= k; sent[j] += k; a.m.helpSent += k; a.m.engaged.add(j);
            long due = now + (long) (d * .25);
            for (int n = 0; n < k; n++) { Echo h = free.get(n); h.helper = true; a.later.add(new Object[] {due, (Runnable) () -> { if (h.hp > 0) helpers.add(h); }}); }
        }
    }

    void trustWave() {
        for (int j = 1; j < a.T; j++) { if (waveDead[j] > 0) trust[j] = Math.max(0, trust[j] - .25 * waveDead[j]); else if (sent[j] > 0) trust[j] = Math.min(1, trust[j] + .05); waveDead[j] = 0; }
    }

    void trustEnd(boolean won) { for (int j = 1; j < a.T; j++) if (sent[j] > 0) trust[j] = Math.max(0, Math.min(1, trust[j] + (won ? .2 : -.1))); }

    // ---------------------------------------------------------------- episode runner and row

    static Map<String, Object> episode(ArenaConfig c) {
        Arena a = new Arena(c, null);
        Siege s = Siege.of(a);
        long now;
        for (now = 1; now <= c.ticks; now++) { a.tick(now); if (s != null && s.finished(now)) break; }
        a.m.ticks = now - 1;
        return s == null ? Map.of() : s.row(Math.min(now, c.ticks));
    }

    Map<String, Object> row(long end) {
        Map<String, Object> r = new LinkedHashMap<>();
        Player p = pl();
        r.put("variant", c.variant); r.put("seed", c.seed);
        String out = ph == null ? "nobase" : p.dead ? "killed" : p.escaped ? "escaped" : "timeout";
        r.put("outcome", out);
        r.put("kill", p.dead ? 1 : 0);
        r.put("looted", p.escaped ? 1 : 0);
        r.put("ttk", p.dead ? tKill : -1);
        r.put("echo_deaths", a.m.deaths);
        r.put("p_dealt", ArenaMetrics.round(a.m.taken));
        Set<Integer> inv = new TreeSet<>(); inv.add(0); for (Echo e : everSquad) inv.add(e.terr); for (int j = 1; j < a.T; j++) if (sent[j] > 0) inv.add(j);
        r.put("terr_involved", inv.size());
        r.put("helpers_sent", Arrays.stream(sent).sum());
        r.put("helpers_arrived", arrivedH.size());
        List<Long> av = arr.values().stream().sorted().toList();
        r.put("arrivals", av.size());
        r.put("arr_spread", av.size() < 2 ? -1 : av.get(av.size() - 1) - av.get(0));
        r.put("in_pos_at_strike", inPosAtStrike); r.put("squad_at_strike", squadAtStrike); r.put("squad_max", maxSquad);
        long ref = target == 0 ? (tKill >= 0 ? tKill : (held(0) ? -1 : tReady)) : tDecide;
        boolean ok = settledAt >= 0 && ref >= 0 && settledAt - ref <= c.siegeSettleN;
        r.put("exp_ok", ok ? 1 : 0);
        r.put("exp_ticks", ok ? settledAt - ref : -1);
        r.put("exp_where", target);
        r.put("party_d", party.isEmpty() ? -1 : ArenaMetrics.round(party.stream().mapToDouble(e -> Echo.flat(e.pos, area[target])).average().getAsDouble()));
        r.put("party_n", party.size());
        int edges = 0; for (int j = 1; j < a.T; j++) if (sent[j] >= 2 && trust[j] >= .5) edges++;
        r.put("ally_edges", edges);
        r.put("sealed", firstOut < 0 && ph != null ? 1 : 0);
        r.put("out_ticks", outTicks);
        r.put("detect_t", tDetect);
        r.put("decision", decision);
        r.put("waves_failed", fails); r.put("asks", asks); r.put("offers", offers); r.put("refusals", refusals); r.put("war", warCalled ? 1 : 0);
        r.put("strikes", a.m.strikes); r.put("hits", a.m.hits); r.put("ticks", end);
        return r;
    }

    // ---------------------------------------------------------------- CLI: Siege spec.json [outDir]  (variants + seeds, or "sweep")

    static final String[] COLS = {"kill", "ttk", "echo_deaths", "terr_involved", "helpers_sent", "helpers_arrived", "arr_spread", "exp_ok", "exp_ticks", "ally_edges", "sealed", "looted", "out_ticks"};

    static double num(Map<String, Object> r, String k) { Object o = r.get(k); return o == null ? Double.NaN : ((Number) o).doubleValue(); }
    static double mean(List<Map<String, Object>> l, String k, boolean skipNeg) {
        return l.stream().mapToDouble(r -> num(r, k)).filter(x -> !Double.isNaN(x) && (!skipNeg || x >= 0)).average().orElse(Double.NaN);
    }

    static double score(List<Map<String, Object>> l) { return mean(l, "kill", false) + .25 * mean(l, "exp_ok", false) - .05 * mean(l, "echo_deaths", false); }

    /** Bootstrap 95% CI of mean(kill) difference vs a reference sample (paired by index when same length is not required). */
    static String ci(List<Map<String, Object>> x, List<Map<String, Object>> ref, String k) {
        if (ref == null || x == ref) return "";
        double[] a = x.stream().mapToDouble(r -> num(r, k)).toArray(), b = ref.stream().mapToDouble(r -> num(r, k)).toArray();
        Random rng = new Random(7); double[] d = new double[1000];
        for (int i = 0; i < d.length; i++) { double s = 0, t = 0; for (int j = 0; j < a.length; j++) s += a[rng.nextInt(a.length)]; for (int j = 0; j < b.length; j++) t += b[rng.nextInt(b.length)]; d[i] = s / a.length - t / b.length; }
        Arrays.sort(d);
        return String.format(Locale.ROOT, " [%+.2f,%+.2f]", d[25], d[974]);
    }

    static String table(Map<String, List<Map<String, Object>>> rows) {
        String[] h = {"variant", "n", "kill%", "kill CI vs first", "ttk", "echo_deaths", "terr", "help_sent", "help_arr", "arr_spread", "exp_ok%", "sealed%", "looted%", "edges"};
        StringBuilder b = new StringBuilder("| " + String.join(" | ", h) + " |\n|" + "---|".repeat(h.length) + "\n");
        List<Map<String, Object>> ref = rows.values().iterator().next();
        for (var e : rows.entrySet()) {
            var l = e.getValue();
            double[] ttk = l.stream().mapToDouble(r -> num(r, "ttk")).filter(x -> x >= 0).sorted().toArray();
            Object[] v = {e.getKey(), l.size(), 100 * mean(l, "kill", false), ci(l, ref, "kill").trim(), ttk.length == 0 ? Double.NaN : ttk[ttk.length / 2], mean(l, "echo_deaths", false), mean(l, "terr_involved", false), mean(l, "helpers_sent", false), mean(l, "helpers_arrived", false),
                mean(l, "arr_spread", true), 100 * mean(l, "exp_ok", false), 100 * mean(l, "sealed", false), 100 * mean(l, "looted", false), mean(l, "ally_edges", false)};
            b.append("|");
            for (Object o : v) b.append(' ').append(o instanceof Double d ? (Double.isNaN(d) ? "-" : String.format(Locale.ROOT, Math.abs(d) >= 100 ? "%.0f" : "%.2f", d)) : o).append(" |");
            b.append('\n');
        }
        return b.toString();
    }

    static List<Map<String, Object>> run(ExecutorService pool, ArenaConfig base, int from, int to, long seed0) throws Exception {
        List<Future<Map<String, Object>>> fs = new ArrayList<>();
        for (int s = from; s < to; s++) { long seed = seed0 + s; fs.add(pool.submit(() -> episode(base.withSeed(seed)))); }
        List<Map<String, Object>> out = new ArrayList<>();
        for (var f : fs) out.add(f.get());
        return out;
    }

    public static void main(String[] argv) throws Exception {
        Path f = Path.of(argv.length > 0 ? argv[0] : "configs/arena/siege.json");
        Path out = Path.of(argv.length > 1 ? argv[1] : "build/arena/siege");
        JsonObject spec = JsonParser.parseString(Files.readString(f)).getAsJsonObject();
        System.setProperty("arena.out", out.toString());
        Files.createDirectories(out);
        int seeds = Integer.getInteger("arena.seeds", spec.has("seeds") ? spec.get("seeds").getAsInt() : 8);
        long seed0 = spec.has("seed0") ? spec.get("seed0").getAsLong() : 1;
        int threads = spec.has("threads") ? spec.get("threads").getAsInt() : 4;
        String only = System.getProperty("arena.only");
        JsonObject base = spec.has("base") ? spec.getAsJsonObject("base") : new JsonObject();
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        try {
            long t0 = System.nanoTime();
            Map<String, ArenaConfig> vs = new LinkedHashMap<>();
            for (var e : spec.getAsJsonObject("variants").entrySet()) if (only == null || Arrays.asList(only.split(",")).contains(e.getKey())) vs.put(e.getKey(), ArenaConfig.of(base, e.getValue().getAsJsonObject(), e.getKey()));
            if (spec.has("sweep")) { sweep(pool, spec.getAsJsonObject("sweep"), vs, seed0, out); return; }
            Map<String, List<Map<String, Object>>> rows = new LinkedHashMap<>();
            for (var v : vs.entrySet()) {
                var l = run(pool, v.getValue(), 0, seeds, seed0); rows.put(v.getKey(), l);
                Files.writeString(out.resolve(v.getKey() + ".jsonl"), l.stream().map(ArenaConfig.GSON::toJson).map(s -> s.replaceAll("\\s+", " ")).reduce("", (x, y) -> x + y + "\n"));
            }
            String t = table(rows);
            Files.writeString(out.resolve("summary.md"), t);
            System.out.println(t + String.format(Locale.ROOT, "siege: %d variants x %d seeds in %.1f s -> %s", vs.size(), seeds, (System.nanoTime() - t0) / 1e9, out.toAbsolutePath()));
        } finally { pool.shutdown(); }
    }

    /** Successive halving over random grid points of the coop/territory switches. Score = kill + .25 exp_ok - .05 echo_deaths. */
    static void sweep(ExecutorService pool, JsonObject sw, Map<String, ArenaConfig> vs, long seed0, Path out) throws Exception {
        ArenaConfig base = vs.get(sw.get("variant").getAsString());
        JsonObject grid = sw.getAsJsonObject("grid");
        int n = sw.has("candidates") ? sw.get("candidates").getAsInt() : 24, s = sw.has("seeds0") ? sw.get("seeds0").getAsInt() : 4, smax = sw.has("seedsMax") ? sw.get("seedsMax").getAsInt() : 32;
        Random rng = new Random(11);
        Map<String, ArenaConfig> cand = new LinkedHashMap<>();
        JsonObject b0 = ArenaConfig.GSON.toJsonTree(base).getAsJsonObject();
        for (int i = 0; i < n * 20 && cand.size() < n; i++) {
            JsonObject o = b0.deepCopy(); StringBuilder nm = new StringBuilder();
            for (var e : grid.entrySet()) { var arr = e.getValue().getAsJsonArray(); var v = arr.get(rng.nextInt(arr.size())); o.add(e.getKey(), v); nm.append(e.getKey().replace("siege", "")).append(v.getAsString()).append(' '); }
            String key = nm.toString().trim();
            if (!cand.containsKey(key)) { o.addProperty("variant", key); cand.put(key, ArenaConfig.GSON.fromJson(o, ArenaConfig.class)); }
        }
        Map<String, List<Map<String, Object>>> cache = new LinkedHashMap<>();
        StringBuilder log = new StringBuilder();
        List<String> alive = new ArrayList<>(cand.keySet());
        while (true) {
            for (String k : alive) { var have = cache.computeIfAbsent(k, x -> new ArrayList<>()); if (have.size() < s) have.addAll(run(pool, cand.get(k), have.size(), s, seed0)); }
            alive.sort(Comparator.comparingDouble((String k) -> -score(cache.get(k))));
            log.append(String.format(Locale.ROOT, "%n### stage seeds=%d candidates=%d%n", s, alive.size()));
            for (int i = 0; i < alive.size(); i++) { var l = cache.get(alive.get(i)); log.append(String.format(Locale.ROOT, "%2d score %.3f kill %.2f exp %.2f deaths %.2f  %s%n", i + 1, score(l), mean(l, "kill", false), mean(l, "exp_ok", false), mean(l, "echo_deaths", false), alive.get(i))); }
            if (alive.size() <= 3 || s >= smax) break;
            alive = new ArrayList<>(alive.subList(0, Math.max(3, (alive.size() + 1) / 2))); s *= 2;
        }
        Files.writeString(out.resolve("sweep.txt"), log.toString());
        System.out.println(log);
    }
}
