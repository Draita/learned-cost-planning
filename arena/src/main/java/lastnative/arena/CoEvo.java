package lastnative.arena;

import com.google.gson.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.function.Function;

/**
 * Player / Echo co-evolution (docs/research/arena-player.md). Usage: CoEvo coevo.json [outDir].
 * Per generation (genRounds rounds each): the player (PlayerGoap brain, learning) trains against a FROZEN snapshot of the latest accepted Echo side while the
 * Echo side (hunter/talk/territory MoaCost + coop values, via Coop.snapshot/restore/freeze) trains against a FROZEN snapshot of the latest accepted player.
 * Each training round plays the current opponent (1 - leagueP) or a random league snapshot (leagueP). A candidate replaces the accepted side only if a paired
 * evaluation (same arena seeds, same opponents: accepted + league) shows it is not worse than the accepted side. Deterministic per seed.
 * Output: generations.csv, crossplay_player.csv, crossplay_echo.csv, summary.txt, brains/ (BrainExport bundle of the final pair).
 */
public final class CoEvo {
    /** Outcome of one round. */
    record Res(int loot, int dead, int fled, double echoDeaths, double pKills, long ticks) {
        static Res of(Map<String, Object> r) {
            return new Res(num(r, "looted") > 0 ? 1 : 0, num(r, "kill") > 0 ? 1 : 0, num(r, "fled") > 0 ? 1 : 0, num(r, "deaths"), num(r, "p_kills"), (long) num(r, "ticks"));
        }
        static double num(Map<String, Object> r, String k) { Object o = r.get(k); return o == null ? 0 : ((Number) o).doubleValue(); }
        double pScore() { return loot - dead; }
        double eScore() { return dead + .5 * (1 - loot) - .1 * echoDeaths; }
    }

    static final class Side<S> { S acc; final List<S> league = new ArrayList<>(); final List<String> names = new ArrayList<>(); }

    final JsonObject spec;
    final ArenaConfig cfg;
    final Path out;
    final int gens, genRounds, evalRounds, crossRounds, leagueMax, threads;
    final double leagueP;
    final long seed;
    final ExecutorService pool;
    final Random rng;
    final String gearSpec;

    CoEvo(JsonObject spec, Path out) {
        this.spec = spec; this.out = out;
        JsonObject base = spec.has("base") ? spec.getAsJsonObject("base") : new JsonObject();
        seed = spec.has("seed") ? spec.get("seed").getAsLong() : 1;
        cfg = ArenaConfig.of(base, null, "coevo").withSeed(seed);
        cfg.league = false; cfg.rounds = 1;
        gearSpec = cfg.gear;
        gens = i("generations", 8); genRounds = i("genRounds", 10); evalRounds = i("evalRounds", 16); crossRounds = i("crossRounds", 16); leagueMax = i("leagueMax", 6); threads = i("threads", 8);
        leagueP = spec.has("leagueP") ? spec.get("leagueP").getAsDouble() : .3;
        pool = Executors.newFixedThreadPool(threads);
        rng = new Random(seed * 7919 + 17);
    }

    int i(String k, int d) { return spec.has(k) ? spec.get(k).getAsInt() : d; }

    public static void main(String[] argv) throws Exception {
        Path f = Path.of(argv.length > 0 ? argv[0] : "configs/arena/coevo.json");
        Path out = Path.of(argv.length > 1 ? argv[1] : "build/arena/coevo");
        Files.createDirectories(out);
        System.setProperty("arena.out", out.toString());
        System.setProperty("arena.brains", out.resolve("brains").toString());
        CoEvo c = new CoEvo(JsonParser.parseString(Files.readString(f)).getAsJsonObject(), out);
        try { c.run(); } finally { c.pool.shutdown(); }
    }

    // ---------------------------------------------------------------- one round
    /** Gear name for round index k of generation g (config gear: a tier, sample = cycling tiers, progress = tier rises with the generation). */
    String gearFor(int g, int k) {
        return switch (gearSpec) {
            case "sample" -> Player.TIERS[Math.floorMod(g * 7 + k, Player.TIERS.length)].name();
            case "progress" -> Player.TIERS[Math.min(Player.TIERS.length - 1, Player.TIERS.length * g / Math.max(1, gens))].name();
            default -> gearSpec;
        };
    }

    /** One fresh-world round, everything frozen: player snapshot ps (null = untrained) against Echo snapshot es (null = untrained); smart = the rule player. */
    Res eval(long s, String gear, Coop.Snap es, PlayerGoap.Snap ps, boolean smart) {
        ArenaConfig c = cfg.withSeed(s); c.gear = gear;
        if (smart) { c.player = "smart"; c.learner = "none"; }
        Arena a = new Arena(c, null);
        if (es != null) Coop.restore(a.learners, es, Coop.of(a));
        Coop.freeze(a.learners, a, true);
        if (!smart) { var b = PlayerGoap.brain(a); if (ps != null) b.restore(ps); b.frozen = true; }
        Map<String, Object>[] row = new Map[1];
        a.runRounds(1, r -> row[0] = r);
        if (a.players.get(0).gp != null && a.players.get(0).gp.bb != null) a.players.get(0).gp.endRound(a.players.get(0).dead);
        return Res.of(row[0]);
    }

    /** Pooled evals in index order (deterministic). */
    List<Res> evalAll(int n, Function<Integer, Callable<Res>> job) throws Exception {
        List<Future<Res>> fs = new ArrayList<>();
        for (int k = 0; k < n; k++) fs.add(pool.submit(job.apply(k)));
        List<Res> out = new ArrayList<>();
        for (var f : fs) out.add(f.get());
        return out;
    }

    /** A training world: one persistent Arena whose Echoes, Memory and clock carry over rounds (Echoes heal `rest` between rounds as Arena.startRound does). */
    final class World {
        final Arena a; int n; Object loaded;
        World(long s) { ArenaConfig c = cfg.withSeed(s); a = new Arena(c, null); }
        Res round(String gear) {
            a.c.gear = gear;
            if (n++ > 0) for (Echo e : a.echoes) if (e.hp > 0) e.hp = Math.min(a.eHealth(), e.hp + a.c.rest * (a.eHealth() - e.hp));
            Map<String, Object>[] row = new Map[1];
            a.runRounds(1, r -> row[0] = r);
            return Res.of(row[0]);
        }
    }

    record Mean(double loot, double dead, double fled, double echoDeaths, double pKills, double ticks) {
        static Mean of(List<Res> l) {
            int n = Math.max(1, l.size());
            return new Mean(100.0 * l.stream().mapToInt(Res::loot).sum() / n, 100.0 * l.stream().mapToInt(Res::dead).sum() / n, 100.0 * l.stream().mapToInt(Res::fled).sum() / n,
                l.stream().mapToDouble(Res::echoDeaths).sum() / n, l.stream().mapToDouble(Res::pKills).sum() / n, l.stream().mapToLong(Res::ticks).sum() / (double) n);
        }
        String csv() { return String.format(Locale.ROOT, "%.1f,%.1f,%.1f,%.3f,%.3f,%.0f", loot, dead, fled, echoDeaths, pKills, ticks); }
    }

    // ---------------------------------------------------------------- generations
    void run() throws Exception {
        long t0 = System.nanoTime();
        Side<PlayerGoap.Snap> P = new Side<>();
        Side<Coop.Snap> E = new Side<>();
        World wp = new World(seed), we = new World(seed);
        P.acc = PlayerGoap.brain(wp.a).snapshot(); P.league.add(P.acc); P.names.add("untrained");
        E.acc = Coop.snapshot(we.a.learners, Coop.of(we.a)); E.league.add(E.acc); E.names.add("untrained");
        StringBuilder gl = new StringBuilder("gen,p_accepted,e_accepted,train_p_loot,train_p_death,train_p_fled,train_p_echo_deaths,train_p_kills,train_p_ticks,train_e_loot,train_e_death,train_e_fled,train_e_echo_deaths,train_e_kills,train_e_ticks,"
            + "pair_loot,pair_death,pair_fled,pair_echo_deaths,pair_kills,pair_ticks,echo_kills_per_round,p_diff,e_diff,p_league,e_league,p_model,wall_s\n");
        System.out.println("coevo: " + gens + " generations x " + genRounds + " rounds, seed " + seed + ", brain " + cfg.brain + ", gear " + gearSpec);
        for (int g = 0; g < gens; g++) {
            final int gen = g; final var pAcc = P.acc; final var eAcc = E.acc;
            // ---- train both sides at once against frozen snapshots of the other side's latest accepted version
            Future<List<Res>> fp = pool.submit(() -> trainPlayer(wp, gen, pAcc, E));
            Future<List<Res>> fe = pool.submit(() -> trainEchoes(we, gen, eAcc, P));
            List<Res> tp = fp.get(), te = fe.get();
            PlayerGoap.Snap pCand = PlayerGoap.brain(wp.a).snapshot();
            Coop.Snap eCand = Coop.snapshot(we.a.learners, Coop.of(we.a));
            // ---- paired acceptance checks
            double[] pd = acceptPlayer(gen, pCand, pAcc, E), ed = acceptEchoes(gen, eCand, eAcc, P);
            boolean pOk = pd[0] >= -.5 * pd[1], eOk = ed[0] >= -.5 * ed[1];
            if (pOk) { P.acc = pCand; P.league.add(pCand); P.names.add("g" + gen); trim(P); }
            if (eOk) { E.acc = eCand; E.league.add(eCand); E.names.add("g" + gen); trim(E); }
            // ---- the accepted pair head to head (fresh worlds)
            final var pa = P.acc; final var ea = E.acc;
            Mean pair = Mean.of(evalAll(evalRounds, k -> () -> eval(seed * 100000 + gen * 1000 + 500 + k, gearFor(gen, k), ea, pa, false)));
            Mean mp = Mean.of(tp), me = Mean.of(te);
            gl.append(String.format(Locale.ROOT, "%d,%d,%d,%s,%s,%s,%.3f,%.3f,%.3f,%d,%d,%d,%d%n", gen, pOk ? 1 : 0, eOk ? 1 : 0, mp.csv(), me.csv(), pair.csv(), pair.dead / 100, pd[0], ed[0], P.league.size(), E.league.size(), pa.version(),
                (System.nanoTime() - t0) / 1_000_000_000L));
            System.out.printf(Locale.ROOT, "gen %d: player %s (d=%+.2f) echoes %s (d=%+.2f) | pair loot %.0f%% death %.0f%% echo deaths %.2f | train loot %.0f%% death %.0f%% (%d s)%n", gen, pOk ? "ACCEPT" : "reject", pd[0], eOk ? "ACCEPT" : "reject", ed[0], pair.loot, pair.dead, pair.echoDeaths, mp.loot, mp.dead, (System.nanoTime() - t0) / 1_000_000_000L);
            Files.writeString(out.resolve("generations.csv"), gl.toString());
        }
        crossplay(P, E);
        export(P, E, we);
    }

    static <S> void trim(Side<S> s) { while (s.league.size() > 12) { s.league.remove(1); s.names.remove(1); } }

    /** Player trains in `w`: the Echo side is the accepted snapshot (1 - leagueP) or a league snapshot, frozen. */
    List<Res> trainPlayer(World w, int gen, PlayerGoap.Snap start, Side<Coop.Snap> E) {
        var b = PlayerGoap.brain(w.a); b.restore(start); b.frozen = false;
        Random r = new Random(seed * 31 + gen * 101 + 1);
        List<Res> out = new ArrayList<>();
        for (int k = 0; k < genRounds; k++) {
            Coop.Snap es = r.nextDouble() < leagueP ? E.league.get(r.nextInt(E.league.size())) : E.acc;
            if (w.loaded != es) { Coop.restore(w.a.learners, es, Coop.of(w.a)); w.loaded = es; }
            Coop.freeze(w.a.learners, w.a, true);
            out.add(w.round(gearFor(gen, k)));
        }
        return out;
    }

    /** Echoes train in `w`: the player is the accepted snapshot or a league snapshot, frozen (greedy, no learning). */
    List<Res> trainEchoes(World w, int gen, Coop.Snap start, Side<PlayerGoap.Snap> P) {
        Coop.restore(w.a.learners, start, Coop.of(w.a)); Coop.freeze(w.a.learners, w.a, false);
        var b = PlayerGoap.brain(w.a); b.frozen = true;
        Random r = new Random(seed * 31 + gen * 101 + 2);
        List<Res> out = new ArrayList<>();
        for (int k = 0; k < genRounds; k++) {
            PlayerGoap.Snap ps = r.nextDouble() < leagueP ? P.league.get(r.nextInt(P.league.size())) : P.acc;
            b.restore(ps); b.frozen = true;
            Coop.freeze(w.a.learners, w.a, false);
            out.add(w.round(gearFor(gen, k)));
        }
        return out;
    }

    /** Paired player check: candidate vs accepted player on identical arena seeds against the accepted Echoes and league Echoes. Returns {mean diff, se}. */
    double[] acceptPlayer(int gen, PlayerGoap.Snap cand, PlayerGoap.Snap inc, Side<Coop.Snap> E) throws Exception {
        List<Coop.Snap> opp = opponents(E, gen);
        return paired(evalRounds, k -> () -> eval(seed * 100000 + gen * 1000 + k, gearFor(gen, k), opp.get(k % opp.size()), cand, false),
            k -> () -> eval(seed * 100000 + gen * 1000 + k, gearFor(gen, k), opp.get(k % opp.size()), inc, false), Res::pScore);
    }

    /** Paired Echo check: candidate vs accepted Echoes on identical arena seeds against the accepted player and league players. */
    double[] acceptEchoes(int gen, Coop.Snap cand, Coop.Snap inc, Side<PlayerGoap.Snap> P) throws Exception {
        List<PlayerGoap.Snap> opp = new ArrayList<>(); opp.add(P.acc);
        Random r = new Random(seed * 13 + gen);
        for (int k = 0; k < Math.min(3, P.league.size()); k++) opp.add(P.league.get(r.nextInt(P.league.size())));
        return paired(evalRounds, k -> () -> eval(seed * 100000 + gen * 1000 + 200 + k, gearFor(gen, k), cand, opp.get(k % opp.size()), false),
            k -> () -> eval(seed * 100000 + gen * 1000 + 200 + k, gearFor(gen, k), inc, opp.get(k % opp.size()), false), Res::eScore);
    }

    List<Coop.Snap> opponents(Side<Coop.Snap> E, int gen) {
        List<Coop.Snap> opp = new ArrayList<>(); opp.add(E.acc);
        Random r = new Random(seed * 17 + gen);
        for (int k = 0; k < Math.min(3, E.league.size()); k++) opp.add(E.league.get(r.nextInt(E.league.size())));
        return opp;
    }

    double[] paired(int n, Function<Integer, Callable<Res>> cand, Function<Integer, Callable<Res>> inc, java.util.function.ToDoubleFunction<Res> score) throws Exception {
        List<Res> a = evalAll(n, cand), b = evalAll(n, inc);
        double[] d = new double[n]; double m = 0;
        for (int k = 0; k < n; k++) { d[k] = score.applyAsDouble(a.get(k)) - score.applyAsDouble(b.get(k)); m += d[k] / n; }
        double v = 0; for (double x : d) v += (x - m) * (x - m) / Math.max(1, n - 1);
        return new double[] {m, Math.sqrt(v / n)};
    }

    // ---------------------------------------------------------------- cross-play and export
    void crossplay(Side<PlayerGoap.Snap> P, Side<Coop.Snap> E) throws Exception {
        StringBuilder sp = new StringBuilder("final_player_vs,n,loot_pct,death_pct,fled_pct,echo_deaths_per_round,player_kills,ticks\n");
        for (int j = 0; j < E.league.size(); j++) {
            final var es = E.league.get(j); final int jj = j;
            sp.append(E.names.get(j)).append(',').append(crossN()).append(',').append(Mean.of(evalAll(crossRounds, k -> () -> eval(seed * 100000 + 90000 + jj * 100 + k, gearFor(gens, k), es, P.acc, false))).csv()).append('\n');
        }
        sp.append("final_echoes_as_listed,").append(crossN()).append(',').append(Mean.of(evalAll(crossRounds, k -> () -> eval(seed * 100000 + 91000 + k, gearFor(gens, k), E.acc, P.acc, false))).csv()).append('\n');
        Files.writeString(out.resolve("crossplay_player.csv"), sp.toString());
        StringBuilder se = new StringBuilder("final_echoes_vs,n,loot_pct,death_pct,fled_pct,echo_deaths_per_round,player_kills,ticks\n");
        for (int j = 0; j < P.league.size(); j++) {
            final var ps = P.league.get(j); final int jj = j;
            se.append(P.names.get(j)).append(',').append(crossN()).append(',').append(Mean.of(evalAll(crossRounds, k -> () -> eval(seed * 100000 + 92000 + jj * 100 + k, gearFor(gens, k), E.acc, ps, false))).csv()).append('\n');
        }
        se.append("rule_smart,").append(crossN()).append(',').append(Mean.of(evalAll(crossRounds, k -> () -> eval(seed * 100000 + 93000 + k, gearFor(gens, k), E.acc, null, true))).csv()).append('\n');
        se.append("untrained_echoes_vs_rule_smart,").append(crossN()).append(',').append(Mean.of(evalAll(crossRounds, k -> () -> eval(seed * 100000 + 93000 + k, gearFor(gens, k), E.league.get(0), null, true))).csv()).append('\n');
        Files.writeString(out.resolve("crossplay_echo.csv"), se.toString());
        System.out.println("crossplay_player.csv\n" + sp + "crossplay_echo.csv\n" + se);
    }

    int crossN() { return crossRounds; }

    void export(Side<PlayerGoap.Snap> P, Side<Coop.Snap> E, World we) throws Exception {
        Coop.restore(we.a.learners, E.acc, Coop.of(we.a));
        int nf = i("finalRounds", crossRounds);
        List<Res> fin = evalAll(nf, k -> () -> eval(seed * 100000 + 94000 + k, gearFor(gens, k), E.acc, P.acc, false));
        List<Map<String, Object>> rows = new ArrayList<>();
        for (Res r : fin) { Map<String, Object> m = new LinkedHashMap<>(); m.put("kill", r.dead()); m.put("looted", r.loot()); m.put("fled", r.fled()); m.put("p_kills", r.pKills()); m.put("deaths", r.echoDeaths()); rows.add(m); }
        try {
            Path f = BrainExport.write("coevo-" + seed, Map.of("coevo_final", cfg), Map.of("coevo_final", rows), Map.of("coevo_final", List.of(we.a)), seed, 1);
            System.out.println("brain bundle -> " + f.toAbsolutePath());
        } catch (Exception | LinkageError e) { System.out.println("BrainExport failed: " + e); }
        Mean m = Mean.of(fin);
        StringBuilder sb = new StringBuilder(String.format(Locale.ROOT, "final pair (n=%d): loot %.1f%% death %.1f%% fled %.1f%% echo deaths/round %.3f player kills/round %.3f ticks %.0f%n", nf, m.loot, m.dead, m.fled, m.echoDeaths, m.pKills, m.ticks));
        for (Player.Gear g : Player.TIERS) {
            List<Res> t = new ArrayList<>(); for (int k = 0; k < nf; k++) if (gearFor(gens, k).equals(g.name())) t.add(fin.get(k));
            if (!t.isEmpty()) { Mean q = Mean.of(t); sb.append(String.format(Locale.ROOT, "tier %s n=%d: death %.1f%% win(loot) %.1f%% echo deaths/round %.3f ticks %.0f%n", g.name(), t.size(), q.dead, q.loot, q.echoDeaths, q.ticks)); }
        }
        Files.writeString(out.resolve("summary.txt"), sb.toString());
    }
}
