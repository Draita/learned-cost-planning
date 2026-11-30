package playerpredictor;

import com.google.gson.Gson;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.TimeUnit;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.item.ItemStack;
import playerpredictor.PlayerPredictor.Cell;
import playerpredictor.PlayerPredictor.Prediction;
import playerpredictor2.FloodSpace;
import playerpredictor2.PlayerPredictor2;
import playerpredictor2.Sensors.Snapshot;

/**
 * player-predictor-2 (its protected setup, with flood-fill exits) beside the original predictor; in this package to
 * reach the original's package-private LevelWorld. It only decides which place comes first at 60 s and 300 s;
 * everything else stays the original's (the backup). Every observed second is appended to a log and replayed on the
 * next start, so training carries across runs. Replay has no blocks, so exits are learned live only.
 */
public final class Predictor2 {
    private static final int[] HORIZONS = {60, 300};
    private static final int REPLAY = 7200; // newest seconds replayed on start
    private static final Gson JSON = new com.google.gson.GsonBuilder().serializeSpecialFloatingPointValues().create();

    private record Trial(long end, int h, Cell origin, Cell pick, Cell original, Set<Cell> visited) {}

    private final PlayerPredictor2 engine = new PlayerPredictor2();
    private final Thread replayer;
    private final List<Trial> open = new ArrayList<>();
    private final Map<Integer, int[]> score = new TreeMap<>(); // horizon -> {compared, predictor 2 hits, original hits}
    private final Path log;
    private volatile Map<Integer, Prediction> picks = Map.of();
    private volatile String error = "";
    private long offered, last, observed, replayed;
    private int openings;
    private String space = "";

    public Predictor2(Path log) {
        this.log = log;
        replayer = new Thread(this::replay, "Predictor2");
        replayer.setDaemon(true);
        replayer.start();
    }

    /** Server thread (it reads blocks): the original predictor's newest view; each sample is learned once. */
    public void offer(PlayerPredictor.View view, ServerPlayer player) {
        if (replayer.isAlive() || view.sensors().tick() <= offered) return;
        offered = view.sensors().tick();
        try {
            int blocks = player.getInventory().items.stream().filter(LevelWorld::building).mapToInt(ItemStack::getCount).sum();
            step(JSON.fromJson(JSON.toJson(view.sensors()), Snapshot.class), view.predictions(),
                world(new LevelWorld(player.serverLevel())), blocks);
        } catch (IOException | RuntimeException e) {
            error = e.toString();
        }
    }

    /** The original's block reader behind predictor 2's copy of the same interface. */
    private static FloodSpace.World world(LevelWorld w) {
        return new FloodSpace.World() {
            public boolean loaded(int x, int z) { return w.loaded(x, z); }
            public long coverRevision() { return w.coverRevision(); }
            public int sky(int x, int y, int z) { return w.sky(x, y, z); }
            public boolean solid(int x, int y, int z) { return w.solid(x, y, z); }
            public boolean liquid(int x, int y, int z) { return w.liquid(x, y, z); }
            public boolean climbable(int x, int y, int z) { return w.climbable(x, y, z); }
            public int door(int x, int y, int z) { return w.door(x, y, z); }
            public boolean glass(int x, int y, int z) { return w.glass(x, y, z); }
            public double breakSeconds(int x, int y, int z) { return w.breakSeconds(x, y, z); }
        };
    }

    /** The original view with Predictor 2's place first (and most probable) at each horizon it has an answer for. */
    public PlayerPredictor.View merge(PlayerPredictor.View v) {
        var chosen = picks;
        if (chosen.isEmpty()) return v;
        var predictions = new HashMap<>(v.predictions());
        chosen.forEach((h, pick) -> {
            var rest = predictions.getOrDefault(h, List.of()).stream().filter(p -> p.destination() != null).toList();
            double top = Math.max(pick.probability(), rest.stream().mapToDouble(Prediction::probability).max().orElse(0));
            var list = new ArrayList<Prediction>();
            list.add(with(pick, top));
            for (var p : rest)
                if (!p.destination().equals(pick.destination())) list.add(with(p, Math.min(p.probability(), top * .999)));
            predictions.put(h, List.copyOf(list));
        });
        return new PlayerPredictor.View(v.sensors(), predictions, v.rules(), v.plans(), v.observedChanges(),
            v.firstOccurrences(), v.storedRules(), v.learningMicros(), v.space(), v.classifiers(), v.exitTiming());
    }

    public void close() {
        try {
            replayer.join(TimeUnit.SECONDS.toMillis(10));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private static Prediction with(Prediction p, double probability) {
        return new Prediction(p.technique(), p.outcome(), p.destination(), probability, p.etaSeconds(), p.support());
    }

    private void replay() {
        if (!Files.isRegularFile(log)) return;
        try (var in = Files.newBufferedReader(log, StandardCharsets.UTF_8)) {
            var lines = new ArrayDeque<String>();
            for (String line; (line = in.readLine()) != null; ) {
                lines.add(line);
                if (lines.size() > REPLAY) lines.removeFirst();
            }
            for (String line : lines) step(JSON.fromJson(line, Snapshot.class), Map.of(), null, 0);
        } catch (IOException | RuntimeException e) {
            error = e.toString(); // a cut-off last line must not stop live learning
        }
    }

    /** world == null means replaying the log: learn only, no blocks, no scoring. */
    private void step(Snapshot s, Map<Integer, List<PlayerPredictor.Prediction>> original, FloodSpace.World world, int blocks) throws IOException {
        if (s.tick() <= last) return;
        if (s.tick() - last > 100) open.clear(); // a gap: do not judge guesses across it
        last = s.tick();
        if (world == null) {
            engine.observe(s);
            replayed++;
            return;
        }
        var view = engine.observe(s, world, blocks);
        observed++;
        var at = new playerpredictor.Sensors.Snapshot(s.tick(), s.x(), s.y(), s.z(), Map.of(), Map.of(), List.of(), null, null);
        Cell here = PlayerPredictor.position(at); // same visit grid as the original, so hits are counted in its cells
        for (var it = open.iterator(); it.hasNext(); ) {
            Trial t = it.next();
            if (!t.origin().equals(here)) t.visited().add(here);
            if (s.tick() < t.end()) continue;
            if (t.pick() != null && t.original() != null) {
                int[] n = score.computeIfAbsent(t.h(), k -> new int[3]);
                n[0]++;
                if (t.visited().contains(t.pick())) n[1]++;
                if (t.visited().contains(t.original())) n[2]++;
            }
            it.remove();
        }
        var chosen = new HashMap<Integer, Prediction>();
        for (int h : HORIZONS) {
            var visit = engine.predict(view, h).visit();
            if (visit != null && visit.destination() != null) {
                var to = visit.destination();
                chosen.put(h, new Prediction(visit.technique(), visit.outcome(), new Cell(to.x(), to.y(), to.z()),
                    visit.probability(), visit.etaSeconds(), visit.support()));
            }
            if (s.tick() / 20 % 5 == 0) {
                var top = original.getOrDefault(h, List.of()).stream().filter(p -> p.destination() != null)
                    .max(Comparator.comparingDouble(Prediction::probability)).map(Prediction::destination).orElse(null);
                var pick = chosen.get(h);
                open.add(new Trial(s.tick() + 20L * h, h, here, pick == null ? null : pick.destination(), top, new HashSet<>()));
            }
        }
        picks = chosen;
        if (view.space() != null) {
            space = view.space().kind();
            openings = Math.max(openings, view.space().openings());
        }
        Files.createDirectories(log.toAbsolutePath().getParent());
        Files.writeString(log, JSON.toJson(s) + "\n", StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        var scores = new TreeMap<String, Object>();
        score.forEach((h, n) -> scores.put("s" + h, Map.of("compared", n[0], "predictor2", n[1], "original", n[2])));
        Files.writeString(log.resolveSibling("predictor2-score.json"), JSON.toJson(Map.of("replayed", replayed,
            "observed", observed, "scores", scores, "error", error, "space", space, "most_openings", openings)),
            StandardCharsets.UTF_8);
    }
}
