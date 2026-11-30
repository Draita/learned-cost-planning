package playerpredictor2;

import java.util.*;
import java.util.function.Consumer;
import java.util.function.ToDoubleFunction;
import java.util.stream.Collectors;
import playerpredictor2.Sensors.Snapshot;

public final class PlayerPredictor {
    public record Cell(int x, int y, int z) {}
    public record Prediction(String technique, String outcome, Cell destination, double probability,
                             double etaSeconds, int support) {}
    public record Rule(List<String> conditions, String outcome, int seconds, int support, int successes,
                       double probability, double brier, double parentBrier, String status) {
        public int failures() { return support - successes; }
    }
    public record Plan(int horizonSeconds, List<String> preconditions, List<String> actions, String observedEffect,
                       double probability, double durationSeconds, int support, String status) {}
    public record Space(String kind, double confidence, boolean covered, int visited, int openings, int wide, boolean complete, List<FloodSpace.Exit> exits) {}
    public record Classifier(String name, int seconds, int support, int hits, double brier, double baseline, String status) {}
    public record Learned(List<Prediction> visits, Map<String,Double> actions) {}
    /** Timed exit odds: p(player leaves through this exit within seconds), with the number of trials behind them (support). */
    public record ExitTiming(Map<Integer,Double> p, int support) {
        public double p(int seconds) { return p.getOrDefault(seconds, .5); }
    }
    public record View(Snapshot sensors, Map<Integer,List<Prediction>> predictions, List<Rule> rules,
                       List<Plan> plans, List<String> observedChanges, List<String> firstOccurrences,
                       int storedRules, long learningMicros, Space space, List<Classifier> classifiers,
                       Map<String, ExitTiming> exitTiming) {
        public Optional<Prediction> visit(Cell position, int seconds) {
            return predictions.getOrDefault(seconds, List.of()).stream()
                .filter(p -> grid(position).equals(p.destination())).findFirst();
        }
    }

    public static final Set<String> TECHNIQUES = Set.of("gaze", "raycast", "attention", "glances", "approach",
        "occupancy", "route", "entrance", "return", "familiar", "unfinished", "rules", "plans", "opening");

    static Cell grid(Cell c) {
        return new Cell(Math.floorDiv(c.x, 8) * 8, Math.floorDiv(c.y, 4) * 4, Math.floorDiv(c.z, 8) * 8);
    }
    static Cell position(Snapshot s) { return grid(new Cell(s.x(), s.y(), s.z())); }
    static String visit(Cell c) { return "visit:" + c.x + "," + c.y + "," + c.z; }
    static Cell destination(String label) {
        if (!label.startsWith("visit:")) return null;
        String[] parts = label.substring(6).split(",");
        return new Cell(Integer.parseInt(parts[0]), Integer.parseInt(parts[1]), Integer.parseInt(parts[2]));
    }

    record Key(int seconds, List<String> conditions, String outcome) {}
    record Saved(Key key, Score score) {}
    record ExitCount(String key, int seconds, int count, int hits) {}
    record ExitTrial(String key, long start, int seconds) {}
    record Memory(long step, Set<String> seen, List<Saved> scores, List<ExitCount> exitOdds) {
        Memory(long step, Set<String> seen, List<Saved> scores) { this(step, seen, scores, null); }
    }
    record Trial(Key key, double probability, double baseline, String outcome, float[] features) {}
    record Evaluation(long tick, int horizon, float[] features, int actual) {}
    record Comparison(Key key, String candidate, String gaze) {}

    static final class Score {
        int count, hits;
        long last;
        double weight, positive, elapsed, error, baseline;
        float[] hazard; // per interval: [0,n) weights, [n,2n) positives; null in older saves
        /** Laplace estimate, or 1 - product(1 - interval probability) once intervals have been scored. */
        double probability() {
            double total = (positive + 1) / (weight + 2);
            if (hazard == null) return total;
            int n = hazard.length / 2;
            double miss = 1, even = 1 - Math.pow(1 - total, 1.0 / n); // intervals without evidence share the total evenly
            for (int i = 0; i < n; i++) miss *= 1 - (hazard[n + i] + 2 * even) / (hazard[i] + 2);
            return 1 - miss;
        }
        void interval(int i, int n, boolean hit) {
            if (hazard == null || hazard.length != 2 * n) hazard = new float[2 * n];
            hazard[i]++;
            if (hit) hazard[n + i]++;
        }
        double eta() { return positive == 0 ? -1 : elapsed / positive; }
        void update(long step, Trial trial, Double delay) {
            double decay = Math.pow(0.999, step - last);
            if (hazard != null) for (int i = 0; i < hazard.length; i++) hazard[i] *= decay;
            int actual = delay == null ? 0 : 1;
            last = step;
            count++;
            hits += actual;
            weight = weight * decay + 1;
            positive = positive * decay + actual;
            elapsed = elapsed * decay + (delay == null ? 0 : delay);
            error = error * decay + Math.pow(trial.probability - actual, 2);
            baseline = baseline * decay + Math.pow(trial.baseline - actual, 2);
        }
        String status(int complexity) {
            if (count >= 8 + 6 * complexity && positive >= 2 && error + .005 * weight < baseline)
                return "ESTABLISHED";
            return count >= 4 && hits >= 2 && error < baseline ? "PROMISING" : "EXPERIMENTAL";
        }
        double brier() { return weight == 0 ? -1 : error / weight; }
    }

    static final class Window {
        final long start;
        final int horizon;
        final Cell origin;
        final List<String> facts;
        final List<Trial> trials = new ArrayList<>();
        final List<Comparison> comparisons = new ArrayList<>();
        final Set<String> trackedOutcomes = new HashSet<>();
        final Map<String,Double> outcomes = new LinkedHashMap<>();
        final List<String> recentActions = new ArrayList<>();
        int interval; // next interval still to evaluate

        Window(Snapshot s, int horizon, List<String> facts) {
            start = s.tick();
            origin = position(s);
            this.horizon = horizon;
            this.facts = facts;
        }

        void observe(Snapshot s, List<String> events, boolean plans) {
            double seconds = (s.tick() - start) / 20.0;
            Cell current = position(s);
            if (!origin.equals(current)) {
                add(visit(current), seconds);
                add("depart", seconds);
            } else if (outcomes.containsKey("depart")) {
                add("return", seconds);
            }
            for (String event : events) {
                add(event, seconds);
                if (!plans || recentActions.isEmpty() && !event.startsWith("action:")) continue;
                if (event.startsWith("action:")) {
                    if (!recentActions.isEmpty() && event.equals(recentActions.getLast())) continue;
                    for (String before : recentActions) add("sequence:" + before + "|" + event, seconds);
                    if (recentActions.size() >= 2) add("sequence:" + String.join("|", recentActions.subList(
                        recentActions.size() - 2, recentActions.size())) + "|" + event, seconds);
                    recentActions.add(event);
                    if (recentActions.size() > 3) recentActions.removeFirst();
                } else if (event.startsWith("gain:") || event.startsWith("lose:") || event.startsWith("change:")) {
                    add("sequence:" + recentActions.getLast() + "|" + event, seconds);
                }
            }
        }

        void add(String outcome, double seconds) {
            if (outcomes.size() < 160 || trackedOutcomes.contains(outcome))
                outcomes.putIfAbsent(outcome, seconds);
        }

        void track(Trial trial) {
            trials.add(trial);
            trackedOutcomes.add(trial.outcome);
        }
    }

    private final List<Integer> horizons;
    private final Set<String> techniques;
    private final Map<Key,Score> scores = new LinkedHashMap<>();
    private final List<Window> windows = new ArrayList<>();
    private final Map<Integer,Long> nextWindow = new HashMap<>();
    private final List<Snapshot> history = new ArrayList<>();
    private final Set<String> seen = new LinkedHashSet<>();
    private final Map<String, Map<Integer, int[]>> exitCounts = new TreeMap<>(); // exit key -> horizon -> {trials, hits}
    private final List<ExitTrial> exitTrials = new ArrayList<>(); // open while an exit is listed: one per horizon
    private final Set<String> armedExits = new HashSet<>();
    private long step;
    final Set<String> boosts = new HashSet<>(List.of("progressive", "pruning")); // benchmark toggles
    ToDoubleFunction<float[]> evaluator;
    Consumer<Evaluation> evaluations;
    List<FloodSpace.Exit> exits = List.of(); // room openings from FloodSpace, set on server thread before observe
    FloodSpace.Scan scan; // latest FloodSpace scan for the dashboard

    public PlayerPredictor(Collection<Integer> horizons, Set<String> techniques) {
        this.horizons = horizons.stream().filter(h -> h > 0 && h <= 600).distinct().sorted().limit(12).toList();
        this.techniques = Set.copyOf(techniques);
    }

    public PlayerPredictor() { this(List.of(60, 180, 300), TECHNIQUES); }

    Memory memory() { return new Memory(step, Set.copyOf(seen),
        scores.entrySet().stream().map(e -> new Saved(e.getKey(), e.getValue())).toList(),
        exitCounts.entrySet().stream().flatMap(e -> e.getValue().entrySet().stream()
            .map(h -> new ExitCount(e.getKey(), h.getKey(), h.getValue()[0], h.getValue()[1]))).toList()); }

    void restore(Memory memory) {
        step = memory.step;
        seen.addAll(memory.seen);
        memory.scores.forEach(saved -> scores.put(saved.key, saved.score));
        if (memory.exitOdds != null) for (ExitCount c : memory.exitOdds) exitCounts.computeIfAbsent(c.key(), k -> new TreeMap<>())
            .put(c.seconds(), new int[] {c.count(), c.hits()}); // older saves have no exit odds
    }

    private List<String> facts(Snapshot s, Snapshot previous, boolean remember) {
        List<String> features = new ArrayList<>();
        s.facts().entrySet().stream().filter(e -> !e.getKey().startsWith("raw."))
            .sorted(Map.Entry.comparingByKey()).forEach(e -> features.add(e.getKey() + "=" + e.getValue()));
        if (!"true".equals(s.facts().get("raw.inventory_missing")))
            features.add("inventory.empty=" + s.inventory().isEmpty());
        s.inventory().keySet().stream().sorted().limit(12).forEach(i -> features.add("has=" + i));
        s.actions().stream().distinct().limit(8).forEach(a -> features.add("lastAction=" + a));
        for (String feature : List.copyOf(features)) {
            if (seen.size() < 4096 && (remember ? seen.add(feature) : !seen.contains(feature))) features.add("first:" + feature);
        }
        if (previous != null) previous.facts().entrySet().stream()
            .filter(e -> !e.getKey().startsWith("raw.") && !Objects.equals(s.facts().get(e.getKey()), e.getValue()))
            .sorted(Map.Entry.comparingByKey()).limit(12)
            .forEach(e -> features.add("previous." + e.getKey() + "=" + e.getValue()));
        return features;
    }

    static List<String> events(Snapshot s, Snapshot previous) {
        List<String> outcomes = new ArrayList<>(s.actions().stream().map(a -> "action:" + a).distinct().limit(32).toList());
        if (previous == null) return outcomes;
        Set<String> items = new TreeSet<>(previous.inventory().keySet());
        items.addAll(s.inventory().keySet());
        for (String item : items) {
            int change = s.inventory().getOrDefault(item, 0) - previous.inventory().getOrDefault(item, 0);
            if (change != 0) outcomes.add((change > 0 ? "gain:" : "lose:") + item);
        }
        new TreeMap<>(s.facts()).forEach((k,v) -> { // sorted: Snapshot maps iterate in per-JVM salted order
            if (!k.startsWith("raw.") && previous.facts().containsKey(k) && !Objects.equals(previous.facts().get(k), v))
                outcomes.add("change:" + k + "=" + v);
        });
        return outcomes;
    }


    public synchronized View observe(Snapshot observation) {
        long begin = System.nanoTime();
        Snapshot previous = history.isEmpty() ? null : history.getLast();
        if (previous != null && observation.tick() <= previous.tick()) throw new IllegalArgumentException("Ticks must increase");
        Snapshot s = NumericFacts.add(observation, history);
        step++;
        List<String> features = facts(s, previous, true);
        Set<String> matching = new HashSet<>(features);
        List<String> outcomes = events(s, previous);
        history.add(s);
        if (history.size() > 512) history.removeFirst();
        Set<String> listed = new HashSet<>();
        for (FloodSpace.Exit exit : exits) listed.add(exit.key());
        exitTrials.removeIf(t -> { boolean gone = !listed.contains(t.key()), late = s.tick() - t.start() > 20L * t.seconds();
            if (gone || late) count(t.key(), t.seconds(), false); return gone || late; });
        armedExits.retainAll(listed);
        for (String key : listed) if (armedExits.add(key)) for (int seconds : horizons) exitTrials.add(new ExitTrial(key, s.tick(), seconds));
        for (Iterator<Window> iterator = windows.iterator(); iterator.hasNext();) {
            Window window = iterator.next();
            long end = window.start + 20L * window.horizon;
            if (s.tick() <= end) window.observe(s, outcomes, techniques.contains("plans"));
            if (boosts.contains("progressive")) progress(window, s.tick());
            if (s.tick() >= end) {
                resolve(window);
                iterator.remove();
            }
        }

        Map<Integer,List<Prediction>> predictions = new LinkedHashMap<>();
        List<Rule> rules = new ArrayList<>();
        List<Plan> plans = new ArrayList<>();
        for (int seconds : horizons) {
            List<Prediction> guesses = new ArrayList<>();
            Window fresh = s.tick() >= nextWindow.getOrDefault(seconds, Long.MIN_VALUE)
                ? new Window(s, seconds, features) : null;
            List<Prediction> candidates = new ArrayList<>(Spatial.predict(history, seconds, techniques));
            FloodSpace.Vec here = FloodSpace.Vec.cell(s.x(), s.y(), s.z());
            if (techniques.contains("opening")) for (FloodSpace.Exit exit : exits) {
                double eta = Math.max(.5, exit.pos().dist(here) / 4.0);
                if (exit.p() > 0 && eta <= seconds * 1.5) candidates.add(new Prediction("opening", exit.key(),
                    grid(new Cell(exit.pos().bx(), exit.pos().by(), exit.pos().bz())), exit.p(), eta, 0));
            }
            for (Prediction guess : candidates) {
                Cell cell = grid(guess.destination());
                if (cell.equals(position(s))) continue;
                String outcome = visit(cell);
                Key key = new Key(seconds, List.of(), "@" + guess.technique());
                Score score = scores.get(key);
                boolean opening = guess.technique().equals("opening");
                if (opening || score != null && score.count >= 3) guesses.add(new Prediction(guess.technique(), guess.outcome(),
                    cell, opening ? guess.probability() : probability(key, score, .5), opening ? guess.etaSeconds() : score.eta(),
                    opening ? guess.support() : score.count));
                if (fresh != null && fresh.trials.stream().noneMatch(t -> t.key.equals(key))) {
                    score = seed(key);
                    fresh.track(new Trial(key, score.probability(), .5, outcome, numeric(key, score, .5)));
                }
            }
            for (var entry : scores.entrySet()) {
                Key key = entry.getKey();
                if (key.seconds != seconds || key.outcome.startsWith("@") || !matching.containsAll(key.conditions)) continue;
                boolean sequence = key.outcome.startsWith("sequence:");
                if (!techniques.contains(sequence ? "plans" : "rules")) continue;
                Score score = entry.getValue();
                if (!key.conditions.isEmpty() || score.count >= 3) {
                    String status = score.status(key.conditions.size());
                    rules.add(new Rule(key.conditions, key.outcome, seconds, score.count, score.hits, score.probability(),
                        score.brier(), score.weight == 0 ? -1 : score.baseline / score.weight, status));
                    if ("ESTABLISHED".equals(status) || (key.conditions.isEmpty() && score.hits >= 2)) {
                        double probability = probability(key, score, simpler(key));
                        if (sequence) {
                            List<String> sequenceSteps = List.of(key.outcome.substring(9).split("\\|"));
                            List<String> actions = sequenceSteps.stream().filter(a -> a.startsWith("action:")).toList();
                            plans.add(new Plan(seconds, key.conditions, actions, sequenceSteps.getLast(), probability,
                                score.eta(), score.count, key.conditions.isEmpty() ? "BASELINE" : status));
                        } else {
                            Cell cell = destination(key.outcome);
                            if (!position(s).equals(cell)) guesses.add(new Prediction("rules", key.outcome,
                                cell, probability, score.eta(), score.count));
                        }
                    }
                }
                if (fresh != null && (fresh.trials.size() < 512 || score.count >= 3)) {
                    double baseline = simpler(key);
                    fresh.track(new Trial(key, score.probability(), baseline, key.outcome, numeric(key, score, baseline)));
                }
            }
            if (fresh != null) {
                compareToGaze(seconds, guesses, fresh);
                windows.add(fresh);
                nextWindow.put(seconds, s.tick() + Math.max(20, seconds * 10L));
            }
            Comparator<Prediction> rank = Comparator.comparingInt(p -> priority(seconds, p));
            predictions.put(seconds, guesses.stream()
                .sorted(rank.thenComparing(Comparator.comparingDouble(Prediction::probability).reversed()))
                .limit(32).toList());
        }
        List<Plan> topPlans = plans.stream().sorted(Comparator.comparingDouble(Plan::probability).reversed())
            .distinct().limit(12).toList();
        List<Classifier> classifiers = new ArrayList<>();
        for (int seconds : horizons) for (String t : techniques) {
            Score score = scores.get(new Key(seconds, List.of(), "@" + t));
            if (score != null) classifiers.add(classifier(t, seconds, score));
            Score versus = scores.get(comparisonKey(seconds, t));
            if (versus != null) classifiers.add(classifier("vs gaze " + t, seconds, versus));
        }
        Space space = scan == null ? null : new Space(scan.kind(), scan.confidence(), scan.covered(), scan.visited(),
            scan.openings().size(), scan.wide(), scan.complete(), exits.stream().limit(12).toList());
        return new View(s, Map.copyOf(predictions),
            rules.stream().sorted(Comparator.comparingInt(Rule::support).reversed()).limit(48).toList(),
            alternatives(topPlans), List.copyOf(outcomes),
            features.stream().filter(f -> f.startsWith("first:")).map(f -> f.substring(6)).toList(),
            scores.size(), (System.nanoTime() - begin) / 1000, space, List.copyOf(classifiers), exitTiming());
    }

    /** Read-only query: learned visits and action/sequence probabilities for a hypothetical snapshot. Never mutates state. */
    public synchronized Learned learned(Snapshot hypothetical, int seconds) {
        List<String> features = facts(NumericFacts.add(hypothetical, List.of()), null, false);
        Set<String> matching = new HashSet<>(features);
        Cell here = position(hypothetical);
        Map<Cell,Prediction> visits = new LinkedHashMap<>();
        Map<String,Double> actions = new TreeMap<>();
        for (var entry : scores.entrySet()) {
            Key key = entry.getKey();
            if (key.seconds != seconds || key.outcome.startsWith("@") || !matching.containsAll(key.conditions)) continue;
            boolean sequence = key.outcome.startsWith("sequence:");
            if (!techniques.contains(sequence ? "plans" : "rules")) continue;
            Score score = entry.getValue();
            if (!"ESTABLISHED".equals(score.status(key.conditions.size())) && !(key.conditions.isEmpty() && score.hits >= 2)) continue;
            if (key.outcome.startsWith("visit:")) {
                Cell cell = destination(key.outcome);
                visits.merge(cell, new Prediction("rules", key.outcome, cell, score.probability(), score.eta(), score.count),
                    (a, b) -> a.probability() >= b.probability() ? a : b);
            } else if (key.outcome.startsWith("action:") || sequence) actions.merge(key.outcome, score.probability(), Math::max);
        }
        Score gaze = scores.get(new Key(seconds, List.of(), "@gaze"));
        if (hypothetical.gaze() != null && gaze != null && gaze.count >= 3) {
            Cell cell = grid(hypothetical.gaze());
            visits.merge(cell, new Prediction("gaze", visit(cell), cell, gaze.probability(), gaze.eta(), gaze.count),
                (a, b) -> a.probability() >= b.probability() ? a : b);
        }
        visits.remove(here);
        List<Prediction> ranked = visits.values().stream().sorted(Comparator.comparingDouble(Prediction::probability).reversed())
            .limit(32).toList();
        return new Learned(ranked, Map.copyOf(actions));
    }

    public synchronized void openings(List<FloodSpace.Exit> found) { exits = List.copyOf(found); }

    /** The player left the room through this exit: open trials for it resolve as hits inside their horizon, the others as misses. */
    public synchronized void leftThrough(String key, long tick) {
        for (ExitTrial t : exitTrials) count(t.key(), t.seconds(), t.key().equals(key) && tick - t.start() <= 20L * t.seconds());
        exitTrials.clear();
        armedExits.clear();
    }

    private void count(String key, int seconds, boolean hit) {
        int[] c = exitCounts.computeIfAbsent(key, k -> new TreeMap<>()).computeIfAbsent(seconds, k -> new int[2]);
        c[0]++;
        if (hit) c[1]++;
    }

    /** Read-only timed odds per exit: (hits + 1) / (trials + 2) per horizon, a 1/2 prior until trials arrive; support = fewest trials. */
    public synchronized Map<String, ExitTiming> exitTiming() {
        Set<String> keys = new TreeSet<>(exitCounts.keySet());
        for (FloodSpace.Exit exit : exits) keys.add(exit.key());
        Map<String, ExitTiming> out = new TreeMap<>();
        for (String key : keys) {
            Map<Integer, Double> p = new TreeMap<>();
            int support = Integer.MAX_VALUE;
            for (int seconds : horizons) {
                int[] c = exitCounts.getOrDefault(key, Map.of()).getOrDefault(seconds, new int[2]);
                p.put(seconds, (c[1] + 1.0) / (c[0] + 2.0));
                support = Math.min(support, c[0]);
            }
            out.put(key, new ExitTiming(Map.copyOf(p), support));
        }
        return out;
    }

    private static Classifier classifier(String name, int seconds, Score score) {
        return new Classifier(name, seconds, score.count, score.hits, score.brier(),
            score.weight == 0 ? -1 : score.baseline / score.weight, score.status(0));
    }

    private static List<Plan> alternatives(List<Plan> observed) {
        List<Plan> result = new ArrayList<>(observed);
        for (Plan start : observed) {
            if (start.actions.size() != 2 || !start.actions.getLast().equals(start.observedEffect)) continue;
            for (Plan end : observed) {
                if (end.horizonSeconds != start.horizonSeconds || end.actions.size() != 2
                    || !end.actions.getFirst().equals(start.actions.getLast())
                    || start.actions.contains(end.actions.getLast())) continue;
                List<String> actions = List.of(start.actions.getFirst(), start.actions.getLast(), end.actions.getLast());
                if (result.stream().anyMatch(p -> p.horizonSeconds == start.horizonSeconds && p.actions.equals(actions))) continue;
                Set<String> conditions = new TreeSet<>(start.preconditions);
                conditions.addAll(end.preconditions);
                result.add(new Plan(start.horizonSeconds, List.copyOf(conditions), actions, end.observedEffect,
                    start.probability * end.probability, -1, 0, "EXPERIMENTAL"));
                if (result.size() >= 16) return List.copyOf(result);
            }
        }
        return List.copyOf(result);
    }

    private Score seed(Key key) {
        return scores.computeIfAbsent(key, unused -> {
            Score score = new Score();
            score.last = step;
            return score;
        });
    }

    private static Key comparisonKey(int seconds, String technique) {
        return new Key(seconds, List.of(), "@versus:" + technique);
    }

    private int priority(int seconds, Prediction prediction) {
        if (prediction.destination == null || prediction.technique.equals("gaze")) return 1;
        Score comparison = scores.get(comparisonKey(seconds, prediction.technique));
        return comparison != null && comparison.count >= 12 && comparison.error + comparison.weight * .015 < comparison.baseline
            ? 0 : 2;
    }

    private void compareToGaze(int seconds, List<Prediction> guesses, Window window) {
        Prediction gaze = guesses.stream().filter(p -> p.technique.equals("gaze")).findFirst().orElse(null);
        if (gaze == null) return;
        Map<String,Prediction> best = new HashMap<>();
        for (Prediction p : guesses) {
            if (p.destination == null || p.technique.equals("gaze")) continue;
            best.merge(p.technique, p, (a, b) -> a.probability >= b.probability ? a : b);
        }
        for (Prediction candidate : best.values()) {
            Key key = comparisonKey(seconds, candidate.technique);
            seed(key);
            String cell = visit(candidate.destination);
            String baseline = visit(gaze.destination);
            window.comparisons.add(new Comparison(key, cell, baseline));
            window.trackedOutcomes.add(cell);
            window.trackedOutcomes.add(baseline);
        }
    }

    private float[] numeric(Key key, Score score, double baseline) {
        Map<String,String> observed = history.getLast().facts();
        return new float[] {(float) score.probability(), (float) baseline, score.count, score.hits,
            (float) score.weight, key.conditions.size(), key.seconds, (float) score.eta(),
            key.outcome.startsWith("@") ? 1 : 0, key.outcome.startsWith("sequence:") ? 1 : 0,
            key.outcome.startsWith("visit:") ? 1 : 0, number(observed, "raw.health"),
            number(observed, "raw.hunger"), number(observed, "raw.block_light"), number(observed, "raw.sky_light"),
            number(observed, "raw.inventory_empty_slots"), number(observed, "raw.session_age")};
    }

    private static float number(Map<String,String> facts, String key) {
        String value = facts.get(key);
        if (value == null) return -1;
        try {
            float parsed = Float.parseFloat(value);
            return Float.isFinite(parsed) ? parsed : -1;
        } catch (NumberFormatException ignored) { return -1; }
    }

    private double probability(Key key, Score score, double baseline) {
        return evaluator == null ? score.probability() : evaluator.applyAsDouble(numeric(key, score, baseline));
    }

    private double simpler(Key key) {
        if (key.conditions.isEmpty()) return .5;
        Score best = scores.get(new Key(key.seconds, List.of(), key.outcome));
        for (int i = 0; i < key.conditions.size() && key.conditions.size() > 1; i++) {
            List<String> subset = new ArrayList<>(key.conditions);
            subset.remove(i);
            Score parent = scores.get(new Key(key.seconds, subset, key.outcome));
            if (parent != null && "ESTABLISHED".equals(parent.status(subset.size()))
                && (best == null || best.weight == 0 || parent.brier() < best.brier())) best = parent;
        }
        return best == null ? .5 : best.probability();
    }

    private static final int[] INTERVALS = {5, 15, 30, 60, 120, 180, 300};

    private static int bound(int i, int horizon) {
        return i < INTERVALS.length && INTERVALS[i] < horizon ? INTERVALS[i] : horizon;
    }

    /** Score each completed interval once, only for trials whose outcome had not happened before it. */
    private void progress(Window window, long tick) {
        int n = 1;
        while (bound(n - 1, window.horizon) < window.horizon) n++;
        for (; window.interval < n && tick >= window.start + 20L * bound(window.interval, window.horizon); window.interval++) {
            int from = window.interval == 0 ? -1 : bound(window.interval - 1, window.horizon);
            for (Trial trial : window.trials) {
                Score score = scores.get(trial.key);
                Double delay = window.outcomes.get(trial.outcome);
                if (score != null && (delay == null || delay > from))
                    score.interval(window.interval, n, delay != null && delay <= bound(window.interval, window.horizon));
            }
        }
    }

    private void resolve(Window window) {
        for (Comparison comparison : window.comparisons) {
            Score score = scores.get(comparison.key);
            double decay = Math.pow(.999, step - score.last);
            score.last = step;
            score.count++;
            score.weight = score.weight * decay + 1;
            score.error = score.error * decay + (window.outcomes.containsKey(comparison.candidate) ? 0 : 1);
            score.baseline = score.baseline * decay + (window.outcomes.containsKey(comparison.gaze) ? 0 : 1);
        }
        window.trials.forEach(trial -> {
            Score score = scores.get(trial.key);
            Double delay = window.outcomes.get(trial.outcome);
            if (score != null) score.update(step, trial, delay);
            if (evaluations != null && trial.features[2] >= 3)
                evaluations.accept(new Evaluation(window.start, window.horizon * 20, trial.features, delay == null ? 0 : 1));
        });
        window.outcomes.entrySet().stream()
            .filter(e -> techniques.contains(e.getKey().startsWith("sequence:") ? "plans" : "rules"))
            .limit(40).forEach(e -> discover(window, e.getKey()));
        if (scores.size() > 8192) prune();
    }

    /** Evict down to 7168. Each horizon gets an equal share, and unconditional priors go last. */
    private void prune() {
        boolean fair = boosts.contains("pruning");
        if (fair) scores.keySet().removeIf(k -> !horizons.contains(k.seconds));
        var groups = scores.entrySet().stream().filter(e -> !e.getKey().outcome.startsWith("@"))
            .collect(Collectors.groupingBy(e -> fair ? e.getKey().seconds : 0));
        int budget = (7168 - scores.size() + groups.values().stream().mapToInt(List::size).sum()) / Math.max(1, groups.size());
        Comparator<Map.Entry<Key,Score>> order = Comparator.comparing(e -> fair && e.getKey().conditions.isEmpty());
        var worst = order.thenComparingDouble(e -> e.getValue().weight * Math.pow(.999, step - e.getValue().last));
        groups.values().stream().flatMap(g -> g.stream().sorted(worst).limit(Math.max(0, g.size() - budget)))
            .map(Map.Entry::getKey).toList().forEach(scores::remove);
    }

    private void discover(Window window, String label) {
        List<String> shuffled = new ArrayList<>(window.facts);
        Collections.shuffle(shuffled, new Random(window.start ^ label.hashCode()));
        List<String> sample = shuffled.stream().distinct().limit(10).sorted().toList();
        seed(new Key(window.horizon, List.of(), label));
        for (int i = 0; i < sample.size(); i++) {
            for (int end = i + 1; end <= Math.min(i + 5, sample.size()); end++) {
                List<String> combination = List.copyOf(sample.subList(i, end));
                Score score = seed(new Key(window.horizon, combination, label));
                if (combination.size() >= 3 && score.hits < combination.size()) break;
            }
        }
    }
}
