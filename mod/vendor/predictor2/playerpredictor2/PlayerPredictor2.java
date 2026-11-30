package playerpredictor2;

import be.ac.ulg.montefiore.run.jahmm.*;
import be.ac.ulg.montefiore.run.jahmm.learn.BaumWelchScaledLearner;
import com.yahoo.labs.samoa.instances.*;
import it.fdf.goap.astar.planner.ASGPlanner;
import it.fdf.goap.domain.*;
import java.util.*;
import java.lang.management.ManagementFactory;
import moa.classifiers.Classifier;
import moa.classifiers.meta.AdaptiveRandomForest;
import moa.classifiers.trees.HoeffdingTree;
import playerpredictor2.PlayerPredictor.*;
import playerpredictor2.PlayerPredictor.Prediction;
import playerpredictor2.Sensors.Snapshot;

/** Cold shadow predictor. All input and feedback must be observed by the caller. */
public final class PlayerPredictor2 {
    static final List<Integer> HORIZONS = List.of(1, 5, 15, 30, 60, 120, 300);
    static final List<String> ACTIONS = List.of("none", "action:attack", "action:break", "action:place", "action:use");
    static final List<String> ALL_ACTIONS = List.of("none", "action:attack", "action:break", "action:place", "action:use",
        "action:hurt", "action:screen", "action:craft", "action:open.storage", "action:open.crafting",
        "action:open.menu", "action:open.other", "action:interact",
        "action:attempt.attack", "action:attempt.place", "action:attempt.craft", "action:attempt.storage",
        "action:attempt.use_block", "action:drop.stack", "action:drop.item", "action:storage.put", "action:storage.take");
    enum Arm {
        ORIGINAL, JGOAP, MOA, JAHMM, BAYES, FULL, ARF, HMM2, HMM4, COST_LIGHT, COST_STRONG, DECAY2, DECAY10, PROTECTED,
        WIDE, RARE, FAST, ACTIVITY_HMM, VISIT_BAYES, LONG_COST;
        boolean wide() { return this == WIDE || this == RARE || this == FAST; }
        boolean gated() { return this == ACTIVITY_HMM || this == VISIT_BAYES || this == LONG_COST; }
        boolean full() { return this == FULL || this == COST_LIGHT || this == COST_STRONG; }
        boolean forest() { return this == ARF || this == PROTECTED || gated(); }
        boolean usesMoa() { return full() || this == MOA || forest(); }
        int hmm() { return full() || this == JAHMM || this == ACTIVITY_HMM ? 1 : this == HMM2 ? 0 : this == HMM4 ? 2 : -1; }
        int bayes() { return full() || this == BAYES || this == VISIT_BAYES ? 1 : this == DECAY2 ? 0 : this == DECAY10 ? 2 : -1; }
        double strength() { return this == COST_LIGHT ? .5 : this == COST_STRONG ? 2 : 1; }
    }
    public record Forecast(String action, double[] actionProbabilities, Prediction visit, Plan sequence, Plan activity,
                    Prediction visitChallenge, Plan activityChallenge) {
        Forecast(String action, double[] p, Prediction visit, Plan sequence, Plan activity) {
            this(action, p, visit, sequence, activity, null, null);
        }
    }
    private static final java.lang.management.ThreadMXBean CPU = ManagementFactory.getThreadMXBean();
    static long cpu() { return CPU.getCurrentThreadCpuTime(); }
    record Option<T>(T value, List<String> steps, double cost) {}

    final PlayerPredictor original = new PlayerPredictor(HORIZONS, PlayerPredictor.TECHNIQUES);
    final double[][] odds = new double[2][ACTIONS.size()];
    private final Classifier[] actionModels = {new HoeffdingTree(), new AdaptiveRandomForest()};
    private final AdaptiveRandomForest[] wideModels = {new AdaptiveRandomForest(), new AdaptiveRandomForest()};
    private final double[][] wideOdds = new double[2][ALL_ACTIONS.size()];
    final long[] wideCpu = new long[2];
    private final int[] support = new int[ALL_ACTIONS.size()];
    private final Map<String, int[]> paired = new HashMap<>();
    private final InstancesHeader wideHeader;
    private final boolean experiments;
    private final FloodSpace.Memory rooms = new FloodSpace.Memory();
    private final List<FloodSpace.Vec> trail = new ArrayList<>();
    private final Behavior[] behaviors = {new Behavior(2), new Behavior(3), new Behavior(4)};
    final long[] modelCpu = new long[2], hmmCpu = new long[3];
    long originalCpu, featureCpu;
    final long[] bayesCpu = new long[3];
    long activityBayesCpu;
    private final InstancesHeader header;
    private final List<ObservationInteger> symbols = new ArrayList<>();
    private final Map<Integer, Evidence[]> evidence = new HashMap<>();
    private final Map<Integer, Evidence> activityEvidence = new HashMap<>();
    private final Map<Cell, double[]> cellActions = new HashMap<>();
    private double[] previousFeatures;
    private double[] previousWide;
    private Snapshot previous;
    private int observations;
    private int actionUpdates;

    public PlayerPredictor2() { this(false); }

    PlayerPredictor2(boolean experiments) {
        this.experiments = experiments;
        var fields = new ArrayList<Attribute>();
        for (String name : List.of("speed", "vertical", "yaw_delta", "pitch_delta", "sprinting", "sneaking"))
            fields.add(new Attribute(name));
        for (String action : ACTIONS) fields.add(new Attribute("seen_" + action));
        fields.add(new Attribute("next_action", ACTIONS));
        header = new InstancesHeader(new Instances("actions", fields, 0));
        header.setClassIndex(fields.size()-1);
        var forest = (AdaptiveRandomForest) actionModels[1];
        forest.ensembleSizeOption.setValue(5);
        forest.numberOfJobsOption.setValue(1);
        for (var model : actionModels) {
            if (!experiments && model != forest) continue;
            model.setModelContext(header);
            model.prepareForUse();
        }
        var expanded = new ArrayList<>(fields.subList(0, 6));
        for (String action : ALL_ACTIONS) expanded.add(new Attribute("seen_" + action));
        expanded.add(new Attribute("next_action", ALL_ACTIONS));
        wideHeader = new InstancesHeader(new Instances("expanded", expanded, 0));
        wideHeader.setClassIndex(expanded.size()-1);
        if (experiments) wideModels[1].treeLearnerOption.setValueViaCLIString("ARFHoeffdingTree -g 20");
        for (var model : experiments ? wideModels : new AdaptiveRandomForest[0]) {
            model.ensembleSizeOption.setValue(5);
            model.numberOfJobsOption.setValue(1);
            model.setModelContext(wideHeader);
            model.prepareForUse();
        }
    }

    /** One instance per player and dimension. World queries must only expose observed terrain. */
    public View observe(Snapshot current, FloodSpace.World world, int blockBudget) {
        var here = FloodSpace.Vec.cell(current.x(), current.y(), current.z());
        trail.add(here);
        if (trail.size() > FloodSpace.TRAIL) trail.removeFirst();
        FloodSpace.observe(rooms, world, here, current.tick(), trail, blockBudget);
        original.scan = rooms.scan;
        original.openings(FloodSpace.exits(rooms));
        if (rooms.left != null) {
            original.leftThrough(rooms.left, current.tick());
            rooms.left = null;
        }
        return observeFrame(current);
    }

    public Forecast predict(View view, int seconds) {
        return forecast(view, seconds, Arm.PROTECTED, visits(view, seconds));
    }

    public View observe(Snapshot current) {
        original.scan = null;
        original.openings(List.of());
        return observeFrame(current);
    }

    private View observeFrame(Snapshot current) {
        long start = cpu();
        int actual = firstAction(current.actions());
        boolean consecutive = previous != null && current.tick()-previous.tick() == 20;
        var features = new double[header.numAttributes()-1];
        if (previous != null) {
            double elapsed = (current.tick()-previous.tick())/20.;
            features[0] = Math.hypot(current.x()-previous.x(), current.z()-previous.z())/elapsed;
            features[1] = (current.y()-previous.y())/elapsed;
            features[2] = Math.abs(Math.IEEEremainder(angle(current, "yaw")-angle(previous, "yaw"), 360));
            features[3] = Math.abs(angle(current, "pitch")-angle(previous, "pitch"));
            if (consecutive) actionUpdates++;
        }
        features[4] = Boolean.parseBoolean(current.facts().get("sprinting")) ? 1 : 0;
        features[5] = Boolean.parseBoolean(current.facts().get("sneaking")) ? 1 : 0;
        features[6+actual] = 1;
        featureCpu += cpu()-start;
        for (int i = experiments ? 0 : 1; i < actionModels.length; i++) {
            start = cpu();
            var model = actionModels[i];
            if (consecutive) model.trainOnInstance(instance(header, previousFeatures, actual));
            probabilities(model.getVotesForInstance(instance(header, features, Double.NaN)), odds[i]);
            modelCpu[i] += cpu()-start;
        }
        if (experiments) observeExperiments(current, features, actual, consecutive);
        previousFeatures = features;
        previous = current;
        start = cpu();
        View result = original.observe(current);
        originalCpu += cpu()-start;
        return result;
    }

    private void observeExperiments(Snapshot current, double[] features, int actual, boolean consecutive) {
        long start = cpu();
        Cell here = PlayerPredictor.position(current);
        cellActions.computeIfAbsent(here, key -> new double[ACTIONS.size()])[actual]++;
        symbols.add(new ObservationInteger(actual != 0 ? 2 : features[0] >= 1 ? 1 : 0));
        if (symbols.size() > 360) symbols.removeFirst();
        observations++;
        int wideActual = wideAction(current.actions());
        var wide = Arrays.copyOf(features, wideHeader.classIndex());
        Arrays.fill(wide, 6, wide.length, 0);
        wide[6+wideActual] = 1;
        if (consecutive) support[wideActual]++;
        featureCpu += cpu()-start;
        for (int i = 0; i < wideModels.length; i++) {
            start = cpu();
            if (consecutive) wideModels[i].trainOnInstance(instance(wideHeader, previousWide, wideActual));
            probabilities(wideModels[i].getVotesForInstance(instance(wideHeader, wide, Double.NaN)), wideOdds[i]);
            wideCpu[i] += cpu()-start;
        }
        previousWide = wide;
        for (int i = 0; i < behaviors.length; i++) {
            start = cpu();
            behaviors[i].update(symbols, observations);
            hmmCpu[i] += cpu()-start;
        }
    }

    private static void probabilities(double[] votes, double[] output) {
        for (int k = 0; k < votes.length; k++) if (!Double.isFinite(votes[k]) || votes[k] < 0) votes[k] = 0;
        double sum = Arrays.stream(votes).sum();
        for (int k = 0; k < output.length; k++)
            output[k] = ((k < votes.length ? votes[k] : 0)+.1)/(sum+.1*output.length);
    }

    private static Instance instance(InstancesHeader header, double[] x, double target) {
        var row = Arrays.copyOf(x, x.length+1);
        row[x.length] = target;
        var example = new DenseInstance(1, row);
        example.setDataset(header);
        return example;
    }

    static int firstAction(List<String> events) {
        for (String event : events) {
            int index = ACTIONS.indexOf("action:" + event);
            if (index > 0) return index;
        }
        return 0;
    }

    static int wideAction(List<String> events) {
        for (String value : events) {
            String action = value.split(":", 2)[0];
            int i = ALL_ACTIONS.indexOf("action:"+action);
            if (i > 0) return i;
            if (action.startsWith("open.")) return ALL_ACTIONS.indexOf("action:open.other");
            if (action.startsWith("interact.")) return ALL_ACTIONS.indexOf("action:interact");
        }
        return 0;
    }

    private static double angle(Snapshot frame, String key) {
        return Double.parseDouble(frame.facts().getOrDefault("raw."+key, "0"));
    }

    double[] states() { return behaviors[1].posterior.clone(); }
    double move() { return behaviors[1].move; }
    double interact() { return behaviors[1].interact; }

    private static final class Behavior {
        final int count;
        final double[] posterior;
        final BaumWelchScaledLearner learner = new BaumWelchScaledLearner();
        final ObservationInteger moving = new ObservationInteger(1), interaction = new ObservationInteger(2);
        Hmm<ObservationInteger> hmm;
        double move, interact;
        Behavior(int count) {
            this.count = count;
            posterior = new double[count];
            learner.setNbIterations(3);
            hmm = seed();
        }
        Hmm<ObservationInteger> seed() {
            double[] initial = new double[count];
            double[][] transitions = new double[count][count];
            var emissions = new ArrayList<OpdfInteger>();
            double[][] priors = {{.8,.1,.1}, {.1,.8,.1}, {.1,.1,.8}, {.1,.45,.45}};
            Arrays.fill(initial, 1./count);
            for (int i = 0; i < count; i++) {
                Arrays.fill(transitions[i], .2/(count-1));
                transitions[i][i] = .8;
                emissions.add(new OpdfInteger(priors[count == 2 && i == 1 ? 3 : i]));
            }
            return new Hmm<>(initial, transitions, emissions);
        }
        void update(List<ObservationInteger> symbols, int observations) {
            if (observations % 120 == 0 && symbols.stream().map(x -> x.value).distinct().count() == 3)
                hmm = learner.learn(seed(), List.of(symbols));
            var slice = symbols.subList(Math.max(0, symbols.size()-16), symbols.size());
            if (!predict(slice)) {
                hmm = seed();
                if (!predict(slice)) throw new IllegalStateException("Invalid state probabilities");
            }
        }
        boolean predict(List<ObservationInteger> slice) {
            var filter = new ForwardBackwardScaledCalculator(slice, hmm);
            for (int s = 0; s < count; s++) posterior[s] = filter.alphaElement(slice.size()-1, s);
            move = interact = 0;
            for (int s = 0; s < count; s++) for (int j = 0; j < count; j++) {
                double next = posterior[s]*hmm.getAij(s, j);
                move += next*hmm.getOpdf(j).probability(moving);
                interact += next*hmm.getOpdf(j).probability(interaction);
            }
            return Double.isFinite(move+interact+Arrays.stream(posterior).sum());
        }
    }

    List<Prediction> visits(View view, int h) {
        return view.predictions().getOrDefault(h, List.of()).stream().filter(p -> p.destination() != null).toList();
    }

    Forecast forecast(View view, int h, Arm arm, List<Prediction> visits) {
        boolean moaOn = actionUpdates > 0 && arm.usesMoa();
        boolean hmmOn = arm.hmm() >= 0 && !arm.gated();
        double[] actionOdds = odds[arm.forest() ? 1 : 0];
        double interact = hmmOn ? behaviors[arm.hmm()].interact : 0;
        double move = hmmOn ? behaviors[arm.hmm()].move : 0;
        double strength = arm.strength();
        if (h == 1) {
            if (arm.wide()) {
                var p = wideOdds[arm == Arm.FAST ? 1 : 0].clone();
                var options = new ArrayList<Option<String>>();
                for (int i = 0; i < p.length; i++) {
                    double bonus = arm == Arm.RARE && i > 0 && support[i] >= 5 && p[i] >= .30
                        && support[i] <= actionUpdates/10 ? 1.4 : 1;
                    double vote = i == 0 || support[i] > 0 ? p[i]*bonus : .001;
                    options.add(new Option<>(ALL_ACTIONS.get(i), List.of(ALL_ACTIONS.get(i)), loss(vote)));
                }
                return new Forecast(plan(options), p, null, null, null);
            }
            var priors = view.predictions().getOrDefault(1, List.of()).stream()
                .filter(p -> ACTIONS.contains(p.outcome())).toList();
            var options = new ArrayList<Option<String>>();
            double none = 1-priors.stream().mapToDouble(Prediction::probability).max().orElse(0);
            var probabilities = new double[ACTIONS.size()];
            for (int i = 0; i < ACTIONS.size(); i++) {
                String name = ACTIONS.get(i);
                double p = i == 0 ? none : priors.stream().filter(v -> v.outcome().equals(name))
                    .mapToDouble(Prediction::probability).max().orElse(.001);
                double blend = Math.min(1, .8*strength);
                double cost = loss(moaOn ? (1-blend)*p+blend*actionOdds[i] : p)
                    + (hmmOn ? strength*.6*loss(i == 0 ? 1-interact : interact) : 0);
                probabilities[i] = Math.exp(-cost);
                options.add(new Option<>(name, List.of(name), cost));
            }
            double total = Arrays.stream(probabilities).sum();
            Arrays.setAll(probabilities, i -> probabilities[i]/total);
            String action = arm == Arm.ORIGINAL ? (priors.isEmpty() || priors.getFirst().probability() < .5
                ? "none" : priors.getFirst().outcome()) : plan(options);
            return new Forecast(action, probabilities, null, null, null);
        }
        var learned = view.plans().stream().filter(p -> p.horizonSeconds() == h && !p.actions().isEmpty()).toList();
        var sequences = learned.stream().filter(p -> p.actions().size() >= 2).toList();
        var activities = learned.stream().filter(p -> !p.observedEffect().startsWith("action:")).toList();
        if (arm == Arm.ORIGINAL || arm == Arm.PROTECTED || arm.wide())
            return new Forecast(null, null, visits.isEmpty() ? null : visits.getFirst(),
                sequences.isEmpty() ? null : sequences.getFirst(), activities.isEmpty() ? null : activities.getFirst());
        if (arm.gated()) return gatedPlan(h, arm, view, visits, sequences, activities);
        var options = new ArrayList<Option<Prediction>>();
        var allStats = evidence.get(h);
        var stats = arm.bayes() < 0 || allStats == null ? null : allStats[arm.bayes()];
        Cell here = PlayerPredictor.position(view.sensors());
        for (int i = 0; i < visits.size(); i++) {
            var p = visits.get(i);
            Cell to = p.destination();
            double distance = Math.hypot(Math.hypot(here.x()-to.x(), here.z()-to.z()), here.y()-to.y());
            double travel = Math.min(2, distance/Math.max(8, 4.*h));
            double adjustment = stats == null ? 0 : stats.adjust(p.technique(), view.sensors().tick());
            double cost = 2.*i/Math.max(1, visits.size()-1) - strength*adjustment;
            if (hmmOn) cost += strength*(travel-.25)*.8*loss(move);
            double[] local = cellActions.get(to);
            if (moaOn && local != null) {
                double total = Arrays.stream(local).sum();
                double affinity = 0;
                for (int k = 0; k < local.length; k++) affinity += local[k]*actionOdds[k];
                cost -= strength*.8*Math.log((affinity+.2)/(total+1));
            } else if (moaOn) cost -= strength*.8*Math.log(.2);
            options.add(new Option<>(p, List.of("approach", p.outcome()), cost));
        }
        return new Forecast(null, null, plan(options),
            learnedPlan(sequences, moaOn, actionOdds, hmmOn, interact, strength),
            learnedPlan(activities, moaOn, actionOdds, hmmOn, interact, strength));
    }

    private Forecast gatedPlan(int h, Arm arm, View view, List<Prediction> visits, List<Plan> sequences, List<Plan> activities) {
        Prediction visit = visits.stream().findFirst().orElse(null), alternative = null;
        Plan activity = activities.stream().findFirst().orElse(null), challenger = null;
        if (!visits.isEmpty()) {
            var options = new ArrayList<Option<Prediction>>();
            for (int i = 0; i < visits.size(); i++) {
                var p = visits.get(i);
                var stats = evidence.get(h);
                double cost = 2.*i/Math.max(1, visits.size()-1);
                if (arm == Arm.VISIT_BAYES && stats != null)
                    cost -= 4*stats[1].adjust(p.technique(), view.sensors().tick());
                if (arm == Arm.LONG_COST && p.etaSeconds() >= 0)
                    cost += Math.min(2, Math.max(0, p.etaSeconds()/h-.5));
                if (arm == Arm.ACTIVITY_HMM && p.etaSeconds() >= 0)
                    cost += .8*loss(behaviors[1].move)*Math.min(1, p.etaSeconds()/h);
                options.add(new Option<>(p, List.of("approach", p.outcome()), cost));
            }
            alternative = plan(options);
        }
        if (!activities.isEmpty()) {
            var options = new ArrayList<Option<Plan>>();
            for (var p : activities) {
                double duration = Math.max(0, p.durationSeconds());
                double cost = loss(p.probability()) + Math.min(2, Math.max(0, duration/h-.5));
                if (arm == Arm.ACTIVITY_HMM)
                    cost = loss(p.probability()) + .5*loss(behaviors[1].interact)*Math.exp(-duration/5);
                if (arm == Arm.VISIT_BAYES) {
                    var stats = activityEvidence.get(h);
                    cost = loss(p.probability()) - (stats == null ? 0 :
                        4*stats.adjust(p.observedEffect(), view.sensors().tick()));
                }
                var steps = new ArrayList<>(p.actions());
                steps.add(p.observedEffect());
                options.add(new Option<>(p, steps, cost));
            }
            challenger = plan(options);
        }
        return new Forecast(null, null, alternative != null && advantage(h, arm, false) ? alternative : visit,
            sequences.stream().findFirst().orElse(null), challenger != null && advantage(h, arm, true) ? challenger : activity,
            alternative, challenger);
    }

    private boolean advantage(int h, Arm arm, boolean activity) {
        var counts = paired.get(h+":"+arm+":"+activity);
        return counts != null && counts[0]+counts[1] >= 5 && counts[0] >= counts[1]+3;
    }

    void compare(int h, Arm arm, boolean activity, boolean alternative, boolean baseline) {
        if (alternative != baseline)
            paired.computeIfAbsent(h+":"+arm+":"+activity, k -> new int[2])[alternative ? 0 : 1]++;
    }

    void matureActivities(int h, long tick, Map<String, Plan> plans, java.util.function.Predicate<Plan> hit) {
        if (plans.isEmpty()) return;
        long started = cpu();
        var stats = activityEvidence.computeIfAbsent(h, key -> new Evidence(5));
        stats.decay(tick);
        stats.total++;
        plans.forEach((key, plan) -> {
            double[] row = stats.techniques.computeIfAbsent(key, ignored -> new double[3]);
            row[0] += hit.test(plan) ? 1 : 0;
            row[1] += plan.probability();
            row[2]++;
        });
        activityBayesCpu += cpu()-started;
    }

    private Plan learnedPlan(List<Plan> plans, boolean moaOn, double[] actionOdds, boolean hmmOn, double interact, double strength) {
        var options = new ArrayList<Option<Plan>>();
        for (Plan p : plans) {
            var steps = new ArrayList<>(p.actions());
            if (!p.observedEffect().startsWith("action:")) steps.add(p.observedEffect());
            int first = ACTIONS.indexOf(p.actions().getFirst());
            double cost = loss(p.probability());
            if (moaOn && first > 0) cost += strength*.6*loss(actionOdds[first]);
            if (hmmOn) cost += strength*.5*steps.size()*loss(interact);
            options.add(new Option<>(p, steps, cost));
        }
        return plan(options);
    }

    private static <T> T plan(List<Option<T>> options) {
        if (options.isEmpty()) return null;
        var planner = new ASGPlanner();
        var start = new GState();
        start.set("started", false);
        planner.setState(start);
        var goal = new GGoal("forecast");
        goal.expect("done", true);
        planner.addGoal(goal);
        var selected = new IdentityHashMap<GAction, T>();
        for (int i = 0; i < options.size(); i++) {
            var option = options.get(i);
            var steps = option.steps();
            for (int j = 0; j < steps.size(); j++) {
                var action = new GAction(steps.get(j));
                if (j == 0) {
                    action.expect("started", false);
                    action.result("started", true);
                } else action.expect(i+":"+(j-1), true);
                if (j+1 == steps.size()) {
                    action.result("done", true);
                    selected.put(action, option.value());
                } else {
                    action.result(i+":"+j, true);
                    if (j > 0) action.result(i+":"+(j-1), false);
                }
                action.cost(j == 0 ? (int) Math.round(1000*(10+option.cost()))-steps.size()+1 : 1);
                planner.addAction(action);
            }
        }
        var result = planner.plan();
        if (!result.hasGoal() || result.actionSize() == 0) throw new IllegalStateException("No plan");
        return selected.get(result.actionAt(result.actionSize()-1));
    }

    private static double loss(double p) { return -Math.log(Math.clamp(p, .001, 1)); }
    private static double logit(double p) {
        p = Math.clamp(p, .000001, .999999);
        return Math.log(p/(1-p));
    }

    void mature(int h, long now, List<Prediction> candidates, Set<Cell> visited) {
        var best = new HashMap<String, Prediction>();
        candidates.forEach(p -> best.merge(p.technique(), p,
            (a,b) -> a.probability() >= b.probability() ? a : b));
        if (best.isEmpty()) return;
        var models = evidence.computeIfAbsent(h, key -> new Evidence[]{new Evidence(2), new Evidence(5), new Evidence(10)});
        for (int i = 0; i < models.length; i++) {
            long start = cpu();
            var stats = models[i];
            stats.decay(now);
            stats.total++;
            best.forEach((key,p) -> {
                double[] row = stats.techniques.computeIfAbsent(key, k -> new double[3]);
                row[0] += visited.contains(p.destination()) ? 1 : 0;
                row[1] += p.probability();
                row[2]++;
            });
            bayesCpu[i] += cpu()-start;
        }
    }

    /** Port of the five-minute half-life, Beta(3,3), clipped logit score-200 correction. */
    private static final class Evidence {
        final Map<String,double[]> techniques = new HashMap<>();
        final int minutes;
        long tick;
        double total;
        Evidence(int minutes) { this.minutes = minutes; }
        void decay(long now) {
            if (now == tick) return;
            double factor = Math.pow(2, (tick-now)/(1200.*minutes));
            total *= factor;
            techniques.values().forEach(row -> Arrays.setAll(row, i -> row[i]*factor));
            tick = now;
        }
        double adjust(String key, long now) {
            decay(now);
            double[] row = techniques.get(key);
            return row == null ? 0 : total/(total+200)*Math.clamp(
                logit((row[0]+3)/(row[2]+6))-logit((row[1]+3)/(row[2]+6)), -1.5, 1.5);
        }
    }
}
