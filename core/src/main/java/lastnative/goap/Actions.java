package lastnative.goap;

import lastnative.core.Api.Vec;
import lastnative.goap.Goap.Action;
import java.util.*;
import java.util.function.ToDoubleBiFunction;

/** Hunt brain primitives (looking belongs to Gaze) over a bounded candidate set. Spot 0 is where the agent stands. Names carry indices for the executor. */
public final class Actions {
    private Actions() {}

    /** near = forecast expected in strike range, -1 none. moved = consecutive moves so far (a second move only starts from cover). */
    public record State(int at, long tick, double chance, int near, boolean hidden, boolean struck, int moved, boolean frozen, boolean holding, boolean said) {
        /** said = a signal was already given in this plan (one per plan). */
        public State(int at, long tick, double chance, int near, boolean hidden, boolean struck, int moved, boolean frozen, boolean holding) {
            this(at, tick, chance, near, hidden, struck, moved, frozen, holding, false);
        }
        // same fields and Double.compare semantics as the generated record methods, without the method-handle dispatch
        @Override public boolean equals(Object o) {
            return o instanceof State n && at == n.at && tick == n.tick && Double.compare(chance, n.chance) == 0 && near == n.near
                && hidden == n.hidden && struck == n.struck && moved == n.moved && frozen == n.frozen && holding == n.holding && said == n.said;
        }
        // a mixed 64-bit hash: the chance doubles of products share most low bits, and the old 31-multiplier sum put them in a few buckets (HashMap trees, equals walks)
        @Override public int hashCode() {
            long h = at * 0x9E3779B97F4A7C15L + tick;
            h = h * 0x9E3779B97F4A7C15L + Double.doubleToLongBits(chance);
            h = h * 0x9E3779B97F4A7C15L + (near * 31L + moved) * 32 + (hidden ? 1 : 0) + (struck ? 2 : 0) + (frozen ? 4 : 0) + (holding ? 8 : 0) + (said ? 16 : 0);
            h ^= h >>> 33; h *= 0xFF51AFD7ED558CCDL; h ^= h >>> 33; h *= 0xC4CEB9FE1A85EC53L; h ^= h >>> 33;
            return (int) h;
        }
    }
    public record Spot(Vec pos, boolean concealed, double exposure, boolean sight, boolean fresh) {}
    /** The player is expected around pos at tick with probability p. */
    public record Forecast(Vec pos, double p, long tick, String source) {}

    /** Scales the chance an action leaves behind. m = 1 leaves the state exactly as it was. */
    static Action<State> weigh(Action<State> a, double m) { return m == 1 ? a : weigh(a, s -> m); }

    /** As above, with a factor that depends on the state the action starts from. */
    static Action<State> weigh(Action<State> a, java.util.function.ToDoubleFunction<State> factor) {
        return new Action<>(a.name(), a.pre(), s -> {
            State n = a.effect().apply(s);
            double m = factor.applyAsDouble(s);
            return n.equals(s) || m == 1 ? n : new State(n.at(), n.tick(), n.chance() * m, n.near(), n.hidden(), n.struck(), n.moved(), n.frozen(), n.holding(), n.said());
        }, a.cost());
    }

    /** As weigh, but only for the first action of a plan: the one taken from the start state. */
    static Action<State> weighFirst(Action<State> a, double m, State start) {
        if (m == 1) return a;
        return new Action<>(a.name(), a.pre(), s -> {
            State n = a.effect().apply(s);
            return n.equals(s) || !s.equals(start) ? n : new State(n.at(), n.tick(), n.chance() * m, n.near(), n.hidden(), n.struck(), n.moved(), n.frozen(), n.holding(), n.said());
        }, a.cost());
    }

    /** Action kind for logs and model features: move/q, move/w, or the primitive name without its index. */
    static String kind(String name) {
        String[] part = name.split("/");
        return part[0].equals("move") && part.length > 2 ? "move/" + part[2] : part[0];
    }

    static final double NEAR = 7;
    static final int WAIT_AFTER = 100;

    /** How long a forecast stays worth walking to: a present position much longer than a predicted passing moment. */
    static int window(Forecast f) { return switch (f.source()) { case "truth", "last-seen", "heard", "director", "order" -> 600; default -> WAIT_AFTER; }; }

    public static State start(long tick, List<Spot> spots) { return new State(0, tick, 1, -1, spots.get(0).concealed(), false, 0, false, false); }

    /** speeds in blocks per second, run 0 = no run gait. mayStrike = the combat restriction allows an attack right now. */
    public static List<Action<State>> build(List<Spot> spots, List<Forecast> forecasts, double quiet, double walk, double run, boolean mayStrike) {
        return build(spots, forecasts, quiet, walk, run, mayStrike, (a, b) -> 0);
    }

    /** leg(a, b) = 0..1, the share of the walk from spot a to spot b that the player can see. */
    public static List<Action<State>> build(List<Spot> spots, List<Forecast> forecasts, double quiet, double walk, double run, boolean mayStrike, Leg leg) {
        return build(spots, forecasts, quiet, walk, run, mayStrike, leg, Tune.DEFAULT);
    }

    public static List<Action<State>> build(List<Spot> spots, List<Forecast> forecasts, double quiet, double walk, double run, boolean mayStrike, Leg leg, Tune tune) {
        return build(spots, forecasts, quiet, walk, run, mayStrike, leg, tune, (int) tune.get("maxMoves"));
    }

    /** As above with the move cap given (the deepening planner raises it past Tune maxMoves). */
    public static List<Action<State>> build(List<Spot> spots, List<Forecast> forecasts, double quiet, double walk, double run, boolean mayStrike, Leg leg, Tune tune, int maxMoves) {
        List<Action<State>> out = new ArrayList<>();
        for (int i = 1; i < spots.size(); i++) { out.add(move(spots, i, "q", quiet, tune.get("quietRisk"), leg, maxMoves)); out.add(move(spots, i, "w", walk, tune.get("walkRisk"), leg, maxMoves)); }
        // run (0 = not offered); risk is a share of the walk risk
        if (run > 0) for (int i = 1; i < spots.size(); i++) out.add(move(spots, i, "r", run, tune.get("walkRisk") * .3, leg, maxMoves));
        for (int j = 0; j < forecasts.size(); j++) out.add(await(spots, forecasts.get(j), j, tune));
        if (mayStrike) out.add(new Action<>("attack", s -> s.near() >= 0 && !s.struck(),
            s -> new State(s.at(), s.tick(), s.chance() * tune.get(s.hidden() ? "hiddenStrike" : "openStrike"), s.near(), s.hidden(), true, 0, s.frozen(), s.holding(), s.said()), s -> 1));
        return out;
    }

    /** A step that makes the player reachable (break, climb): no hit itself, but it opens one. Same strike prior as attack (hiddenStrike / openStrike by hidden state); the learners correct it. */
    static Action<State> opener(String name, double seconds, Tune tune) {
        return new Action<>(name, s -> !s.struck() && s.moved() == 0,
            s -> new State(s.at(), s.tick() + (long) (seconds * 20), s.chance() * tune.get(s.hidden() ? "hiddenStrike" : "openStrike"), s.near(), s.hidden(), true, 0, s.frozen(), s.holding(), s.said()), s -> 1 + seconds * .05);
    }

    /** Feint: run off to spot i out of the player's sight; the plan may wait and strike from there. Counts as no move, so a strike can follow. */
    static Action<State> feint(List<Spot> spots, int i, double speed, Tune tune) {
        Spot to = spots.get(i);
        return new Action<>("feint/" + i, s -> !s.struck() && s.moved() == 0 && s.at() != i,
            s -> new State(i, s.tick() + (long) Math.ceil(seconds(spots, s, to, speed) * 20), s.chance() * tune.get("feintChance"), -1, to.concealed(), false, 0, s.frozen(), false, s.said()),
            s -> seconds(spots, s, to, speed) * .05);
    }

    /** Rock throw from where the agent stands: a clear line to the player within max range; the brain offers it only when its own throw cooldown is over. Same strike prior as attack. */
    static Action<State> rock(List<Spot> spots, Vec prey, double max, Tune tune) {
        return new Action<>("throw", s -> { if (s.struck() || !spots.get(s.at()).sight()) return false; return spots.get(s.at()).pos().dist(prey) <= max; },
            s -> new State(s.at(), s.tick() + 20, s.chance() * tune.get(s.hidden() ? "hiddenStrike" : "openStrike"), s.near(), s.hidden(), true, 0, s.frozen(), s.holding(), s.said()), s -> 1);
    }

    /** The player is out of reach for now (inside somewhere, or high up): settle at a chosen distance and keep watch. */
    static Action<State> hold(String name, List<Spot> spots, int i, Vec prey, double dist) {
        Spot at = spots.get(i);
        double off = Math.abs(Math.hypot(at.pos().x() - prey.x(), at.pos().z() - prey.z()) - dist);
        return new Action<>(name + "/" + i, s -> s.at() == i && !s.holding() && off <= 3,
            s -> new State(s.at(), s.tick(), s.chance() * (s.hidden() ? 1 : .85), -1, s.hidden(), false, 0, s.frozen(), true, s.said()),
            s -> .1 + off * .3);
    }

    /** A cheap, meaningless call (kind signalA to signalF): it changes nothing but costs a little; what it is worth the learner finds out from the hunt outcome. */
    static Action<State> signal(String name, Tune tune) { return signal(name, tune, tune.get("signalCost")); }

    static Action<State> signal(String name, Tune tune, double cost) {
        return new Action<>(name, s -> !s.said() && !s.struck(),
            s -> new State(s.at(), s.tick(), s.chance(), s.near(), s.hidden(), s.struck(), s.moved(), s.frozen(), s.holding(), true), s -> cost);
    }

    /** Peek: stay at a watch spot (its hold time is kept by the executor). Only added alongside the peek goal. */
    static Action<State> watch(int i) {
        return new Action<>("watch/" + i, s -> s.at() == i && !s.holding() && !s.struck(),
            s -> new State(s.at(), s.tick(), s.chance(), -1, s.hidden(), false, 0, s.frozen(), true, s.said()), s -> .1);
    }

    /** Run down a player who is getting away. */
    /** Line-of-sight exposure of the leg from spot a to spot b, 0..1 (primitive: no boxing on the planner's hot path). */
    @FunctionalInterface public interface Leg { double of(int a, int b); }

    static Action<State> chase() { return chase(Tune.DEFAULT); }

    static Action<State> chase(Tune tune) {
        return new Action<>("chase", s -> !s.struck(),
            s -> new State(s.at(), s.tick(), s.chance() * tune.get("chaseChance"), s.near(), s.hidden(), true, 0, s.frozen(), s.holding(), s.said()), s -> .5);
    }

    /** A move may follow another only from cover: the second step of a two-move run must start on a concealed spot. */
    static Action<State> move(List<Spot> spots, int i, String gait, double speed, double risk, Leg leg) { return move(spots, i, gait, speed, risk, leg, 2); }

    /** maxMoves = most consecutive moves before the strike; every move after the first starts from cover. */
    static Action<State> move(List<Spot> spots, int i, String gait, double speed, double risk, Leg leg, int maxMoves) {
        Spot to = spots.get(i);
        return new Action<>("move/" + i + "/" + gait, s -> s.moved() < maxMoves && (s.moved() == 0 || spots.get(s.at()).concealed()) && !s.struck() && s.at() != i,
            s -> new State(i, s.tick() + (long) Math.ceil(seconds(spots, s, to, speed) * 20),
                // run is only offered when already in view: being heard costs nothing more, getting out of sight sooner helps
                s.chance() * (1 - to.exposure() * (gait.equals("r") ? .1 : gait.equals("q") ? .2 : .6)) * (1 - .3 * leg.of(s.at(), i)),
                -1, to.concealed(), false, s.moved() + 1, s.frozen(), false, s.said()),
            s -> seconds(spots, s, to, speed) * .05 + to.exposure() * risk + leg.of(s.at(), i) * risk * spots.get(s.at()).pos().dist(to.pos()) / 10);
    }

    private static double seconds(List<Spot> spots, State s, Spot to, double speed) { return spots.get(s.at()).pos().dist(to.pos()) * 1.25 / speed; }

    static Action<State> await(List<Spot> spots, Forecast f, int j) { return await(spots, f, j, Tune.DEFAULT); }

    static Action<State> await(List<Spot> spots, Forecast f, int j, Tune tune) {
        return new Action<>("wait/" + j,
            s -> !s.struck() && s.near() != j && s.tick() <= f.tick() + window(f) &&spots.get(s.at()).pos().dist(f.pos()) <= tune.get("strikeRange"),
            s -> new State(s.at(), Math.max(s.tick(), f.tick()), s.chance() * f.p(), j, s.hidden(), false, 0, s.frozen(), s.holding(), s.said()),
            // the time it stands: until the forecast's moment, then, unless the player comes (chance p), the rest of the window; a sighting long past costs
            // its hold like a move costs its travel, instead of nothing
            s -> (Math.max(0, f.tick() - s.tick()) + (1 - f.p()) * window(f)) / 20.0 * .02 + .1);
    }
}
