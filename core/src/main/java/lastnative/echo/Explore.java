package lastnative.echo;

import lastnative.core.Api.Vec;
import lastnative.goap.Goap;
import java.util.*;
import java.util.function.Predicate;
import java.util.function.ToDoubleFunction;

/** The exploration domain (spec 4.1) on the shared Goap.plan. Costs are in the same utility units as priorities. */
public final class Explore {
    private Explore() {}

    /** An expiring objective, as issued by the territory. It names a goal and a place, never a path. */
    public record Objective(String kind, Vec target, double priority, long expiry) {}

    public enum Place { HERE, COVER, FRONTIER, SOUND, VIEWPOINT, ALLY, OBJECTIVE, ROAM }
    public record State(Place at, boolean covered, Set<String> met) {
        State move(Place p) { return new State(p, p == Place.COVER || p == Place.VIEWPOINT, met); }
        State meet(String g) { var s = new HashSet<>(met); s.add(g); return new State(at, covered, Set.copyOf(s)); }
        public static final State START = new State(Place.HERE, false, Set.of());
    }

    /** What the Echo itself knows. distance = blocks to each place it knows of; a missing place cannot be gone to. */
    public record World(double energy, double health, double knownness, boolean news, boolean sound, double uncertainty,
                        Objective objective, boolean objectiveDone, Map<Place, Double> distance, long now) {}

    public static final String REST = "rest", RECOVER = "recover", ROAM = "roam", SCOUT = "scout", CHECK = "check",
        OBSERVE = "observe", DELIVER = "deliver", OBJECTIVE = "objective";
    static final double UNSURE = .5;
    /** Ticks after which an unfinished goal is dropped. */
    public static final Map<String, Long> TIMEOUT = Map.of(REST, 1200L, RECOVER, 2400L, ROAM, 600L, SCOUT, 1800L,
        CHECK, 600L, OBSERVE, 1200L, DELIVER, 1800L, OBJECTIVE, 6000L);

    public static List<Goap.Goal<State>> goals(World w) {
        List<Goap.Goal<State>> out = new ArrayList<>();
        if (w.energy() < .5) out.add(goal(REST, 60 * (1 - w.energy())));
        if (w.health() < .7) out.add(goal(RECOVER, 90 * (1 - w.health())));
        if (w.knownness() < 1) out.add(goal(SCOUT, 20 * (1 - w.knownness())));
        if (w.sound()) out.add(goal(CHECK, 35));
        if (w.uncertainty() > UNSURE) out.add(goal(OBSERVE, 40 * w.uncertainty()));
        if (w.news()) out.add(goal(DELIVER, 45));
        if (w.objective() != null && w.objective().expiry() > w.now() && !w.objectiveDone()) out.add(goal(OBJECTIVE, 50 * w.objective().priority()));
        return out;
    }

    private static Goap.Goal<State> goal(String name, double priority) { return new Goap.Goal<>(name, priority, s -> s.met().contains(name)); }

    static List<Goap.Action<State>> actions(World w) {
        List<Goap.Action<State>> out = new ArrayList<>();
        for (Place p : Place.values()) { // enum order keeps equal-cost ties deterministic
            Double d = w.distance().get(p);
            if (d == null) continue;
            double cost = .5 + d / 32;
            out.add(new Goap.Action<>("go-" + p, s -> s.at() != p, s -> s.move(p), s -> cost));
        }
        out.add(act("rest", State::covered, REST, 1));
        out.add(act("recover", State::covered, RECOVER, 1));
        out.add(act("roam", s -> s.at() == Place.ROAM, ROAM, .1));
        out.add(act("look", s -> s.at() == Place.FRONTIER, SCOUT, 1));
        out.add(act("listen", s -> s.at() == Place.SOUND, CHECK, 1));
        out.add(act("watch", s -> s.at() == Place.VIEWPOINT, OBSERVE, 2));
        out.add(act("message", s -> s.at() == Place.ALLY, DELIVER, .5));
        out.add(act("execute", s -> s.at() == Place.OBJECTIVE, OBJECTIVE, 1));
        return out;
    }

    private static Goap.Action<State> act(String name, Predicate<State> pre, String goal, double cost) {
        return new Goap.Action<>(name, pre, s -> s.meet(goal), s -> cost);
    }

    /** Best plan; random wander only when no goal has positive utility. Null only when ROAM has no distance either. */
    public static Goap.Plan<State> plan(World w, ToDoubleFunction<State> chance) {
        var actions = actions(w);
        var p = Goap.plan(State.START, goals(w), actions, chance, 3, 256, 1_000_000_000L);
        return p != null ? p : Goap.plan(State.START, List.of(goal(ROAM, 100)), actions, s -> 1, 3, 256, 1_000_000_000L);
    }

    /** The done-test against the real world; arrived = the plan's last step finished. */
    public static boolean done(String goal, World w, boolean arrived) {
        return switch (goal) {
            case REST -> w.energy() >= .9;
            case RECOVER -> w.health() >= .9;
            case CHECK -> !w.sound() || arrived;
            case OBSERVE -> w.uncertainty() <= UNSURE; // only a fresh fact ends it
            case DELIVER -> !w.news();
            case OBJECTIVE -> w.objectiveDone() || w.objective() == null || w.objective().expiry() <= w.now();
            default -> arrived;
        };
    }

    public static boolean timedOut(String goal, long started, long now) { return now - started >= TIMEOUT.getOrDefault(goal, 600L); }
}
