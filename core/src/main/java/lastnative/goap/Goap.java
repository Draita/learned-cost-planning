package lastnative.goap;

import java.util.*;
import java.util.function.*;

/** The only planner. Stateless: every call owns its search. Best-first on accumulated cost, bounded by depth, nodes and time. */
public final class Goap {
    private Goap() {}

    public record Action<S>(String name, Predicate<S> pre, UnaryOperator<S> effect, ToDoubleFunction<S> cost) {}
    public record Goal<S>(String name, double priority, Predicate<S> done) {}
    public record Plan<S>(Goal<S> goal, List<Action<S>> steps, S end, double cost, double utility) {}

    /** Optional out-parameter: the caller reads how much of the budget a search used. With collect set, candidates gets the best goal of every expanded node that satisfies one. */
    public static final class Stats<S> {
        public int nodes;
        /** Child states generated (effects applied): the search work, whatever the clock did. */
        public int children;
        /** bounded: the node cap or the time guard cut the search; timedOut: the wall-clock guard did, so the result may differ between hosts. */
        public boolean bounded, timedOut, collect;
        public final List<Plan<S>> candidates = new ArrayList<>();
    }

    /** f = g plus the caller's lower bound on the cost still to pay (A* order); = g without a bound. */
    private record Node<S>(S state, Node<S> parent, Action<S> via, int depth, double g, long order, double f) {
        Node(S state, Node<S> parent, Action<S> via, int depth, double g, long order) { this(state, parent, via, depth, g, order, g); }
        List<Action<S>> path() {
            Deque<Action<S>> out = new ArrayDeque<>();
            for (Node<S> n = this; n.via != null; n = n.parent) out.addFirst(n.via);
            return List.copyOf(out);
        }
    }

    public static <S> Plan<S> plan(S start, List<Goal<S>> goals, List<Action<S>> actions, ToDoubleFunction<S> chance,
                                   int maxDepth, int maxNodes, long maxNanos) {
        return plan(start, goals, actions, chance, maxDepth, maxNodes, maxNanos, new Stats<>());
    }

    public static <S> Plan<S> plan(S start, List<Goal<S>> goals, List<Action<S>> actions, ToDoubleFunction<S> chance,
                                   int maxDepth, int maxNodes, long maxNanos, Stats<S> stats) {
        return plan(start, goals, actions, chance, maxDepth, maxNodes, maxNanos, stats, null);
    }

    /**
     * As above, best-first on g + bound(state) (A*). bound must never exceed the cost still to pay before any goal of positive priority is done
     * (admissible): the best plan found by a full search is then the same, and a search cut by the node cap or the clock reaches a far goal
     * instead of spending the budget on cheap detours that lead nowhere. null = no bound (plain best-first on cost).
     */
    public static <S> Plan<S> plan(S start, List<Goal<S>> goals, List<Action<S>> actions, ToDoubleFunction<S> chance,
                                   int maxDepth, int maxNodes, long maxNanos, Stats<S> stats, ToDoubleFunction<S> bound) {
        List<Goal<S>> open = goals.stream().filter(g -> !g.done().test(start)).toList();
        if (open.isEmpty()) return null;
        double maxPriority = open.stream().mapToDouble(Goal::priority).max().orElse(0);
        long deadline = System.nanoTime() + maxNanos;
        PriorityQueue<Node<S>> frontier = new PriorityQueue<>((x, y) -> { int c = Double.compare(x.f, y.f); return c != 0 ? c : Long.compare(x.order, y.order); }); // = comparingDouble(f).thenComparingLong(order), without the lambda chain
        long order = 0;
        Map<S, Double> closed = new HashMap<>();
        frontier.add(new Node<>(start, null, null, 0, 0, order++, bound == null ? 0 : Math.max(0, bound.applyAsDouble(start))));
        Plan<S> best = null;
        double bestUtility = 0;
        int expanded = 0;
        while (!frontier.isEmpty()) {
            if (expanded >= maxNodes) { stats.bounded = true; break; }
            if (System.nanoTime() > deadline) { stats.bounded = stats.timedOut = true; break; } // live guard only
            Node<S> n = frontier.poll();
            if (n.f >= maxPriority - bestUtility) break;         // nothing further can beat the best utility
            Double seen = closed.get(n.state);
            if (seen != null && seen <= n.g) continue;
            closed.put(n.state, n.g);
            expanded++;
            double p = Math.min(1, chance.applyAsDouble(n.state));
            Goal<S> nodeGoal = null;
            double nodeUtility = 0;
            for (Goal<S> goal : open) {
                if (!goal.done().test(n.state)) continue;
                double utility = goal.priority() * p - n.g;
                if (nodeGoal == null || utility > nodeUtility) { nodeGoal = goal; nodeUtility = utility; }
                if (utility > bestUtility) {
                    bestUtility = utility;
                    best = new Plan<>(goal, n.path(), n.state, n.g, utility);
                }
            }
            if (stats.collect && nodeGoal != null) stats.candidates.add(new Plan<>(nodeGoal, n.path(), n.state, n.g, nodeUtility));
            if (n.depth >= maxDepth) continue;
            for (Action<S> a : actions) {
                if (!a.pre().test(n.state)) continue;
                S next = a.effect().apply(n.state);
                stats.children++;
                if (next.equals(n.state)) continue;
                double childG = n.g + Math.max(0, a.cost().applyAsDouble(n.state));
                double childF = bound == null ? childG : childG + Math.max(0, bound.applyAsDouble(next));
                if (maxPriority - childF <= bestUtility) continue; // a child this costly cannot beat the best utility
                Double done = closed.get(next); // closed costs only fall, so this child would be skipped when polled anyway
                if (done != null && done <= childG) continue;
                Node<S> child = new Node<>(next, n, a, n.depth + 1, childG, order++, childF);
                // goals are also tested as a child is made, not only when it is polled: a search the clock cuts still returns the best goal it reached
                // (a whole plan, never a partial route); a finished search returns the same plan, since a better one costs less than maxPriority - bestUtility
                double cp = Math.min(1, chance.applyAsDouble(next));
                for (Goal<S> goal : open) if (goal.priority() * cp - childG > bestUtility && goal.done().test(next)) { bestUtility = goal.priority() * cp - childG; best = new Plan<>(goal, child.path(), next, childG, bestUtility); }
                frontier.add(child);
            }
        }
        stats.nodes = expanded;
        return best;
    }

    /**
     * Extends the best few plans. picks = best, then the highest-utility candidates whose end is not samePlace as one already picked, up to k.
     * Each pick is continued by a search from rest(pick.end) for goals of strictly higher priority. All searches share totalNanos.
     * Returns the route with the highest utility if it beats best, else best.
     */
    public static <S> Plan<S> deepen(Plan<S> best, List<Plan<S>> candidates, int k, List<Goal<S>> goals, List<Action<S>> actions, ToDoubleFunction<S> chance,
                                     int maxDepth, int maxNodes, long totalNanos, UnaryOperator<S> rest, BiPredicate<S, S> samePlace) {
        return deepen(best, candidates, k, goals, actions, chance, maxDepth, maxNodes, totalNanos, rest, samePlace, new Stats<>());
    }

    /** As above; stats.timedOut is set when the time guard cut or skipped an extension. */
    public static <S> Plan<S> deepen(Plan<S> best, List<Plan<S>> candidates, int k, List<Goal<S>> goals, List<Action<S>> actions, ToDoubleFunction<S> chance,
                                     int maxDepth, int maxNodes, long totalNanos, UnaryOperator<S> rest, BiPredicate<S, S> samePlace, Stats<S> stats) {
        return deepen(best, candidates, k, goals, actions, chance, maxDepth, maxNodes, totalNanos, rest, samePlace, stats, null);
    }

    /** As above; with an expander each extension is a resumable Search narrowed by it (the plain planner's node for node when it returns every action), and stats.children counts its work. */
    public static <S> Plan<S> deepen(Plan<S> best, List<Plan<S>> candidates, int k, List<Goal<S>> goals, List<Action<S>> actions, ToDoubleFunction<S> chance,
                                     int maxDepth, int maxNodes, long totalNanos, UnaryOperator<S> rest, BiPredicate<S, S> samePlace, Stats<S> stats, Expander<S> expander) {
        if (best == null) return null;
        List<Plan<S>> picks = new ArrayList<>(List.of(best));
        for (Plan<S> c : candidates.stream().sorted(Comparator.comparingDouble((Plan<S> p) -> p.utility()).reversed()).toList()) {
            if (picks.size() >= k) break;
            if (picks.stream().noneMatch(p -> samePlace.test(p.end(), c.end()))) picks.add(c);
        }
        long deadline = System.nanoTime() + totalNanos;
        Plan<S> out = best;
        for (Plan<S> pick : picks) {
            long left = deadline - System.nanoTime();
            if (left <= 0) { stats.timedOut = true; break; }
            List<Goal<S>> higher = goals.stream().filter(g -> g.priority() > pick.goal().priority()).toList();
            if (higher.isEmpty()) continue;
            Stats<S> one = new Stats<>();
            Plan<S> ext;
            if (expander == null) ext = plan(rest.apply(pick.end()), higher, actions, chance, maxDepth, maxNodes, left, one);
            else {
                Search<S> sr = new Search<>(rest.apply(pick.end()), higher, actions, chance, maxDepth, maxNodes, expander, false);
                one.timedOut = !sr.run(left);
                stats.children += sr.children;
                ext = sr.best;
            }
            stats.timedOut |= one.timedOut;
            if (ext == null) continue;
            List<Action<S>> steps = new ArrayList<>(pick.steps());
            steps.addAll(ext.steps());
            double cost = pick.cost() + ext.cost();
            double utility = ext.goal().priority() * Math.min(1, chance.applyAsDouble(ext.end())) - cost;
            if (utility > out.utility()) out = new Plan<>(ext.goal(), List.copyOf(steps), ext.end(), cost, utility);
        }
        return out;
    }

    /** Which actions to try from a state (a subset of the action list, in its order). Lets a caller cap and narrow the branching per depth. */
    @FunctionalInterface public interface Expander<S> { List<Action<S>> at(S state); }

    /** Like Expander, but also told the depth of the node (0 = the start): lets a caller narrow the branching per step when the state does not carry the depth. */
    @FunctionalInterface public interface DepthExpander<S> { List<Action<S>> at(S state, int depth); }

    /**
     * A resumable plan(): the same best-first search, but run() may stop on the time guard and be called again to continue exactly where it stopped.
     * finished = the search ended by itself (frontier empty, bound proven, or the node cap), so best is final; false = only the clock stopped it.
     * With an expander that returns every action it is the plain planner, node for node.
     */
    public static final class Search<S> {
        private final List<Goal<S>> open;
        private final List<Action<S>> actions;
        private final Expander<S> expander;
        private DepthExpander<S> byDepth;
        private final ToDoubleFunction<S> chance;
        private final int maxDepth, maxNodes;
        private final boolean collect;
        private final double maxPriority;
        private final PriorityQueue<Node<S>> frontier = new PriorityQueue<>((x, y) -> { int c = Double.compare(x.g, y.g); return c != 0 ? c : Long.compare(x.order, y.order); });
        private final Map<S, Double> closed = new HashMap<>();
        private long order;
        private double bestUtility;
        public Plan<S> best;
        public int expanded, children, runs;
        public boolean finished, bounded;
        public final List<Plan<S>> candidates = new ArrayList<>();

        public Search(S start, List<Goal<S>> goals, List<Action<S>> actions, ToDoubleFunction<S> chance, int maxDepth, int maxNodes, Expander<S> expander, boolean collect) {
            this.open = goals.stream().filter(g -> !g.done().test(start)).toList();
            this.actions = actions; this.chance = chance; this.maxDepth = maxDepth; this.maxNodes = maxNodes; this.collect = collect;
            this.expander = expander != null ? expander : s -> this.actions;
            maxPriority = open.stream().mapToDouble(Goal::priority).max().orElse(0);
            if (open.isEmpty()) finished = true;
            else frontier.add(new Node<>(start, null, null, 0, 0, order++));
        }

        /** Branch per depth instead (overrides the plain expander). */
        public Search<S> byDepth(DepthExpander<S> d) { byDepth = d; return this; }

        /** Runs for at most maxNanos; true when finished. */
        public boolean run(long maxNanos) {
            runs++;
            long deadline = System.nanoTime() + maxNanos;
            while (!finished) {
                if (frontier.isEmpty()) { finished = true; break; }
                if (expanded >= maxNodes) { bounded = true; finished = true; break; }
                if (System.nanoTime() > deadline) return false;
                Node<S> n = frontier.poll();
                if (n.g >= maxPriority - bestUtility) { finished = true; break; }
                Double seen = closed.get(n.state);
                if (seen != null && seen <= n.g) continue;
                closed.put(n.state, n.g);
                expanded++;
                double p = Math.min(1, chance.applyAsDouble(n.state));
                Goal<S> nodeGoal = null;
                double nodeUtility = 0;
                for (Goal<S> goal : open) {
                    if (!goal.done().test(n.state)) continue;
                    double utility = goal.priority() * p - n.g;
                    if (nodeGoal == null || utility > nodeUtility) { nodeGoal = goal; nodeUtility = utility; }
                    if (utility > bestUtility) { bestUtility = utility; best = new Plan<>(goal, n.path(), n.state, n.g, utility); }
                }
                if (collect && nodeGoal != null) candidates.add(new Plan<>(nodeGoal, n.path(), n.state, n.g, nodeUtility));
                if (n.depth >= maxDepth) continue;
                for (Action<S> a : byDepth != null ? byDepth.at(n.state, n.depth) : expander.at(n.state)) {
                    if (!a.pre().test(n.state)) continue;
                    S next = a.effect().apply(n.state);
                    children++;
                    if (next.equals(n.state)) continue;
                    double childG = n.g + Math.max(0, a.cost().applyAsDouble(n.state));
                    if (maxPriority - childG <= bestUtility) continue;
                    Double done = closed.get(next);
                    if (done != null && done <= childG) continue;
                    Node<S> child = new Node<>(next, n, a, n.depth + 1, childG, order++);
                    double cp = Math.min(1, chance.applyAsDouble(next)); // goals tested as the child is made, as in plan()
                    for (Goal<S> goal : open) if (goal.priority() * cp - childG > bestUtility && goal.done().test(next)) { bestUtility = goal.priority() * cp - childG; best = new Plan<>(goal, child.path(), next, childG, bestUtility); }
                    frontier.add(child);
                }
            }
            return true;
        }
    }
}
