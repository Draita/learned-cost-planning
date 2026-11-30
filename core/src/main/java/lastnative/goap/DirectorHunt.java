package lastnative.goap;

import lastnative.core.Api.*;
import playerpredictor.PlayerPredictor;
import lastnative.core.Config;
import java.util.*;

/** Director side of the hunt: the lost-player hint and the orders (Orders). It never holds the creature back. */
public final class DirectorHunt {
    /** 6 minutes at 20 ticks a second: how long the creature may go without a glance before the director gives up the player's spot. */
    static final long LOST_HINT = 7200;
    /** The hint decision (extend here for other conditions): the creature lost the player for LOST_HINT ticks. Nearest player wins; null = no hint. */
    public static Vec hint(long lostFor, List<Vec> players, Vec creature) {
        if (lostFor < LOST_HINT || players.isEmpty()) return null;
        return players.stream().min(Comparator.comparingDouble(p -> p.dist(creature))).orElse(null);
    }

    private final Menace menace;
    private final Orders orders;

    public DirectorHunt(Config config) { this(config, Tune.DEFAULT); }
    public DirectorHunt(Config config, Tune tune) { this.menace = new Menace(config); this.orders = new Orders(tune); }

    // The director no longer learns or holds back; these keep the mod's wiring compiling until it drops them.
    public static MoaCost moaFor(java.nio.file.Path log) { return moaFor(log, MoaCost.Learning.LEARN); }
    public static MoaCost moaFor(java.nio.file.Path log, MoaCost.Learning mode) { return new MoaCost(log, List.of("engage"), 3, mode); }
    public void moa(MoaCost m) {}

    /** The predictor's likely exits (60 s odds when timed) for a guard order. */
    public static List<Orders.Exit> exits(PlayerPredictor.View view) {
        if (view == null || view.space() == null) return List.of();
        var timing = view.exitTiming();
        return view.space().exits().stream().map(e -> new Orders.Exit(new Vec(e.pos().x(), e.pos().y(), e.pos().z()),
            timing != null && timing.containsKey(e.key()) ? timing.get(e.key()).p(60) : e.p())).toList();
    }

    /** The predictor's most likely place in 60 s for a cut-off order; null when unknown. */
    public static Vec guess(PlayerPredictor.View view) {
        if (view == null) return null;
        var top = view.predictions().getOrDefault(60, List.of()).stream().max(Comparator.comparingDouble(q -> q.probability()));
        var dest = top.isPresent() ? top.get().destination() : null;
        return dest == null ? null : new Vec(dest.x(), dest.y(), dest.z());
    }

    public Menace menace() { return menace; }
    public Orders orders() { return orders; }

    /** The orders for this tick (see Orders). */
    public Orders.Order order(long tick, long lostFor, List<Vec> players, Vec creature, List<Orders.Exit> exits, Vec guess, boolean strikeCue) {
        return orders.update(new Orders.Input(tick, lostFor, false, players, creature, exits, guess, strikeCue, null));
    }
    /** A sighting older than this is no longer a position to plan around; its pose and activity are current only for FRESH ticks. */
    static final long REMEMBER = 2400, FRESH = 20;

    /** Orders from what the creature itself knows: its last sighting (null or old = no player at all), never server truth. */
    public Orders.Order order(long tick, long lostFor, Seen seen, long seenAge, Vec creature, List<Orders.Exit> exits, Vec guess) {
        boolean known = seen != null && seenAge <= REMEMBER, fresh = known && seenAge <= FRESH;
        boolean cue = fresh && Orders.strikeCue(seen.activity() == Activity.MINE, 1, seen.look().dot(creature.sub(seen.pos()).norm()) < 0);
        return order(tick, lostFor, known ? List.of(seen.pos()) : List.of(), creature, exits, guess, cue);
    }
    public String goal() { return "engage"; }
}
