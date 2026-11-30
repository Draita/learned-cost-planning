package lastnative.goap;

import lastnative.core.Api.*;
import java.util.*;

/**
 * Five director orders. Orders are suggestions the creature weighs; they never give the player's exact position, never override
 * vanish or spooked, and are dropped once the creature sees the player or the player spots it. Kinds, in priority order:
 * guard exit (wait near a likely exit), cut-off (head for the predicted spot), strike window (a flag), approach side (a spot bias).
 * Learning: a kind, or an approach side, that got the creature spotted twice is skipped for BAN ticks.
 */
public final class Orders {
    public enum Kind { NONE, GUARD_EXIT, CUT_OFF, STRIKE_WINDOW, APPROACH_SIDE }

    /** An order: pos is the waiting or destination spot (null for the flag-only strike window); until is the last tick it holds. */
    public record Order(Kind kind, Vec pos, long until, long issued) {
        public static final Order NONE = new Order(Kind.NONE, null, 0, 0);
    }

    /** A room exit with its odds of being used soon (timed when known). */
    public record Exit(Vec pos, double odds) {}

    /** Ticks without a sighting before a cut-off or guard order may be issued (one minute). */
    static final long SILENT = 1200;
    /** Cut-off lasts at most CUT_MAX ticks; a strike window at most STRIKE_MAX. */
    static final long CUT_MAX = 1200, STRIKE_MAX = 200;
    /** A guard waits within LEASH blocks of its exit; further off, the order ends. */
    static final double LEASH = 64;
    /** Spotted twice under one kind or side: skipped for BAN ticks (10 minutes). */
    static final long BAN = 12000;
    static final int FAILS = 2;
    /** Snap a cut-off destination to this grid, in blocks. */
    static final double GRID = 8;

    private final EnumMap<Kind, Integer> fails = new EnumMap<>(Kind.class);
    private final EnumMap<Kind, Long> banned = new EnumMap<>(Kind.class);
    private final Map<String, Integer> sideFails = new HashMap<>();
    private final Map<String, Long> sideBanned = new HashMap<>();
    private Order current = Order.NONE;
    private String side;

    private final Tune tune;

    public Orders() { this(Tune.DEFAULT); }
    public Orders(Tune tune) { this.tune = tune; }

    /** What the director knows this tick. exits and guess come from the predictor; players are the true player positions. */
    public record Input(long tick, long lostFor, boolean spotted, List<Vec> players, Vec creature,
                        List<Exit> exits, Vec guess, boolean strikeCue, String quietSide) {}

    /** The strike-window cue: the player is mining, hurt below half, or facing away from the creature. */
    public static boolean strikeCue(boolean mining, double hp, boolean facingAway) {
        return mining || hp < .5 || facingAway;
    }

    /** The side the player has looked at least (behind, side); null when there is no reading. */
    public static String quietSide(Map<String, Double> looked) {
        String best = null;
        for (String s : List.of("behind", "side")) {
            if (!looked.containsKey(s)) continue;
            if (best == null || looked.get(s) < looked.get(best)) best = s;
        }
        return best;
    }

    /** Advances the orders by one tick and returns the one in force (NONE when none). */
    public Order update(Input in) {
        if (tune.get("orders") == 0) { current = Order.NONE; side = null; return current; }
        long now = in.tick();
        // a spotted creature while an order runs: a failure for that kind (and for the side it approached from)
        if (in.spotted() && current.kind() != Kind.NONE) {
            Kind k = current.kind();
            int n = fails.merge(k, 1, Integer::sum);
            if (n >= FAILS) { banned.put(k, now + BAN); fails.remove(k); }
            if (side != null) {
                int m = sideFails.merge(side, 1, Integer::sum);
                if (m >= FAILS) { sideBanned.put(side, now + BAN); sideFails.remove(side); }
            }
        }
        boolean sighted = in.lostFor() < now - current.issued();
        boolean drop = current.kind() != Kind.NONE && (now >= current.until() || sighted || in.spotted() || in.players().isEmpty()
            || (current.kind() == Kind.GUARD_EXIT && in.creature().dist(current.pos()) > LEASH));
        if (drop) current = Order.NONE;
        if (current.kind() == Kind.NONE && !in.spotted() && !in.players().isEmpty()) {
            Order next = issue(in);
            if (next != null) current = next;
        }
        side = in.quietSide() != null && sideBanned.getOrDefault(in.quietSide(), 0L) <= now ? in.quietSide() : null;
        return current;
    }

    private Order issue(Input in) {
        long now = in.tick();
        boolean silent = in.lostFor() >= SILENT;
        if (silent && !live(Kind.GUARD_EXIT, now)) {
            Exit best = null;
            for (Exit e : in.exits()) if (e.odds() >= tune.get("guardOdds") && in.creature().dist(e.pos()) <= LEASH
                && (best == null || e.odds() > best.odds())) best = e;
            if (best != null) return new Order(Kind.GUARD_EXIT, best.pos(), now + (long) tune.get("guardMax"), now);
        }
        if (silent && in.guess() != null && !live(Kind.CUT_OFF, now))
            return new Order(Kind.CUT_OFF, snap(in.guess()), now + CUT_MAX, now);
        if (in.strikeCue() && !live(Kind.STRIKE_WINDOW, now))
            return new Order(Kind.STRIKE_WINDOW, null, now + STRIKE_MAX, now);
        return null;
    }

    private boolean live(Kind k, long now) { return banned.getOrDefault(k, 0L) > now; }

    /** A cut-off destination on the GRID blocks: the nearest grid cell centre, keeping the height. */
    static Vec snap(Vec v) {
        return new Vec(Math.round(v.x() / GRID) * GRID, v.y(), Math.round(v.z() / GRID) * GRID);
    }

    public Order current() { return current; }

    /** The quiet approach side in force, or null when none is clear or it is skipped. */
    public String side() { return side; }

    public Map<Kind, Long> bans() { return Collections.unmodifiableMap(banned); }
}
