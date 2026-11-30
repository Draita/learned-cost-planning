package lastnative.echo;

import java.util.*;
import java.util.function.DoubleSupplier;

/** Which GOAP domain runs (spec 4.2), plus the hunting motivation roll. */
public enum Activity {
    EXPLORE, HUNT, WITHDRAW, RECOVER;

    public record Motive(double hunger, double confidence, double provocation, double caution, double pressureBudget) {
        /** A zero budget is a hard no: provocation never exceeds the director (self-defence goes through the Selector). */
        public double chance(double base) {
            return pressureBudget <= 0 ? 0 : Math.max(0, Math.min(1, base * hunger * confidence * pressureBudget + provocation - caution));
        }
    }

    /**
     * U.judge: deaths against a player (all sides, after team-damage offsets) say how strong it is. From JUDGE deaths on, a hunt
     * needs at least that many Echoes at hand (self included); below it the Echo keeps away until the pack or colony has grown.
     */
    public static final int JUDGE = 3;
    public static boolean outmatched(int fallen, int pack) { return fallen >= JUDGE && pack < fallen; }

    /** Time-since-hunt drive, 0..1. */
    public static double hunger(long sinceHunt, long full) { return Math.max(0, Math.min(1, sinceHunt / (double) full)); }

    /** One roll per (target, opportunity window): replans get the first answer back. One instance per Echo. */
    public static final class Opportunity {
        private record Roll(long until, boolean yes) {}
        private final Map<UUID, Roll> rolls = new HashMap<>();
        private final long window;
        private final double base;
        public Opportunity(long window, double base) { this.window = window; this.base = base; }

        public boolean startHunt(UUID target, long now, Motive m, DoubleSupplier rng) {
            Roll r = rolls.get(target);
            if (r == null || now >= r.until()) {
                double v = rng.getAsDouble(), c = m.chance(base);
                lastValue = v; lastChance = c; lastAt = now;
                rolls.put(target, r = new Roll(now + window, v < c));
            }
            return r.yes();
        }
        /** Observation only (research trace): the latest fresh roll's draw, chance and tick. */
        public double lastValue = Double.NaN, lastChance = Double.NaN;
        public long lastAt = Long.MIN_VALUE;
    }

    /** health 0..1; attacked = under attack now; withdrawOrdered = the director lowered the budget; striking = mid attack. */
    /** support 0..1 = hunting kin close by (NaN = unknown: the fixed thresholds). */
    /** range = blocks to the threat (NaN = unknown), a BreakOff feature. */
    public record Signals(double health, boolean attacked, boolean huntApproved, boolean withdrawOrdered, boolean striking, boolean safe, double support, double range) {
        public Signals(double health, boolean attacked, boolean huntApproved, boolean withdrawOrdered, boolean striking, boolean safe, double support) {
            this(health, attacked, huntApproved, withdrawOrdered, striking, safe, support, Double.NaN);
        }
        public Signals(double health, boolean attacked, boolean huntApproved, boolean withdrawOrdered, boolean striking, boolean safe) {
            this(health, attacked, huntApproved, withdrawOrdered, striking, safe, Double.NaN);
        }
        /** Breaks off below this: alone sooner (.45), with the pack around later (.15). Under fire a BreakOff learner decides instead. */
        public double hurt() { return Double.isNaN(support) ? Selector.HURT : .45 - .30 * support; }
        /** Rejoins from this: alone only near full (.9), while the pack still fights much sooner (.55). */
        public double healed() { return Double.isNaN(support) ? Selector.HEALED : .9 - .35 * support; }
    }

    /** Minimum dwell per activity; self-defence bypasses it. */
    public static final class Selector {
        public static final long DWELL = 200;
        static final double HURT = .35, HEALED = .9;
        private Activity current = EXPLORE;
        private long since = Long.MIN_VALUE / 4;
        /** Learned run-or-fight under fire (null = the health threshold): true = break off. */
        public java.util.function.Predicate<Signals> breakOff;

        public Activity current() { return current; }

        public Activity update(long now, Signals s) {
            double hurt = s.hurt(), healed = s.healed();
            if (s.attacked()) return set(now, (breakOff != null && s.health() < BreakOff.CONSIDER ? breakOff.test(s) : s.health() < hurt) ? WITHDRAW : HUNT);
            if (s.striking() && current == HUNT) return current; // an active attacker finishes first
            if (current == EXPLORE && s.huntApproved() && !s.withdrawOrdered() && s.health() >= hurt) return set(now, HUNT); // a chance to hunt is taken at once
            if (now - since < DWELL) return current;
            Activity next;
            if (current == WITHDRAW) next = !s.safe() ? WITHDRAW : s.health() < healed ? RECOVER : EXPLORE;
            else if (current == RECOVER && s.health() < healed) next = s.safe() ? RECOVER : WITHDRAW;
            else if (s.health() < hurt || (s.withdrawOrdered() && current == HUNT)) next = WITHDRAW;
            else next = s.huntApproved() && !s.withdrawOrdered() ? HUNT : EXPLORE;
            return set(now, next);
        }

        private Activity set(long now, Activity a) {
            if (a != current) { current = a; since = now; }
            return current;
        }
    }
}
