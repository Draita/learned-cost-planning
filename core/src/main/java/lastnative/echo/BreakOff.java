package lastnative.echo;

import java.util.*;
import lastnative.goap.MoaCost;

/**
 * Run or fight, learned. While a hurt Echo is being hit (health under CONSIDER) it either fights on or breaks off, and the choice
 * is judged by what follows, not by a tuned threshold: a break-off that still takes a hit or dies within TRIAL is punished, one
 * that gets clear pays; fighting on pays if the Echo lives through TRIAL and is punished if it dies. The learner sees health,
 * distance to the player, support near the Echo and kin at the player, so it can find out on its own that turning away inside
 * the player's reach costs more than it saves. With no data (equal odds) the old health threshold decides.
 */
public final class BreakOff {
    public static final List<String> ARMS = List.of("fight", "withdraw");
    public static final int FEATURES = 4;
    static final long TRIAL = 100;
    public static final double CONSIDER = .6, EXPLORE = .1, RANGE = 16;

    private final MoaCost moa;
    private final Random rng;
    private String arm;
    private double[] x;
    private long at;
    private boolean hit;
    private java.util.UUID actor;

    public BreakOff(MoaCost moa, Random rng) { this.moa = moa; this.rng = rng; }

    /** Journal rows carry this Echo's id and the tick. */
    public BreakOff actor(java.util.UUID id) { actor = id; return this; }

    static double[] features(Activity.Signals s, double pack) {
        return new double[] {s.health(), Double.isNaN(s.range()) ? Double.NaN : Math.min(1, s.range() / RANGE), s.support(), pack};
    }

    /** true = break off. Keeps the running trial's choice until it is judged. */
    public boolean decide(Activity.Signals s, double pack, long now) {
        if (arm != null) return arm.equals("withdraw");
        double[] f = features(s, pack);
        boolean w;
        if (rng.nextDouble() < EXPLORE) w = rng.nextBoolean();
        else {
            double pf = moa.p("fight", f), pw = moa.p("withdraw", f);
            if (pf == .5 && pw == .5) { pf = moa.rate("fight"); pw = moa.rate("withdraw"); } // advisor silent (falls back to rates): each choice's own record
            w = Math.abs(pw - pf) < 1e-9 ? s.health() < s.hurt() : pw > pf;
        }
        arm = w ? "withdraw" : "fight"; x = f; at = now; hit = false;
        return w;
    }

    /** Every tick: hitNow = hit by a player this tick. Judges the trial at its end. */
    public void tick(long now, boolean hitNow) {
        if (arm == null) return;
        if (hitNow && now > at) hit = true;
        // still being hit while withdrawing: the withdraw failed now, so the next tick decides again with that punishment applied
        if (hit && arm.equals("withdraw")) { moa.learn(arm, x, false, actor, now); arm = null; return; }
        if (now - at >= TRIAL) { moa.learn(arm, x, arm.equals("withdraw") ? !hit : true, actor, now); arm = null; }
    }

    /** The Echo died: the running choice failed. */
    public void died() { if (arm != null) { moa.learn(arm, x, false, actor, at); arm = null; } }

    /** Observation only: the running choice, null when none. */
    public String running() { return arm; }
}
