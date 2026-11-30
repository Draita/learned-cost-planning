package lastnative.goap;

import static lastnative.core.Api.clamp;
import java.util.List;
import lastnative.core.Api.*;
import lastnative.core.Config;

/** How much the player is watching the creature. Owned by the DirectorHunt; the creature only gets the lieLow order. */
public final class Menace {
    static final int LOOK_LONG = 40, LOOK_LONGER = 100, OFF_RESET = 40; // ticks: 2 s, 5 s, 2 s off screen resets the look
    static final double HIDDEN_ANGLE = 15, HIDDEN_RANGE = 24, HIDDEN_SHARE = .5, DRAIN = .03, LOCK_ON = .7, LOCK_OFF = .3;

    private final Config config;
    private double score;
    private boolean lieLow;
    private long last = Long.MIN_VALUE, lookTicks, offTicks;

    public Menace(Config config) { this.config = config; }

    public double score() { return score; }
    public boolean lieLow() { return lieLow; }
    long look() { return lookTicks; }

    /** Gain per second by angle in degrees: 0 = .08, 27.5 = .04, 55 and beyond = .01, linear in between. */
    static double gain(double deg) {
        return deg <= 27.5 ? .08 - .04 * deg / 27.5 : deg <= 55 ? .04 - .03 * (deg - 27.5) / 27.5 : .01;
    }

    /** Called every control tick with this tick's visibility records and the creature's body. */
    public void update(long tick, List<Visibility> vis, Body b) {
        double dt = last == Long.MIN_VALUE ? 0 : Math.max(0, Math.min(5, tick - last));
        last = tick;
        double seen = Double.MAX_VALUE, hidden = Double.MAX_VALUE; // smallest angle of a viewer on screen / hidden but close
        if (vis != null) for (var v : vis) {
            double d = v.viewerEye().dist(b.eye());
            if (v.shown() > 0) { if (d <= config.sightRange) seen = Math.min(seen, HuntBrain.angleTo(v, b)); }
            else if (!lieLow && d <= HIDDEN_RANGE) { double a = HuntBrain.angleTo(v, b); if (a <= HIDDEN_ANGLE) hidden = Math.min(hidden, a); } // lying low: a hidden viewer is not looking
        }
        boolean onScreen = seen != Double.MAX_VALUE, looking = onScreen || hidden != Double.MAX_VALUE;
        if (looking) {
            offTicks = 0;
            lookTicks += (long) dt;
            double mult = lookTicks < LOOK_LONG ? 1 : lookTicks <= LOOK_LONGER ? 2 : 3;
            score += (onScreen ? gain(seen) : HIDDEN_SHARE * gain(hidden)) * mult * dt / 20; // a visible viewer takes precedence
        } else {
            offTicks += (long) dt;
            if (offTicks >= OFF_RESET) lookTicks = 0;
            score -= DRAIN * dt / 20;
        }
        score = clamp(score, 0, 1);
        if (score >= LOCK_ON) lieLow = true; else if (score < LOCK_OFF) lieLow = false;
    }
}
