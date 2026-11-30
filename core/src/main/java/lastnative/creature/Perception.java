package lastnative.creature;

import lastnative.core.Api.*;
import lastnative.core.*;
import lastnative.nav.Acoustics;
import lastnative.nav.Exposure;
import java.util.*;
import static lastnative.creature.Cfg.*;

/** The only place turning truth into restricted, noisy knowledge. */
public final class Perception {
    static final double MAX_LIGHT = 15.0;   // const: minecraft light levels 0..15
    private Perception() {}

    public static Percept sense(long tick, Body b, List<PlayerTruth> players, List<Sound> sounds, List<BlockChange> changes, List<Thing> things,
                                double damage, String attacker, WorldView w, Organism o, Config c) {
        Vec eye = b.eye();
        List<Seen> seen = new ArrayList<>();
        List<Visibility> visibility = new ArrayList<>();
        List<HuntSight> huntSight = new ArrayList<>();
        boolean exposed = false;
        double screenDot = Math.cos(Math.toRadians(c.screenHalfAngle));
        for (PlayerTruth p : players) {
            Vec pe = p.eye();
            double distance = pe.dist(eye);
            double range = p.visibleRange(c);
            Vec look = p.look().norm();
            double shown = distance <= range ? Exposure.shown(w, b.pos(), b.mode().height, c.bodyWidth, pe, null, 0, c) : 0;
            boolean clear = shown > 0;
            boolean onScreen = look.dot(eye.sub(pe).norm()) >= screenDot;
            double seenShare = onScreen ? Exposure.shown(w, b.pos(), b.mode().height, c.bodyWidth, pe, look, screenDot, c) : 0; // score counts only what the player is facing
            if (clear) visibility.add(new Visibility(p.id(), seenShare, onScreen, false, range, pe, look, p.flying() ? null : p.pos(), p.vel()));
            exposed |= clear;
            boolean startled = changes.stream().anyMatch(k -> p.id().equals(k.player()) && nearPlacement(k, b, c));
            Seen s = see(b, eye, p, w, o, c, startled || p.id().equals(attacker) || clear && distance <= c.reach); if (s != null) seen.add(s);
            huntSight.add(huntSight(b, p, w, c, s != null));
        }
        List<Heard> heard = new ArrayList<>();
        for (Sound s : sounds) {
            if (o.id.equals(s.sourceId())) continue;
            double rec = Acoustics.received(w, s.pos(), s.strength(), b.pos(), c);
            if (rec < c.hearThreshold) continue;
            double weak = 1 - Api.clamp(rec / (c.hearThreshold * kp(c, "hearWeakScale"))), occluded = w.clear(s.pos(), eye) ? 0 : 1;
            double unc = c.hearUncertainty * (kp(c, "hearBase") + kp(c, "hearWeak") * weak + kp(c, "hearOccluded") * occluded);
            Vec ctr = s.pos().add((o.rand() - .5) * 2 * unc, 0, (o.rand() - .5) * 2 * unc);
            heard.add(new Heard(s.type(), ctr, unc, Api.clamp(rec), s.sourceId(), s.tick(), s.id(), s.sourceId() != null));
        }
        int max = (int) kp(c, "maxItems");
        List<BlockChange> ch = new ArrayList<>();
        for (BlockChange k : changes) if (ch.size() < max && (nearPlacement(k, b, c) || visible(w, eye, k.pos(), c))) ch.add(k);
        List<Thing> th = new ArrayList<>();
        for (Thing t : things) if (th.size() < max && visible(w, eye, t.pos(), c)) th.add(t);
        return new Percept(tick, b, seen, heard, ch, th, damage, attacker, w.ambient(b.pos()), exposed, false, visibility, huntSight);
    }

    private static HuntSight huntSight(Body b, PlayerTruth p, WorldView w, Config c, boolean noticed) {
        Vec eye = b.eye(), offset = p.eye().sub(eye);
        Vec feet = b.pos(), target = p.pos();
        String reason = !w.traversable(feet.bx(), feet.bz()) || !w.traversable(target.bx(), target.bz()) ? "no ticking body"
            : p.flying() || p.sleeping() ? "inactive target"
            : offset.len() > c.huntSightRange ? "range"
            : !w.visualClear(eye, p.eye()) ? "occlusion"
            : !noticed && b.look().len() > .5 && b.look().norm().dot(offset.norm()) < Math.cos(Math.toRadians(ka(c, "fovHalf"))) ? "outside focus"
            : "eye ray";
        Seen sighting = reason.equals("eye ray") ? new Seen(p.id(), target, p.vel(), p.look(), 1, 0, p.armed(), false, p.activity()) : null;
        return new HuntSight(p.id(), sighting, reason);
    }

    private static boolean nearPlacement(BlockChange change, Body body, Config c) {
        return change.placed() && change.pos().dist(body.pos()) <= c.huntStartleRange;
    }

    public static boolean directGaze(WorldView w, Body b, Vec viewerEye, Vec viewerLook, Config c) {
        Vec offset = b.eye().sub(viewerEye), look = viewerLook.norm();
        return offset.len() <= c.sightRange && look.dot(offset.norm()) >= Math.cos(Math.toRadians(c.screenHalfAngle))
            && Exposure.visible(w, b.pos(), b.mode().height, viewerEye, look, Math.cos(Math.toRadians(c.stareHalfAngle)), c);
    }

    static boolean visible(WorldView w, Vec eye, Vec p, Config c) {
        return eye.dist(p) <= c.sightRange && w.clear(eye, p.add(0, .5, 0));
    }

    static Seen see(Body b, Vec eye, PlayerTruth p, WorldView w, Organism o, Config c) { return see(b, eye, p, w, o, c, false); }

    private static Seen see(Body b, Vec eye, PlayerTruth p, WorldView w, Organism o, Config c, boolean alert) {
        Vec pe = p.eye(), dir = pe.sub(eye); double d = dir.len();
        double lf = kp(c, "lightFloor");
        double lightF = lf + (1 - lf) * w.light(p.pos().bx(), p.pos().by(), p.pos().bz()) / MAX_LIGHT;
        double range = c.sightRange * lightF * (p.sneaking() ? kp(c, "sneakVisibility") : 1) * (p.sleeping() ? kp(c, "sleepVisibility") : 1);
        if (d > range) return null;
        Vec look = b.look().norm();
        double cos = look.len() < .5 ? 1 : look.dot(dir.norm());
        if (!alert && cos < Math.cos(Math.toRadians(ka(c, "fovHalf")))) return null;
        if (!(w.clear(eye, pe) || w.clear(eye, p.pos().add(0, kp(c, "feetProbe"), 0)))) return null;
        double conf = Api.clamp((1 - d / range) * (cos >= Math.cos(Math.toRadians(ka(c, "centralHalf"))) ? 1 : kp(c, "peripheralConfidence")), kp(c, "minConfidence"), 1);
        if (o.rand() > Api.clamp(kp(c, "missBase") + kp(c, "missGain") * conf)) return null;                 // missed observation
        double sigma = kp(c, "posNoiseBase") + d * kp(c, "posNoiseDist") * (1 - conf);
        Vec pos = p.pos().add((o.rand() - .5) * 2 * sigma, (o.rand() - .5) * sigma, (o.rand() - .5) * 2 * sigma);
        Vec toMe = b.pos().add(0, b.mode().height * .5, 0).sub(pe).norm();
        double fo = kp(c, "faceOffset");
        double face = Api.clamp((p.look().norm().dot(toMe) - fo) / (1 - fo));
        double ex = Exposure.at(w, b.pos(), b.mode().height, List.of(new Eye(pe, p.look(), 1)), c);
        double wb = kp(c, "watchBase");
        double watching = Api.clamp(face * (wb + (1 - wb) * ex) + (o.rand() - .5) * kp(c, "watchNoise") * (1 - conf));
        Vec vel = p.vel().mul(1 + (o.rand() - .5) * kp(c, "velNoise") * (1 - conf));
        return new Seen(p.id(), pos, vel, p.look(), conf, watching, p.armed() && d < range * kp(c, "armedRange"), p.sleeping() && d < range * kp(c, "sleepRange"),
            conf > kp(c, "activityConfidence") ? p.activity() : Activity.TRAVEL);
    }
}
