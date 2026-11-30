package lastnative.creature;

import lastnative.core.Api;
import lastnative.core.Api.Drive;
import lastnative.core.Config;
import lastnative.core.Organism;
import static lastnative.core.Api.clamp;
import static lastnative.creature.Cfg.*;

/** Continuous drive dynamics. Drive values live in Organism.drives (0..1). */
public final class Drives {
    private Drives() {}

    /** Per-update inputs, all derived from the percept and memory. dmg = damage fraction of max health this update. */
    public record In(double dt, double hp, boolean seen, double prox, double watch, double startle, boolean armed, double dmg, double conf,
                     double novelty, double beliefConf, boolean episode, double familiar, double hurtMemory, double trap, boolean hasBuild) {}

    static void ease(Organism o, Drive k, double target, double rate) { o.d(k, o.d(k) + (clamp(target) - o.d(k)) * Math.min(1, rate)); }

    public static void update(Organism o, Config c, In i) {
        double dt = i.dt, seen = i.seen ? 1 : 0;
        double inj = clamp((kd(c, "injuryStart") - i.hp) / kd(c, "injuryRange"));
        double pain = Math.max(o.d(Drive.PAIN) * Math.exp(-dt / kd(c, "painDecaySeconds")), clamp(i.dmg * kd(c, "painGain")));
        o.d(Drive.PAIN, pain);
        double st = o.d(Drive.STRESS) + c.stressGain * (dt * (kd(c, "stressProx") * i.prox + kd(c, "stressWatch") * i.watch * seen + kd(c, "stressConfine") * i.conf + kd(c, "stressInjury") * inj)
            + kd(c, "stressStartle") * i.startle * c.threatSensitivity + clamp(i.dmg * kd(c, "stressDamage")) * kd(c, "stressDamageShare"))
            + dt * (-c.stressDecay * (i.seen ? kd(c, "stressDecaySeen") : kd(c, "stressDecayUnseen")));
        o.d(Drive.STRESS, st);
        double s = o.d(Drive.STRESS);
        o.d(Drive.INJURY_FEAR, clamp(inj + kd(c, "injuryMemoryGain") * i.hurtMemory));
        double fear = o.d(Drive.INJURY_FEAR), ws = kd(c, "weightScale");
        o.d(Drive.SELF_PRESERVATION, clamp(c.selfPreservation / ws * (kd(c, "selfBase") + fear + kd(c, "selfStress") * s)));
        double r = Math.min(1, dt * kd(c, "easeRate"));
        ease(o, Drive.CURIOSITY, c.curiosity / ws * (1 - kd(c, "curiosityFear") * fear) * (1 - kd(c, "curiosityStress") * s) * (1 - kd(c, "curiositySuspicion") * o.d(Drive.SUSPICION)), r);
        double ob = kd(c, "objectBase");
        ease(o, Drive.OBJECT_INTEREST, c.objectInterest / ws * (ob + (1 - ob) * i.novelty) * (1 - kd(c, "objectStress") * s) * (1 - kd(c, "objectFear") * fear), r);
        double eb = kd(c, "exposureBase");
        ease(o, Drive.EXPOSURE_AVERSION, c.exposureAversion / ws * (eb + (1 - eb) * i.watch) + kd(c, "exposureStress") * s + kd(c, "exposureFear") * fear, r);
        ease(o, Drive.PERSONAL_SPACE, c.personalSpace / ws * (1 + s + fear), r);
        ease(o, Drive.SUSPICION, c.suspicion / ws * (kd(c, "suspicionBase") + i.trap + (i.armed ? kd(c, "suspicionArmed") : 0)), r * kd(c, "suspicionRate"));
        ease(o, Drive.CONFINEMENT_FEAR, c.confinementAversion / ws * (i.conf + kd(c, "confineTrap") * i.trap + kd(c, "confineBase")), r);
        ease(o, Drive.FAMILIARITY, i.familiar, r * kd(c, "familiarityRate"));
        ease(o, Drive.PREDICTABILITY, i.beliefConf, r);
        ease(o, Drive.IMITATION, i.hasBuild ? c.imitation * (1 - s) : 0, r * kd(c, "imitationRate"));
        ease(o, Drive.RECOVERY, (1 - i.hp) * kd(c, "recoveryGain") * (1 - kd(c, "recoveryStress") * s), r);
        if (i.episode) ease(o, Drive.AGGRESSION, 1, Math.min(1, dt * kd(c, "aggressionRise")));
        else o.d(Drive.AGGRESSION, o.d(Drive.AGGRESSION) - c.aggressionDecay * dt);
    }

    /** Dynamic personal radius in blocks, never beyond observeMax. */
    public static double radius(Organism o, Config c, double hp, double approach, boolean armed, double pursuitSec, double conf, double hurtMemory) {
        double r = c.personalRadius * c.personalSpace * (1 + kd(c, "radiusArmed") * (armed ? 1 : 0) + kd(c, "radiusApproach") * clamp(approach / kd(c, "approachScale"))
            + kd(c, "radiusStress") * o.d(Drive.STRESS) + kd(c, "radiusInjury") * (1 - hp)
            + kd(c, "radiusConfine") * conf + kd(c, "radiusPursuit") * clamp(pursuitSec / kd(c, "pursuitScale")) + kd(c, "radiusHurt") * hurtMemory);
        return Api.clamp(r, kd(c, "radiusMin"), c.observeMax);
    }
}
