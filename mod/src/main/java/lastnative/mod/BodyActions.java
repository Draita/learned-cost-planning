package lastnative.mod;

import lastnative.core.Api.*;
import lastnative.core.Config;
import net.minecraft.nbt.TagParser;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.phys.Vec3;

/** Server-timed strike for the GOAP creature: windup, then validated impact. Interruption leaves no phantom effect. */
final class BodyActions {
    private final OrganismEntity e;
    private final Overseer ov;
    boolean hold;
    private Act last;
    private int windup, recover;

    BodyActions(OrganismEntity e, Overseer ov) { this.e = e; this.ov = ov; }

    void cancel() { windup = recover = 0; }

    /** Returns the animation phase of the running action (OrganismEntity.NONE if none). Sets hold when the body must stand still. */
    int tick(Intent in, Config c) {
        hold = false;
        if (last != in.act()) { if (last != null) cancel(); last = in.act(); }
        return in.act() == Act.ATTACK ? attack(in, c) : OrganismEntity.NONE;
    }

    private int attack(Intent in, Config c) {
        ServerPlayer t = ov.player(in.targetPlayer());
        if (windup > 0) {
            hold = true;
            if (t != null) e.faceTarget(t.position());
            if (--windup == 0) impact(t, c);
            return OrganismEntity.ATTACK;
        }
        if (recover > 0) { recover--; hold = true; return OrganismEntity.ATTACK; }
        if (t == null || !t.isAlive() || e.distanceTo(t) > c.reach * c.attackStartFraction || !e.hasLineOfSight(t)) return OrganismEntity.NONE;
        windup = Math.max(1, (int) c.attackWindup);
        hold = true;
        return OrganismEntity.ATTACK;
    }

    private void impact(ServerPlayer t, Config c) {
        boolean near = t != null && t.isAlive() && e.distanceTo(t) <= c.reach + c.hitReachSlack && e.hasLineOfSight(t);
        if (near && !ov.actors.peaceful()) e.doHurtTarget(t);
        recover = (int) c.attackRecovery;
        e.emit(ModSounds.ATTACK, c.attackNoise);
    }

    static net.minecraft.nbt.Tag parse(String s) {
        try { return TagParser.parseTag(s); } catch (Exception ex) { return new net.minecraft.nbt.CompoundTag(); }
    }
}
