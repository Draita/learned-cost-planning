package lastnative.mod;

import lastnative.core.Api.*;
import lastnative.core.Config;
import net.minecraft.core.BlockPos;
import net.minecraft.nbt.TagParser;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.GameRules;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.sounds.SoundSource;
import net.minecraft.world.phys.Vec3;

/** Server-timed strike for the GOAP creature: windup, then validated impact. Interruption leaves no phantom effect. */
final class BodyActions {
    private final OrganismEntity e;
    private final Overseer ov;
    boolean hold;
    private Act last;
    private int windup, recover;
    private BlockPos brk;   // block being cracked (BREAK_OBSTRUCTION)
    private double brkProg;
    private int placed, placeCd; // HUNT_CLIMB: blocks placed, ticks since last

    BodyActions(OrganismEntity e, Overseer ov) { this.e = e; this.ov = ov; }

    void cancel() {
        windup = recover = 0;
        clearCracks();
        placed = 0; placeCd = 0;
    }

    private void clearCracks() {
        if (brk != null && e.level() instanceof ServerLevel l) l.destroyBlockProgress(e.getId(), brk, -1);
        brk = null; brkProg = 0;
    }

    /** Returns the animation phase of the running action (OrganismEntity.NONE if none). Sets hold when the body must stand still. */
    int tick(Intent in, Config c) {
        hold = false;
        if (last != in.act()) { if (last != null) cancel(); last = in.act(); }
        return in.act() == Act.ATTACK ? attack(in, c) : in.act() == Act.HUNT_ROCK ? throwRock(in, c)
            : in.act() == Act.BREAK_OBSTRUCTION ? breakBlock(in, c) : in.act() == Act.HUNT_CLIMB ? climb(in, c) : OrganismEntity.NONE;
    }

    /** BREAK_OBSTRUCTION: walk the path, then stand, face the block and crack it at echoBreakRate; gamerule mobGriefing gates the actual break. */
    private int breakBlock(Intent in, Config c) {
        if (in.target() == null || !(e.level() instanceof ServerLevel l)) return OrganismEntity.NONE;
        BlockPos p = BlockPos.containing(in.target().x(), in.target().y(), in.target().z());
        if (brk != null && !brk.equals(p)) clearCracks();
        var st = l.getBlockState(p);
        if (st.isAir() || st.getDestroySpeed(l, p) < 0) { clearCracks(); return OrganismEntity.NONE; }
        Vec3 mid = new Vec3(in.target().x(), in.target().y() + .5, in.target().z());
        if (e.getEyePosition().distanceTo(mid) > c.reach + 1.5) return OrganismEntity.NONE; // still walking
        hold = true;
        e.faceTarget(mid);
        double sec = ov.wv.breakSeconds(p.getX(), p.getY(), p.getZ());
        if (sec < 0) { clearCracks(); return OrganismEntity.NONE; }
        brk = p;
        double need = Math.max(1, sec / Math.max(1e-6, c.echoBreakRate) * 20);
        brkProg++;
        l.destroyBlockProgress(e.getId(), p, Math.min(9, (int) (brkProg / need * 10)));
        if (brkProg >= need) {
            if (l.getGameRules().getBoolean(GameRules.RULE_MOBGRIEFING)) l.destroyBlock(p, true, e);
            clearCracks();
        }
        return OrganismEntity.ATTACK;
    }

    /** HUNT_CLIMB: walk to the column beside the pillar, then jump and place cobblestone underfoot up to climbMax blocks, until the feet reach target.y. */
    private int climb(Intent in, Config c) {
        if (in.target() == null || !(e.level() instanceof ServerLevel l)) return OrganismEntity.NONE;
        placeCd++;
        Vec t = in.target();
        if (Math.hypot(t.x() - e.getX(), t.z() - e.getZ()) > 1.2) return OrganismEntity.NONE; // still walking (a path ends about a block short)
        if (e.getY() >= t.y() - 0.5) return OrganismEntity.NONE;
        hold = true;
        boolean grief = l.getGameRules().getBoolean(GameRules.RULE_MOBGRIEFING);
        double nx = e.getX() + Math.max(-.1, Math.min(.1, t.x() - e.getX())), nz = e.getZ() + Math.max(-.1, Math.min(.1, t.z() - e.getZ()));
        e.setPos(nx, e.getY(), nz);
        if (e.onGround()) { if (grief && placed < (int) c.climbMax) e.hop(); return OrganismEntity.NONE; }
        BlockPos b = new BlockPos((int) Math.floor(e.getX()), (int) Math.floor(e.getY()) - 1, (int) Math.floor(e.getZ()));
        if (grief && placed < (int) c.climbMax && placeCd >= 4 && l.getBlockState(b).isAir() && e.getY() >= b.getY() + 1) {
            l.setBlock(b, Blocks.COBBLESTONE.defaultBlockState(), 3);
            placed++; placeCd = 0;
        }
        return OrganismEntity.NONE;
    }

    private int throwRock(Intent in, Config c) {
        ServerPlayer t = ov.player(in.targetPlayer());
        if (windup > 0) {
            hold = true;
            if (t != null) e.faceTarget(t.position());
            if (--windup == 0) { if (t != null && t.isAlive() && e.hasLineOfSight(t) && !ov.actors.peaceful()) launch(t, c); recover = (int) c.rockRecovery; }
        } else if (recover > 0) { recover--; hold = true; }
        else if (t != null && t.isAlive()) { windup = Math.max(1, (int) c.rockWindup); hold = true; }
        return OrganismEntity.NONE;
    }

    private void launch(ServerPlayer t, Config c) {
        Vec3 eye = e.getEyePosition();
        Vec3 aim = new Vec3(t.getX(), t.getY() + t.getBbHeight() * 0.7, t.getZ());
        double flight = Math.max(1, eye.distanceTo(aim) / c.rockSpeed);
        aim = aim.add(t.getDeltaMovement().scale(flight)).add(0, 0.5 * c.rockGravity * flight * flight, 0);
        Vec3 v = aim.subtract(eye).normalize().scale(c.rockSpeed);
        var r = e.getRandom();
        v = v.yRot((float) Math.toRadians(r.nextGaussian() * c.rockNoise)).xRot((float) Math.toRadians(r.nextGaussian() * c.rockNoise));
        RockEntity rock = new RockEntity(e.level(), e);
        rock.damage = (float) c.rockDamage;
        rock.gravity = c.rockGravity;
        rock.setPos(eye.x, eye.y - 0.1, eye.z);
        rock.setDeltaMovement(v);
        e.level().addFreshEntity(rock);
        e.level().playSound(null, e.blockPosition(), SoundEvents.SNOWBALL_THROW, SoundSource.HOSTILE, 1f, 0.5f);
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
