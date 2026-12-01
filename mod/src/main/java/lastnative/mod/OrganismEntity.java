package lastnative.mod;

import java.util.*;
import lastnative.core.Api.*;
import lastnative.core.Climb;
import lastnative.core.Config;
import lastnative.core.Posture;
import lastnative.creature.Perception;
import lastnative.nav.Acoustics;
import lastnative.nav.Nav;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.chat.Component;
import net.minecraft.network.syncher.EntityDataAccessor;
import net.minecraft.network.syncher.EntityDataSerializers;
import net.minecraft.network.syncher.SynchedEntityData;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.sounds.SoundEvent;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.sounds.SoundSource;
import net.minecraft.util.Mth;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.*;
import net.minecraft.world.entity.ai.attributes.AttributeSupplier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.ai.control.BodyRotationControl;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.*;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.BedPart;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import software.bernie.geckolib.animatable.GeoEntity;
import software.bernie.geckolib.util.GeckoLibUtil;
import software.bernie.geckolib.animatable.instance.AnimatableInstanceCache;
import software.bernie.geckolib.animation.*;
import software.bernie.geckolib.animation.AnimationState;

/** Physical body of the GOAP creature. No vanilla goals: intent -> direct physics motor + server-timed strikes. */
public class OrganismEntity extends PathfinderMob implements GeoEntity {
    public static final int NONE = 0, ATTACK = 1, JUMP_TAKEOFF = 4, JUMP_AIR = 5, JUMP_LAND = 6, RETREAT = 8, SLEEP_L = 9, SLEEP_R = 10, SLEEP_P = 11; // const: animation phase ids
    static final EntityDataAccessor<Byte> MODE = SynchedEntityData.defineId(OrganismEntity.class, EntityDataSerializers.BYTE);
    static final EntityDataAccessor<Byte> PHASE = SynchedEntityData.defineId(OrganismEntity.class, EntityDataSerializers.BYTE);

    /** Defaults for the places that run without a server (dimensions, attributes, client). */
    public static final Config DEF = new Config();
    private final AnimatableInstanceCache cache = GeckoLibUtil.createInstanceCache(this);
    private Mode posture = Mode.WALK;

    // server-only state
    private Overseer ov;
    private BodyActions actions;
    private Intent intent;
    private Percept percept;
    private Vec lastGaze;
    private long lastGazeTick;
    private int idx, stuckTicks, jumpT, airTicks, landT, kinBlock;
    /** Blocks of personal space between Echoes, and ticks of kin contact without progress before it counts as stuck. */
    static final double SEPARATION = 1.2, CHARGE_FREE = 5;
    static final int KIN_STUCK = 20;
    /** blocks per tick an Echo standing still is eased out of another Echo (vanilla entity push is overwritten by setDeltaMovement every tick) */
    static final double STAND_PUSH = .05;
    private boolean stuck;
    private Vec3 lastProgress = Vec3.ZERO;
    private double damage, stride;
    private double stepX = Double.NaN, stepY, stepZ; // position at the last motor tick, for stride distance
    /** Footstep rhythm: blocks travelled per step on ground and on a climb, heavy pitch range, crawl softening. */
    static final double STEP_LEN = 0.7, CLIMB_STEP_LEN = 1.2, CRAWL_VOLUME = .6, HEAVY_PITCH = .7, CRAWL_PITCH = .6, PITCH_SPREAD = .15; // const: footstep feel
    private String attacker;
    private long lastSnd, thingsAt = -999; // const: never-scanned sentinel
    private List<Thing> things = List.of();
    private float stepHeight = -1;
    private int postureTicks, lowTicks, climbTicks, postureFlips, earlyClimbAborts; // hold clocks and jitter counters, read by the probe

    public OrganismEntity(EntityType<? extends PathfinderMob> t, Level l) { super(t, l); }

    public static AttributeSupplier.Builder attributes() {
        Config d = DEF;
        return Mob.createMobAttributes().add(Attributes.MAX_HEALTH, d.health).add(Attributes.ATTACK_DAMAGE, d.damage).add(Attributes.ATTACK_KNOCKBACK, d.attackKnockback)
            .add(Attributes.KNOCKBACK_RESISTANCE, d.knockbackResistance).add(Attributes.MOVEMENT_SPEED, d.baseMoveSpeed).add(Attributes.FOLLOW_RANGE, d.followRange).add(Attributes.STEP_HEIGHT, d.stepHeight);
    }

    @Override protected void defineSynchedData(SynchedEntityData.Builder b) {
        super.defineSynchedData(b);
        b.define(MODE, (byte) Mode.WALK.ordinal()).define(PHASE, (byte) 0);
    }

    public Mode posture() { return posture; }
    /** Ground posture changes since the body spawned (stand, sneak, run, crawl). A healthy creature rarely flips. */
    public int postureFlips() { return postureFlips; }
    /** Climbs left before their commit time (dropped, or handed over mid-climb). Training penalises these. */
    public int earlyClimbAborts() { return earlyClimbAborts; }
    public int phase() { return entityData.get(PHASE); }
    public Intent intent() { return intent; }
    public Percept percept() { return percept; }
    /** Session hands over the next intent; setIntent cancels a strike only when the act or target changes. */
    public void debugIntent(Intent in) {
        if (in == null) return;
        setIntent(in);
    }

    // ---- dimensions ----
    @Override protected EntityDimensions getDefaultDimensions(Pose p) {
        double h = posture == null ? Mode.WALK.height : posture.height;
        return EntityDimensions.scalable((float) DEF.bodyWidth, (float) h).withEyeHeight((float) (h * DEF.eyeHeightRatio));
    }
    @Override public void onSyncedDataUpdated(EntityDataAccessor<?> key) {
        if (MODE.equals(key)) { posture = Mode.values()[entityData.get(MODE)]; refreshDimensions(); }
        super.onSyncedDataUpdated(key);
    }
    private boolean fits(Mode m) {
        double hw = DEF.bodyWidth / 2;
        AABB b = new AABB(getX() - hw, getY(), getZ() - hw, getX() + hw, getY() + m.height, getZ() + hw).deflate(1e-3);
        return level().noCollision(this, b);
    }
    /** Switch posture box. A larger box is only taken when it is clear; otherwise the lower posture stays. */
    private boolean setPosture(Mode m) {
        if (m == posture) return true;
        if (m.height > posture.height && !fits(m)) return false;
        boolean reaction = Posture.standing(posture) && (m == Mode.FREEZE || m == Mode.SIT || m == Mode.SLEEP); // a spotted freeze or rest is not a flip
        if (!m.climb() && !posture.climb() && !reaction) postureFlips++;
        if (posture.climb() && !m.climb() && Climb.committed(true, climbTicks, Climb.commitTicks(ov.c.speed(posture)))) earlyClimbAborts++;
        if (m.climb() && !posture.climb()) climbTicks = 0;
        if (Posture.low(m) && !(Posture.crawl(m) && Posture.crawl(posture))) lowTicks = 0; // entering a low pose starts its hold; crawl variants share one
        posture = m; postureTicks = 0;
        entityData.set(MODE, (byte) m.ordinal());
        refreshDimensions();
        return true;
    }

    // ---- lifecycle ----
    public void bind(Overseer o) { ov = o; actions = new BodyActions(this, o); applyConfig(); setHealth((float) Math.min(o.o.health, getMaxHealth())); }
    public void applyConfig() {
        Config c = ov.c;
        getAttribute(Attributes.MAX_HEALTH).setBaseValue(c.health);
        getAttribute(Attributes.ATTACK_DAMAGE).setBaseValue(c.damage);
        if (getHealth() > c.health) setHealth((float) c.health);
    }
    @Override protected BodyRotationControl createBodyControl() {
        return new BodyRotationControl(this) {
            @Override public void clientTick() { if (level().isClientSide) yBodyRot = getYRot(); }
        };
    }
    @Override public boolean removeWhenFarAway(double d) { return false; }
    @Override public boolean requiresCustomPersistence() { return true; }
    /** Overworld only. */
    @Override public boolean canUsePortal(boolean allowPassengers) { return false; }
    @Override public boolean canBeLeashed() { return false; }
    @Override public boolean startRiding(Entity e, boolean force) { return false; }
    @Override public void setCustomName(Component c) {}
    @Override public boolean isPushable() { return false; }

    // ---- hearing/sound surface ----
    @Override protected void playStepSound(BlockPos p, BlockState s) {}
    @Override protected void playBlockFallSound() {}
    @Override public boolean causeFallDamage(float f, float m, DamageSource s) { return false; }
    @Override protected SoundEvent getAmbientSound() { return null; }
    @Override public void playAmbientSound() {}
    @Override protected SoundEvent getHurtSound(DamageSource s) { return ModSounds.HURT; }
    @Override protected SoundEvent getDeathSound() { return ModSounds.DEATH; }
    @Override public Fallsounds getFallSounds() { return new Fallsounds(ModSounds.LAND, ModSounds.LAND); }
    @Override protected MovementEmission getMovementEmission() { return posture != null && posture.silent ? MovementEmission.NONE : MovementEmission.EVENTS; }
    @Override public boolean dampensVibrations() { return posture != null && posture.silent; }
    @Override public boolean onClimbable() { return posture.climb(); }

    /** Server-authoritative sound emission. level is a source strength (0..1), converted to playback volume here. */
    void emit(SoundEvent ev, double level) {
        if (level <= 0) return;
        Config c = ov.c;
        level().playSound(null, getX(), getY(), getZ(), ev, SoundSource.HOSTILE, volume(c, level), (float) (c.pitchBase + random.nextFloat() * c.pitchSpread));
    }
    private static float volume(Config c, double level) { return (float) Mth.clamp(c.playbackBase + level * c.playbackGain, c.playbackMin, c.playbackMax); }
    private static float stepVolume(Config c, double src, double material, double cap) { return (float) Math.min(cap, src * c.playbackGain * material); }
    /** Footstep of the ground (or the wall when climbing): the block's own step sound, heavy low pitch, quieter when crawling. */
    private void stepSound(Config c, double speedBps) {
        double loud = ov.wv.loudness(getBlockX(), getBlockY() - 1, getBlockZ());
        double src = Acoustics.source(posture, speedBps, loud, c);
        if (src <= 0) return;
        boolean fast = posture == Mode.RUN || posture == Mode.HURRIED_CRAWL || posture == Mode.CLIMB_FAST;
        boolean crawl = posture == Mode.CRAWL || posture == Mode.HURRIED_CRAWL;
        double cap = fast ? c.fastStepVolumeCap : c.stepVolumeCap;
        net.minecraft.world.level.block.SoundType st = stepBlock().getSoundType();
        float pitch = (float) ((crawl ? CRAWL_PITCH : HEAVY_PITCH) + random.nextDouble() * PITCH_SPREAD) * st.getPitch();
        float vol = stepVolume(c, src, st.getVolume() * (crawl ? CRAWL_VOLUME : 1), cap);
        level().playSound(null, getX(), getY(), getZ(), st.getStepSound(), SoundSource.HOSTILE, vol, pitch);
    }
    /** Block under the feet, or the wall beside a climber. */
    private BlockState stepBlock() {
        if (posture.climb()) {
            int[] w = wall();
            if (w[0] != 0 || w[1] != 0) return level().getBlockState(new BlockPos(getBlockX() + w[0], getBlockY(), getBlockZ() + w[1]));
        }
        return level().getBlockState(getOnPos());
    }

    // ---- damage / death ----
    @Override public boolean hurt(DamageSource s, float amt) {
        boolean r = super.hurt(s, amt);
        if (r && !level().isClientSide && ov != null) {
            damage += amt;
            Entity src = s.getEntity();
            attacker = src instanceof ServerPlayer p ? p.getStringUUID() : src != null ? BuiltInRegistries.ENTITY_TYPE.getKey(src.getType()).toString() : null;
            ov.o.lastHurt = ov.o.tick;
            actions.cancel();
        }
        return r;
    }
    @Override public void die(DamageSource s) {
        if (!level().isClientSide && ov != null && ov.owns(this) && ov.o.alive) {
            for (String st : ov.o.inventory)
                ItemStack.parse(level().registryAccess(), BodyActions.parse(st)).ifPresent(i -> spawnAtLocation(i));
            ov.o.inventory.clear();
            ov.onDeath(this, s.getMsgId());
        }
        super.die(s);
    }
    @Override protected void dropAllDeathLoot(ServerLevel l, DamageSource s) {}
    @Override protected void tickDeath() {
        if (++deathTime >= (int) (ov == null ? DEF : ov.c).deathTicks && !level().isClientSide() && !isRemoved()) remove(RemovalReason.KILLED);
    }
    @Override public boolean shouldDropExperience() { return false; }
    @Override public void addAdditionalSaveData(CompoundTag t) {}
    @Override public boolean saveAsPassenger(CompoundTag t) { return false; }

    // ---- server tick + motor ----
    @Override protected void customServerAiStep() {
        Actors all = LastNative.ACTORS;
        if (all == null || !all.has(ov) || !ov.owns(this) || !ov.o.alive || ov.wv == null) { discard(); return; }
        Config c = ov.c;
        long t = ov.o.tick;
        ov.sync(this);
        if (percept == null || damage > 0 || t % (long) c.perceptionInterval == 0 || t % (long) c.brainInterval == 0) {
            List<Sound> snd = ov.takeSounds(lastSnd);
            lastSnd = ov.lastSoundId();
            percept = Perception.sense(t, body(), ov.players, snd, ov.takeChanges(), things((ServerLevel) level()), damage, attacker, ov.wv, ov.o, c);
            damage = 0; attacker = null; // one percept carries each hit
        }
        if (intent == null) return;
        int phase = actions.tick(intent, c);
        motor(c, phase);
    }

    private Body body() {
        return new Body(Overseer.vec(position()), Overseer.vec(getLookAngle()), Overseer.vec(getDeltaMovement()), posture, onGround(), stuck, getHealth(), getMaxHealth());
    }
    private void setIntent(Intent n) {
        if (intent == null || n.act() != intent.act() || !Objects.equals(n.targetPlayer(), intent.targetPlayer())) actions.cancel();
        intent = n; idx = 0;
        if (n.path() == null || n.path().isEmpty()) { stuck = false; stuckTicks = 0; }
    }

    private List<Thing> things(ServerLevel lv) {
        Config c = ov.c;
        if (ov.o.tick - thingsAt < c.thingsInterval) return things;
        thingsAt = ov.o.tick;
        List<Thing> out = new ArrayList<>();
        BlockPos b = blockPosition();
        Vec eye = Overseer.vec(getEyePosition());
        int lights = 0, rad = (int) c.thingScanRadius, down = (int) c.thingScanDown, up = (int) c.thingScanUp, cap = (int) c.thingLimit, lightCap = (int) c.thingLightLimit;
        BlockPos.MutableBlockPos m = new BlockPos.MutableBlockPos();
        for (int x = -rad; x <= rad; x++) for (int z = -rad; z <= rad; z++) {
            m.set(b.getX() + x, b.getY(), b.getZ() + z);
            if (!lv.hasChunkAt(m)) continue;
            for (int y = -down; y <= up && out.size() < cap; y++) {
                m.set(b.getX() + x, b.getY() + y, b.getZ() + z);
                BlockState s = lv.getBlockState(m);
                if (s.isAir()) continue;
                Block k = s.getBlock();
                ThingKind kind = null; String key = null;
                if (k instanceof ChestBlock || k instanceof BarrelBlock) { kind = ThingKind.CONTAINER; key = k instanceof ChestBlock ? "chest" : "barrel"; }
                else if (k instanceof BedBlock && s.getValue(BedBlock.PART) == BedPart.HEAD) { kind = ThingKind.BED; key = "bed"; }
                else if (k instanceof DoorBlock && s.getValue(DoorBlock.HALF) == net.minecraft.world.level.block.state.properties.DoubleBlockHalf.LOWER) { kind = ThingKind.DOOR; key = "door"; }
                else if (s.getLightEmission() >= c.thingLightLevel && lights < lightCap && !(k instanceof LiquidBlock)) { kind = ThingKind.LIGHT; key = "light"; lights++; }
                if (kind != null && ov.wv.clear(eye, Vec.cell(m.getX(), m.getY(), m.getZ()).add(0, .5, 0))) out.add(new Thing(kind, Vec.cell(m.getX(), m.getY(), m.getZ()), key));
            }
        }
        for (ItemEntity ie : lv.getEntitiesOfClass(ItemEntity.class, getBoundingBox().inflate(c.itemScanRadius)))
            if (out.size() < cap) out.add(new Thing(ThingKind.ITEM, Overseer.vec(ie.position()), BuiltInRegistries.ITEM.getKey(ie.getItem().getItem()).getPath()));
        return things = out;
    }

    private boolean finishingClimb() {
        return posture.climb() && !stuck && intent != null && intent.path() != null
            && idx < intent.path().size() && intent.path().get(idx).mode().climb();
    }

    private boolean shortOf(Intent in, Config c) {
        Vec t = in.target();
        if (t == null) return false;
        double flat = Math.hypot(t.x() - getX(), t.z() - getZ());
        return switch (in.act()) {
            case INTERCEPT, FIND_CONCEALMENT -> in.path() != null && !in.path().isEmpty() && flat >= 1.2;
            case HUNT_CLIMB -> flat >= 1.2;
            case BREAK_OBSTRUCTION -> ov.wv.solid(t.bx(), t.by(), t.bz()) && getEyePosition().distanceTo(new Vec3(t.x(), t.y() + .5, t.z())) > c.reach + 1.5;
            default -> false;
        };
    }

    private void motor(Config c, int actPhase) {
        List<Step> path = intent.path() == null ? List.of() : intent.path();
        Vec feet = Overseer.vec(position());
        while (idx < path.size() && Nav.reached(feet, path.get(idx), c)) idx++;
        // running flat out: do not brake on every step, aim at the next one once this one is within a tick's reach
        if (intent.act() == Act.ATTACK)
            while (onGround() && idx + 1 < path.size() && path.get(idx + 1).pos().by() <= path.get(idx).pos().by() && !path.get(idx).mode().climb() && !path.get(idx + 1).mode().climb()
                    && Math.abs(path.get(idx).pos().y() - feet.y()) < c.reachWalkV && Math.abs(path.get(idx + 1).pos().y() - feet.y()) < c.reachWalkV
                    && Math.hypot(path.get(idx).pos().x() - feet.x(), path.get(idx).pos().z() - feet.z()) <= c.speed(path.get(idx).mode()) / 20.0) idx++; // const: ticks per second
        Step tgt = idx < path.size() ? path.get(idx) : null;
        if (posture.climb()) climbTicks++;
        postureTicks++; lowTicks++;
        // a climb run under two blocks high, on solid ground at both ends, is ordinary stepping, not a climb
        boolean stepping = tgt != null && tgt.mode().climb() && !posture.climb() && ordinaryRun(path, idx, feet);
        if (tgt != null && tgt.mode().climb() && !stepping && !actions.hold && !Climb.committed(posture.climb(), climbTicks, Climb.commitTicks(c.speed(posture)))) {
            Vec to = tgt.pos();
            int cells = tgt.mode().cells();
            if (!Nav.climbContact(ov.wv, getBlockX(), getBlockY(), getBlockZ(), cells)
                    || !Nav.climbContact(ov.wv, to.bx(), to.by(), to.bz(), cells)) {
                intent = new Intent(Act.WAIT, feet, List.of(), Mode.WALK, null, List.of(), null, null, "climb lost");
                stuck = true; // the planner sees this and replans
                percept = null;
                setPosture(Mode.WALK);
                setNoGravity(false);
                setDeltaMovement(0, -c.gravity, 0);
                return;
            }
        }
        Mode want = tgt != null ? tgt.mode() : intent.mode() != null ? intent.mode() : posture;
        if (tgt == null && want.climb()) want = want.silent ? Mode.SNEAK : Mode.WALK;
        if (stepping) want = Mode.WALK;
        // stand and crawl changes are held (Posture); a low gap, a hit, a strike or a step up overrides the hold
        boolean lowGap = !Nav.fits(ov.wv, getBlockX(), getBlockY(), getBlockZ(), posture.cells())
            || tgt != null && !Nav.fits(ov.wv, tgt.pos().bx(), tgt.pos().by(), tgt.pos().bz(), posture.cells());
        boolean override = hurtTime > 0 || tgt != null && !want.climb() && want.height > posture.height && tgt.pos().by() > feet.by(); // hit, or a step up that may only stand the body up; a strike does not break the hold
        boolean climbCommitted = Climb.committed(posture.climb(), climbTicks, Climb.commitTicks(c.speed(posture)));
        Mode take = Posture.next(posture, want, postureTicks, lowTicks, lowGap, want.height <= posture.height || fits(want), override, climbCommitted);
        setPosture(take);
        boolean hold = actions.hold || posture == Mode.SIT || posture == Mode.SLEEP || posture == Mode.FREEZE;
        double sp = hold ? 0 : c.speed(posture) / 20.0; // const: ticks per second
        Vec3 p = position(), d = getDeltaMovement();
        double vx = d.x, vy = d.y, vz = d.z;
        double tx = tgt != null ? tgt.pos().x() : p.x, ty = tgt != null ? tgt.pos().y() : p.y, tz = tgt != null ? tgt.pos().z() : p.z;
        double hx = tx - p.x, hz = tz - p.z, hd = Math.hypot(hx, hz);
        boolean climbing = posture.climb();
        float sh = (float) (posture.silent ? c.stepHeightSilent : c.stepHeight);
        if (sh != stepHeight) { getAttribute(Attributes.STEP_HEIGHT).setBaseValue(sh); stepHeight = sh; }
        setNoGravity(climbing);
        if (hurtTime <= c.hurtStaggerTicks) {
            if (tgt == null || sp == 0 || hd < 1e-6) { vx = 0; vz = 0; }
            else { double s = Math.min(sp, hd); vx = hx / hd * s; vz = hz / hd * s; }
        }
        // keep apart from other Echoes: push off and slip past on opposite sides; never in the last blocks of a charge (Arena: a flat push cost 36% of strikes)
        boolean closing = intent.act() == Act.ATTACK && intent.target() != null && Math.hypot(intent.target().x() - p.x, intent.target().z() - p.z) < CHARGE_FREE;
        if (!climbing && !closing) { // also standing still: two bodies that reached the same spot ease apart (STAND_PUSH), they never stand inside each other
            double px = 0, pz = 0;
            for (OrganismEntity o : level().getEntitiesOfClass(OrganismEntity.class, getBoundingBox().inflate(SEPARATION), e -> e != this)) {
                double dx = p.x - o.getX(), dz = p.z - o.getZ(), dd = Math.max(1e-3, Math.hypot(dx, dz)), w = Math.max(0, SEPARATION - dd) / SEPARATION;
                double side = getId() < o.getId() ? .5 : -.5;
                px += (dx - side * dz) / dd * w; pz += (dz + side * dx) / dd * w;
            }
            double push = sp > 0 ? sp * .6 : STAND_PUSH;
            if (px != 0 || pz != 0) { vx += px * push; vz += pz * push; if (sp > 0) kinBlock++; } else kinBlock = 0;
        }
        int actionPhase = actPhase;
        if (climbing) {
            vy = tgt == null || sp == 0 ? 0 : Mth.clamp(ty - p.y, -sp, sp);
            fallDistance = 0;
            int[] w = wall();
            if (tgt != null && !ov.wv.solid(tgt.pos().bx(), tgt.pos().by() - 1, tgt.pos().bz())) {
                vx += w[0] * c.wallPush; vz += w[1] * c.wallPush;
            }
            if (w[0] != 0 || w[1] != 0) face(w[0], w[1], (float) c.faceTurnRate);
        } else {
            if (isInWater()) vy = vy * c.waterDrag + (ty > p.y + c.waterRiseThreshold ? c.waterRise : -c.waterSink);
            else vy = (vy - c.gravity) * c.airDrag;
            if (onGround() && tgt != null && sp > 0 && !posture.silent && ty > p.y + c.jumpMinRise && ty <= p.y + c.jumpMaxRise && (hd < c.jumpApproach || horizontalCollision) && hurtTime <= c.hurtStaggerTicks) {
                vy = c.jumpVelocity; jumpT = (int) c.jumpTakeoffTicks;
                emit(ModSounds.JUMP, c.jumpNoise);
            }
        }
        setDeltaMovement(vx, vy, vz);
        if (!climbing && (Math.abs(vx) > 1e-4 || Math.abs(vz) > 1e-4)) face(vx, vz, (float) c.walkTurnRate);
        lookStep(c);
        // progress / stuck
        if (tgt != null && sp > 0) {
            // hopping in place is not progress
            double across = Math.hypot(p.x - lastProgress.x, p.z - lastProgress.z), up = Math.abs(p.y - lastProgress.y);
            if (across * across + (climbing ? up * up : 0) > c.stuckProgress) { lastProgress = position(); stuckTicks = 0; stuck = false; }
            else if (++stuckTicks > c.stuckTicksLimit) stuck = true;
        } else { stuckTicks = 0; lastProgress = position(); }
        if (kinBlock > KIN_STUCK && stuckTicks > 0) stuck = true; // penalty: kin in the way and no progress -> the planner replans and bans that spot
        // walked to the end of its path (or given none) yet short of where the step needs it: a move or a climb not at its target (Nav gave a partial
        // route), a break with the block out of reach. The step cannot finish; it fails like a stuck body (= Arena Echo.shortOf)
        if (tgt == null && !hold && shortOf(intent, c)) stuck = true;
        // phases
        airTicks = onGround() ? 0 : airTicks + 1;
        if (landT > 0) landT--;
        int ph = actionPhase != NONE ? actionPhase : jumpT > 0 && !onGround() ? JUMP_TAKEOFF : airTicks > c.airTicksForAirClip && !climbing ? JUMP_AIR : landT > 0 && onGround() ? JUMP_LAND
            : posture == Mode.SLEEP ? SLEEP_L + Math.floorMod(ov.o.id.hashCode() + (int) (ov.o.tick / 24000), 3) // const: three sleep variants, ticks per day
            : intent.act() == Act.RETREAT && sp > 0 ? RETREAT : NONE;
        if (jumpT > 0) jumpT--;
        if (phase() != ph) entityData.set(PHASE, (byte) ph);
        // contacts: stride sounds from real travel toward a target (own position sample; shoves while idle make no steps)
        double moved = Double.isNaN(stepX) ? 0 : Math.sqrt(Math.pow(getX() - stepX, 2) + Math.pow(getZ() - stepZ, 2) + (climbing ? Math.pow(getY() - stepY, 2) : 0));
        stepX = getX(); stepY = getY(); stepZ = getZ();
        if ((onGround() || climbing) && moved > 1e-3 && (tgt != null || climbing)) {
            stride += moved;
            double len = climbing ? CLIMB_STEP_LEN : STEP_LEN;
            if (stride >= len) { stride = 0; stepSound(c, moved * 20); }
        }
        if (posture.silent) stride = 0;
    }

    /** The run of climb-mode steps starting at path[from] (the caller checks path[from] is a climb) is ordinary stepping under Climb rules. */
    private boolean ordinaryRun(List<Step> path, int from, Vec feet) {
        int top = Integer.MIN_VALUE, j = from;
        for (; j < path.size() && path.get(j).mode().climb(); j++) top = Math.max(top, path.get(j).pos().by());
        Step first = path.get(from), end = path.get(j - 1);
        return Climb.ordinary(top - feet.by(), ov.wv.solid(first.pos().bx(), first.pos().by() - 1, first.pos().bz()),
            ov.wv.solid(end.pos().bx(), end.pos().by() - 1, end.pos().bz()));
    }

    /** Vertical wall direction (dx,dz) beside the climbing body, or zeros. */
    private int[] wall() {
        int[][] ds = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
        for (int[] q : ds) if (ov.wv.solid(getBlockX() + q[0], getBlockY(), getBlockZ() + q[1])
                || ov.wv.solid(getBlockX() + q[0], getBlockY() + 1, getBlockZ() + q[1])) return q;
        return new int[]{0, 0};
    }

    @Override public void travel(Vec3 in) {
        if (level().isClientSide || isDeadOrDying() || ov == null) { super.travel(in); return; }
        Vec3 d = getDeltaMovement();
        boolean was = onGround();
        double v = d.y;
        move(MoverType.SELF, d);
        if (!was && onGround() && v < -ov.c.landSpeedThreshold && !posture.climb() && airTicks > 2) {
            landT = Math.min(5, (int) ov.c.landTicks); // landing clip recovers in 0.22 seconds
            emit(ModSounds.LAND, ov.c.landNoise * Mth.clamp(-v, ov.c.landSpeedMin, ov.c.landSpeedMax) * ov.wv.loudness(getBlockX(), getBlockY() - 1, getBlockZ()));
        }
    }

    private void face(double dx, double dz, float maxStep) {
        float want = (float) (Mth.atan2(dz, dx) * Mth.RAD_TO_DEG) - 90f;
        setYRot(Mth.approachDegrees(getYRot(), want, maxStep));
        yBodyRot = getYRot();
    }
    private void lookStep(Config c) {
        float hw = getYRot();
        float pitch = 0;
        float turnRate = (float) c.headTurnRate;
        Vec la = intent.lookAt();
        if (percept != null && intent.targetPlayer() != null) {
            for (Seen seen : percept.seen()) {
                if (!seen.player().equals(intent.targetPlayer())) continue;
                ServerPlayer player = ov.player(seen.player());
                if (player != null && (posture == Mode.FREEZE || seen.pos().equals(la)) && hasLineOfSight(player)) {
                    la = Overseer.vec(player.getEyePosition());
                }
                break;
            }
        }
        if (la != null && la.equals(Overseer.vec(position()))) la = null;
        if (la != null) {
            lastGaze = la;
            lastGazeTick = ov.o.tick;
        } else if (ov.o.tick - lastGazeTick <= c.perceptionInterval) {
            la = lastGaze;
        }
        if (la != null) {
            Vec3 e = getEyePosition();
            double dx = la.x() - e.x, dy = la.y() - e.y, dz = la.z() - e.z;
            hw = (float) (Mth.atan2(dz, dx) * Mth.RAD_TO_DEG) - 90f;
            pitch = (float) -(Mth.atan2(dy, Math.hypot(dx, dz)) * Mth.RAD_TO_DEG);
            if (posture == Mode.FREEZE && Math.abs(Mth.wrapDegrees(hw - getYRot())) > c.modelHeadYawLimit) face(dx, dz, turnRate);
        } else if (posture == Mode.FREEZE) {
            hw += (float) (Mth.sin(ov.o.tick * Mth.TWO_PI / 80f) * Math.min(c.headYawLimit, c.modelHeadYawLimit)); // const: four-second scan cycle
        }
        // aim behind the body: clamping flips the head from one side to the other, so it looks straight ahead instead
        float rel = Mth.wrapDegrees(hw - getYRot());
        hw = getYRot() + (Math.abs(rel) > c.headYawLimit ? 0 : rel);
        yHeadRot = Mth.approachDegrees(yHeadRot, hw, turnRate);
        setXRot(Mth.approachDegrees(getXRot(), Mth.clamp(pitch, -(float) c.headPitchLimit, (float) c.headPitchLimit), turnRate));
    }
    void hop() { jumpFromGround(); }
    void faceTarget(Vec3 t) { face(t.x - getX(), t.z - getZ(), (float) ov.c.faceTurnRate); }

    // ---- animation (clips driven by synched data + actual velocity) ----
    @Override public AnimatableInstanceCache getAnimatableInstanceCache() { return cache; }
    @Override public void registerControllers(AnimatableManager.ControllerRegistrar r) { r.add(new AnimationController<>(this, "main", (int) DEF.transitionTicks, this::anim)); }

    private double speedBps() {
        double dx = getX() - xo, dz = getZ() - zo, dy = posture.climb() ? getY() - yo : 0;
        return Math.sqrt(dx * dx + dz * dz + dy * dy) * 20;
    }
    private PlayState anim(AnimationState<OrganismEntity> s) {
        double v = speedBps();
        Config c = DEF;
        boolean moving = v > c.animMovingSpeed, once = false;
        String clip;
        double ref = 0;
        if (isDeadOrDying()) { clip = "death"; once = true; }
        else {
            int ph = phase();
            if (ph == ATTACK) { clip = "attack"; once = true; }
            else if (ph == JUMP_TAKEOFF) { clip = "jump_takeoff"; once = true; }
            else if (ph == JUMP_AIR) clip = "jump_air";
            else if (ph == JUMP_LAND) { clip = "jump_land"; once = true; }
            else if (hurtTime > c.recoilTicks && !Posture.low(posture)) { clip = "hurt"; once = true; } // a low pose is held: no hit clip breaks it
            else if (ph == RETREAT) { clip = "retreat"; ref = c.locoRefSpeed.get(clip); }
            else if (ph >= SLEEP_L) clip = ph == SLEEP_L ? "sleep_side_left" : ph == SLEEP_R ? "sleep_side_right" : "sleep_prone";
            else switch (posture) {
                case FREEZE -> clip = "freeze";
                case SIT -> clip = "sit";
                case SLEEP -> clip = "sleep_side_left";
                case CRAWL, HURRIED_CRAWL -> { clip = "crawl"; ref = c.locoRefSpeed.get(clip); }
                case SNEAK -> { clip = moving ? "stalk" : "crouch"; ref = c.locoRefSpeed.get("stalk"); }
                case CLIMB_SLOW -> { clip = "climb"; ref = c.locoRefSpeed.get(clip); }
                case CLIMB_FAST -> { clip = "climb_fast"; ref = c.locoRefSpeed.get(clip); }
                case RUN -> { clip = moving ? "run" : "idle"; ref = c.locoRefSpeed.get("run"); }
                default -> { clip = moving ? "walk" : "idle"; ref = c.locoRefSpeed.get("walk"); }
            }
        }
        s.getController().transitionLength(clip.startsWith("jump_") ? 0 : (int) c.transitionTicks);
        boolean loco = ref > 0 && (moving || posture.climb() || posture == Mode.CRAWL);
        s.getController().setAnimationSpeed(loco ? Mth.clamp(v / ref, posture.climb() || posture == Mode.CRAWL ? 0 : c.animSpeedMin, c.animSpeedMax) : 1);
        String n = "animation.echo_weaver." + clip;
        if (clip.equals("jump_air")) return s.setAndContinue(RawAnimation.begin().thenPlayAndHold(n));
        return s.setAndContinue(once ? RawAnimation.begin().thenPlay(n) : RawAnimation.begin().thenLoop(n));
    }
}
