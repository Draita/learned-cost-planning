package lastnative.mod;

import net.minecraft.core.particles.ItemParticleOption;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.projectile.ThrowableItemProjectile;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.EntityHitResult;
import net.minecraft.world.phys.HitResult;

/** Thrown cobble. Damage is credited to the owner (the organism) via the thrown damage source. */
public class RockEntity extends ThrowableItemProjectile {
    public float damage = 2f;
    public double gravity = 0.05;

    public RockEntity(EntityType<? extends RockEntity> t, Level l) { super(t, l); }
    public RockEntity(Level l, LivingEntity owner) { super(LastNative.ROCK, owner, l); }

    @Override protected Item getDefaultItem() { return Items.COBBLESTONE; }
    @Override protected double getDefaultGravity() { return gravity; }
    @Override protected boolean canHitEntity(Entity o) { return !(o instanceof OrganismEntity) && o != getOwner() && super.canHitEntity(o); }

    @Override protected void onHitEntity(EntityHitResult r) {
        super.onHitEntity(r);
        r.getEntity().hurt(damageSources().thrown(this, getOwner()), damage);
    }

    @Override protected void onHit(HitResult r) {
        super.onHit(r);
        if (!level().isClientSide) { level().broadcastEntityEvent(this, (byte) 3); discard(); }
    }

    @Override public void handleEntityEvent(byte id) {
        if (id == 3) for (int i = 0; i < 8; i++) level().addParticle(new ItemParticleOption(ParticleTypes.ITEM, getItem()), getX(), getY(), getZ(), 0, 0, 0);
    }
}
