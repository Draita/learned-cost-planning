package goapmod.mixin;

import goapmod.GoapMod;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.LivingEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Replaces ServerLivingEntityEvents.AFTER_DAMAGE (absent before fabric-api 0.105). Taken = health+absorption lost, as AFTER_DAMAGE reported. */
@Mixin(LivingEntity.class)
abstract class LivingEntityMixin {
    @Unique private float echo$before;

    @Inject(method = "actuallyHurt", at = @At("HEAD"))
    private void echo$head(DamageSource s, float a, CallbackInfo ci) { var e = (LivingEntity) (Object) this; echo$before = e.getHealth() + e.getAbsorptionAmount(); }

    @Inject(method = "actuallyHurt", at = @At("TAIL"))
    private void echo$tail(DamageSource s, float a, CallbackInfo ci) {
        var e = (LivingEntity) (Object) this;
        if (!e.level().isClientSide) GoapMod.damaged(e, s, echo$before - (e.getHealth() + e.getAbsorptionAmount()));
    }
}
