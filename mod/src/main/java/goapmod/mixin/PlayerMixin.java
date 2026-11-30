package goapmod.mixin;

import goapmod.GoapMod;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.player.Player;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Player.actuallyHurt re-implements LivingEntity's and never calls super, so hits on players are only seen here. */
@Mixin(Player.class)
abstract class PlayerMixin {
    @Unique private float echo$before;

    @Inject(method = "actuallyHurt", at = @At("HEAD"))
    private void echo$head(DamageSource s, float a, CallbackInfo ci) { var e = (Player) (Object) this; echo$before = e.getHealth() + e.getAbsorptionAmount(); }

    @Inject(method = "actuallyHurt", at = @At("TAIL"))
    private void echo$tail(DamageSource s, float a, CallbackInfo ci) {
        var e = (Player) (Object) this;
        if (!e.level().isClientSide) GoapMod.damaged(e, s, echo$before - (e.getHealth() + e.getAbsorptionAmount()));
    }
}
