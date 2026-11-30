package lastnative.mod;

import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.object.builder.v1.entity.FabricDefaultAttributeRegistry;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerEntityEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.fabricmc.fabric.api.event.player.AttackEntityCallback;
import net.fabricmc.fabric.api.event.player.PlayerBlockBreakEvents;
import net.fabricmc.fabric.api.event.player.UseBlockCallback;
import net.minecraft.core.Registry;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.MobCategory;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class LastNative implements ModInitializer {
    public static final String ID = "last_native";
    public static final Logger LOG = LoggerFactory.getLogger(ID);
    /** Not saved: identity lives in OrganismData, so chunk saves can never duplicate the organism. */
    public static final EntityType<OrganismEntity> ORGANISM = Registry.register(BuiltInRegistries.ENTITY_TYPE, id("organism"),
        EntityType.Builder.of(OrganismEntity::new, MobCategory.MISC).sized((float) OrganismEntity.DEF.bodyWidth, (float) OrganismEntity.DEF.entityHeight).noSave().clientTrackingRange((int) OrganismEntity.DEF.trackingRange).updateInterval(1).build("organism"));
    public static final EntityType<RockEntity> ROCK = Registry.register(BuiltInRegistries.ENTITY_TYPE, id("rock"),
        EntityType.Builder.<RockEntity>of(RockEntity::new, MobCategory.MISC).sized(.25f, .25f).noSave().clientTrackingRange(4).updateInterval(10).build("rock"));
    /** Main-thread only; null while no server runs. */
    public static volatile Actors ACTORS;

    public static ResourceLocation id(String p) { return ResourceLocation.fromNamespaceAndPath(ID, p); }

    @Override public void onInitialize() {
        ModSounds.init();
        FabricDefaultAttributeRegistry.register(ORGANISM, OrganismEntity.attributes());
        ServerLifecycleEvents.SERVER_STARTED.register(s -> ACTORS = new Actors(s));
        ServerLifecycleEvents.SERVER_STOPPING.register(s -> { if (ACTORS != null) ACTORS.shutdown(); });
        ServerLifecycleEvents.SERVER_STOPPED.register(s -> ACTORS = null);
        ServerTickEvents.END_SERVER_TICK.register(s -> { if (ACTORS != null) ACTORS.tick(); });
        ServerEntityEvents.ENTITY_UNLOAD.register((e, l) -> { if (ACTORS != null) ACTORS.onUnload(e); });
        PlayerBlockBreakEvents.AFTER.register((l, p, pos, st, be) -> { if (ACTORS != null && p instanceof ServerPlayer sp) ACTORS.onBreak(sp, pos, st); });
        UseBlockCallback.EVENT.register((p, l, hand, hit) -> {
            if (ACTORS != null && p instanceof ServerPlayer sp) ACTORS.onUse(sp, new Overseer.InteractionHandRef(hand), hit);
            return InteractionResult.PASS;
        });
        AttackEntityCallback.EVENT.register((p, l, hand, e, hit) -> {
            if (ACTORS != null && p instanceof ServerPlayer sp) ACTORS.onAttack(sp);
            return InteractionResult.PASS;
        });
    }
}
