package lastnative.client;

import lastnative.mod.LastNative;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.api.EnvType;
import net.fabricmc.api.Environment;
import net.fabricmc.fabric.api.client.rendering.v1.EntityRendererRegistry;

@Environment(EnvType.CLIENT)
public class LastNativeClient implements ClientModInitializer {
    @Override public void onInitializeClient() {
        EntityRendererRegistry.register(LastNative.ORGANISM, AlienRenderer::new);
        EntityRendererRegistry.register(LastNative.ROCK, net.minecraft.client.renderer.entity.ThrownItemRenderer::new);
    }
}
