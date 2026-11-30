package lastnative.client;

import lastnative.core.Api.Mode;
import lastnative.mod.LastNative;
import lastnative.mod.OrganismEntity;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.util.Mth;
import software.bernie.geckolib.constant.DataTickets;
import software.bernie.geckolib.model.GeoModel;
import software.bernie.geckolib.animation.AnimationState;
import software.bernie.geckolib.model.data.EntityModelData;

public class AlienModel extends GeoModel<OrganismEntity> {
    private static final ResourceLocation GEO = LastNative.id("geo/echo_weaver.geo.json"), ANIM = LastNative.id("animations/echo_weaver.animation.json"), TEX = LastNative.id("textures/entity/echo_weaver.png");
    private static final double MAX_HEAD = Math.toRadians(OrganismEntity.DEF.modelHeadYawLimit), MAX_PITCH = Math.toRadians(OrganismEntity.DEF.modelHeadPitchLimit);

    @Override public ResourceLocation getModelResource(OrganismEntity e) { return GEO; }
    @Override public ResourceLocation getTextureResource(OrganismEntity e) { return TEX; }
    @Override public ResourceLocation getAnimationResource(OrganismEntity e) { return ANIM; }

    /** Small, bounded head look added on top of the clip. Skipped when lying, sitting or dying. */
    @Override public void setCustomAnimations(OrganismEntity e, long id, AnimationState<OrganismEntity> st) {
        super.setCustomAnimations(e, id, st);
        Mode m = e.posture();
        if (e.isDeadOrDying() || m == Mode.SLEEP || m == Mode.SIT) return;
        var head = getAnimationProcessor().getBone("head");
        EntityModelData d = st.getData(DataTickets.ENTITY_MODEL_DATA);
        if (head == null || d == null) return;
        head.setRotY((float) Mth.clamp(head.getRotY() + Mth.wrapDegrees(d.netHeadYaw()) * Mth.DEG_TO_RAD, -MAX_HEAD, MAX_HEAD));
        head.setRotX((float) Mth.clamp(head.getRotX() + d.headPitch() * Mth.DEG_TO_RAD, -MAX_PITCH, MAX_PITCH));
    }
}
