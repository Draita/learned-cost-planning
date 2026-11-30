package lastnative.client;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.math.Axis;
import lastnative.mod.OrganismEntity;
import net.minecraft.client.renderer.MultiBufferSource;
import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.util.Mth;
import software.bernie.geckolib.cache.object.BakedGeoModel;
import software.bernie.geckolib.renderer.GeoEntityRenderer;

public class AlienRenderer extends GeoEntityRenderer<OrganismEntity> {
    private static final float MODEL_SCALE = 1.75f;
    private float pitch;

    public AlienRenderer(EntityRendererProvider.Context ctx) {
        super(ctx, new AlienModel());
        shadowRadius = (float) OrganismEntity.DEF.shadowRadius;
        withScale(MODEL_SCALE); // Echo Weaver is ~1.65 blocks tall unscaled; scaled to fill the 2.9-block hitbox
    }

    /** No flip on death: the death clip does the collapse. */
    @Override protected float getDeathMaxRotation(OrganismEntity e) { return 0; }

    @Override public void preRender(PoseStack ps, OrganismEntity e, BakedGeoModel model, MultiBufferSource bs, com.mojang.blaze3d.vertex.VertexConsumer buf, boolean reRender,
                                    float pt, int light, int overlay, int colour) {
        super.preRender(ps, e, model, bs, buf, reRender, pt, light, overlay, colour);
        if (e.posture().climb()) ps.translate(0, 0, -OrganismEntity.DEF.wallOffset); // hug the wall the body faces
        var c = OrganismEntity.DEF;
        double dh = Math.hypot(e.getX() - e.xo, e.getZ() - e.zo), dy = e.getY() - e.yo;
        float target = e.onGround() && dh > c.slopeMinMove ? (float) (Mth.clamp(Math.toDegrees(Math.atan2(dy, dh)), -c.slopeMaxDegrees, c.slopeMaxDegrees) * c.slopeScale) : 0;
        pitch += (target - pitch) * (float) c.slopeSmoothing; // cheap slope adaptation instead of foot IK
        if (Math.abs(pitch) > c.slopeDeadband) ps.mulPose(Axis.XP.rotationDegrees(pitch));
    }
}
