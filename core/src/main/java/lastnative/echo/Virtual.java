package lastnative.echo;

import lastnative.core.Api.Vec;
import java.util.List;
import java.util.UUID;

/** An Echo without a body (spec 4.7): it keeps its mind. Also the snapshot a body hands back on deactivation. */
public record Virtual(UUID id, String dim, Vec pos, float posError, float health, Activity activity, Explore.Objective objective,
                      List<Step> plan, long stepStarted, long lastSimTick, FactStore memory, long rngState, List<Attempt> open) {
    /** to != null: walk there. Otherwise wait left ticks. */
    public record Step(String action, Vec to, long left) {}
    /** An attempt open at virtualisation keeps its deadline and ends censored unless a real event resolves it. */
    public record Attempt(long id, String kind, long deadline) {}

    public static final float MAX_HEALTH = 20;

    public static Virtual fresh(UUID id, String dim, Vec pos, long now) {
        return new Virtual(id, dim, pos, 0, MAX_HEALTH, Activity.EXPLORE, null, List.of(), now, now, new FactStore(id),
            Population.mix(id.getLeastSignificantBits()), List.of());
    }

    /** A new objective replaces the current plan. */
    public Virtual withObjective(Explore.Objective o) {
        return new Virtual(id, dim, pos, posError, health, activity, o, List.of(), lastSimTick, lastSimTick, memory, rngState, open);
    }
}
