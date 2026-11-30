package lastnative.agent;

import com.google.gson.JsonArray;
import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.google.gson.JsonPrimitive;
import lastnative.goap.MoaCost;
import lastnative.learn.Advisor;

/**
 * What the Echo hunter (HuntBrain) and the Arena player (PlayerGoap.Brain) share: one learned-cost source, {@link MoaCost}, which asks its
 * {@link #advice() advice} (CatBoost base x Bayesian correction, lastnative.learn.HuntAdvice) for p and factor when one is attached, and
 * settles every finished attempt the same way: {@link #settle} teaches the advice, {@link #row} writes the journal line the trainer reads.
 * Subclasses own the actions, goals and reward; this class owns nothing the two would implement twice.
 */
public abstract class AgentBrain {
    /** Learned costs of the agent's actions (null = none yet). */
    protected MoaCost moa;

    /** The attached advice, or null when the agent runs on plain MoaCost. */
    public final Advisor advice() { return moa == null ? null : moa.advice; }

    /** An attempt ended: its SUCCESS or FAILURE teaches the advice. Censored, cancelled and death rows are not outcomes. */
    public static void settle(Advisor advice, String kind, double[] x, MoaCost.Result result) {
        if (advice != null && kind != null && (result == MoaCost.Result.SUCCESS || result == MoaCost.Result.FAILURE)) advice.learn(kind, x, result == MoaCost.Result.SUCCESS);
    }

    /** Teaches the advice one outcome of this agent. */
    protected final void settle(String kind, double[] x, boolean worked) { settle(advice(), kind, x, worked ? MoaCost.Result.SUCCESS : MoaCost.Result.FAILURE); }

    /** The journal row {v, kind, x, result} of one outcome (NaN and infinity as null); callers may append more properties (run, round ...). */
    public static JsonObject row(int version, String kind, double[] x, boolean worked) {
        JsonArray v = new JsonArray();
        for (double e : x) v.add(Double.isFinite(e) ? new JsonPrimitive(e) : JsonNull.INSTANCE);
        return row(version, kind, v, worked);
    }

    /** Same for a float vector (printed as floats, not widened to doubles). */
    public static JsonObject row(int version, String kind, float[] x, boolean worked) {
        JsonArray v = new JsonArray();
        for (float e : x) v.add(Float.isFinite(e) ? new JsonPrimitive(e) : JsonNull.INSTANCE);
        return row(version, kind, v, worked);
    }

    private static JsonObject row(int version, String kind, JsonArray x, boolean worked) {
        JsonObject j = new JsonObject();
        j.addProperty("v", version); j.addProperty("kind", kind);
        j.add("x", x);
        j.addProperty("result", worked ? "SUCCESS" : "FAILURE");
        return j;
    }
}
