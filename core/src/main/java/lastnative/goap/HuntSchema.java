package lastnative.goap;

import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * The one definition of the hunter advisor's feature vector: the MoaCost row "x" (HuntPlanner.x: situation slots, then candidate
 * slots) plus the action as a categorical (one 0/1 column per kind after the NAMES columns). The CatBoost trainer reads
 * configs/schema/hunt_schema.json, which this class writes (main) and a test keeps equal to the code.
 * Change NAMES or ACTIONS by editing here and bumping VERSION; the shipped brain is trained on this schema only.
 */
public final class HuntSchema {
    public static final int VERSION = 6;
    /** Slot order = HuntPlanner: 0-10 situation, 11-25 candidate (SITUATION .. SITUATION + CANDIDATE), 26 DEPTH (the step's place in the plan), 27-29 (v2) side_deaths, allies, intrusion. */
    public static final List<String> NAMES = List.of("dist", "height", "seconds_since_seen", "stared", "hidden", "exposure",
        "pack", "ambush", "above", "fleeing", "own_health",
        "travel_time", "route_exposure", "cover_on_arrival", "evidence_age", "forecast_miss", "reserved",
        "side", "chase_held", "mate_seen", "mate_eta", "mate_spot_dist", "sig_a_0", "sig_a_1", "sig_b_0", "sig_b_1",
        "depth", "side_deaths", "allies", "intrusion",
        // v3: terrain around the player and its escape directions (HuntPlanner.terrain)
        "target_perch", "target_wet", "target_unreachable", "escape_open", "escape_covered", "spot_covers_exit", "spot_guards_exit",
        // v4: the player's habits, pack state, light and noise (HuntPlanner.x)
        "habit_perch", "habit_wet", "habit_shelter", "habit_hurt", "mate_hp", "mates_close", "spot_light", "route_loud", "stall_seconds", "rock_ready",
        // v6: what each action does (HuntPlanner.x, NaN where it does not apply), the other signals and who they go to
        "prey_dist_eye", "rock_margin", "break_seconds", "climb_height", "time_to_contact", "forecast_cover_at_spot", "spot_gain_exposure", "spot_gain_dist", "lead_blocks",
        "sig_c_0", "sig_c_1", "sig_d_0", "sig_d_1", "sig_a_caller_prey", "sig_b_caller_prey", "sig_c_caller_prey", "sig_d_caller_prey",
        "addr_count", "addr_dist", "addr_eta", "reply_e_age", "reply_e_dist", "reply_f_age", "reply_f_dist");
    /** = HuntBrain.KINDS. */
    public static final List<String> ACTIONS = HuntBrain.KINDS;
    public static final String FILE = "configs/schema/hunt_schema.json";

    private HuntSchema() {}

    /** Model input width: NAMES then one column per action. */
    public static int columns() { return NAMES.size() + ACTIONS.size(); }

    public static JsonObject json() {
        JsonObject o = new JsonObject();
        o.addProperty("version", VERSION);
        JsonArray n = new JsonArray(), a = new JsonArray();
        NAMES.forEach(n::add); ACTIONS.forEach(a::add);
        o.add("names", n); o.add("actions", a);
        return o;
    }

    public static String text() { return new GsonBuilder().setPrettyPrinting().create().toJson(json()) + "\n"; }

    /** java ... lastnative.goap.HuntSchema [file]: writes the schema the Python trainer reads. */
    public static void main(String[] args) throws IOException {
        Path f = Path.of(args.length > 0 ? args[0] : FILE);
        if (f.getParent() != null) Files.createDirectories(f.getParent());
        Files.writeString(f, text(), StandardCharsets.UTF_8);
        System.out.println("wrote " + f.toAbsolutePath());
    }
}
