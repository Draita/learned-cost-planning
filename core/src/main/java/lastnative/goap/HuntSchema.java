package lastnative.goap;

import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

/**
 * The one definition of the hunter advisor's feature vector: the MoaCost row "x" (HuntPlanner.x: situation slots, then candidate
 * slots) plus the action as a categorical (one 0/1 column per kind after the NAMES columns). The CatBoost trainer reads
 * configs/schema/hunt_schema.json, which this class writes (main) and a test keeps equal to the code.
 * Change NAMES or ACTIONS only by appending and bump VERSION; journal rows shorter than NAMES are padded with NaN (= unknown).
 */
public final class HuntSchema {
    public static final int VERSION = 5;
    /** Slot order = HuntPlanner: 0-10 situation, 11-25 candidate (SITUATION .. SITUATION + CANDIDATE), 26 DEPTH (NaN unless beam ranking fills it), 27-29 (v2) side_deaths, allies, intrusion. */
    public static final List<String> NAMES = List.of("dist", "height", "seconds_since_seen", "stared", "hidden", "exposure",
        "pack", "ambush", "above", "fleeing", "own_health",
        "travel_time", "route_exposure", "cover_on_arrival", "evidence_age", "forecast_miss", "reserved",
        "side", "chase_held", "mate_seen", "mate_eta", "mate_spot_dist", "sig_a_0", "sig_a_1", "sig_b_0", "sig_b_1",
        "depth", "side_deaths", "allies", "intrusion",
        // v3: terrain around the player and its escape directions (HuntPlanner.terrain)
        "target_perch", "target_wet", "target_unreachable", "escape_open", "escape_covered", "spot_covers_exit", "spot_guards_exit",
        // v4: the player's habits, pack state, light and noise (HuntPlanner.x)
        "habit_perch", "habit_wet", "habit_shelter", "habit_hurt", "mate_hp", "mates_close", "spot_light", "route_loud", "stall_seconds", "rock_ready");
    /** = HuntBrain.KINDS. */
    public static final List<String> ACTIONS = HuntBrain.KINDS;
    public static final String FILE = "configs/schema/hunt_schema.json";

    private HuntSchema() {}

    /** Model input width: NAMES then one column per action. */
    public static int columns() { return NAMES.size() + ACTIONS.size(); }

    /** x cut or padded with NaN to NAMES.size(). */
    public static double[] fit(double[] x) {
        if (x.length == NAMES.size()) return x;
        double[] y = Arrays.copyOf(x, NAMES.size());
        for (int i = x.length; i < y.length; i++) y[i] = Double.NaN;
        return y;
    }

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
