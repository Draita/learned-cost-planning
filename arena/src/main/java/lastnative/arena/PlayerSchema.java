package lastnative.arena;

import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;
import lastnative.goap.HuntModel;
import lastnative.goap.MoaCost;
import lastnative.learn.HuntAdvice;

/**
 * Feature schema of the Arena player's macro advisor (PlayerGoap v2 only, never shipped in the mod): the macro row x (PlayerGoap.macroX, MF2 values) plus the macro
 * action as a categorical. configs/schema/player_schema.json is what the CatBoost trainer reads (tools/train/train_echo_catboost.py --schema ... --journal echo-player.csv);
 * this class writes it and PlayerSchemaTest keeps it equal to the code. A change of NAMES / ACTIONS bumps VERSION.
 * -Darena.playerModel=<file> makes a v2 world's macro learner advise as CatBoost base + live residual correction (HuntAdvice over this schema); a missing or unusable file = the old MoaCost.
 */
final class PlayerSchema {
    static final int VERSION = 4;
    static final List<String> NAMES = List.of("nearest_echo", "hp", "echoes_10", "dist_loot", "dist_exit", "stamina", "has_loot", "dark", "in_strike", "shelter_recent",
        "barricade_recent", "recent_damage", "in_shelter", "blocks_left", "arrows_left", "fire_uses_left", "pearl_available", "hazard_dist", "fence_sides",
        // own shelter state, what is known of the Echoes and their rocks
        "shelter_phase", "shelter_height", "shelter_hit", "shelter_failed_recent", "echoes_known", "last_seen_age", "echo_spread", "rock_near", "ranged_hit_recent",
        // the scene: Echoes in sight, closing speed, calls heard, hp trend, time left, open directions, where the nearest Echo stands relative to the exit and the loot,
        // whether it blocks the way to either, its hp when last seen, time since the loot, hidden cells nearby, only-from-memory and none-known flags
        "echoes_los", "closing_speed", "heard_count", "heard_age", "heard_dist", "hp_trend", "time_left", "open_dirs", "echo_exit_cos", "echo_loot_cos", "loot_blocked", "exit_blocked",
        "hp_seen", "loot_age", "hidden_share", "memory_only", "none_known",
        // per action: the macro's own destination (loot, exit, a cover cell, the Echo it fights, my own cell): distance, exposure to the known Echoes, hidden from them, race (+ = I arrive first), Echo near the way
        "act_dist", "act_exposed", "act_hidden", "act_race", "act_blocked");
    static final List<String> ACTIONS = PlayerGoap.ACTS2;
    static final String FILE = "configs/schema/player_schema.json";
    /** Journal file (per variant-seed folder) the trainer reads: one append-only JSON row {kind, x, result, run, round, t, value, loss, late, propensity} per scored macro attempt (PlayerGoap.Att). */
    static final String JOURNAL = "echo-player.csv";
    /** Alternatives not picked at a logged decision (result ALT, own state vector each): offline trainer only, never read by the online learner. */
    static final String ALT_JOURNAL = "echo-player-alt.csv";
    /** Residual correction inputs: bias, nearest echo, hp, echoes within 10, has loot, in strike range, echoes in sight, closing speed, calls heard, hp trend, time left. */
    static final int[] PHI = {0, 1, 2, 6, 8, 28, 29, 30, 33, 34};
    private static final ConcurrentHashMap<String, HuntModel> MODELS = new ConcurrentHashMap<>();

    private PlayerSchema() {}

    static JsonObject json() {
        JsonObject o = new JsonObject();
        o.addProperty("version", VERSION);
        JsonArray n = new JsonArray(), a = new JsonArray();
        NAMES.forEach(n::add); ACTIONS.forEach(a::add);
        o.add("names", n); o.add("actions", a);
        return o;
    }

    static String text() { return new GsonBuilder().setPrettyPrinting().create().toJson(json()) + "\n"; }

    static double[] phi(double[] v) {
        double[] f = new double[PHI.length + 1];
        f[0] = 1;
        for (int i = 0; i < PHI.length; i++) f[i + 1] = Double.isFinite(v[PHI[i]]) ? v[PHI[i]] : 0;
        return f;
    }

    static HuntModel model(String json) { return HuntModel.parse(json, VERSION, NAMES.size(), ACTIONS); }

    /** A fresh advice (correction at its neutral prior) over the model in file; null when file is null, missing or unusable. The parsed model is shared across worlds. */
    static HuntAdvice advice(String file) {
        if (file == null || file.isBlank()) return null;
        try {
            HuntModel m = MODELS.computeIfAbsent(file, f -> {
                try { return model(Files.readString(Path.of(f))); } catch (IOException e) { throw new IllegalStateException(e); }
            });
            return new HuntAdvice(m, null, ACTIONS, NAMES.size(), PlayerSchema::phi, PHI.length + 1);
        } catch (RuntimeException e) {
            System.getLogger(PlayerSchema.class.getName()).log(System.Logger.Level.WARNING, "player model unusable, staying on MoaCost: " + file, e);
            return null;
        }
    }

    /** A macro learner that advises through advice (an empty MoaCost carrying it). */
    static MoaCost carrier(HuntAdvice advice) {
        MoaCost m = new MoaCost(null, ACTIONS, NAMES.size());
        m.advice = advice;
        return m;
    }

    public static void main(String[] args) throws IOException {
        Path f = Path.of(args.length > 0 ? args[0] : FILE);
        if (f.getParent() != null) Files.createDirectories(f.getParent());
        Files.writeString(f, text(), StandardCharsets.UTF_8);
        System.out.println("wrote " + f.toAbsolutePath());
    }
}
