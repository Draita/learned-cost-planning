package lastnative.goap;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * One JSONL row per hunt decision: what the creature knew, the action it chose, and what followed within WINDOW ticks.
 * Off unless created. Rows whose window was cut short by a new episode or close are written with complete=false.
 */
public final class HuntLog implements AutoCloseable {
    public static final int WINDOW = 200;
    static final String[] SPOT_NAMES = {"walk_dist", "player_dist", "exposure", "hidden", "height"};
    private static final Gson GSON = new com.google.gson.GsonBuilder().serializeSpecialFloatingPointValues().create();

    private static final class Pending {
        final long tick; final String scenario, episode, action; final double[] features; final boolean explored;
        double[] spot; // the place a move goes to, SPOT_NAMES order; null for other actions
        boolean damaged, killed, spotted;
        Pending(long tick, String scenario, String episode, double[] features, String action, boolean explored) {
            this.tick = tick; this.scenario = scenario; this.episode = episode; this.features = features; this.action = action; this.explored = explored;
        }
    }

    private final Path file;
    private final List<Pending> pending = new ArrayList<>();
    private String scenario = "none", episode = "none";
    private boolean broken;

    public HuntLog(Path file) throws IOException {
        this.file = file;
        Path parent = file.toAbsolutePath().getParent();
        if (parent != null) Files.createDirectories(parent);
        JsonObject header = new JsonObject();
        header.add("names", GSON.toJsonTree(HuntModel.NAMES));
        header.addProperty("window", WINDOW);
        header.add("spot_names", GSON.toJsonTree(SPOT_NAMES));
        append(header);
    }

    /** Starts a new episode. Rows still open from the previous one are written as incomplete. */
    public void episode(String scenario, String episode) {
        finish(false);
        this.scenario = scenario;
        this.episode = episode;
    }

    /** Records a decision made at tick. features follow HuntModel.NAMES; explored marks an alternative action. */
    public void decision(long tick, double[] features, String action, boolean explored) {
        pending.add(new Pending(tick, scenario, episode, features, action, explored));
    }

    /** Adds the chosen hiding spot to the last decision. A separate field: the model's features stay as they are. */
    public void spot(double... values) {
        if (!pending.isEmpty()) pending.get(pending.size() - 1).spot = values;
    }

    /** Called every tick with what happened to the player. Writes rows whose window has closed. */
    public void tick(long tick, boolean damaged, boolean killed, boolean spotted) {
        for (var it = pending.iterator(); it.hasNext(); ) {
            Pending p = it.next();
            if (tick <= p.tick) continue;
            p.damaged |= damaged; p.killed |= killed; p.spotted |= spotted;
            if (tick - p.tick >= WINDOW) { write(p, true); it.remove(); }
        }
    }

    @Override public void close() { finish(false); }

    private void finish(boolean complete) {
        for (Pending p : pending) write(p, complete);
        pending.clear();
    }

    private void write(Pending p, boolean complete) {
        JsonObject row = new JsonObject();
        row.addProperty("episode", p.episode);
        row.addProperty("scenario", p.scenario);
        row.addProperty("tick", p.tick);
        row.addProperty("action", p.action);
        row.addProperty("explored", p.explored);
        JsonArray f = new JsonArray();
        for (double v : p.features) f.add(v);
        row.add("features", f);
        if (p.spot != null) row.add("spot", GSON.toJsonTree(p.spot));
        row.addProperty("damaged", p.damaged);
        row.addProperty("killed", p.killed);
        row.addProperty("spotted", p.spotted);
        row.addProperty("complete", complete);
        append(row);
    }

    private void append(JsonObject row) {
        if (broken) return;
        try {
            Files.writeString(file, GSON.toJson(row) + "\n", java.nio.charset.StandardCharsets.UTF_8,
                java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        } catch (IOException e) {
            broken = true; // a full disk must not stop the game; the rows written so far are kept
        }
    }
}
