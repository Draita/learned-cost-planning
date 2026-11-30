package lastnative.goap;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import lastnative.core.Api.Vec;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.*;

/**
 * What the hunter learns while the player plays. One instance is shared by the DirectorHunt and the HuntBrain.
 * Move tally (success per action kind), strategy tally (goal + approach side + player busy), places where it was noticed,
 * and the player's look-back rhythm. Counts fade with a 20 minute half-life of play time. Off = no effect and no recording.
 */
public final class Memory {
    public static final String FILE = "echo-memory.json";
    static final double HALF_LIFE = 20 * 60 * 20, PRIOR = 3, RANGE = 4, RISKY = 2, CAP = 64, EXPOSURE = .3, FAVOUR = .1, CLEAR = .1;
    static final double ALPHA = .2, MIN_FACTOR = .5, MAX_FACTOR = 1.5, GOAL_MIN = .7, GOAL_MAX = 1.3;
    /** Saved form version. Files without one (or older) keep only the places and the look-back rhythm on load. */
    static final int VERSION = 2;
    static final int RECENT = 3, MIN_SAMPLES = 5, LOG = 20, SHOW = 5;
    static final long UNSET = Long.MIN_VALUE;

    static final long COOL_MIN = 5 * 60 * 20, COOL_MAX = 20 * 60 * 20;
    static final double COOL_GOAL = .3, COOL_KIND = .5;

    private static final class Tally { double n, sum; }
    private static final class Place { final Vec pos; double w; Place(Vec pos, double w) { this.pos = pos; this.w = w; } }
    /** Cooldown of one strategy: its goal and first-move kind, failures in a row, rounds so far, play time it lasts until. */
    private static final class Cool { String goal, kind; int streak, level; long until; Cool(String goal, String kind) { this.goal = goal; this.kind = kind; } }

    private boolean on = true;
    /** Read only: factors still apply, nothing is recorded, faded or saved. */
    public boolean frozen;
    private final Map<String, Tally> moves = new TreeMap<>(), goals = new TreeMap<>(), strategies = new TreeMap<>(), sides = new TreeMap<>();
    private final Map<String, Cool> cool = new TreeMap<>();
    private final List<Place> places = new ArrayList<>();
    /** Risky places remembered so far (tests and the dashboard). */
    public int placeCount() { return places.size(); }
    /** Per-player habits (hunt schema v4): {on a pillar, in water, boxed in, hurts Echoes, last sample tick}, running averages, NaN until seen. Not saved. */
    private final Map<String, double[]> habits = new HashMap<>();
    public double[] habit(String player) { return habits.computeIfAbsent(player, k -> new double[] {Double.NaN, Double.NaN, Double.NaN, 0, -1e18}); }
    private final ArrayDeque<String> recent = new ArrayDeque<>(), log = new ArrayDeque<>();
    // look-back rhythm: EWMA of the interval between checks and of its deviation; samples is the (faded) number of intervals
    private double mean, dev, samples;
    private long clock, lastCheck = UNSET, lastTick = UNSET; // clock = play time in ticks

    public boolean on() { return on; }
    public void on(boolean v) { on = v; }

    /** Play time since the last call fades every count. Backwards ticks (a rebuilt organism) add nothing. */
    public void advance(long tick) {
        if (on && !frozen && lastTick != UNSET && tick > lastTick) {
            long dt = tick - lastTick;
            double f = Math.pow(.5, dt / HALF_LIFE);
            clock += dt;
            for (Map<String, Tally> m : List.of(moves, goals, strategies, sides)) for (Tally t : m.values()) { t.n *= f; t.sum *= f; }
            for (Place p : places) p.w *= f;
            places.removeIf(p -> p.w < .05);
            samples *= f;
        }
        lastTick = tick;
    }

    /** Multiplier for an action kind's chance. 1 with nothing learned; always within 0.5 to 1.5. */
    public double factor(String kind) {
        double f = 1;
        double[] all = totals(moves);
        if (on && all[0] > 0) {
            double overall = all[1] / all[0], n = n(moves, kind);
            f = 1 + (est(moves.get(kind), overall) - overall) + .2 / Math.sqrt(n + 1) - .2 / Math.sqrt(all[0] / moves.size() + 1);
            f = clamp(f, MIN_FACTOR, MAX_FACTOR);
        }
        if (on) for (Cool c : cool.values()) if (c.until > clock && c.kind.equals(kind)) f *= COOL_KIND; // cooling strategy: never zero
        return f;
    }

    /** Goal priority multiplier from the strategy tally: 1 with nothing learned, within 0.7 to 1.3, 0.3 while every tried strategy of the goal cools. */
    public double goalFactor(String goal) {
        if (!on) return 1;
        List<String> tried = strategies.keySet().stream().filter(k -> k.startsWith(goal + "|")).toList();
        if (!tried.isEmpty() && tried.stream().allMatch(k -> cool.containsKey(k) && cool.get(k).until > clock)) return COOL_GOAL;
        double[] all = totals(goals);
        if (all[0] <= 0) return 1;
        double overall = all[1] / all[0];
        return clamp(1 + est(goals.get(goal), overall) - overall, GOAL_MIN, GOAL_MAX);
    }

    /** One finished attempt of a kind, scored 0 (noticed close) to 1 (hit the player). */
    public void score(String kind, double value) { if (on && !frozen) add(moves, kind, value); }

    /** Remembers the kind of a finished attempt for the recent-moves penalty. */
    public void endAttempt(String kind) {
        if (!on || frozen) return;
        recent.addFirst(kind);
        while (recent.size() > RECENT) recent.pollLast();
    }

    /**
     * A finished attempt by plan goal, approach side (front/side/behind), whether the player was mining, and its first-move kind.
     * Also logged. Three failures in a row (<= 0.1) start a cooldown of 5 play minutes; each later failed round doubles it, up to 20.
     * One good result (>= 0.5) clears the streak and any cooldown.
     */
    public void strategy(String goal, String side, boolean busy, String kind, double value) {
        if (!on || frozen) return;
        String key = goal + "|" + side + "|" + (busy ? "mining" : "free");
        add(goals, goal, value); add(strategies, key, value); add(sides, side, value);
        log.addFirst(key + "=" + String.format(Locale.ROOT, "%.2f", value));
        while (log.size() > LOG) log.pollLast();
        Cool c = cool.computeIfAbsent(key, k -> new Cool(goal, kind));
        c.kind = kind;
        if (value >= .5) { c.streak = 0; c.level = 0; c.until = 0; }
        else if (value <= .1) {
            c.streak++;
            if (c.streak >= 3 || c.level > 0) { c.until = clock + Math.min(COOL_MIN << c.level, COOL_MAX); c.level++; }
        }
    }

    /** Strategies in cooldown now: key -> play ticks left. */
    public Map<String, Long> cooling() {
        Map<String, Long> out = new TreeMap<>();
        if (on) for (var e : cool.entrySet()) if (e.getValue().until > clock) out.put(e.getKey(), e.getValue().until - clock);
        return out;
    }

    /** Approach side of a body seen from the player's eye and look: front = in the look, behind = opposite, else side. */
    public static String side(Vec eye, Vec look, Vec at) {
        Vec d = at.sub(eye);
        if (d.len() < 1e-6) return "side";
        double c = look.norm().dot(d.norm());
        return c > .5 ? "front" : c < -.5 ? "behind" : "side";
    }

    /** True when a spot lies on the one approach side that is clearly the best so far (n >= 5, 0.1 above every other side). */
    public boolean favoured(Vec eye, Vec look, Vec at) {
        String best = bestSide();
        return best != null && best.equals(side(eye, look, at));
    }

    private String bestSide() {
        double[] all = totals(sides);
        if (!on || all[0] <= 0) return null;
        double overall = all[1] / all[0];
        String best = null;
        double top = Double.NEGATIVE_INFINITY, second = Double.NEGATIVE_INFINITY;
        for (String s : sides.keySet()) {
            double e = est(sides.get(s), overall);
            if (e > top) { second = top; top = e; best = s; } else second = Math.max(second, e);
        }
        return best != null && n(sides, best) >= MIN_SAMPLES && top - second >= CLEAR && top >= overall + CLEAR ? best : null;
    }

    /** The creature was noticed here. Nearby places merge with a count; the table keeps at most CAP places. */
    public void notice(Vec at) {
        if (!on || frozen) return;
        Place near = places.stream().filter(p -> hyp(p.pos, at) <= RANGE).findFirst().orElse(null);
        if (near != null) { near.w += 1; return; }
        places.add(new Place(at, 1));
        if (places.size() > CAP) places.remove(Collections.min(places, Comparator.comparingDouble(p -> p.w)));
    }

    /** A spot within RANGE of a place noticed RISKY times or more is not hidden. */
    public boolean risky(Vec at) {
        return on && places.stream().anyMatch(p -> p.w >= RISKY && hyp(p.pos, at) <= RANGE);
    }

    /** A look-back: the viewer's angle fell under 60 degrees after being above 90. */
    public void check() {
        if (!on || frozen) return;
        if (lastCheck != UNSET && clock > lastCheck) {
            double x = clock - lastCheck;
            if (mean == 0) mean = x;
            else { dev += ALPHA * (Math.abs(x - mean) - dev); mean += ALPHA * (x - mean); }
            samples += 1;
        }
        lastCheck = clock;
    }

    /** At least MIN_SAMPLES intervals, and their spread under 40% of the mean. */
    public boolean regular() { return samples >= MIN_SAMPLES && dev < .4 * mean; }

    /** A regular rhythm and more than 70% of the interval gone since the last check. */
    public boolean checkDue() { return on && lastCheck != UNSET && regular() && clock - lastCheck > .7 * mean; }

    public double n(String kind) { return n(moves, kind); }
    public double sum(String kind) { Tally t = moves.get(kind); return t == null ? 0 : t.sum; }
    public double goalN(String goal) { return n(goals, goal); }

    public void clear() {
        for (Map<String, Tally> m : List.of(moves, goals, strategies, sides)) m.clear();
        places.clear(); recent.clear(); log.clear(); cool.clear();
        mean = dev = samples = 0; clock = 0; lastCheck = lastTick = UNSET;
    }

    /** Forgets only the noticed places and the look-rhythm state; tallies, strategy results and cooldowns stay. */
    public void forgetPlaces() {
        places.clear();
        mean = dev = samples = 0; lastCheck = UNSET;
    }

    /** Machine readable one-liner for the goap memory command. */
    public String line() {
        Map<String, Long> cooling = cooling();
        String cool = cooling.isEmpty() ? "none" : String.join(",", cooling.entrySet().stream()
            .map(e -> e.getKey() + ":" + String.format(Locale.ROOT, "%.0fs", e.getValue() / 20.0)).toList());
        return String.format(Locale.ROOT, "goapmemory=%s attempts=%.1f kinds=%d places=%d checks=%.1f regular=%s %s cooling=%s",
            on ? "on" : "off", totals(moves)[0], moves.size(), places.size(), samples, regular(), strategyText(), cool);
    }

    /** "best ... worst ... last5 ..." over the strategy tally. */
    private String strategyText() {
        String best = extreme(true), worst = extreme(false);
        List<String> last = new ArrayList<>();
        log.stream().limit(SHOW).forEach(last::add);
        return "best=" + (best == null ? "none" : best) + " worst=" + (worst == null ? "none" : worst)
            + " last5=" + (last.isEmpty() ? "none" : String.join(",", last));
    }

    /** Strategy key with its shrunk success estimate, highest or lowest. */
    private String extreme(boolean best) {
        double[] all = totals(strategies);
        if (all[0] <= 0) return null;
        double overall = all[1] / all[0];
        String pick = null;
        double v = 0;
        for (String k : strategies.keySet()) {
            double e = est(strategies.get(k), overall);
            if (pick == null || (best ? e > v : e < v)) { pick = k; v = e; }
        }
        return String.format(Locale.ROOT, "%s %.2f (n %.1f)", pick, v, strategies.get(pick).n);
    }

    /** Dashboard view: success per move (mean score), its factor, strategies, and the look rhythm in seconds. */
    public JsonObject report() {
        var j = new JsonObject();
        j.addProperty("on", on);
        j.addProperty("places", places.size());
        j.addProperty("checks", samples);
        j.addProperty("regular", regular());
        j.addProperty("meanSeconds", mean / 20);
        j.addProperty("devSeconds", dev / 20);
        j.addProperty("dueNow", checkDue());
        j.addProperty("sinceSeconds", lastCheck == UNSET ? 0 : (clock - lastCheck) / 20.0);
        var ms = new JsonArray();
        for (String k : moves.keySet()) {
            var e = new JsonObject();
            e.addProperty("kind", k);
            e.addProperty("n", n(k));
            e.addProperty("success", n(k) > 0 ? sum(k) / n(k) : 0);
            e.addProperty("factor", factor(k));
            ms.add(e);
        }
        j.add("moves", ms);
        j.addProperty("best", extreme(true));
        j.addProperty("worst", extreme(false));
        var last = new JsonArray();
        log.stream().limit(SHOW).forEach(last::add);
        j.add("last", last);
        var cd = new JsonArray();
        cooling().forEach((k, ticks) -> { var e = new JsonObject(); e.addProperty("key", k); e.addProperty("seconds", ticks / 20.0); cd.add(e); });
        j.add("cooling", cd);
        return j;
    }

    public void save(Path file) throws IOException {
        if (frozen) return;
        var j = new JsonObject();
        j.addProperty("version", VERSION);
        j.add("moves", table(moves)); j.add("goals", table(goals)); j.add("strategies", table(strategies)); j.add("sides", table(sides));
        var ps = new JsonArray();
        for (Place p : places) {
            var e = new JsonObject();
            e.addProperty("x", p.pos.x()); e.addProperty("y", p.pos.y()); e.addProperty("z", p.pos.z()); e.addProperty("w", p.w);
            ps.add(e);
        }
        j.add("places", ps);
        var r = new JsonArray(); recent.forEach(r::add); j.add("recent", r);
        var l = new JsonArray(); log.forEach(l::add); j.add("log", l);
        var cs = new JsonObject();
        cool.forEach((k, c) -> {
            var e = new JsonObject();
            e.addProperty("goal", c.goal); e.addProperty("kind", c.kind); e.addProperty("streak", c.streak);
            e.addProperty("level", c.level); e.addProperty("until", c.until);
            cs.add(k, e);
        });
        j.add("cooldown", cs);
        var rh = new JsonObject();
        rh.addProperty("mean", mean); rh.addProperty("dev", dev); rh.addProperty("samples", samples);
        rh.addProperty("clock", clock); rh.addProperty("lastCheck", lastCheck);
        j.add("rhythm", rh);
        // an older file is copied aside once, before the first overwrite
        if (Files.exists(file) && version(Files.readString(file)) < VERSION)
            Files.copy(file, file.resolveSibling(file.getFileName() + ".v1.bak"), StandardCopyOption.REPLACE_EXISTING);
        MoaCost.writeAtomic(file, j.toString());
    }

    /** Saved form version; no field or an unreadable file counts as the original version 1. */
    private static int version(String text) {
        try { JsonObject j = JsonParser.parseString(text).getAsJsonObject(); return j.has("version") ? j.get("version").getAsInt() : 1; }
        catch (RuntimeException e) { return 1; }
    }

    /**
     * Replaces everything with the file's contents. A missing file leaves the table empty; a broken one throws.
     * A file older than VERSION keeps only the noticed places and the look-back rhythm; the tallies, strategies, cooldowns and recent list start over.
     */
    public void load(Path file) throws IOException {
        clear();
        if (!Files.exists(file)) return;
        try {
            JsonObject j = JsonParser.parseString(Files.readString(file)).getAsJsonObject();
            boolean current = version(j.toString()) >= VERSION;
            if (current) {
                read(j.getAsJsonObject("moves"), moves); read(j.getAsJsonObject("goals"), goals);
                read(j.getAsJsonObject("strategies"), strategies); read(j.getAsJsonObject("sides"), sides);
                for (JsonElement e : j.getAsJsonArray("recent")) recent.addLast(e.getAsString());
                for (JsonElement e : j.getAsJsonArray("log")) log.addLast(e.getAsString());
                for (var e : j.getAsJsonObject("cooldown").entrySet()) {
                    JsonObject o = e.getValue().getAsJsonObject();
                    Cool c = new Cool(o.get("goal").getAsString(), o.get("kind").getAsString());
                    c.streak = (int) num(o, "streak"); c.level = (int) num(o, "level"); c.until = o.get("until").getAsLong();
                    cool.put(e.getKey(), c);
                }
            }
            for (JsonElement e : j.getAsJsonArray("places")) {
                JsonObject o = e.getAsJsonObject();
                places.add(new Place(new Vec(num(o, "x"), num(o, "y"), num(o, "z")), num(o, "w")));
            }
            JsonObject r = j.getAsJsonObject("rhythm");
            mean = num(r, "mean"); dev = num(r, "dev"); samples = num(r, "samples");
            clock = r.get("clock").getAsLong(); lastCheck = r.get("lastCheck").getAsLong();
        } catch (RuntimeException e) {
            clear();
            throw new IOException("broken " + FILE + ": " + e.getMessage(), e);
        }
    }

    private static JsonObject table(Map<String, Tally> m) {
        var j = new JsonObject();
        m.forEach((k, t) -> { var e = new JsonObject(); e.addProperty("n", t.n); e.addProperty("sum", t.sum); j.add(k, e); });
        return j;
    }

    private static void read(JsonObject j, Map<String, Tally> into) {
        for (var e : j.entrySet()) {
            Tally t = new Tally();
            t.n = num(e.getValue().getAsJsonObject(), "n"); t.sum = num(e.getValue().getAsJsonObject(), "sum");
            into.put(e.getKey(), t);
        }
    }

    private static void add(Map<String, Tally> m, String key, double value) {
        Tally t = m.computeIfAbsent(key, k -> new Tally());
        t.n += 1; t.sum += value;
    }

    /** Shrunk success estimate: the key's mean pulled towards the overall mean by PRIOR pseudo-attempts. */
    private static double est(Tally t, double overall) {
        double n = t == null ? 0 : t.n, sum = t == null ? 0 : t.sum;
        return (sum + PRIOR * overall) / (n + PRIOR);
    }

    private static double[] totals(Map<String, Tally> m) {
        double n = 0, sum = 0;
        for (Tally t : m.values()) { n += t.n; sum += t.sum; }
        return new double[] {n, sum};
    }

    private static double n(Map<String, Tally> m, String key) { Tally t = m.get(key); return t == null ? 0 : t.n; }
    private static double num(JsonObject o, String k) { return o.get(k).getAsDouble(); }
    private static double hyp(Vec a, Vec b) { return Math.hypot(a.x() - b.x(), a.z() - b.z()); }
    private static double clamp(double v, double lo, double hi) { return Math.min(hi, Math.max(lo, v)); }
}
