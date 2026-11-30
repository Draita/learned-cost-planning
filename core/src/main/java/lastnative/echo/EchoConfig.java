package lastnative.echo;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonSyntaxException;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;

/**
 * config/echo_entity.json (Design update 2026-11-29). Missing file: defaults are written. Out-of-range values are clamped.
 * Unparsable JSON throws, so a broken edit never silently resets the world's tuning. /echo reload calls load again.
 */
public final class EchoConfig {
    public boolean enabled = true;
    /** Ecology switch: off = one organism only, no regional population. */
    public boolean ecology = true;
    public int averageColonySize = 6, maxColonySize = 12;
    /** Multiplier on environmental death. */
    public double ecologyScale = 1;
    /** 0..1: more hunters per player, more hunters in the world, shorter quiet windows. */
    public double aggression = .4;
    /** Resistance added per death in a region (raises aid and lowers expansion there). */
    public double deathPenalty = 1;
    public long birthInterval = 24000, expeditionInterval = 72000;
    /** Region side in blocks. */
    public double territorySize = 512;
    /** Blocks from a colony to the founding target of a long-distance expedition. */
    public double expansionDistance = 1500;
    /** World-wide Echo population above which no new clusters are founded. */
    public int maxPopulation = 400;

    static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();

    public static EchoConfig load(Path file) throws IOException {
        if (!Files.exists(file)) {
            EchoConfig d = new EchoConfig().clamp();
            write(file, d);
            return d;
        }
        String text = Files.readString(file, StandardCharsets.UTF_8);
        EchoConfig c;
        try {
            c = GSON.fromJson(text, EchoConfig.class);
        } catch (JsonSyntaxException | IllegalStateException e) {
            throw new IOException("bad " + file + ": " + e.getMessage(), e);
        }
        if (c == null) throw new IOException("empty " + file);
        return c.clamp();
    }

    static void write(Path file, EchoConfig c) throws IOException {
        if (file.getParent() != null) Files.createDirectories(file.getParent());
        Files.writeString(file, GSON.toJson(c) + "\n", StandardCharsets.UTF_8);
    }

    EchoConfig clamp() {
        averageColonySize = clampI(averageColonySize, 1, 64);
        maxColonySize = clampI(maxColonySize, averageColonySize, 64);
        ecologyScale = clampD(ecologyScale, 0, 5);
        aggression = clampD(aggression, 0, 1);
        deathPenalty = clampD(deathPenalty, 0, 10);
        birthInterval = clampL(birthInterval, 1200, 1_000_000);
        expeditionInterval = clampL(expeditionInterval, 1200, 1_000_000);
        maxPopulation = clampI(maxPopulation, 1, 100000);
        territorySize = clampD(territorySize, 128, 4096);
        expansionDistance = clampD(expansionDistance, territorySize, 20000);
        return this;
    }

    /** Population rules for this config; hardMax = maxColonySize, the rest from the defaults. */
    public Population.Rules rules() {
        var d = Population.Rules.DEFAULT;
        return new Population.Rules(territorySize, d.safeRadius(), d.ramp(), maxColonySize, d.emptyChance(), d.step(), d.maturity(),
            birthInterval, d.birthChance(), d.envDeath() * ecologyScale, expeditionInterval, d.expeditionChance(), d.speed(),
            d.resistanceHalfLife());
    }

    /** Pressure limits; enabled = false gives world 0 (no hunts). */
    public Pressure.Limits limits() {
        var d = Pressure.Limits.DEFAULT;
        return new Pressure.Limits(1 + (int) Math.round(aggression * 3), enabled ? 2 + (int) Math.round(aggression * 10) : 0,
            d.warning(), d.recovery(), Math.round(d.quiet() * (1 - .5 * aggression)));
    }

    /** Sets the colony tunables that are not part of Rules on a population. */
    public void apply(Population p) { p.colony(averageColonySize, deathPenalty, expansionDistance); p.worldCap(maxPopulation); }

    static int clampI(int v, int lo, int hi) { return Math.max(lo, Math.min(hi, v)); }
    static long clampL(long v, long lo, long hi) { return Math.max(lo, Math.min(hi, v)); }
    static double clampD(double v, double lo, double hi) { return Double.isNaN(v) ? lo : Math.max(lo, Math.min(hi, v)); }
}
