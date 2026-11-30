package playerpredictor2;

import java.util.HashMap;
import java.util.List;
import playerpredictor2.Sensors.Snapshot;

/** Numeric observations exposed to the existing categorical rule learner. */
final class NumericFacts {
    private static final int WINDOW_TICKS = 60;
    private static final double TURN_DEGREES = 45, SNEAK_BLOCKS = 8;

    private NumericFacts() {}

    static Snapshot add(Snapshot now, List<Snapshot> history) {
        var facts = new HashMap<>(now.facts());
        if (!"true".equals(facts.get("raw.inventory_missing")))
            facts.put("dirt_at_least_5", Boolean.toString(now.inventory().getOrDefault("minecraft:dirt", 0) >= 5));

        double turn = history.isEmpty() ? Double.NaN : turn(now, history.getLast());
        if (Double.isFinite(turn)) {
            facts.put("raw.head_turn_degrees", Double.toString(turn));
            facts.put("head_turn_at_least_45", Boolean.toString(turn >= TURN_DEGREES));
        }

        double sneak = sneakDistance(now, history);
        if (Double.isFinite(sneak)) {
            facts.put("raw.sneak_distance_3s", Double.toString(sneak));
            facts.put("sneaked_8_blocks_within_3s", Boolean.toString(sneak >= SNEAK_BLOCKS));
        }

        double recentTurn = turn;
        for (int i = history.size() - 1; i >= 0 && now.tick() - history.get(i).tick() < WINDOW_TICKS; i--) {
            double prior = number(history.get(i), "raw.head_turn_degrees", Double.NaN);
            if (Double.isFinite(prior)) recentTurn = Double.isFinite(recentTurn) ? Math.max(recentTurn, prior) : prior;
        }
        if (Double.isFinite(recentTurn) && Double.isFinite(sneak)) {
            double score = .4 * Math.min(1, recentTurn / TURN_DEGREES) + .6 * Math.min(1, sneak / SNEAK_BLOCKS);
            facts.put("raw.turn_sneak_score", Double.toString(score));
            facts.put("turn_sneak_cue", Boolean.toString(score >= .75));
        }
        return new Snapshot(now.tick(), now.x(), now.y(), now.z(), facts, now.inventory(), now.actions(), now.gaze(), now.raycast());
    }

    private static double turn(Snapshot now, Snapshot previous) {
        if (now.tick() - previous.tick() > WINDOW_TICKS) return Double.NaN;
        double yaw = Math.toRadians(number(now, "raw.yaw", Double.NaN) - number(previous, "raw.yaw", Double.NaN));
        double pitch = Math.toRadians(number(now, "raw.pitch", Double.NaN));
        double priorPitch = Math.toRadians(number(previous, "raw.pitch", Double.NaN));
        double dot = Math.sin(pitch) * Math.sin(priorPitch) + Math.cos(pitch) * Math.cos(priorPitch) * Math.cos(yaw);
        return Math.toDegrees(Math.acos(Math.clamp(dot, -1, 1)));
    }

    private static double sneakDistance(Snapshot now, List<Snapshot> history) {
        String sneaking = now.facts().get("sneaking");
        if (sneaking == null) return Double.NaN;
        if (!"true".equals(sneaking)) return 0;
        double distance = 0;
        Snapshot later = now;
        for (int i = history.size() - 1; i >= 0; i--) {
            Snapshot earlier = history.get(i);
            if (now.tick() - earlier.tick() > WINDOW_TICKS || !"true".equals(earlier.facts().get("sneaking"))) break;
            distance += Math.hypot(number(later, "raw.x", later.x()) - number(earlier, "raw.x", earlier.x()),
                number(later, "raw.z", later.z()) - number(earlier, "raw.z", earlier.z()));
            later = earlier;
        }
        return later == now ? Double.NaN : distance;
    }

    private static double number(Snapshot snapshot, String key, double fallback) {
        String raw = snapshot.facts().get(key);
        if (raw == null) return fallback;
        try {
            double value = Double.parseDouble(raw);
            return Double.isFinite(value) ? value : fallback;
        } catch (NumberFormatException invalid) {
            return fallback;
        }
    }
}
