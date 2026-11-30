package playerpredictor2;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Spatial hypotheses derived only from observations available at prediction time. */
final class Spatial {
    private Spatial() {}

    static List<PlayerPredictor.Prediction> predict(List<Sensors.Snapshot> history,
                                                     int seconds, Set<String> techniques) {
        if (history == null || history.isEmpty() || seconds <= 0) return List.of();
        Sensors.Snapshot now = history.getLast();
        long cutoff = now.tick() - Math.max(100, Math.min(1200, seconds * 60L));
        int first = history.size() - 1;
        while (first > 0 && history.get(first - 1).tick() >= cutoff) first--;
        List<Sensors.Snapshot> frames = history.subList(first, history.size());

        List<PlayerPredictor.Prediction> result = new ArrayList<>();
        focus(result, "gaze", frames, seconds, techniques, false);
        focus(result, "raycast", frames, seconds, techniques, true);
        attention(result, frames, seconds, techniques, false);
        attention(result, frames, seconds, techniques, true);
        approach(result, frames, seconds, techniques);
        occupancy(result, frames, seconds, techniques);
        route(result, frames, seconds, techniques);
        entrance(result, frames, seconds, techniques);
        revisit(result, frames, seconds, techniques, false);
        revisit(result, frames, seconds, techniques, true);
        unfinished(result, frames, seconds, techniques);
        result.removeIf(p -> p.destination() == null || p.probability() <= 0
            || p.etaSeconds() > seconds * 1.5);
        return result;
    }

    private static void focus(List<PlayerPredictor.Prediction> out, String name,
                              List<Sensors.Snapshot> frames, int seconds,
                              Set<String> enabled, boolean ray) {
        if (!enabled(enabled, name)) return;
        Sensors.Snapshot now = frames.getLast();
        PlayerPredictor.Cell target = ray ? now.raycast() : now.gaze();
        if (target == null) return;
        int support = 0;
        for (int i = frames.size() - 1; i >= 0; i--) {
            Sensors.Snapshot s = frames.get(i);
            if (now.tick() - s.tick() > 80) break;
            PlayerPredictor.Cell point = ray ? s.raycast() : s.gaze();
            if (point == null) continue;
            if (near(point, target, 3)) support++;
        }
        add(out, name, "visit", target, cell(now),
            Math.min(.57, .19 + support * .035), support, seconds);
    }

    private static void attention(List<PlayerPredictor.Prediction> out,
                                  List<Sensors.Snapshot> frames, int seconds,
                                  Set<String> enabled, boolean brief) {
        String name = brief ? "glances" : "attention";
        if (!enabled(enabled, name)) return;
        Map<PlayerPredictor.Cell, Integer> counts = new HashMap<>();
        Map<PlayerPredictor.Cell, Integer> runs = new HashMap<>();
        Map<PlayerPredictor.Cell, Double> weights = new HashMap<>();
        PlayerPredictor.Cell previous = null;
        long now = frames.getLast().tick();
        for (Sensors.Snapshot s : frames) {
            PlayerPredictor.Cell point = s.gaze() != null ? s.gaze() : s.raycast();
            if (point == null) { previous = null; continue; }
            PlayerPredictor.Cell key = PlayerPredictor.grid(point);
            counts.merge(key, 1, Integer::sum);
            boolean revisit = !key.equals(previous);
            if (revisit) runs.merge(key, 1, Integer::sum);
            if (!brief || revisit) weights.merge(key, Math.exp(-(now - s.tick()) / 240.0), Double::sum);
            previous = key;
        }
        Map<PlayerPredictor.Cell, Integer> evidence = brief ? runs : counts;
        Map.Entry<PlayerPredictor.Cell, Integer> best = evidence.entrySet().stream()
            .filter(e -> e.getValue() >= (brief ? 2 : 3))
            .max(Comparator.comparingDouble(e -> weights.getOrDefault(e.getKey(), 0.0))).orElse(null);
        if (best != null) add(out, name, "visit", best.getKey(), cell(frames.getLast()),
            Math.min(.67, .24 + best.getValue() * (brief ? .075 : .045)),
            best.getValue(), seconds);
    }

    private static void approach(List<PlayerPredictor.Prediction> out,
                                 List<Sensors.Snapshot> frames, int seconds,
                                 Set<String> enabled) {
        if (!enabled(enabled, "approach") || frames.size() < 2) return;
        Sensors.Snapshot now = frames.getLast();
        PlayerPredictor.Cell target = now.raycast() != null ? now.raycast() : now.gaze();
        if (target == null) return;
        int support = 0;
        double lastDistance = Double.POSITIVE_INFINITY;
        for (Sensors.Snapshot s : frames) {
            if (now.tick() - s.tick() > 120) continue;
            double distance = distance(cell(s), target);
            if (distance + 1 < lastDistance) support++;
            lastDistance = distance;
        }
        if (support >= 2 && distance(cell(now), target) > 2)
            add(out, "approach", "visit", target, cell(now),
                Math.min(.76, .31 + support * .06), support, seconds);
    }

    private static void occupancy(List<PlayerPredictor.Prediction> out,
                                  List<Sensors.Snapshot> frames, int seconds,
                                  Set<String> enabled) {
        if (!enabled(enabled, "occupancy")) return;
        PlayerPredictor.Cell here = cell(frames.getLast());
        Map<PlayerPredictor.Cell, Integer> counts = new HashMap<>();
        for (Sensors.Snapshot s : frames) {
            PlayerPredictor.Cell key = PlayerPredictor.grid(cell(s));
            if (distance(key, here) > 5) counts.merge(key, 1, Integer::sum);
        }
        Map.Entry<PlayerPredictor.Cell, Integer> best = counts.entrySet().stream()
            .filter(e -> e.getValue() >= 3).max(Map.Entry.comparingByValue()).orElse(null);
        if (best != null) add(out, "occupancy", "visit", best.getKey(), here,
            Math.min(.5, .17 + best.getValue() * .02), best.getValue(), seconds);
    }

    private static void route(List<PlayerPredictor.Prediction> out,
                              List<Sensors.Snapshot> frames, int seconds,
                              Set<String> enabled) {
        if (!enabled(enabled, "route") || frames.size() < 2) return;
        Sensors.Snapshot now = frames.getLast();
        var here = PlayerPredictor.position(now);
        Map<PlayerPredictor.Cell, Integer> transitions = new HashMap<>();
        for (int i = 1; i < frames.size(); i++) {
            var to = PlayerPredictor.position(frames.get(i));
            if (here.equals(PlayerPredictor.position(frames.get(i - 1))) && !here.equals(to))
                transitions.merge(to, 1, Integer::sum);
        }
        var familiar = transitions.entrySet().stream().max(Map.Entry.comparingByValue());
        if (familiar.isPresent()) {
            var next = familiar.get();
            add(out, "route", "continue", next.getKey(), cell(now), .35, next.getValue(), seconds);
            return;
        }
        Sensors.Snapshot before = frames.getFirst();
        for (int i = frames.size() - 2; i >= 0; i--) {
            before = frames.get(i);
            if (now.tick() - before.tick() >= 30) break;
        }
        double elapsed = (now.tick() - before.tick()) / 20.0;
        if (elapsed < .5) return;
        double dx = (now.x() - before.x()) / elapsed;
        double dz = (now.z() - before.z()) / elapsed;
        double speed = Math.hypot(dx, dz);
        if (speed < .25 || speed > 12) return;
        double horizon = Math.min(seconds, 6);
        PlayerPredictor.Cell target = new PlayerPredictor.Cell(
            now.x() + (int) Math.round(dx * horizon), now.y(),
            now.z() + (int) Math.round(dz * horizon));
        add(out, "route", "continue", target, cell(now), .35,
            Math.max(1, (int) Math.round(elapsed)), seconds);
    }

    private static void entrance(List<PlayerPredictor.Prediction> out,
                                 List<Sensors.Snapshot> frames, int seconds,
                                 Set<String> enabled) {
        if (!enabled(enabled, "entrance")) return;
        Sensors.Snapshot now = frames.getLast();
        PlayerPredictor.Cell target = null;
        int support = 0;
        for (Sensors.Snapshot s : frames) {
            if (now.tick() - s.tick() > 160 || s.facts() == null) continue;
            PlayerPredictor.Cell point = parseCell(s.facts().get("raw.entrance"));
            if (point != null) { target = point; support++; }
        }
        String label = "open".equals(now.facts().get("enclosure")) ? "enter" : "exit";
        if (target != null) add(out, "entrance", label, target, cell(now),
            Math.min(.72, .29 + support * .04), support, seconds);
    }

    private static void revisit(List<PlayerPredictor.Prediction> out,
                                List<Sensors.Snapshot> frames, int seconds,
                                Set<String> enabled, boolean familiar) {
        String name = familiar ? "familiar" : "return";
        if (!enabled(enabled, name) || frames.size() < 3) return;
        PlayerPredictor.Cell here = cell(frames.getLast());
        PlayerPredictor.Cell target = null;
        int support = 0;
        if (familiar) {
            Map<PlayerPredictor.Cell, Integer> visits = new HashMap<>();
            PlayerPredictor.Cell previous = null;
            for (Sensors.Snapshot s : frames) {
                PlayerPredictor.Cell key = PlayerPredictor.grid(cell(s));
                if (!key.equals(previous)) visits.merge(key, 1, Integer::sum);
                previous = key;
            }
            for (Map.Entry<PlayerPredictor.Cell, Integer> entry : visits.entrySet()) {
                if (entry.getValue() > support && distance(entry.getKey(), here) > 8) {
                    target = entry.getKey(); support = entry.getValue();
                }
            }
            if (support < 2) return;
        } else {
            for (int i = frames.size() - 2; i >= 0; i--) {
                var frame = frames.get(i);
                if ("open".equals(frame.facts().get("enclosure")) || !frame.facts().containsKey("enclosure")) continue;
                target = parseCell(frame.facts().get("raw.entrance"));
                if (target == null) target = cell(frame);
                target = PlayerPredictor.grid(target);
                break;
            }
            if (target == null) return;
            if (distance(target, here) <= 8) return;
            support = 1;
            for (Sensors.Snapshot s : frames)
                if (near(cell(s), target, 5)) support++;
        }
        add(out, name, "return", target, here,
            familiar ? Math.min(.49, .2 + support * .05) : .24,
            support, seconds);
    }

    private static void unfinished(List<PlayerPredictor.Prediction> out,
                                   List<Sensors.Snapshot> frames, int seconds,
                                   Set<String> enabled) {
        if (!enabled(enabled, "unfinished")) return;
        Sensors.Snapshot now = frames.getLast();
        Set<String> finished = new java.util.HashSet<>();
        for (int i = frames.size() - 1; i >= 0; i--) {
            Sensors.Snapshot s = frames.get(i);
            if (now.tick() - s.tick() > 240) break;
            if (s.actions() == null) continue;
            for (String action : s.actions().reversed()) {
                if (action == null) continue;
                String a = action.toLowerCase(java.util.Locale.ROOT);
                if (a.startsWith("place:")) finished.add("place");
                if (a.startsWith("craft:") || a.equals("open.crafting")) finished.add("craft");
                if (a.startsWith("open.storage")) finished.add("storage");
                if (a.contains("start") || a.contains("begin") || a.contains("attempt")) {
                    if (a.startsWith("attempt.") && finished.contains(a.substring(8).split(":", 2)[0])) continue;
                    PlayerPredictor.Cell target = s.raycast() != null ? s.raycast() : s.gaze();
                    if (target != null) add(out, "unfinished", "resume", target,
                        cell(now), .42, 1, seconds);
                    return;
                }
            }
        }
    }

    private static void add(List<PlayerPredictor.Prediction> out, String technique,
                            String outcome, PlayerPredictor.Cell target,
                            PlayerPredictor.Cell here, double score, int support,
                            int seconds) {
        double distance = distance(here, target);
        double eta = Math.max(.5, distance / 4.0);
        if (eta <= seconds * 1.5)
            out.add(new PlayerPredictor.Prediction(technique, outcome, PlayerPredictor.grid(target),
                score, eta, support));
    }

    private static boolean enabled(Set<String> techniques, String name) {
        return techniques == null || techniques.contains(name);
    }

    private static PlayerPredictor.Cell cell(Sensors.Snapshot s) {
        return new PlayerPredictor.Cell(s.x(), s.y(), s.z());
    }

    private static boolean near(PlayerPredictor.Cell a, PlayerPredictor.Cell b, int radius) {
        return distance(a, b) <= radius;
    }

    private static double distance(PlayerPredictor.Cell a, PlayerPredictor.Cell b) {
        return Math.sqrt(Math.pow(a.x() - b.x(), 2) + Math.pow(a.y() - b.y(), 2)
            + Math.pow(a.z() - b.z(), 2));
    }

    private static PlayerPredictor.Cell parseCell(String value) {
        if (value == null) return null;
        String[] parts = value.trim().split("[,; ]+");
        if (parts.length != 3) return null;
        try {
            return new PlayerPredictor.Cell(Integer.parseInt(parts[0]),
                Integer.parseInt(parts[1]), Integer.parseInt(parts[2]));
        } catch (NumberFormatException e) {
            return null;
        }
    }
}
