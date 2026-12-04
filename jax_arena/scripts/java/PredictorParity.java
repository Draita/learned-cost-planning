import java.util.*;
import playerpredictor.PlayerPredictor;
import playerpredictor.Sensors;

/** Java side of tests/test_predictor.py: feeds the Arena's live predictor (PlayerPredictor(15, 30, 60), all techniques, no openings) a scripted
 *  1 Hz player trail as Arena.feedLive does (HuntBrain.snapshot: gaze = raycast = cell(pos + 4 look)) and prints, per step, the trail input and
 *  every prediction (technique, destination, probability, eta).
 *  Build/run (repo echo_entity/): javac -cp libs/player-predictor-1.0.0.jar -d build/pp jax_arena/scripts/java/PredictorParity.java
 *    && java -cp build/pp;libs/player-predictor-1.0.0.jar PredictorParity > jax_arena/tests/data/predictor_java.txt */
public final class PredictorParity {
    public static void main(String[] a) {
        var pred = new PlayerPredictor(List.of(15, 30, 60), PlayerPredictor.TECHNIQUES);
        Random r = new Random(7);
        double x = 10.3, y = 64, z = 20.7, yaw = 0;
        int steps = a.length > 0 ? Integer.parseInt(a[0]) : 600;
        for (int i = 0; i < steps; i++) {
            long tick = 20L * (i + 1);
            // scripted walk: legs of straight motion, pauses, a back-and-forth patrol (revisits), and a ramp in y
            int phase = (i / 12) % 6;
            double sp = phase == 2 ? 0 : phase == 4 ? 5.5 : 3.0;
            if (phase == 3) yaw = Math.PI * ((i / 6) % 2);            // patrol: turn around every 6 s
            else if (i % 12 == 0) yaw += (r.nextDouble() - .3) * 2.2;  // new leg heading
            double lx = -Math.sin(yaw), lz = Math.cos(yaw);
            x += lx * sp; z += lz * sp; if (phase == 5) y += .5;
            int bx = (int) Math.floor(x), by = (int) Math.floor(y), bz = (int) Math.floor(z);
            var g = new PlayerPredictor.Cell((int) Math.floor(x + 4 * lx), (int) Math.floor(y), (int) Math.floor(z + 4 * lz));
            var s = new Sensors.Snapshot(tick, bx, by, bz, Map.of("activity", "walk", "armed", "false"), Map.of(), List.of(), g, g);
            var v = pred.observe(s);
            System.out.println("S " + tick + " " + bx + " " + by + " " + bz + " " + g.x() + " " + g.y() + " " + g.z());
            for (var e : new TreeMap<>(v.predictions()).entrySet()) for (var p : e.getValue()) {
                if (p.technique().equals("rules") || p.destination() == null) continue;
                System.out.printf(Locale.ROOT, "P %d %s %d %d %d %.9f %.9f %d%n", e.getKey(), p.technique(), p.destination().x(), p.destination().y(), p.destination().z(), p.probability(), p.etaSeconds(), p.support());
            }
        }
    }
}
