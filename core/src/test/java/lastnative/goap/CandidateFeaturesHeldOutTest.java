package lastnative.goap;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.google.gson.JsonParser;
import java.nio.file.*;
import java.util.*;
import org.junit.jupiter.api.Test;

/** C7 held-out check on a real hunter journal (env C7_JOURNAL): per-candidate features vs context only; skipped without one. */
class CandidateFeaturesHeldOutTest {
    record R(String kind, double[] x, boolean y) {}

    @Test void heldOutGain() throws Exception {
        String f = System.getenv("C7_JOURNAL");
        assumeTrue(f != null && Files.exists(Path.of(f)));
        List<R> rows = new ArrayList<>();
        for (String l : Files.readAllLines(Path.of(f))) {
            try {
                var j = JsonParser.parseString(l).getAsJsonObject();
                if (!j.has("kind")) continue;
                String r = j.get("result").getAsString();
                if (!r.equals("SUCCESS") && !r.equals("FAILURE")) continue;
                var a = j.getAsJsonArray("x");
                double[] x = new double[HuntPlanner.FEATURES];
                Arrays.fill(x, Double.NaN);
                for (int i = 0; i < Math.min(a.size(), x.length); i++) if (!a.get(i).isJsonNull()) x[i] = a.get(i).getAsDouble();
                rows.add(new R(j.get("kind").getAsString(), x, r.equals("SUCCESS")));
            } catch (RuntimeException e) { /* skip broken line */ }
        }
        int cut = rows.size() * 7 / 10;
        double full = run(rows, cut, false), ctx = run(rows, cut, true);
        Map<String, double[]> t = new HashMap<>();
        double rate = 0;
        for (int i = 0; i < rows.size(); i++) {
            R r = rows.get(i);
            double[] c = t.computeIfAbsent(r.kind(), k -> new double[2]);
            if (i >= cut) { double p = (c[1] + 1) / (c[0] + 2); rate -= Math.log(r.y() ? p : 1 - p); }
            else { c[0]++; if (r.y()) c[1]++; }
        }
        rate /= rows.size() - cut;
        System.out.printf(Locale.ROOT, "C7 held-out: rows=%d test=%d logloss full=%.4f contextOnly=%.4f perActionRate=%.4f gain=%.1f%%%n",
            rows.size(), rows.size() - cut, full, ctx, rate, 100 * (ctx - full) / ctx);
    }

    static double run(List<R> rows, int cut, boolean mask) {
        var m = HuntBrain.moaFor(null);
        m.guard = false;
        double loss = 0;
        for (int i = 0; i < rows.size(); i++) {
            R r = rows.get(i);
            double[] x = r.x().clone();
            if (mask) Arrays.fill(x, HuntPlanner.SITUATION, x.length, Double.NaN);
            if (i >= cut) { double p = Math.min(1 - 1e-6, Math.max(1e-6, m.p(r.kind(), x))); loss -= Math.log(r.y() ? p : 1 - p); }
            else m.learn(r.kind(), x, r.y());
        }
        return loss / (rows.size() - cut);
    }
}
