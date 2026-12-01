package lastnative.arena.mappo;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;
import java.util.function.IntSupplier;
import java.util.function.Supplier;
import lastnative.goap.Policy;

/**
 * One world's MAPPO side (Arena.mappo, null = off). Read from system properties, so no config field changes:
 *   -Darena.mappo=<weights.json> | random   the actor (random = uniform over the offered candidates)
 *   -Darena.mappo.mode=sample|greedy|shadow default sample; shadow = the planner decides as ever, the exact actor inputs and the planner's own pick are logged (behaviour cloning data, logp = 0)
 *   -Darena.mappo.k=3                       planner-ranked spots on offer for moves
 *   -Darena.mappo.out=<dir>                 experience files exp-<variant>-<seed>.bin (absent = nothing written)
 * Experience file (big-endian, java.io.DataOutputStream): header "MAPPO1" XN SN CN KINDS, then records:
 *   'R' round | 'Z' endTick kill | 'E' tick type value (0 damage dealt to the player, 1 kill, 2 Echo death, team events) | 'X' tick echo (that Echo's trajectory ends)
 *   'D' tick echo n chosen logp S[SN] C[CN] then n x (kind, x[XN]) (floats)
 */
public final class Mappo {
    private static volatile Net cached; private static volatile String cachedFor;

    final Net net; final boolean greedy, shadow; final int k;
    private final Random rng;
    private final DataOutputStream out;
    public long decisions;

    private Mappo(Net net, boolean greedy, boolean shadow, int k, long seed, DataOutputStream out) { this.net = net; this.greedy = greedy; this.shadow = shadow; this.k = k; this.rng = new Random(seed * 0x9E3779B97F4A7C15L + 5); this.out = out; }

    /** null when -Darena.mappo is not set. */
    public static Mappo of(String variant, long seed) {
        String w = System.getProperty("arena.mappo");
        if (w == null) return null;
        try {
            Net net = null;
            if (!w.equals("random")) synchronized (Mappo.class) { if (!w.equals(cachedFor)) { cached = Net.load(Path.of(w)); cachedFor = w; } net = cached; }
            DataOutputStream o = null;
            String dir = System.getProperty("arena.mappo.out");
            if (dir != null) {
                Files.createDirectories(Path.of(dir));
                o = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(Path.of(dir, "exp-" + variant + "-" + seed + ".bin")), 1 << 20));
                o.writeBytes("MAPPO1"); o.writeInt(Net.XN); o.writeInt(Net.SN); o.writeInt(Net.CN); o.writeInt(Net.KINDS);
            }
            return new Mappo(net, "greedy".equals(System.getProperty("arena.mappo.mode")), "shadow".equals(System.getProperty("arena.mappo.mode")), Integer.getInteger("arena.mappo.k", 3), seed, o);
        } catch (IOException e) { throw new UncheckedIOException(e); }
    }

    /** The policy of one Echo: index = its place in the arena's list (read at decision time), obs / critic = what it knows / what only the trainer's critic sees. */
    public Policy policy(IntSupplier index, Supplier<double[]> obs, Supplier<double[]> critic) {
        return new Policy() {
            @Override public int topSpots() { return k; }
            @Override public boolean shadow() { return shadow; }
            @Override public void observe(long tick, List<String> names, int[] kinds, double[][] x, int planned) {
                if (out == null || planned < 0) return;
                decisions++;
                write(tick, index.getAsInt(), x.length, planned, 0, obs.get(), critic.get(), kinds, x);
            }
            @Override public int choose(long tick, List<String> names, int[] kinds, double[][] x) {
                int n = x.length;
                double[] s = obs.get();
                double[] p;
                if (net == null) { p = new double[n]; java.util.Arrays.fill(p, 1.0 / n); }
                else p = net.probs(s, x, kinds);
                int pick = 0;
                if (greedy) { for (int i = 1; i < n; i++) if (p[i] > p[pick]) pick = i; }
                else { double u = rng.nextDouble(), c = 0; pick = n - 1; for (int i = 0; i < n; i++) { c += p[i]; if (u < c) { pick = i; break; } } }
                decisions++;
                if (out != null) write(tick, index.getAsInt(), n, pick, Math.log(Math.max(1e-30, p[pick])), s, critic.get(), kinds, x);
                return pick;
            }
        };
    }

    private void write(long tick, int echo, int n, int pick, double logp, double[] s, double[] c, int[] kinds, double[][] x) {
        try {
            out.writeByte('D'); out.writeInt((int) tick); out.writeShort(echo); out.writeShort(n); out.writeShort(pick); out.writeFloat((float) logp);
            for (double v : s) out.writeFloat((float) v);
            for (double v : c) out.writeFloat((float) v);
            for (int i = 0; i < n; i++) { out.writeByte(kinds[i]); for (double v : x[i]) out.writeFloat((float) v); }
        } catch (IOException e) { throw new UncheckedIOException(e); }
    }

    public void roundStart(int round) { if (out == null) return; try { out.writeByte('R'); out.writeInt(round); } catch (IOException e) { throw new UncheckedIOException(e); } }
    public void roundEnd(long tick, boolean kill) { if (out == null) return; try { out.writeByte('Z'); out.writeInt((int) tick); out.writeByte(kill ? 1 : 0); } catch (IOException e) { throw new UncheckedIOException(e); } }
    public void event(long tick, int type, double value) { if (out == null) return; try { out.writeByte('E'); out.writeInt((int) tick); out.writeByte(type); out.writeFloat((float) value); } catch (IOException e) { throw new UncheckedIOException(e); } }
    public void died(long tick, int echo) { if (out == null) return; try { out.writeByte('X'); out.writeInt((int) tick); out.writeShort(echo); } catch (IOException e) { throw new UncheckedIOException(e); } }
    public void close() { if (out == null) return; try { out.flush(); out.close(); } catch (IOException e) { throw new UncheckedIOException(e); } }
}
