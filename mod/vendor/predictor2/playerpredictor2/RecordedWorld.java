package playerpredictor2;

import com.google.gson.JsonObject;
import java.io.ByteArrayOutputStream;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.zip.DataFormatException;
import java.util.zip.Inflater;

/**
 * FloodSpace.World rebuilt from a recorder {@code kind:"blocks"} grid, plus the player's own later break/place events
 * applied as they come due in replay time ({@link #advance}). Outside the grid: not loaded / solid, like unloaded chunks.
 * Only terrain the player's client had loaded is ever exposed.
 */
final class RecordedWorld implements FloodSpace.World {
    private record Change(long tick, long cell, int tuple) {}
    private final int x0, y0, z0, sx, sy, sz, serial;
    private final char[] cells;
    private final List<boolean[]> flags = new ArrayList<>(); // solid, liquid, climbable, glass, unloaded
    private final List<int[]> ints = new ArrayList<>();       // door, sky
    private final List<Double> breaks = new ArrayList<>();
    private final Map<Long, Integer> changed = new HashMap<>();
    private final List<Change> pending = new ArrayList<>();
    private int applied;
    private final int air, placed;

    RecordedWorld(JsonObject row, int serial) {
        this.serial = serial;
        x0 = row.get("x0").getAsInt(); y0 = row.get("y0").getAsInt(); z0 = row.get("z0").getAsInt();
        sx = row.get("sx").getAsInt(); sy = row.get("sy").getAsInt(); sz = row.get("sz").getAsInt();
        for (var e : row.getAsJsonArray("palette")) add(e.getAsString());
        air = add("0,0,0,0,0,0.0,0");
        placed = add("1,0,0,0,0,1.5,0");
        byte[] raw = inflate(Base64.getDecoder().decode(row.get("data").getAsString()), sx * sy * sz * 2);
        cells = new char[sx * sy * sz];
        for (int i = 0; i < cells.length; i++) cells[i] = (char) ((raw[2 * i] & 0xff) | (raw[2 * i + 1] & 0xff) << 8);
    }

    private int add(String t) {
        if (t.equals("u")) { flags.add(new boolean[] {true, false, false, false, true}); ints.add(new int[] {0, UNKNOWN}); breaks.add(0.0); }
        else {
            String[] f = t.split(",");
            flags.add(new boolean[] {f[0].equals("1"), f[1].equals("1"), f[2].equals("1"), f[3].equals("1"), false});
            ints.add(new int[] {Integer.parseInt(f[4]), Integer.parseInt(f[6])});
            breaks.add(Double.parseDouble(f[5]));
        }
        return flags.size() - 1;
    }

    private static byte[] inflate(byte[] packed, int size) {
        var in = new Inflater();
        in.setInput(packed);
        var out = new ByteArrayOutputStream(size);
        byte[] buf = new byte[16384];
        try { while (!in.finished()) { int n = in.inflate(buf); if (n == 0 && in.needsInput()) break; out.write(buf, 0, n); } }
        catch (DataFormatException e) { throw new IllegalArgumentException("bad blocks row", e); }
        finally { in.end(); }
        if (out.size() != size) throw new IllegalArgumentException("blocks row has " + out.size() + " bytes, expected " + size);
        return out.toByteArray();
    }

    /** Queues the player's own break (air) or place (solid) at a block, effective from tick. */
    void change(long tick, int x, int y, int z, boolean place) { if (inside(x, y, z)) pending.add(new Change(tick, key(x, y, z), place ? placed : air)); }

    /** Applies queued changes up to tick. Replay calls this before each observation. */
    void advance(long tick) {
        while (applied < pending.size() && pending.get(applied).tick() <= tick) { var c = pending.get(applied++); changed.put(c.cell(), c.tuple()); }
    }

    private boolean inside(int x, int y, int z) { return x >= x0 && x < x0 + sx && y >= y0 && y < y0 + sy && z >= z0 && z < z0 + sz; }
    private static long key(int x, int y, int z) { return ((long) x & 0x3FFFFFF) << 38 | ((long) z & 0x3FFFFFF) << 12 | (y & 0xFFF); }
    private int tuple(int x, int y, int z) {
        Integer c = changed.isEmpty() ? null : changed.get(key(x, y, z));
        return c != null ? c : cells[((y - y0) * sz + (z - z0)) * sx + (x - x0)];
    }
    private int at(int x, int y, int z) { return inside(x, y, z) ? tuple(x, y, z) : -1; }

    @Override public long coverRevision() { return (long) serial << 20 | applied; }
    @Override public boolean loaded(int x, int z) { return inside(x, y0, z) && !flags.get(tuple(x, y0, z))[4]; }
    @Override public int sky(int x, int y, int z) { int t = at(x, y, z); return t < 0 ? UNKNOWN : ints.get(t)[1]; }
    @Override public boolean solid(int x, int y, int z) { int t = at(x, y, z); return t < 0 || flags.get(t)[0]; }
    @Override public boolean liquid(int x, int y, int z) { int t = at(x, y, z); return t >= 0 && flags.get(t)[1]; }
    @Override public boolean climbable(int x, int y, int z) { int t = at(x, y, z); return t >= 0 && flags.get(t)[2]; }
    @Override public boolean glass(int x, int y, int z) { int t = at(x, y, z); return t >= 0 && flags.get(t)[3]; }
    @Override public int door(int x, int y, int z) { int t = at(x, y, z); return t < 0 ? 0 : ints.get(t)[0]; }
    @Override public double breakSeconds(int x, int y, int z) { int t = at(x, y, z); return t < 0 ? 0 : breaks.get(t); }
}
