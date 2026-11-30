package lastnative.echo;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.*;

/**
 * Research trace (observation only): one CSV row per Echo per sampled think tick, to see why Echoes rarely attack or never
 * together. Rows are built by the caller; this class only formats, appends (header once), flushes every FLUSH lines and stops
 * at the size cap. Not thread safe: server thread only.
 */
public final class ResearchTrace implements AutoCloseable {
    public static final List<String> COLUMNS = List.of(
        "tick", "echo", "territory", "player", "dist", "home_dist", "zone", "licensed", "activity", "goal", "plan", "replanned",
        "seen", "known", "approved", "roll", "chance", "pressure", "veto", "hold_fire", "may", "may_reason",
        "order", "strategy", "role", "intent", "attack_cost", "choice", "sig_out", "sig_in",
        "has_path", "in_reach", "strike", "landed", "echo_hp", "player_hp", "facing", "bearing");
    public static final long CAP = 50L * 1024 * 1024;
    public static final int FLUSH = 100;

    /** One row: columns not set stay empty. */
    public static final class Row {
        private final Map<String, String> v = new HashMap<>();
        public Row set(String col, String val) {
            if (!COLUMNS.contains(col)) throw new IllegalArgumentException("unknown column " + col);
            v.put(col, val == null ? "" : val);
            return this;
        }
        public Row set(String col, long val) { return set(col, Long.toString(val)); }
        public Row set(String col, boolean val) { return set(col, val ? "1" : "0"); }
        /** NaN or infinite stays empty. */
        public Row set(String col, double val) { return set(col, Double.isNaN(val) || Double.isInfinite(val) ? "" : String.format(Locale.ROOT, "%.2f", val)); }
        public String line() { return ResearchTrace.line(COLUMNS.stream().map(c -> v.getOrDefault(c, "")).toList()); }
    }

    public static String header() { return String.join(",", COLUMNS); }

    /** RFC 4180 quoting for fields holding a comma, quote or line break. */
    public static String line(List<String> fields) {
        StringBuilder b = new StringBuilder();
        for (int i = 0; i < fields.size(); i++) {
            if (i > 0) b.append(',');
            String f = fields.get(i);
            if (f.indexOf(',') >= 0 || f.indexOf('"') >= 0 || f.indexOf('\n') >= 0 || f.indexOf('\r') >= 0) b.append('"').append(f.replace("\"", "\"\"")).append('"');
            else b.append(f);
        }
        return b.toString();
    }

    private final Path file;
    private final long cap;
    private BufferedWriter out;
    private long size;
    private int pending;
    private boolean full;

    public ResearchTrace(Path file) { this(file, CAP); }
    public ResearchTrace(Path file, long cap) { this.file = file; this.cap = cap; }

    public Path file() { return file; }
    public boolean full() { return full; }

    public void write(Row row) {
        if (full) return;
        try {
            if (out == null) {
                if (file.getParent() != null) Files.createDirectories(file.getParent());
                size = Files.exists(file) ? Files.size(file) : 0;
                out = Files.newBufferedWriter(file, StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND);
                if (size == 0) { String h = header() + "\n"; out.write(h); size += h.length(); }
            }
            String l = row.line() + "\n";
            if (size + l.length() > cap) { full = true; close(); return; }
            out.write(l);
            size += l.length();
            if (++pending >= FLUSH) { out.flush(); pending = 0; }
        } catch (IOException e) {
            full = true;
            System.getLogger(ResearchTrace.class.getName()).log(System.Logger.Level.WARNING, "research trace stopped: " + e.getMessage());
        }
    }

    @Override public void close() {
        if (out == null) return;
        try { out.flush(); out.close(); } catch (IOException ignored) { }
        out = null;
        pending = 0;
    }
}
