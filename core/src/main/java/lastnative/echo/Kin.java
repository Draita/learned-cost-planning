package lastnative.echo;

import com.google.gson.Gson;
import lastnative.core.Api.Vec;
import java.util.*;

/** One Echo's memory of individual kin. Data only from own perception (observe) and messages (told); never live entities. */
public final class Kin {
    public static final int CAP = 32;
    static final double TOLD = .8, MIN = .1, SPEED = .2, DRIFT_CAP = 64;
    static final long HALF = 6000;
    /** Health not yet reported. Never NaN: gson refuses to persist it (crash 2026-11-29). */
    public static final double UNKNOWN = -1;
    static double hp(double h) { return Double.isFinite(h) ? h : UNKNOWN; }

    public record Entry(UUID id, Population.Key territory, Vec at, String dim, long seen, double health, String activity,
                        String intent, double confidence, int sent, int received, int helped, int failed) {
        /** Last known gap plus how far it may have walked since, capped. */
        public double distance(Vec self, long now) { return at.dist(self) + Math.min(DRIFT_CAP, SPEED * Math.max(0, now - seen)); }
        public double conf(long now) { return confidence * Math.pow(.5, Math.max(0, now - seen) / (double) HALF); }
    }

    private UUID owner;
    private final Map<UUID, Entry> m = new LinkedHashMap<>();

    public Kin(UUID owner) { this.owner = owner; }

    private Entry of(UUID id) { return m.getOrDefault(id, new Entry(id, null, null, "", 0, UNKNOWN, "", "", 0, 0, 0, 0, 0)); }

    private void put(Entry e, long now) {
        m.put(e.id(), e);
        while (m.size() > CAP) m.values().stream().filter(x -> !x.id().equals(e.id())).min(Comparator.comparingDouble(x -> x.conf(now)))
            .ifPresent(x -> m.remove(x.id()));
    }

    public void observe(UUID id, Population.Key terr, Vec at, String dim, double health, String activity, long now) {
        if (id.equals(owner)) return;
        Entry o = of(id);
        put(new Entry(id, terr, at, dim, now, hp(health), activity, o.intent(), 1, o.sent(), o.received(), o.helped(), o.failed()), now);
    }

    public void told(UUID from, Signal s, Signal.Payload p, Population.Key fromTerr, Vec senderAt, long now) {
        if (from.equals(owner)) return;
        Entry o = of(from);
        boolean upd = senderAt != null && (o.at() == null || o.conf(now) <= TOLD || o.seen() > now); // never overwrite a sharper own sighting
        double health = o.health();
        String act = o.activity(), intent = o.intent();
        if (p != null && s != null) switch (s) {
            case STATUS -> {
                if (Double.isFinite(p.health())) health = p.health();
                if (p.intent() != null) { intent = p.intent(); act = p.intent(); }
            }
            case HUNT_JOIN, ROLE_CLAIM -> { act = "hunt"; intent = p.role() != null ? p.role() : "hunt"; }
            default -> { }
        }
        put(new Entry(from, upd && fromTerr != null ? fromTerr : o.territory(), upd ? senderAt : o.at(), o.dim(),
            upd ? now : o.seen(), health, act, intent, upd ? TOLD : o.confidence(), o.sent(), o.received() + 1, o.helped(), o.failed()), now);
    }

    private void edit(UUID id, int sent, int helped, int failed) {
        Entry o = m.get(id);
        if (o != null) m.put(id, new Entry(id, o.territory(), o.at(), o.dim(), o.seen(), o.health(), o.activity(), o.intent(),
            o.confidence(), o.sent() + sent, o.received(), o.helped() + helped, o.failed() + failed));
    }

    public void sentTo(UUID id) { edit(id, 1, 0, 0); }
    public void coop(UUID id, boolean success) { edit(id, 0, success ? 1 : 0, success ? 0 : 1); }

    public Entry get(UUID id) { return m.get(id); }
    public Collection<Entry> all() { return List.copyOf(m.values()); }
    public void forget(UUID id) { m.remove(id); }

    public List<Entry> near(Vec self, double r, long now, int max) {
        return m.values().stream().filter(e -> e.at() != null && e.conf(now) > MIN && e.distance(self, now) <= r)
            .sorted(Comparator.comparingDouble(e -> e.distance(self, now))).limit(max).toList();
    }

    public List<Entry> territory(Population.Key k, long now) {
        return m.values().stream().filter(e -> k.equals(e.territory()) && e.conf(now) > MIN).toList();
    }

    public String save() { return new com.google.gson.GsonBuilder().serializeSpecialFloatingPointValues().create().toJson(this); }

    public static Kin load(UUID owner, String s) {
        Kin k = s == null || s.isBlank() ? null : new Gson().fromJson(s, Kin.class);
        if (k == null) return new Kin(owner);
        k.owner = owner;
        return k;
    }
}
