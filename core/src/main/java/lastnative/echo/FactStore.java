package lastnative.echo;

import com.google.gson.Gson;
import java.util.*;

/** One Echo's facts, keyed by subject UUID, with a fixed cap. Plain fields so gson can persist it as is. */
public final class FactStore {
    public static final int CAP = 64;
    /** A told fact is judged against a direct observation made within WINDOW ticks of it; SLACK blocks on top of both radii. */
    static final long WINDOW = 200;
    static final double SLACK = 8;

    private UUID owner;
    private int cap;
    private final Map<UUID, List<Fact>> bySubject = new LinkedHashMap<>();
    /** sender -> {facts confirmed, facts failed} */
    private final Map<UUID, double[]> senders = new LinkedHashMap<>();

    private Kin kin;
    public Kin kin() { if (kin == null) kin = new Kin(owner); return kin; }

    public FactStore(UUID owner) { this(owner, CAP); }
    public FactStore(UUID owner, int cap) { this.owner = owner; this.cap = cap; }

    public UUID owner() { return owner; }
    public int size() { return bySubject.values().stream().mapToInt(List::size).sum(); }
    public List<Fact> all() { return bySubject.values().stream().flatMap(List::stream).toList(); }
    public List<Fact> about(UUID subject) { return List.copyOf(bySubject.getOrDefault(subject, List.of())); }

    /** 1 for an untested sender, falling as its facts keep failing. */
    public double trust(UUID sender) {
        double[] t = senders.get(sender);
        return t == null ? 1 : (2 + t[0]) / (2 + t[0] + t[1]);
    }

    private boolean direct(Fact f) { return f.source() == Fact.Source.SEEN && owner.equals(f.observer()) && owner.equals(f.sender()); }

    /** Adds a perceived or received fact. False when it changed nothing worth passing on. */
    public boolean add(Fact f, long now) {
        if (f.expiry() <= now) return false;
        if (owner.equals(f.observer()) && !owner.equals(f.sender())) return false; // own report coming back is no confirmation
        List<Fact> list = bySubject.computeIfAbsent(f.subject(), k -> new ArrayList<>());
        for (int i = 0; i < list.size(); i++) {
            Fact old = list.get(i);
            if (!old.origin().equals(f.origin())) continue;
            // same origin counts once; a second copy can only lower confidence or shorten life, never change the source
            list.set(i, new Fact(old.origin(), old.observer(), old.sender(), old.kind(), old.subject(), old.at(), old.dim(),
                old.seenTick(), Math.min(old.confidence(), f.confidence()), old.radius(), Math.min(old.expiry(), f.expiry()), old.source(), old.due()));
            return false;
        }
        if (direct(f)) {
            list.removeIf(o -> {
                if (!o.kind().equals(f.kind()) || o.seenTick() > f.seenTick()) return false;
                if (!direct(o)) judge(o, f);
                return true;
            });
        } else {
            for (Fact o : list) if (direct(o) && o.kind().equals(f.kind()) && f.seenTick() <= o.seenTick()) { judge(f, o); return false; }
        }
        // one witness, one current report per subject, kind and source
        for (Fact o : list) if (sameWitness(o, f) && o.seenTick() > f.seenTick()) return false;
        list.removeIf(o -> sameWitness(o, f));
        list.add(f);
        boolean kept = true;
        while (size() > cap) kept &= evict(now) != f;
        return kept;
    }

    private static boolean sameWitness(Fact a, Fact b) {
        return a.kind().equals(b.kind()) && a.observer().equals(b.observer()) && a.source() == b.source();
    }

    private void judge(Fact told, Fact truth) {
        if (told.source() == Fact.Source.PREDICTED || owner.equals(told.sender()) || Math.abs(truth.seenTick() - told.seenTick()) > WINDOW) return;
        boolean ok = told.dim().equals(truth.dim()) && told.at().dist(truth.at()) <= told.radius() + truth.radius() + SLACK;
        senders.computeIfAbsent(told.sender(), k -> new double[2])[ok ? 0 : 1]++;
    }

    /** The holder looked at the fact's spot soon after and found nothing: drop it and discount its sender. */
    public void refute(Fact f, long now) {
        List<Fact> list = bySubject.get(f.subject());
        if (list == null || !list.removeIf(o -> o.origin().equals(f.origin()))) return;
        if (f.source() != Fact.Source.PREDICTED && !owner.equals(f.sender()) && now - f.seenTick() <= WINDOW)
            senders.computeIfAbsent(f.sender(), k -> new double[2])[1]++;
    }

    /** relevance x freshness */
    double score(Fact f, long now) {
        double source = switch (f.source()) { case SEEN -> 1; case HEARD -> .7; case TOLD -> .6; case PREDICTED -> .3; };
        double fresh = Math.max(0, f.expiry() - now) / (double) Math.max(1, f.expiry() - f.seenTick());
        return f.confidence() * trust(f.sender()) * source * fresh;
    }

    private Fact evict(long now) {
        Fact worst = all().stream().min(Comparator.comparingDouble(f -> score(f, now))).orElseThrow();
        bySubject.get(worst.subject()).removeIf(o -> o == worst);
        bySubject.values().removeIf(List::isEmpty);
        return worst;
    }

    public void expire(long now) {
        for (List<Fact> l : bySubject.values()) l.removeIf(f -> f.expiry() <= now);
        bySubject.values().removeIf(List::isEmpty);
    }

    /** Freshest observed beats any forecast; ties by trusted confidence. Null when nothing is known. */
    public Fact best(UUID subject, String kind, long now) {
        return bySubject.getOrDefault(subject, List.of()).stream().filter(f -> f.expiry() > now && f.kind().equals(kind))
            .max(Comparator.<Fact>comparingInt(f -> f.source() == Fact.Source.PREDICTED ? 0 : 1).thenComparingLong(Fact::seenTick)
                .thenComparingDouble(f -> f.confidence() * trust(f.sender()))).orElse(null);
    }

    /** 0 = just seen and sure, 1 = nothing known. */
    public double uncertainty(UUID subject, String kind, long now) {
        Fact f = best(subject, kind, now);
        return f == null ? 1 : 1 - Math.min(1, score(f, now));
    }

    public String toJson() { return new com.google.gson.GsonBuilder().serializeSpecialFloatingPointValues().create().toJson(this); }
    public static FactStore fromJson(String json) { return new Gson().fromJson(json, FactStore.class); }
}
