package lastnative.echo;

import com.google.gson.Gson;
import java.util.*;
import java.util.function.Predicate;

/**
 * Regional population (spec 4.6): deterministic seeding from (world seed, region), tombstones, births, deaths, split, merge,
 * abandonment, travel between regions, resistance. Needs no chunks. Only instantiated regions exist. No ML.
 */
public final class Population {
    public record Key(int x, int z) {
        String text() { return x + "," + z; }
        public double blocks(Key o, double size) { return Math.hypot(x - o.x, z - o.z) * size; }
    }
    public record Rules(double regionSize, double safeRadius, double ramp, int hardMax, double emptyChance, long step,
                        long maturity, long birthInterval, double birthChance, double envDeath, long expeditionInterval,
                        double expeditionChance, double speed, double resistanceHalfLife) {
        public static final Rules DEFAULT = new Rules(512, 384, 6000, 12, .35, 1200, 24000, 24000, .3, .001, 72000, .25, .2, 72000);
    }
    /** Map bounds (BigMap): regions failing this are never created, travelled to or found. Default accepts all. */
    public static java.util.function.Predicate<Key> inWorld = k -> true;
    /** Hook (BigMap hive layer): per-region capacity bypassing the default formula and hardMax; null or <= 0 = default. */
    public static java.util.function.ToIntFunction<Key> capacityOverride = null;
    public record Member(UUID id, long born) {}
    public enum What { SEEDED, BIRTH, DEATH, DEPART, ARRIVE, FAILED }
    /** The caller creates, moves or removes the matching virtual record. */
    public record Event(What what, UUID id, Key region, long tick) {}
    public record Group(List<Member> members, Key from, Key to, long departed, long arrives, String why) {}

    public static final class Cell {
        Key key;
        int capacity, reserved;
        final List<Member> members = new ArrayList<>();
        /** opened + births + arrivals - deaths - departures = members.size() */
        public int opened, births, arrivals, deaths, departures;
        boolean tombstone;
        double suitability = .5;
        long lastBirth, lastExpedition, resistanceAt;
        double resistance;
        public Key key() { return key; }
        public int size() { return members.size(); }
        public int capacity() { return capacity; }
        public int reserved() { return reserved; }
        /** Emptied. Seeding never refills it; only travellers can. */
        public boolean tombstone() { return tombstone; }
        public List<Member> members() { return Collections.unmodifiableList(members); }
        public boolean balanced() { return opened + births + arrivals - deaths - departures == members.size(); }
    }

    private Rules rules;
    private long worldSeed, lastStep, serial, rng;
    private final Map<String, Cell> cells = new LinkedHashMap<>();
    private final List<Group> travelling = new ArrayList<>();
    private final Map<UUID, Long> baseVisited = new HashMap<>();
    /** Colony tunables from EchoConfig via colony(); fromJson restores defaults for older saves. */
    private int average = 6, worldCap = 400;
    private double deathPenalty = 1, expansion = 1500;
    private List<Key> bases = new ArrayList<>();

    public Population(long worldSeed, Rules rules, long now) {
        this.worldSeed = worldSeed; this.rules = rules; this.lastStep = now; this.rng = mix(worldSeed ^ 0x5eed);
    }

    static long mix(long z) {
        z += 0x9E3779B97F4A7C15L;
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }
    static double unit(long h) { return (h >>> 11) * 0x1.0p-53; }
    private double next() { rng += 0x9E3779B97F4A7C15L; return unit(mix(rng)); }

    public Rules rules() { return rules; }
    /** Live change (/echo reload): applies from the next step; members, tombstones and resistance are kept. */
    public void rules(Rules r) { rules = r; }
    public Key keyAt(double x, double z) { return new Key((int) Math.floor(x / rules.regionSize()), (int) Math.floor(z / rules.regionSize())); }
    public Cell cell(Key k) { return cells.get(k.text()); }
    public Collection<Cell> cells() { return Collections.unmodifiableCollection(cells.values()); }
    public List<Group> travelling() { return List.copyOf(travelling); }
    public int total() { return cells.values().stream().mapToInt(Cell::size).sum() + travelling.stream().mapToInt(g -> g.members().size()).sum(); }

    /** Seeds a region once; a region that exists (also an emptied one) is returned untouched. */
    public Cell instantiate(Key k, long now, List<Event> out) { return instantiate(k, now, out, true); }

    /** seed = false: a travel target the player never approached is founded empty; travellers never conjure natives (no runaway). */
    private Cell instantiate(Key k, long now, List<Event> out, boolean seed) {
        Cell c = cells.get(k.text());
        if (c != null) return c;
        c = new Cell();
        c.key = k;
        long h = mix(mix(worldSeed ^ k.x() * 0x632BE59BD9B4E019L) ^ k.z() * 0x9E3779B97F4A7C15L);
        double dist = Math.hypot((k.x() + .5) * rules.regionSize(), (k.z() + .5) * rules.regionSize());
        double far = Math.max(0, Math.min(1, (dist - rules.safeRadius()) / rules.ramp()));
        c.suitability = .25 + .5 * unit(mix(h + 3));
        c.capacity = capacity(c, 1);
        if (seed && dist >= rules.safeRadius() && unit(mix(h + 2)) >= rules.emptyChance()) {
            int n = Math.max(2, Math.min(c.capacity, (int) Math.round(c.capacity * (.4 + .4 * far))));
            for (int i = 0; i < n; i++) {
                Member m = new Member(new UUID(mix(h + 10 + i), mix(h + 1000 + i)), now - rules.maturity());
                c.members.add(m);
                if (out != null) out.add(new Event(What.SEEDED, m.id(), k, now));
            }
        }
        c.opened = c.members.size();
        c.lastBirth = c.lastExpedition = c.resistanceAt = now;
        cells.put(k.text(), c);
        return c;
    }

    /** A member that already exists (debug spawn): joins the region's cell as an adult and counts as a birth. */
    public void adopt(Key k, UUID id, long now, List<Event> out) {
        Cell c = instantiate(k, now, out);
        c.members.add(new Member(id, now - rules.maturity()));
        c.births++;
    }

    /** Carrying capacity: average colony at mean suitability, a little more far out, shrunk by crowding; never above max. */
    int capacity(Cell c, double density) {
        if (capacityOverride != null) { int v = capacityOverride.applyAsInt(c.key); if (v > 0) return v; }
        double dist = Math.hypot((c.key.x() + .5) * rules.regionSize(), (c.key.z() + .5) * rules.regionSize());
        double far = Math.max(0, Math.min(1, (dist - rules.safeRadius()) / rules.ramp()));
        double crowd = 1 / (1 + Math.max(0, density - 1));
        return (int) Math.max(2, Math.min(rules.hardMax(), Math.round(average * 2 * c.suitability * (.75 + .5 * far) * crowd)));
    }

    /** Members in the 3x3 block around a cell over the average colony size: 1 = at average. */
    double density(Cell c) {
        int n = 0;
        for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) {
            Cell o = cells.get((c.key.x() + i) + "," + (c.key.z() + j));
            if (o != null) n += o.size();
        }
        return n / (9.0 * average);
    }

    /** Colony tunables (EchoConfig.apply): average colony size, resistance added per death, expansion distance in blocks. */
    public void colony(int average, double deathPenalty, double expansionDistance) {
        this.average = Math.max(1, average);
        this.deathPenalty = Math.max(0, deathPenalty);
        this.expansion = Math.max(rules.regionSize(), expansionDistance);
    }

    /** Ecological limit on the whole population: no new clusters are founded above it (recolonising and splitting still work). */
    public void worldCap(int cap) { worldCap = Math.max(1, cap); }

    /** Known player base: long-distance expeditions may found clusters near it. */
    public void knownBase(double x, double z) { Key k = keyAt(x, z); if (!bases.contains(k)) bases.add(k); }
    public List<Key> knownBases() { return List.copyOf(bases); }

    /** 1 + resistance: scales territorial aggression after defeats; 1 for an unknown region. */
    public double aggression(Key k, long now) { Cell c = cell(k); return c == null ? 1 : 1 + resistance(c, now); }

    /** Approach: instantiate every region within radius blocks of a position. */
    public List<Event> around(double x, double z, double radius, long now) {
        List<Event> out = new ArrayList<>();
        Key a = keyAt(x - radius, z - radius), b = keyAt(x + radius, z + radius);
        for (int i = a.x(); i <= b.x(); i++) for (int j = a.z(); j <= b.z(); j++) if (inWorld.test(new Key(i, j))) instantiate(new Key(i, j), now, out);
        return out;
    }

    public int adults(Cell c, long now) { return (int) c.members.stream().filter(m -> now - m.born() >= rules.maturity()).count(); }

    public double resistance(Cell c, long now) { return c.resistance * Math.pow(.5, (now - c.resistanceAt) / rules.resistanceHalfLife()); }

    /** A server-confirmed death, in a region or on the road. False for an unknown or already dead ID. */
    public boolean die(UUID id, long now) {
        for (Cell c : cells.values()) {
            if (!c.members.removeIf(m -> m.id().equals(id))) continue;
            c.deaths++;
            c.resistance = resistance(c, now) + deathPenalty;
            c.resistanceAt = now;
            abandonIfEmpty(c);
            return true;
        }
        for (int i = 0; i < travelling.size(); i++) {
            Group g = travelling.get(i);
            List<Member> left = new ArrayList<>(g.members());
            if (!left.removeIf(m -> m.id().equals(id))) continue;
            cells.get(g.to().text()).reserved--;
            if (left.isEmpty()) travelling.remove(i);
            else travelling.set(i, new Group(left, g.from(), g.to(), g.departed(), g.arrives(), g.why()));
            return true;
        }
        return false;
    }

    private void abandonIfEmpty(Cell c) { if (c.members.isEmpty()) c.tombstone = true; }

    /** Up to n adults leave now and arrive after walking there. Null when there is nobody to send or no room to reserve. */
    public Group send(Key from, Key to, int n, long now, String why, List<Event> out) {
        Cell a = cell(from);
        if (a == null || from.equals(to) || n <= 0 || !inWorld.test(to)) return null;
        Cell b = instantiate(to, now, out, false);
        int room = Math.min(n, b.capacity - b.size() - b.reserved);
        List<Member> go = a.members.stream().filter(m -> now - m.born() >= rules.maturity()).limit(Math.max(0, room)).toList();
        if (go.isEmpty()) return null;
        a.members.removeAll(go);
        a.departures += go.size();
        b.reserved += go.size();
        Group g = new Group(go, from, to, now, now + (long) Math.ceil(from.blocks(to, rules.regionSize()) / rules.speed()), why);
        travelling.add(g);
        for (Member m : go) if (out != null) out.add(new Event(What.DEPART, m.id(), from, now));
        abandonIfEmpty(a);
        return g;
    }

    /** A probabilistic scouting visit to a player base, with a minimum interval per base; never on a timer alone. */
    public Group expedition(UUID base, Key from, Key to, long now, List<Event> out) {
        Long last = baseVisited.get(base);
        Cell a = cell(from);
        if (a == null || (last != null && now - last < rules.expeditionInterval()) || adults(a, now) < 3) return null;
        if (next() >= rules.expeditionChance() / (1 + resistance(instantiate(to, now, out, false), now))) return null;
        Group g = send(from, to, 1, now, "expedition", out);
        if (g != null) baseVisited.put(base, now);
        return g;
    }

    /** Runs whole steps of world time up to now, at most maxSteps; the remainder is carried to the next call. */
    public List<Event> advance(long now, Predicate<Key> threatened, int maxSteps) {
        List<Event> out = new ArrayList<>();
        for (int i = 0; i < maxSteps && now - lastStep >= rules.step(); i++) {
            lastStep += rules.step();
            arrive(lastStep, out);
            for (Cell c : List.copyOf(cells.values())) live(c, lastStep, threatened.test(c.key), out);
        }
        return out;
    }

    private void arrive(long t, List<Event> out) {
        for (Iterator<Group> it = travelling.iterator(); it.hasNext(); ) {
            Group g = it.next();
            if (g.arrives() > t) continue;
            it.remove();
            Cell b = cells.get(g.to().text());
            b.reserved -= g.members().size();
            for (Member m : g.members()) {
                if (b.size() < b.capacity) { b.members.add(m); b.arrivals++; b.tombstone = false; out.add(new Event(What.ARRIVE, m.id(), b.key, t)); }
                else out.add(new Event(What.FAILED, m.id(), b.key, t)); // lost on the road: declared, not silently kept
            }
        }
    }

    private void live(Cell c, long t, boolean threatened, List<Event> out) {
        if (c.members.isEmpty()) return;
        c.capacity = capacity(c, density(c));
        for (Member m : List.copyOf(c.members)) if (next() < rules.envDeath()) {
            c.members.remove(m);
            c.deaths++;
            out.add(new Event(What.DEATH, m.id(), c.key, t));
        }
        int adults = adults(c, t);
        double ratio = (c.size() + c.reserved) / (double) c.capacity; // logistic: births fade as the colony nears capacity
        double slow = 1 / (1 + Math.exp(10 * (ratio - .5)));
        if (!threatened && adults >= 2 && c.size() + c.reserved < c.capacity && t - c.lastBirth >= rules.birthInterval() && next() < rules.birthChance() * slow) {
            serial++;
            Member m = new Member(new UUID(mix(worldSeed + serial), mix(worldSeed - serial * 31)), t);
            c.members.add(m);
            c.births++;
            c.lastBirth = t;
            out.add(new Event(What.BIRTH, m.id(), c.key, t));
        }
        abandonIfEmpty(c);
        if (c.members.isEmpty() || threatened || t - c.lastExpedition < rules.expeditionInterval() / 4) return;
        if (c.size() == 1 && c.reserved == 0) { // below viability: join a living neighbour
            Cell to = neighbour(c, t, o -> o.size() >= 1 && o.size() + o.reserved < o.capacity);
            if (to != null && send(c.key, to.key, 1, t, "merge", out) != null) c.lastExpedition = t;
        } else if (c.size() > c.capacity) { // overcrowded (capacity fell): migrate the excess
            Cell to = neighbour(c, t, o -> o.size() + o.reserved + 1 <= o.capacity);
            if (to != null && send(c.key, to.key, c.size() - c.capacity, t, "migrate", out) != null) c.lastExpedition = t;
        } else if (c.size() >= c.capacity) { // full: split into a neighbour, else found a cluster far away (world cap permitting)
            Cell to = neighbour(c, t, o -> o.size() + o.reserved + 2 <= o.capacity);
            if (to != null) { if (send(c.key, to.key, c.size() / 3, t, "split", out) != null) c.lastExpedition = t; }
            else if (total() < worldCap && next() < rules.expeditionChance() / (1 + resistance(c, t)) && found(c, t, out) != null) c.lastExpedition = t;
        } else if (adults >= 4) { // recolonise an emptied neighbour, else found a cluster far away
            Cell to = neighbour(c, t, o -> o.size() == 0 && o.reserved == 0);
            if (to != null) {
                if (next() < rules.expeditionChance() / (1 + resistance(to, t)) && send(c.key, to.key, 2, t, "recolonise", out) != null) c.lastExpedition = t;
            }
        }
    }

    /** Long-distance expedition founding a cluster: a known player base half the time, else the least resisted of three bearings
     *  at expansion distance (redirected away from defeats). Emptied regions only, as tombstones are recolonised by travellers. */
    Group found(Cell from, long t, List<Event> out) {
        Key to = null;
        if (!bases.isEmpty() && next() < .5) to = bases.get((int) (next() * bases.size()));
        else {
            double best = Double.MAX_VALUE, cx = (from.key.x() + .5) * rules.regionSize(), cz = (from.key.z() + .5) * rules.regionSize();
            for (int i = 0; i < 3; i++) {
                double a = next() * Math.PI * 2, d = expansion * (1 + next());
                Key k = keyAt(cx + Math.cos(a) * d, cz + Math.sin(a) * d);
                if (!inWorld.test(k)) continue;
                Cell o = cells.get(k.text());
                if (o != null && o.size() > 0) continue;
                double r = o == null ? 0 : resistance(o, t);
                if (r < best) { best = r; to = k; }
            }
        }
        if (to == null || to.equals(from.key)) return null;
        return send(from.key, to, 2, t, "found", out);
    }

    /** Adjacent instantiated region that fits, least resisted first; the unvisited world is never created here. */
    Cell neighbour(Cell c, long t, Predicate<Cell> fits) {
        Cell best = null;
        for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) {
            Cell o = i == 0 && j == 0 ? null : cells.get((c.key.x() + i) + "," + (c.key.z() + j));
            if (o != null && inWorld.test(o.key) && fits.test(o) && (best == null || resistance(o, t) < resistance(best, t))) best = o;
        }
        return best;
    }

    public String toJson() { return new com.google.gson.GsonBuilder().serializeSpecialFloatingPointValues().create().toJson(this); }
    public static Population fromJson(String json) {
        Population p = new Gson().fromJson(json, Population.class);
        if (p.average <= 0) p.average = 6; // saves from before colony tunables existed
        if (p.expansion <= 0) p.expansion = 1500;
        if (p.worldCap <= 0) p.worldCap = 400;
        if (p.bases == null) p.bases = new ArrayList<>();
        return p;
    }
}
