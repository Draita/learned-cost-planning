package lastnative.echo;

import lastnative.core.Api.Vec;
import java.util.*;

/**
 * The one dispatcher (spec 4.5): local acoustic range, novelty filter, per-actor cooldown, queue cap, hop limit, expiry,
 * and claims on (target, role). Mode SILENT and SHUFFLED are the ablation arms; both keep the same send bookkeeping.
 */
public final class Comms {
    public enum Type { SIGHTING, WARNING, HELP, INTENT, STRATEGY, ASK }
    public enum Mode { NORMAL, SILENT, SHUFFLED }
    public enum Status { SENT, EXPIRED, HOPS, COOLDOWN, NOT_NOVEL, SILENCED }
    public static final double RANGE = 32;
    public static final long COOLDOWN = 100;
    /** Inter-territory carry speed, blocks per tick (walking). */
    public static final double SPEED = 0.1;
    public static final int QUEUE = 16, MAX_HOPS = 3, POOL = 64;

    public record Claim(UUID target, String role, UUID owner, double cost, long expiry) {}
    /** to = null means everyone the scope reaches. terr = the territory concerned: destination for INTER, sender's otherwise. */
    public record Msg(UUID id, UUID from, UUID to, Type type, List<Fact> facts, Claim claim, int hops, long expiry,
                      Signal signal, Signal.Payload payload, Signal.Scope scope, Population.Key fromTerritory, Population.Key toTerritory) {
        private static final Map<Type, Signal> LEGACY = Map.of(Type.SIGHTING, Signal.PLAYER_SEEN, Type.WARNING, Signal.THREAT,
            Type.HELP, Signal.HELP, Type.INTENT, Signal.HUNT_CALL, Type.STRATEGY, Signal.STRATEGY_RESULT, Type.ASK, Signal.ASK);
        public static Msg of(UUID from, Type type, List<Fact> facts, Claim claim, long expiry) {
            return new Msg(UUID.randomUUID(), from, null, type, List.copyOf(facts), claim, 0, expiry, LEGACY.get(type),
                Signal.Payload.EMPTY.withFacts(facts), Signal.Scope.BROADCAST, null, null);
        }
        public static Msg of(UUID from, Signal s, Signal.Payload p, Population.Key terr, long now) {
            boolean inter = s.scope == Signal.Scope.INTER;
            return new Msg(UUID.randomUUID(), from, null, null, p.facts(), null, 0, now + s.ttl, s, p, s.scope,
                inter ? null : terr, inter ? terr : null);
        }
        public Msg to(UUID id) { return new Msg(this.id, from, id, type, facts, claim, hops, expiry, signal, payload, scope, fromTerritory, toTerritory); }
        Msg hops(int h) { return new Msg(id, from, to, type, facts, claim, h, expiry, signal, payload, scope, fromTerritory, toTerritory); }
        public Msg relay(UUID by) { return new Msg(UUID.randomUUID(), by, null, type, facts, claim, hops + 1, expiry, signal, payload, scope, fromTerritory, toTerritory); }
    }
    public record Listener(UUID id, String dim, Vec pos, Population.Key territory) {
        public Listener(UUID id, String dim, Vec pos) { this(id, dim, pos, null); }
    }
    public record Sent(Status status, List<UUID> to) {
        /** It made a sound (the player can hear it too). */
        public boolean audible() { return status == Status.SENT || status == Status.SILENCED; }
    }

    /** Claims as one receiver remembers them: lowest cost wins, ties by owner ID. */
    public static final class Claims {
        private final Map<String, Claim> won = new HashMap<>();
        private static String key(UUID target, String role) { return target + "|" + role; }

        public boolean offer(Claim c, long now) {
            if (c.expiry() <= now) return false;
            String k = key(c.target(), c.role());
            Claim old = won.get(k);
            if (old != null && old.expiry() > now && !old.owner().equals(c.owner())
                && (old.cost() < c.cost() || (old.cost() == c.cost() && old.owner().compareTo(c.owner()) < 0))) return false;
            won.put(k, c);
            return true;
        }
        public Claim holder(UUID target, String role, long now) {
            Claim c = won.get(key(target, role));
            return c == null || c.expiry() <= now ? null : c;
        }
        /** Death or unload of the owner. */
        public void release(UUID owner) { won.values().removeIf(c -> c.owner().equals(owner)); }
    }

    private final Map<UUID, Deque<Msg>> inbox = new HashMap<>();
    private final Map<UUID, Claims> claims = new HashMap<>();
    private final Map<UUID, Long> lastSent = new HashMap<>();
    private final Map<UUID, Fact> riders = new HashMap<>();
    private final Map<UUID, Map<String, Long>> said = new HashMap<>();
    private final List<Fact> pool = new ArrayList<>();
    private static final class Pending {
        final Msg msg; final long at; final Set<UUID> got = new HashSet<>();
        Pending(Msg msg, long at) { this.msg = msg; this.at = at; }
    }
    private final List<Pending> transit = new ArrayList<>();
    private final Map<Signal, long[]> stats = new EnumMap<>(Signal.class);
    private final Random shuffle;
    private Mode mode = Mode.NORMAL;
    /** Usefulness chain counters: sent, delivered, consumed (changed the receiver's state), dropped. */
    public long sent, delivered, consumed, dropped;

    /** Per signal: {sent, delivered, consumed}. */
    public Map<Signal, long[]> stats() { return Collections.unmodifiableMap(stats); }
    private void stat(Signal s, int i) { if (s != null) stats.computeIfAbsent(s, k -> new long[3])[i]++; }

    public Comms(long seed) { shuffle = new Random(seed); }
    public void mode(Mode m) { mode = m; }
    public Claims claims(UUID actor) { return claims.computeIfAbsent(actor, k -> new Claims()); }

    private static String key(Msg m) {
        var p = m.payload();
        String pk = p == null ? "" : "|" + p.target() + "|" + (p.at() == null ? "" : Math.round(p.at().x() / 8) + "," + Math.round(p.at().z() / 8));
        return (m.signal() != null ? m.signal() : m.type()) + pk + "|" + m.facts().stream().map(f -> f.origin().toString()).sorted().toList()
            + (m.claim() == null ? "" : "|" + m.claim().target() + m.claim().role() + m.claim().cost());
    }

    private void enqueue(Msg out, UUID to) {
        Deque<Msg> q = inbox.computeIfAbsent(to, k -> new ArrayDeque<>());
        q.addLast(out);
        if (q.size() > QUEUE) { q.removeFirst(); dropped++; }
        delivered++; stat(out.signal(), 1);
    }

    /** A fact that rides on this sender's Talk messages until cleared (null); cooldown, novelty and Talk credit ignore it. */
    public void ride(UUID from, Fact f) { if (f == null) riders.remove(from); else riders.put(from, f); }

    public Sent send(Msg m, Listener from, Collection<Listener> around, long now) {
        if (m.expiry() <= now) return new Sent(Status.EXPIRED, List.of());
        if (m.hops() > MAX_HOPS) return new Sent(Status.HOPS, List.of());
        Long last = lastSent.get(m.from());
        boolean urgent = m.signal() != null && m.signal().urgency >= .9;
        if (!urgent && last != null && now - last < COOLDOWN) return new Sent(Status.COOLDOWN, List.of());
        Map<String, Long> mine = said.computeIfAbsent(m.from(), k -> new HashMap<>());
        mine.values().removeIf(until -> until <= now);
        if (mine.putIfAbsent(key(m), m.expiry()) != null) return new Sent(Status.NOT_NOVEL, List.of());
        lastSent.put(m.from(), now);
        sent++; stat(m.signal(), 0);
        Fact rider = m.signal() != null ? riders.get(m.from()) : null;
        if (rider != null) { // rides along after the cooldown and novelty checks, so it never changes whether a Talk message goes out
            List<Fact> fs = new ArrayList<>(m.facts()); fs.add(rider);
            m = new Msg(m.id(), m.from(), m.to(), m.type(), List.copyOf(fs), m.claim(), m.hops(), m.expiry(), m.signal(),
                m.payload() == null ? null : m.payload().withFacts(fs), m.scope(), m.fromTerritory(), m.toTerritory());
        }
        if (m.claim() != null) claims(m.from()).offer(m.claim(), now);
        if (mode == Mode.SILENT) return new Sent(Status.SILENCED, List.of());
        List<Fact> body = m.facts();
        if (mode == Mode.SHUFFLED) { // same traffic and size, content drawn from other past traffic
            body = new ArrayList<>();
            for (Fact f : m.facts()) body.add(pool.isEmpty() ? f : pool.get(shuffle.nextInt(pool.size())));
        }
        for (Fact f : m.facts()) { pool.add(f); if (pool.size() > POOL) pool.remove(0); }
        UUID by = m.from(); List<Fact> told = body.stream().map(f -> f.relayedBy(by)).toList();
        var terr = from.territory() != null ? from.territory() : m.fromTerritory();
        Msg out = new Msg(m.id(), m.from(), m.to(), m.type(), told, m.claim(), m.hops(), m.expiry(), m.signal(),
            m.payload() == null ? null : m.payload().withFacts(told), m.scope(), terr, m.toTerritory());
        var scope = m.scope() == null ? Signal.Scope.BROADCAST : m.scope();
        List<UUID> to = new ArrayList<>();
        if (scope == Signal.Scope.INTER) {
            long eta = now + (long) Math.ceil(terr == null || m.toTerritory() == null ? 0
                : terr.blocks(m.toTerritory(), Population.Rules.DEFAULT.regionSize()) / SPEED);
            transit.add(new Pending(out, eta));
            return new Sent(Status.SENT, to);
        }
        double reach = scope == Signal.Scope.TERRITORY ? RANGE * 2 : RANGE;
        Set<UUID> reached = new HashSet<>(List.of(from.id()));
        List<Listener> frontier = List.of(from);
        for (int h = m.hops(); !frontier.isEmpty() && h <= MAX_HOPS; h++) { // TERRITORY relays hop by hop; others stop after one
            List<Listener> next = new ArrayList<>(), fr = frontier;
            for (Listener l : around) {
                if (reached.contains(l.id()) || (m.to() != null ? !m.to().equals(l.id()) : scope == Signal.Scope.DIRECT)) continue;
                if (scope == Signal.Scope.TERRITORY && !Objects.equals(l.territory(), terr)) continue;
                if (fr.stream().noneMatch(f -> l.dim().equals(f.dim()) && l.pos().dist(f.pos()) <= reach)) continue;
                reached.add(l.id()); next.add(l);
                enqueue(out.hops(h), l.id());
                to.add(l.id());
            }
            frontier = scope == Signal.Scope.TERRITORY && m.to() == null ? next : List.of();
        }
        return new Sent(Status.SENT, to);
    }

    /** A call: a sound everyone within reach hears. No cooldown or novelty (it is not a message the sender's talk budget pays for), same books as send. */
    public Sent call(Msg m, Listener from, Collection<Listener> around, double reach, long now) { return call(m, from, around, reach, now, null); }

    /** Same, heard only by the listeners in only (null = everyone within reach). */
    public Sent call(Msg m, Listener from, Collection<Listener> around, double reach, long now, Collection<UUID> only) {
        sent++; stat(m.signal(), 0);
        if (mode == Mode.SILENT) return new Sent(Status.SILENCED, List.of());
        Msg out = new Msg(m.id(), m.from(), null, m.type(), m.facts(), null, 0, now + m.signal().ttl, m.signal(), m.payload(), m.scope(), from.territory(), null);
        List<UUID> to = new ArrayList<>();
        for (Listener l : around) {
            if (l.id().equals(from.id()) || !l.dim().equals(from.dim()) || l.pos().dist(from.pos()) > reach || only != null && !only.contains(l.id())) continue;
            enqueue(out, l.id());
            to.add(l.id());
        }
        return new Sent(Status.SENT, to);
    }

    /** Delivers inter-territory messages whose carrier has arrived to the listeners living in the destination territory. */
    public void tick(long now, Collection<Listener> around) {
        for (var it = transit.iterator(); it.hasNext(); ) {
            Pending p = it.next();
            if (p.msg.expiry() <= now) { it.remove(); dropped++; continue; }
            if (p.at > now) continue;
            for (Listener l : around)
                if (!l.id().equals(p.msg.from()) && Objects.equals(l.territory(), p.msg.toTerritory()) && p.got.add(l.id()))
                    enqueue(p.msg, l.id());
            if (!p.got.isEmpty()) it.remove();
        }
    }

    /** Applies the queued messages to the receiver's facts and claims and returns the live ones. */
    public List<Msg> receive(FactStore memory, long now) {
        Deque<Msg> q = inbox.remove(memory.owner());
        if (q == null) return List.of();
        List<Msg> out = new ArrayList<>();
        for (Msg m : q) {
            if (m.expiry() <= now) { dropped++; continue; }
            boolean used = false;
            for (Fact f : m.facts()) used |= memory.add(f, now) && !(m.signal() != null && f.kind().equals("intent")); // a ride-along intent does not credit the Talk choice
            if (m.claim() != null) used |= claims(memory.owner()).offer(m.claim(), now);
            if (used) { consumed++; stat(m.signal(), 2); }
            out.add(m);
        }
        return out;
    }

    /** Death or unload: its claims are released everywhere and its queue dropped. */
    public void forget(UUID actor) {
        inbox.remove(actor); claims.remove(actor); transit.removeIf(p -> p.msg.from().equals(actor)); lastSent.remove(actor); said.remove(actor);
        for (Claims c : claims.values()) c.release(actor);
    }
}
