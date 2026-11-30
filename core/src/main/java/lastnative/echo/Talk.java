package lastnative.echo;

import lastnative.core.Api.Vec;
import lastnative.echo.Signal.*;
import lastnative.goap.Goap;
import lastnative.goap.MoaCost;
import java.util.*;

/**
 * Communication as GOAP: situation -> relevant signal categories -> parameterised say(SIG,scope,rcpt) actions plus "wait".
 * One shared MoaCost scales each say's cost by its learned usefulness. Never crosses all signals with all kin: DIRECT goes to
 * the top-k kin by relevance only. Payloads carry only the fields the signal declares, filled from FactStore/Kin.
 */
public final class Talk {
    public static final int K = 3, FEATURES = 12, NODES = 64, PENDING = 256;
    public static final long WINDOW = 1200;
    static final double RANGE = 48, WAIT = .6;
    public static final List<String> ACTIONS = Arrays.stream(Signal.values()).map(Enum::name).toList();

    /** A message that needs an answer. */
    public record Inbox(UUID id, UUID from, Signal signal, Population.Key territory) {}
    /** target = the player or prey this is about (may be null). */
    public record Situation(UUID self, Population.Key territory, Vec pos, double health, Activity activity, String intent,
                            String strategy, UUID target, FactStore facts, Kin kin, boolean sawPlayer, boolean lostPlayer,
                            boolean hurt, boolean crowded, boolean defeat, boolean huntActive, List<Inbox> inbox) {}
    public record Out(Signal signal, Scope scope, UUID to, Population.Key toTerritory, Payload payload, UUID id) {}

    private record Cand(Signal sig, Scope scope, UUID to, Population.Key terr, Payload payload, double[] x, boolean reply, String name) {}
    private record St(int said, boolean waited) {}
    private record Pending(Signal sig, double[] x, long at) {}

    /** Shared learner for all Echoes (log may be null = memory only). */
    public static MoaCost model(java.nio.file.Path log, MoaCost.Learning mode) { return new MoaCost(log, ACTIONS, FEATURES, mode); }

    private final MoaCost moa;
    private final Map<UUID, Pending> pending = new LinkedHashMap<>();
    private final Map<String, Long> last = new HashMap<>();
    /** perf stats of the last choose call */
    public int candidates, nodes;

    public Talk(MoaCost moa) { this.moa = moa; }

    public int pending() { return pending.size(); }

    /** Label a sent message: useful = consumed and answered / joined / hunt progressed within the window. */
    public boolean outcome(UUID msgId, boolean useful) {
        Pending p = pending.remove(msgId);
        if (p == null) return false;
        moa.learn(p.sig().name(), p.x(), useful);
        return true;
    }

    public List<Out> choose(Situation s, long now) {
        expire(now);
        List<Cand> all = candidates(s, now);
        candidates = all.size();
        nodes = 0;
        List<Out> out = new ArrayList<>();
        for (int round = 0; round < 2 && !all.isEmpty(); round++) {
            Cand c = pick(all);
            if (c == null) break;
            Out o = new Out(c.sig(), c.scope(), c.to(), c.terr(), c.payload(), UUID.randomUUID());
            out.add(o);
            last.put(s.self() + c.sig().name(), now);
            if (c.to() != null) s.kin().sentTo(c.to());
            if (moa.mode() == MoaCost.Learning.LEARN || moa.mode() == MoaCost.Learning.COLD) remember(o.id(), new Pending(c.sig(), c.x(), now));
            Cand done = c;
            all = all.stream().filter(k -> k.reply() != done.reply() && !k.sig().equals(done.sig())).toList();
        }
        return out;
    }

    private Cand pick(List<Cand> all) {
        Map<String, Cand> byName = new HashMap<>();
        List<Goap.Action<St>> acts = new ArrayList<>();
        for (Cand c : all) {
            byName.put(c.name(), c);
            double base = (1 - c.sig().urgency) * (c.reply() ? .5 : 1);
            double f = Math.max(.5, moa.factor(c.sig().name(), c.x()));
            acts.add(new Goap.Action<>(c.name(), st -> st.said() == 0 && !st.waited(), st -> new St(st.said() + 1, st.waited()), st -> base / f));
        }
        acts.add(new Goap.Action<>("wait", st -> st.said() == 0 && !st.waited(), st -> new St(st.said(), true), st -> WAIT));
        var goals = List.of(new Goap.Goal<St>("tell", 1, st -> st.said() > 0), new Goap.Goal<St>("hold", 1, st -> st.waited()));
        var stats = new Goap.Stats<St>();
        var plan = Goap.plan(new St(0, false), goals, acts, st -> 1, 1, NODES, 20_000_000L, stats);
        nodes += stats.nodes;
        return plan == null || plan.steps().isEmpty() ? null : byName.get(plan.steps().get(0).name());
    }

    private void remember(UUID id, Pending p) {
        pending.put(id, p);
        while (pending.size() > PENDING) { var it = pending.entrySet().iterator(); var e = it.next(); it.remove(); moa.learn(e.getValue().sig().name(), e.getValue().x(), false); }
    }

    private void expire(long now) {
        for (var it = pending.values().iterator(); it.hasNext(); ) {
            Pending p = it.next();
            if (now - p.at() > WINDOW) { it.remove(); moa.learn(p.sig().name(), p.x(), false); }
        }
    }

    // ---- candidates ----

    List<Cand> candidates(Situation s, long now) {
        List<Cand> out = new ArrayList<>();
        List<Entry2> rel = relevant(s, now);
        for (Inbox m : s.inbox()) {
            for (Signal g : replies(m.signal())) {
                if (g.scope == Scope.DIRECT) add(out, s, g, Scope.DIRECT, m.from(), null, m.from(), true, now);
            }
        }
        Set<Signal.Cat> cats = cats(s);
        for (Signal g : Signal.of(cats.toArray(new Signal.Cat[0]))) {
            if (cooling(s, g, now)) continue;
            if (g.scope == Scope.DIRECT) {
                for (int i = 0; i < Math.min(K, rel.size()); i++) add(out, s, g, Scope.DIRECT, rel.get(i).e.id(), null, null, false, now);
            } else if (g.scope == Scope.INTER) {
                Population.Key other = rel.stream().map(r -> r.e.territory()).filter(t -> t != null && !t.equals(s.territory())).findFirst().orElse(null);
                if (other != null) add(out, s, g, Scope.INTER, null, other, null, false, now);
            } else add(out, s, g, g.scope, null, null, null, false, now);
        }
        return out;
    }

    private record Entry2(Kin.Entry e, double rel) {}

    /** Top kin by relevance: confident, near, same territory, reliable. */
    private List<Entry2> relevant(Situation s, long now) {
        return s.kin().near(s.pos(), RANGE * 4, now, Kin.CAP).stream()
            .map(e -> new Entry2(e, e.conf(now) / (1 + e.distance(s.pos(), now) / 16) + (s.territory() != null && s.territory().equals(e.territory()) ? .2 : 0) + .05 * (e.helped() - e.failed())))
            .sorted(Comparator.comparingDouble((Entry2 r) -> -r.rel)).limit(K).toList();
    }

    private boolean cooling(Situation s, Signal g, long now) {
        Long t = last.get(s.self() + g.name());
        return t != null && now - t < Math.min(300, g.ttl / 4);
    }

    static Set<Signal.Cat> cats(Situation s) {
        Set<Signal.Cat> c = EnumSet.noneOf(Signal.Cat.class);
        if (s.sawPlayer() || s.lostPlayer()) c.add(Signal.Cat.PLAYER);
        if (s.hurt()) { c.add(Signal.Cat.THREAT); c.add(Signal.Cat.REINFORCE); }
        if (s.crowded()) c.add(Signal.Cat.POPULATION);
        if (s.defeat()) { c.add(Signal.Cat.STRATEGY); c.add(Signal.Cat.THREAT); }
        if (s.huntActive()) c.add(Signal.Cat.HUNT);
        if (s.activity() == Activity.WITHDRAW) c.add(Signal.Cat.REINFORCE);
        if (c.isEmpty() && s.intent() != null && s.activity() == Activity.EXPLORE) c.add(Signal.Cat.ROUTE);
        if (c.isEmpty()) c.add(Signal.Cat.SELF);
        return c;
    }

    static List<Signal> replies(Signal in) {
        return switch (in) {
            case HELP -> List.of(Signal.ACK, Signal.HUNT_JOIN, Signal.STATUS);
            case HUNT_CALL -> List.of(Signal.HUNT_JOIN, Signal.ACK, Signal.ROLE_CLAIM, Signal.STATUS);
            case ASK -> List.of(Signal.STATUS, Signal.ACK);
            default -> List.of();
        };
    }

    private void add(List<Cand> out, Situation s, Signal g, Scope scope, UUID to, Population.Key terr, UUID replyTo, boolean reply, long now) {
        Payload p = payload(s, g, replyTo, now);
        if (p == null) return;
        double[] x = features(s, g, scope, reply, now);
        out.add(new Cand(g, scope, to, terr, p, x, reply, "say(" + g + "," + scope + "," + (to != null ? to.toString().substring(0, 8) : terr != null ? terr : "-") + ")"));
    }

    double[] features(Situation s, Signal g, Scope scope, boolean reply, long now) {
        return new double[] {s.health(), b(s.sawPlayer()), b(s.lostPlayer()), b(s.hurt()), b(s.crowded()), b(s.defeat()), b(s.huntActive()),
            s.activity().ordinal() / 3.0, b(!s.inbox().isEmpty()), Math.min(1, s.kin().near(s.pos(), RANGE, now, 8).size() / 8.0), scope.ordinal() / 3.0, b(reply)};
    }

    private static double b(boolean v) { return v ? 1 : 0; }

    /** Only g.fields are filled; null when a required piece of knowledge is missing. */
    Payload payload(Situation s, Signal g, UUID replyTo, long now) {
        Set<Field> f = g.fields;
        UUID target = s.target();
        Fact seen = null, predicted = null;
        if (target != null) {
            for (Fact k : s.facts().about(target)) {
                if (k.expiry() <= now) continue;
                if (k.source() == Fact.Source.PREDICTED) { if (predicted == null || k.seenTick() > predicted.seenTick()) predicted = k; }
                else if (seen == null || k.seenTick() > seen.seenTick()) seen = k;
            }
        }
        boolean needTarget = f.contains(Field.TARGET) && (g.cat == Signal.Cat.HUNT || g.cat == Signal.Cat.PLAYER || g.cat == Signal.Cat.THREAT) && replyTo == null;
        if (needTarget && target == null) return null;
        if (g == Signal.PREDICTION && predicted == null) return null;
        if (g.cat == Signal.Cat.PLAYER && g != Signal.PREDICTION && seen == null && predicted == null) return null;
        List<Fact> facts = new ArrayList<>();
        if (f.contains(Field.FACTS)) {
            if (g != Signal.PREDICTION && seen != null) facts.add(seen);
            if ((g == Signal.PREDICTION || seen == null) && predicted != null) facts.add(predicted);
        }
        Fact ref = seen != null ? seen : predicted;
        Vec at = !f.contains(Field.AT) ? null : ref != null && ref.at() != null && g.cat != Signal.Cat.REINFORCE && g.cat != Signal.Cat.SELF ? ref.at() : s.pos();
        int count = f.contains(Field.COUNT) ? 1 + s.kin().near(s.pos(), RANGE, now, 8).size() : 0;
        double value = !f.contains(Field.VALUE) ? Double.NaN : g == Signal.PREDICTION && predicted != null ? predicted.confidence() : s.crowded() ? count : 1 - s.health();
        String role = f.contains(Field.ROLE) ? (s.hurt() || s.health() < .5 ? "support" : "hunter") : null;
        String intent = f.contains(Field.INTENT) ? s.intent() : null;
        String strat = f.contains(Field.STRATEGY) ? s.strategy() : null;
        String outcome = f.contains(Field.OUTCOME) ? (s.defeat() ? "defeat" : s.huntActive() ? "progress" : "none") : null;
        return new Payload(facts, f.contains(Field.TARGET) ? target : null, at, intent, strat, role, count, value, outcome,
            f.contains(Field.HEALTH) ? s.health() : Double.NaN);
    }
}
