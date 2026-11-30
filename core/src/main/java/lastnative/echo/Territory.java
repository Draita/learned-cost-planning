package lastnative.echo;

import lastnative.core.Api.Vec;
import lastnative.echo.Population.Cell;
import lastnative.echo.Population.Event;
import lastnative.echo.Population.Key;
import lastnative.goap.Goap;
import lastnative.goap.MoaCost;
import java.util.*;
import java.util.function.Predicate;
import java.util.function.ToDoubleFunction;

/**
 * Territory domain (spec 4.1, C12) on the shared planner. Issues expiring objectives and moves members between regions;
 * never paths, targets or attacks. Aid requests and aid travel at walking speed and the donor loses the members it sends.
 * fixedRule = the comparison arm: the nearest neighbour with an adult always sends one.
 */
public final class Territory {
    /** Members a donor keeps. */
    static final int KEEP = 3, CAP = 8;
    public static final long OBJECTIVE_TTL = 12000, REQUEST_TTL = 12000;

    /** threat 0..1. */
    public record View(int adults, int size, int capacity, double threat, boolean helperKnown, boolean request,
                       boolean emptyNeighbour, double resistance, boolean roomNearby, boolean stale) {}
    public record State(Set<String> met, boolean aidAsked, boolean released) {
        State meet(String g) { var s = new HashSet<>(met); s.add(g); return new State(Set.copyOf(s), aidAsked, released); }
    }

    public static Goap.Plan<State> plan(View v) {
        boolean outmatched = v.threat() > .3 && v.threat() * 8 > v.adults();
        List<Goap.Goal<State>> goals = new ArrayList<>();
        List<Goap.Action<State>> actions = new ArrayList<>();
        if (v.threat() > .3) goals.add(goal("defend", 100 * v.threat()));
        if (v.request() && v.threat() <= .3 && v.adults() > KEEP) goals.add(goal("reinforce", 60));
        if (v.threat() > .8 && v.adults() <= 2 && v.roomNearby()) goals.add(goal("migrate", 120));
        if (v.emptyNeighbour() && v.threat() <= .3 && v.adults() > KEEP) goals.add(goal("recolonise", 30 / (1 + v.resistance())));
        if (v.size() >= v.capacity() && v.roomNearby()) goals.add(goal("expand", 35));
        if (v.stale()) goals.add(goal("scout", 15));
        goals.add(goal("hold", 3));
        actions.add(new Goap.Action<>("request-aid", s -> outmatched && v.helperKnown() && !s.aidAsked(), s -> new State(s.met(), true, s.released()), s -> 1));
        actions.add(issue("defend", s -> !outmatched || !v.helperKnown() || s.aidAsked()));
        actions.add(new Goap.Action<>("release-members", s -> !s.released(), s -> new State(s.met(), s.aidAsked(), true), s -> 2));
        for (String g : List.of("reinforce", "migrate", "recolonise", "expand")) actions.add(issue(g, State::released));
        actions.add(issue("scout", s -> true));
        actions.add(issue("hold", s -> true));
        return Goap.plan(new State(Set.of(), false, false), goals, actions, s -> 1, 3, 128, 1_000_000_000L);
    }

    private static Goap.Goal<State> goal(String g, double p) { return new Goap.Goal<>(g, p, s -> s.met().contains(g)); }
    private static Goap.Action<State> issue(String g, Predicate<State> pre) {
        return new Goap.Action<>("issue-" + g, pre, s -> s.meet(g), s -> 1);
    }

    /** from asks, to donates; deliverAt: the request is carried, not known at once. */
    public record Request(Key from, Key to, long deliverAt, long expiry) {}
    public record Issued(Key region, Explore.Objective objective) {}

    /**
     * The moves a hunt plan is built from (the learner arms): gather = meet at a hidden spot, guard = block the escape side,
     * flank = come in from the side, bait = show itself and fall back on the pack, press = attack at once. Every plan ends in a
     * strike; the plan's name is its moves ("gather+flank+guard"). No plan is written down: the planner buys moves while the
     * strike they cheapen is worth their time.
     */
    public static final List<String> STRATEGIES = List.of("gather", "guard", "flank", "bait", "press");
    /** Situation numbers per move outcome for MoaCost(log, STRATEGIES, FEATURES): members, threat, target health, past failures, aggression (all 0..1). */
    public static final int FEATURES = 5;
    /** Per move: its time cost, and how far it can cut the strike's cost at full learned odds. */
    static final double[] TIME = {2.2, 1.5, 1.8, 1.8, .4}, WEIGHT = {.35, .2, .25, .3, .25}; // untrained odds buy 0-1 moves; learning earns longer plans
    /** Strike cost unprepared, plan switch cost, familiarity weight (a move this player saw lately costs more). */
    static final double STRIKE = 10, SWITCH = 2, FAM = .5, IN_PLACE = 6, ENGAGED = 6;
    /** Hits on the player in this hunt after which it is going well: no regroup then. */
    static final int MAX_EACH = 2, MIN_PACK = 2, WINNING = 3;
    static final long FAM_HALF = 6000, GATHER_MAX = 100, ASK_FRESH = 100, MIN_SWITCH = 200;
    /**
     * Outcome label weights. A kill pays most; a failed hunt (half its Echoes dead, or it ran out: the player got away) costs
     * more than one Echo's death, so waiting is never free; driving the player out is worth a little.
     */
    static final int WIN = 4, DEATH = 3, LOSS = 2, DRIVEN = 1, INJURED = 1, SECURE_W = 1, STAY_MAX = 2, SOLO = 1;
    /** Hunters this close to the player count as at hand (the solo-fight label). */
    static final double SOLO_NEAR = 8;
    /** Observation: hunters seen fighting alone (solo labels given). */
    public int solo;
    /** The player reaching a hunter blows the gathering: strike at once (false = wait as planned; Arena A/B). */
    public boolean strikeWhenFound = true;
    static final long STAY_EVERY = 1200, STALE = 2400, EXPEL = 3600, SECURE = 6000;
    public static final long HUNT_TTL = 3000, RECOVERY = 1200, RAMP = 12000, AVOID_TTL = 12000;
    /** Aggression after a defeat: 60% of normal for the pause, then back to full over RAMP. */
    static final double DEFEAT_DROP = .6;
    /**
     * step() may run as often as every second (hunt orders react at once); a region's colony plan (expand, migrate, reinforce,
     * recolonise, objectives) and its intrusion decay still run at most once per PLAN_EVERY ticks.
     */
    public static final long PLAN_EVERY = 1200;

    /** A member the caller knows about (health 0..1) and a hunted player seen by the territory (health in hp, 0..20). */
    public record Known(UUID id, Vec at, double health) {}
    public record Sighting(UUID target, Vec at, double health) {}
    /** What the territory knows, from Kin/FactStore; never live world state. */
    public interface Source {
        default Sighting target(Key region) { return null; }
        default List<Known> members(Key region) { return List.of(); }
        /** 0..1: how well the player would see an Echo waiting at spot (the caller's world); 0 = unknown. */
        default double exposed(Vec spot, Vec player) { return 0; }
        Source NONE = new Source() {};
    }
    /** A signal for the caller to send through Comms. */
    public record Out(Signal signal, Signal.Payload payload, Key fromTerritory, Key toTerritory) {}
    /** One Echo's job in a hunt: the move, where, and the side it closes from at the strike (null = its own choice). */
    public record Role(String move, Vec spot, String side) {}
    /**
     * rally = the meeting spot (the player's place when the plan has none), at = where the player was. strike = false while the
     * pack is still getting into place; the order is sent again with strike = true when it goes in.
     */
    public record HuntOrder(Key region, UUID target, String strategy, List<UUID> participants, Vec rally, long expiry,
                            Vec at, Map<UUID, Role> roles, boolean strike) {}
    public record Step(List<Issued> issued, List<Out> out, List<HuntOrder> hunts) {}

    /** Plan state: moves bought so far (in STRATEGIES order, so one set is one plan), members used, struck. */
    private record HState(int gather, int guard, int flank, int bait, int press, int last, boolean struck) {
        int used() { return guard + flank + bait + press; }
        int n(int m) { return switch (m) { case 0 -> gather; case 1 -> guard; case 2 -> flank; case 3 -> bait; default -> press; }; }
        HState buy(int m) { return new HState(gather + (m == 0 ? 1 : 0), guard + (m == 1 ? 1 : 0), flank + (m == 2 ? 1 : 0), bait + (m == 3 ? 1 : 0), press + (m == 4 ? 1 : 0), m, false); }
        HState strike() { return new HState(gather, guard, flank, bait, press, last, true); }
    }
    /** A planned hunt before roles: the moves (with counts), its cost and the strike's share of it. */
    private record Planned(HState s, double cost, double strike) {}
    private record Ask(UUID echo, long at) {}
    private static final class Terr {
        double intrusion;
        boolean base;
        long recoverUntil;
        int wins;
        HuntOrder hunt;
        String last;
        boolean inside, intruded;
        long lastIn, paidAt, secureAt, planAt = Long.MIN_VALUE / 4;
        int stays;
        final Map<String, double[]> x = new HashMap<>();
        /** The running hunt: every move it used (re-plans add theirs), deaths, when it began and last re-planned, its strike cost. */
        final Set<String> moves = new LinkedHashSet<>();
        int deaths, hits;
        /** Hunters already counted as fighting alone in this hunt. */
        final Set<UUID> solo = new HashSet<>();
        long huntAt, replanAt, aidAt = Long.MIN_VALUE / 4;
        double strikeCost;
        /** How visible the running hunt's meeting spot was to the player (0..1), NaN when it had none. */
        double meetSeen = Double.NaN;
    }
    private record Fail(String strategy, Vec at, long until) {}

    private final List<Request> requests = new ArrayList<>();
    private final Map<Key, Explore.Objective> objectives = new HashMap<>();
    private final boolean fixedRule;
    private final Map<Key, Terr> terr = new HashMap<>();
    private final Map<Key, List<Fail>> fails = new HashMap<>();
    private final List<Out> pending = new ArrayList<>();
    private final List<Ask> asks = new ArrayList<>();
    /** Observation only: per hunt step, why no new hunt started (no-sighting, recovering, low-aggression, too-few, busy-*) or "ok". */
    public final Map<String, Integer> idle = new TreeMap<>();
    /** Per player, per move: how much of it the player has seen lately (value, tick). */
    private final Map<UUID, Map<String, double[]>> seenMoves = new HashMap<>();
    private lastnative.learn.Advisor moa;
    /** Learned cost of a meeting spot the player can see: starts indifferent (0), each hunt outcome nudges it; may go negative. */
    private double coverWeight;
    static final double COVER_RATE = .25, COVER_MAX = 4;
    private int entered, expelled, stayed, secured;

    public Territory(boolean fixedRule) { this.fixedRule = fixedRule; }

    public List<Request> requests() { return List.copyOf(requests); }
    private final Map<Key, Double> score = new HashMap<>();
    /** Observation only (research trace): prior x advisor factor of the strategy last chosen for this region, NaN when none. */
    public double score(Key k) { return score.getOrDefault(k, Double.NaN); }
    public Explore.Objective objective(Key k, long now) {
        var o = objectives.get(k);
        return o == null || o.expiry() <= now ? null : o;
    }

    private static Cell donorFor(Population pop, Cell c, long now) {
        return pop.neighbour(c, now, o -> pop.adults(o, now) > 0);
    }

    /** One round for every living cluster, run every few minutes of world time. */
    public Step step(Population pop, long now, ToDoubleFunction<Key> threat, List<Event> events) { return step(pop, now, threat, events, Source.NONE); }

    /** As above, plus collective hunts from what the caller's sources know (see {@link #hunt}). */
    public Step step(Population pop, long now, ToDoubleFunction<Key> threat, List<Event> events, Source src) {
        requests.removeIf(r -> r.expiry() <= now);
        objectives.values().removeIf(o -> o.expiry() <= now);
        fails.values().forEach(l -> l.removeIf(f -> f.until() <= now));
        List<Issued> out = new ArrayList<>();
        List<Out> sig = new ArrayList<>(pending);
        List<HuntOrder> hunts = new ArrayList<>();
        pending.clear();
        for (Cell c : List.copyOf(pop.cells())) {
            if (c.size() == 0) continue;
            double th = threat.applyAsDouble(c.key());
            Request asked = requests.stream().filter(r -> r.to().equals(c.key()) && r.deliverAt() <= now).findFirst().orElse(null);
            Terr tr = terr.computeIfAbsent(c.key(), k -> new Terr());
            boolean due = now - tr.planAt >= PLAN_EVERY || asked != null; // a neighbour's call for aid is answered at once
            if (fixedRule) {
                if (!due) continue;
                tr.planAt = now;
                if (th > .3) ask(pop, c, now);
                if (asked != null) { pop.send(c.key(), asked.from(), 1, now, "aid", events); requests.remove(asked); }
                continue;
            }
            double aggr = aggression(c.key(), now);
            tr.intrusion = Math.max(th, due ? tr.intrusion * .8 : tr.intrusion);
            if (!due) { // between colony plans: only the hunt reacts
                drive(pop, c, now, th, aggr, tr, src, sig, hunts);
                continue;
            }
            tr.planAt = now;
            Cell empty = pop.neighbour(c, now, o -> o.size() == 0 && o.reserved() == 0);
            Cell room = pop.neighbour(c, now, o -> o.size() + o.reserved() < o.capacity() && threat.applyAsDouble(o.key()) <= .3 && !avoided(pop, o.key()));
            int sz = aggr > .7 && pop.adults(c, now) > KEEP + 2 ? Math.max(c.size(), c.capacity()) : c.size(); // aggressive colonies expand early
            var plan = plan(new View(pop.adults(c, now), sz, c.capacity(), th, donorFor(pop, c, now) != null, asked != null,
                empty != null, empty == null ? 0 : pop.resistance(empty, now), room != null, !objectives.containsKey(c.key())));
            if (plan == null) continue;
            String goal = plan.goal().name();
            if (plan.steps().stream().anyMatch(a -> a.name().equals("request-aid"))) ask(pop, c, now);
            Key target = c.key();
            switch (goal) {
                case "reinforce" -> {
                    target = asked.from();
                    pop.send(c.key(), target, Math.min(2, pop.adults(c, now) - KEEP), now, "aid", events);
                    requests.remove(asked);
                }
                case "migrate" -> { target = room.key(); pop.send(c.key(), target, c.size(), now, "migrate", events); }
                case "recolonise" -> { target = empty.key(); pop.send(c.key(), target, 2, now, "recolonise", events); }
                case "expand" -> {
                    target = room.key();
                    int n = Math.max(1, c.size() / 3);
                    pop.send(c.key(), target, n, now, "expand", events);
                    sig.add(new Out(Signal.EXPAND, Signal.Payload.EMPTY.withTarget(null, centre(pop, target)).withRole(null, n, Double.NaN), c.key(), target));
                }
                default -> { }
            }
            double size = pop.rules().regionSize();
            var objective = new Explore.Objective(goal, new Vec((target.x() + .5) * size, 64, (target.z() + .5) * size),
                Math.min(1, plan.goal().priority() / 100), now + OBJECTIVE_TTL);
            objectives.put(c.key(), objective);
            out.add(new Issued(c.key(), objective));
            drive(pop, c, now, th, aggr, tr, src, sig, hunts);
        }
        asks.removeIf(a -> now - a.at() > ASK_FRESH);
        sig.addAll(pending);
        pending.clear();
        return new Step(out, sig, hunts);
    }

    /**
     * One hunt step for a region, every territory step: a hunt that ran out fails (the player got away); a pack still getting
     * into place is sent in together once most are there or it waited GATHER_MAX; in the fight, hunters' regroup requests make
     * the territory weigh a new plan against carrying on; with no hunt, maybe a new one.
     */
    private void drive(Population pop, Cell c, long now, double th, double aggr, Terr tr, Source src, List<Out> sig, List<HuntOrder> hunts) {
        HuntOrder h = tr.hunt;
        if (h != null && h.expiry() <= now) {
            // a timeout is a strategy failure only when the pack engaged: no hit, no death, no hunter alone on the player = nobody ever struck, nothing to blame
            if (tr.hits == 0 && tr.deaths == 0 && tr.solo.isEmpty()) { idle.merge("end-idle", 1, Integer::sum); tr.hunt = null; }
            else { idle.merge("end-timeout", 1, Integer::sum); result(c.key(), h.strategy(), false, h.at(), now); }
            h = null;
        }
        if (h == null) { var o = hunt(pop, c, now, th, aggr, tr, src, sig, Double.NaN); if (o != null) hunts.add(o); return; }
        idle.merge(h.strike() ? "busy-striking" : "busy-gathering", 1, Integer::sum);
        Sighting s = src.target(c.key());
        if (!h.strike()) {
            Map<UUID, Vec> pos = new HashMap<>();
            for (Known m : src.members(c.key())) pos.put(m.id(), m.at());
            int need = 0, in = 0;
            for (var e : h.roles().entrySet()) {
                String mv = e.getValue().move();
                if (!mv.equals("gather") && !mv.equals("flank")) continue;
                need++;
                Vec p = pos.get(e.getKey());
                if (p != null && flat(p, e.getValue().spot()) < IN_PLACE) in++;
            }
            // the player is already on a hunter (it found one of them): the wait is blown, strike now
            boolean found = strikeWhenFound && s != null && h.roles().keySet().stream().map(pos::get).anyMatch(p -> p != null && flat(p, s.at()) < ENGAGED);
            if (!found && in * 2 < need && now - tr.replanAt < GATHER_MAX) return; // half in place, or 5 s waited: in together
            Vec at = s != null && s.target().equals(h.target()) ? s.at() : h.at();
            tr.hunt = new HuntOrder(h.region(), h.target(), h.strategy(), h.participants(), h.rally(), h.expiry(), at, h.roles(), true);
            sig.add(new Out(Signal.ATTACK_NOW, Signal.Payload.EMPTY.withTarget(h.target(), at).withIntent("hunt", h.strategy()).withRole(null, h.participants().size(), aggr), c.key(), c.key()));
            hunts.add(tr.hunt);
            return;
        }
        var party = h.participants();
        if (s != null) { // punishment: a hunter on the player with no other hunter at hand (a pack fed in one by one) costs the plan's moves, once per hunter per hunt
            List<Vec> on = new ArrayList<>(); List<UUID> who = new ArrayList<>();
            for (Known m : src.members(c.key())) if (party.contains(m.id()) && flat(m.at(), s.at()) < SOLO_NEAR) { on.add(m.at()); who.add(m.id()); }
            if (on.size() == 1 && flat(on.get(0), s.at()) < ENGAGED && tr.solo.add(who.get(0))) { solo++; label(tr, SOLO, false); }
        }
        long asked = asks.stream().map(Ask::echo).filter(party::contains).distinct().count();
        if (asked == 0 || s == null || now - tr.replanAt < MIN_SWITCH) return;
        asks.removeIf(a -> party.contains(a.echo()));
        // no regroup while it is going well (the player hit WINNING times) or a hunter is already on the player: pulling back then only hands it free hits
        if (tr.hits >= WINNING || src.members(c.key()).stream().anyMatch(m -> party.contains(m.id()) && flat(m.at(), s.at()) < ENGAGED)) return;
        double carryOn = tr.strikeCost * (1 + asked / (double) party.size()) + LOSS * tr.deaths / 2.0;
        var o = hunt(pop, c, now, th, aggr, tr, src, sig, carryOn - SWITCH);
        if (o != null) hunts.add(o);
    }

    /**
     * A hunt plan on the shared planner: buy moves (time x how often this player saw them), then strike (cheaper the better the
     * bought moves' learned odds), assign each member the job it fits, and issue. budget NaN = a new hunt; else a re-plan that
     * must gather and cost less than budget (carrying on minus the switch cost). Null when nothing is issued.
     */
    private HuntOrder hunt(Population pop, Cell c, long now, double th, double aggr, Terr tr, Source src, List<Out> sig, double budget) {
        Sighting s = src.target(c.key());
        boolean replan = !Double.isNaN(budget);
        if (!replan) idle.merge(s == null ? "no-sighting" : now < tr.recoverUntil ? "recovering" : aggr < .3 ? "low-aggression" : "ok", 1, Integer::sum);
        if (s == null || !replan && (aggr < .3 || now < tr.recoverUntil)) return null;
        List<Known> mem = src.members(c.key()).stream().filter(m -> m.health() >= .3)
            .sorted(Comparator.comparingDouble(m -> m.at().dist(s.at()))).limit(CAP).toList();
        Cell donor = donorFor(pop, c, now);
        int avail = mem.size(), want = MIN_PACK + Math.min(2, recent(c.key()));
        if (!replan && avail < want && donor != null && pop.adults(donor, now) > KEEP && now - tr.aidAt >= PLAN_EVERY) {
            tr.aidAt = now;
            sig.add(new Out(Signal.REINFORCE, Signal.Payload.EMPTY.withTarget(null, s.at()).withRole(null, want - avail, Double.NaN), c.key(), donor.key()));
        }
        if (avail < MIN_PACK) { if (!replan) idle.merge("too-few", 1, Integer::sum); return null; } // too few to start: wait for them
        double[] x = {Math.min(1, avail / 8.0), th, Math.min(1, s.health() / 20), Math.min(1, recent(c.key()) / 3.0), aggr};
        double[] p = new double[STRATEGIES.size()], time = new double[p.length];
        for (int m = 0; m < p.length; m++) {
            String g = STRATEGIES.get(m);
            p[m] = Math.min(1, prior(g, x) * (moa == null ? 1 : moa.factor(g, x))) * Math.pow(.5, failures(c.key(), g, s.at()));
            time[m] = TIME[m] * (1 + FAM * seen(s.target(), g, now));
        }
        var plan = plan(avail, p, time);
        if (plan == null || replan && (plan.end().gather() == 0 || plan.cost() >= budget)) return null;
        HState st = plan.end();
        // jobs: the meeting spot, then the escape side (from the pack through the player) is guarded and flanked
        Vec meet = st.gather() > 0 ? meet(pop, c, s.at(), mem, src) : null;
        if (!replan || meet != null) tr.meetSeen = meet == null ? Double.NaN : src.exposed(meet, s.at());
        Vec from = meet != null ? meet : mean(mem);
        Vec esc = new Vec(s.at().x() - from.x(), 0, s.at().z() - from.z());
        esc = esc.len() < 1e-6 ? new Vec(1, 0, 0) : esc.norm();
        Vec side = new Vec(-esc.z(), 0, esc.x());
        List<Role> jobs = new ArrayList<>();
        for (int i = 0; i < st.bait(); i++) jobs.add(new Role("bait", s.at().sub(esc.mul(8)), null));
        for (int i = 0; i < st.guard(); i++) jobs.add(new Role("guard", s.at().add(esc.mul(12)).add(side.mul(i == 0 ? 0 : 6)), null));
        for (int i = 0; i < st.flank(); i++) jobs.add(new Role("flank", s.at().add(side.mul(i == 0 ? 14 : -14)), "side"));
        Vec stage = s.at().sub(esc.mul(10)); // press waits here, on the pack's side, and goes in at the strike with everyone
        for (int i = 0; i < st.press(); i++) jobs.add(new Role("press", stage, null));
        Map<UUID, Role> roles = new LinkedHashMap<>();
        List<Known> free = new ArrayList<>(mem);
        for (Role r : jobs) {
            Known k = free.stream().min(Comparator.comparingDouble(m -> fit(r, m))).orElse(null);
            if (k == null) break;
            free.remove(k);
            roles.put(k.id(), r);
        }
        for (Known k : free) roles.put(k.id(), meet != null ? new Role("gather", meet, null) : new Role("press", stage, null));
        String name = name(st);
        if (!replan) { tr.moves.clear(); tr.deaths = 0; tr.hits = 0; tr.huntAt = now; tr.solo.clear(); }
        for (int m = 0; m < p.length; m++) if (st.n(m) > 0) { String g = STRATEGIES.get(m); tr.moves.add(g); tr.x.put(g, x); saw(s.target(), g, now); }
        tr.replanAt = now;
        tr.strikeCost = strikeCost(st, p);
        tr.last = name;
        score.put(c.key(), 1 - tr.strikeCost / STRIKE);
        boolean strike = meet == null && st.flank() == 0;
        var order = new HuntOrder(c.key(), s.target(), name, List.copyOf(roles.keySet()), meet != null ? meet : s.at(), now + HUNT_TTL,
            s.at(), Collections.unmodifiableMap(roles), strike);
        tr.hunt = order;
        sig.add(new Out(Signal.HUNT_CALL, Signal.Payload.EMPTY.withTarget(s.target(), order.rally()).withIntent("hunt", name).withRole(null, roles.size(), aggr), c.key(), c.key()));
        return order;
    }

    /** Cheapest plan: moves in STRATEGIES order (one set = one plan), each using a member (gather keeps at least one for itself), then strike. */
    private static Goap.Plan<HState> plan(int avail, double[] p, double[] time) {
        List<Goap.Action<HState>> acts = new ArrayList<>();
        for (int m = 0; m < STRATEGIES.size(); m++) {
            int mv = m;
            acts.add(new Goap.Action<>(STRATEGIES.get(m), st -> !st.struck() && mv >= st.last() && st.n(mv) < (mv == 0 ? 1 : MAX_EACH)
                && (mv == 0 || st.used() < avail - st.gather()) && (mv != 3 || st.gather() > 0), st -> st.buy(mv), st -> time[mv]));
        }
        acts.add(new Goap.Action<>("strike", st -> !st.struck(), HState::strike, st -> strikeCost(st, p)));
        return Goap.plan(new HState(0, 0, 0, 0, 0, 0, false), List.of(new Goap.Goal<HState>("hunt", 100, HState::struck)), acts, st -> 1, 9, 4000, 1_000_000_000L);
    }

    /** The strike's cost: STRIKE cut by each bought move's learned odds x weight (a second of a kind adds half). */
    private static double strikeCost(HState st, double[] p) {
        double cut = 0;
        for (int m = 0; m < p.length; m++) cut += p[m] * WEIGHT[m] * (st.n(m) == 0 ? 0 : st.n(m) == 1 ? 1 : 1.5);
        return STRIKE * (1 - Math.min(.9, cut));
    }

    private static String name(HState st) {
        StringJoiner j = new StringJoiner("+");
        for (int m = 0; m < STRATEGIES.size(); m++) if (st.n(m) > 0) j.add(STRATEGIES.get(m) + (st.n(m) > 1 ? st.n(m) : ""));
        return j.toString();
    }

    /** How badly a member fits a job: walk there, plus health (bait and press want the healthy, a guard may be hurt). */
    private static double fit(Role r, Known m) {
        double h = m.health(), walk = m.at().dist(r.spot()) / 32;
        return walk + switch (r.move()) { case "bait" -> 2 * (1 - h); case "press" -> 1.5 * (1 - h); case "flank" -> 1 - h; case "guard" -> .5 * h; default -> 0; };
    }

    /** The meeting spot: 18 or 26 blocks from the player, cheapest walk for the pack, off failure sites, at home; how much the player's sight matters is learned (coverWeight). */
    private Vec meet(Population pop, Cell c, Vec player, List<Known> mem, Source src) {
        Vec home = centre(pop, c.key());
        double size = pop.rules().regionSize(), best = Double.MAX_VALUE;
        Vec out = player;
        for (double r : new double[] {18, 26}) for (int i = 0; i < 12; i++) {
            double a = i * Math.PI / 6;
            Vec v = player.add(new Vec(Math.cos(a) * r, 0, Math.sin(a) * r));
            double cost = mem.stream().mapToDouble(m -> m.at().dist(v)).average().orElse(0) / 32 + (coverWeight == 0 ? 0 : coverWeight * src.exposed(v, player))
                + (flat(v, home) > size * .75 ? .5 : 0);
            for (Fail f : fails.getOrDefault(c.key(), List.of())) if (f.at().dist(v) < 24) cost += 1;
            if (cost < best) { best = cost; out = v; }
        }
        return out;
    }

    private static Vec mean(List<Known> mem) {
        double x = 0, y = 0, z = 0;
        for (Known m : mem) { x += m.at().x(); y += m.at().y(); z += m.at().z(); }
        return new Vec(x / mem.size(), y / mem.size(), z / mem.size());
    }
    private static double flat(Vec a, Vec b) { return Math.hypot(a.x() - b.x(), a.z() - b.z()); }

    /** How much of this move the player has seen lately (fades by half every FAM_HALF). */
    private double seen(UUID who, String g, long now) {
        double[] v = seenMoves.getOrDefault(who, Map.of()).get(g);
        return v == null ? 0 : v[0] * Math.pow(.5, (now - v[1]) / (double) FAM_HALF);
    }
    private void saw(UUID who, String g, long now) { double f = seen(who, g, now); seenMoves.computeIfAbsent(who, k -> new HashMap<>()).put(g, new double[] {f + 1, now}); }

    /** Hand-set prior per move (members, threat, target health, failures, aggression); the learner then scales it with what worked. */
    static double prior(String g, double[] x) {
        double m = x[0], th = x[1], h = x[2];
        double p = switch (g) {
            case "gather" -> .35 + .3 * h + .1 * m;
            case "guard" -> .25 + .35 * m;
            case "flank" -> .3 + .3 * m - .1 * th;
            case "bait" -> .4 - .3 * th;
            default -> .25 + .5 * (1 - h) - .2 * th;
        };
        return Math.max(.05, Math.min(1, p));
    }

    /** A hunter asks its territory to regroup (the territory decides; asking again soon costs the Echo more, see EchoBehaviour). */
    public void regroup(UUID echo, long now) { asks.add(new Ask(echo, now)); }

    /** The region whose running hunt this Echo is in, null when none. */
    public Key regionOf(UUID echo) {
        for (var e : terr.entrySet()) if (e.getValue().hunt != null && e.getValue().hunt.participants().contains(echo)) return e.getKey();
        return null;
    }
    public HuntOrder hunt(Key k) { Terr t = terr.get(k); return t == null ? null : t.hunt; }

    /**
     * An Echo died. In a running hunt it costs LOSS, and the hunt only fails once half its Echoes are dead. False when it was in
     * no hunt.
     */
    public boolean died(UUID echo, Vec at, long now) {
        Key k = regionOf(echo);
        if (k == null) return false;
        Terr t = terr.get(k);
        t.deaths++;
        label(t, LOSS, false);
        if (t.deaths * 2 >= t.hunt.participants().size()) { idle.merge("end-deaths", 1, Integer::sum); result(k, t.hunt.strategy(), false, at, now); }
        return true;
    }

    /** The player went down: the running hunt of this region (or of the killer's) wins. */
    public boolean won(Key region, UUID killer, Vec at, long now) {
        Key k = killer != null && regionOf(killer) != null ? regionOf(killer) : region;
        Terr t = k == null ? null : terr.get(k);
        if (t == null || t.hunt == null) return false;
        idle.merge("end-win", 1, Integer::sum);
        result(k, t.hunt.strategy(), true, at, now);
        return true;
    }

    private int recent(Key k) { return fails.getOrDefault(k, List.of()).size(); }
    private int failures(Key k, String g, Vec at) {
        return fails.getOrDefault(k, List.of()).stream().filter(f -> List.of(f.strategy().split("\\+")).stream().anyMatch(s -> s.replaceAll("\\d", "").equals(g))).mapToInt(f -> f.at().dist(at) < 64 ? 2 : 1).sum();
    }
    private boolean avoided(Population pop, Key k) {
        Vec c = centre(pop, k);
        return fails.values().stream().flatMap(List::stream).anyMatch(f -> f.at().dist(c) < pop.rules().regionSize() * .75);
    }
    private static Vec centre(Population pop, Key k) { double sz = pop.rules().regionSize(); return new Vec((k.x() + .5) * sz, 64, (k.z() + .5) * sz); }

    /** Territorial aggression 0..1: raised by intrusion and a known player base, cut right after a defeat, ramping back over RAMP. */
    public double aggression(Key k, long now) {
        Terr t = terr.get(k);
        if (t == null) return .35;
        double raw = Math.min(1, .35 + .5 * t.intrusion + (t.base ? .15 : 0) + .15 * Math.min(1, t.stays / 4.0));
        double mult = t.recoverUntil == 0 ? 1 : now < t.recoverUntil ? DEFEAT_DROP : DEFEAT_DROP + (1 - DEFEAT_DROP) * Math.min(1, (now - t.recoverUntil) / (double) RAMP);
        return raw * mult;
    }

    public void knownBase(Key k, boolean known) { terr.computeIfAbsent(k, x -> new Terr()).base = known; }
    public Territory moa(MoaCost m) { moa = m == null ? null : lastnative.learn.Advisor.of(m); return this; }
    public Territory advisor(lastnative.learn.Advisor a) { moa = a; return this; }
    /** Observation only: the learned meeting-spot sight cost. */
    public double coverWeight() { return coverWeight; }

    /**
     * Outcome of a hunt: a defeat opens a recovery period (longer with recent defeats), records the failed strategy and place so
     * hunts and expansion avoid them for AVOID_TTL, and is announced as STRATEGY_RESULT on the next step.
     */
    public void result(Key region, String strategy, boolean success, Vec at, long now) {
        Terr t = terr.computeIfAbsent(region, k -> new Terr());
        t.hunt = null;
        if (success) t.wins++;
        else {
            t.recoverUntil = now + RECOVERY; // a fixed pause: repeated defeats no longer stack it
            fails.computeIfAbsent(region, k -> new ArrayList<>()).add(new Fail(strategy, at, now + AVOID_TTL));
        }
        t.last = strategy;
        label(t, success ? WIN : DEATH, success);
        // a win at a seen spot says sight did not matter; a defeat says it did
        if (!Double.isNaN(t.meetSeen)) coverWeight = Math.max(-COVER_MAX, Math.min(COVER_MAX, coverWeight + COVER_RATE * t.meetSeen * (success ? -1 : 1)));
        t.meetSeen = Double.NaN;
        pending.add(new Out(Signal.STRATEGY_RESULT, Signal.Payload.EMPTY.withTarget(null, at).withIntent(null, strategy)
            .withOutcome(success ? "win" : "defeat", Double.NaN).withRole(null, 0, aggression(region, now)), region, region));
    }

    /** Weighted label for every move of the territory's running/last hunt (a repeated MoaCost.learn per move). */
    private void label(Terr t, int weight, boolean worked) {
        if (moa == null) return;
        for (String g : t.moves) { double[] x = t.x.get(g); if (x != null) for (int i = 0; i < weight; i++) moa.learn(g, x, worked); }
    }

    /**
     * Presence feedback from what the Echoes know only: seenIn = region of the freshest sighting of a player (null = none fresh),
     * echoNear = an Echo of this territory is close or hunting. Inside = sighted inside; staying costs a growing penalty per
     * STAY_EVERY; expelled = then sighted elsewhere, or unseen for EXPEL with an Echo near (strong positive); secure = no known intruder
     * for SECURE after an intrusion, once per intrusion.
     */
    public void observe(Key region, Key seenIn, boolean echoNear, long now) {
        Terr t = terr.computeIfAbsent(region, k -> new Terr());
        if (region.equals(seenIn)) {
            if (!t.inside) { t.inside = t.intruded = true; t.paidAt = now; t.stays = 0; entered++; }
            t.lastIn = now;
        } else if (t.inside) {
            if (seenIn != null || echoNear && now - t.lastIn >= EXPEL) { t.inside = false; t.stays = 0; expelled++; t.secureAt = now; label(t, DRIVEN, true); }
            else if (now - t.lastIn >= STALE * 2) { t.inside = false; t.stays = 0; t.secureAt = now; } // lost track: no label
        } else if (t.intruded && now - Math.max(t.lastIn, t.secureAt) >= SECURE) { t.intruded = false; secured++; label(t, SECURE_W, true); }
        if (t.inside && now - t.lastIn < STALE && now - t.paidAt >= STAY_EVERY) {
            t.paidAt = now; t.stays++; stayed++;
            label(t, Math.min(STAY_MAX, 1 + t.stays / 4), false);
        }
    }

    /** An Echo of this territory hit a player (a server damage event). */
    public void injured(Key region, long now) {
        Terr t = terr.computeIfAbsent(region, k -> new Terr());
        if (t.hunt != null) t.hits++;
        label(t, INJURED, true);
    }

    /** terr:in/out/stay/secure counters. */
    public String stats() { return "terr:" + entered + "/" + expelled + "/" + stayed + "/" + secured; }

    private void ask(Population pop, Cell c, long now) {
        if (requests.stream().anyMatch(r -> r.from().equals(c.key()))) return;
        Cell d = donorFor(pop, c, now);
        if (d == null || requests.stream().filter(r -> r.to().equals(d.key())).count() >= CAP) return;
        pending.add(new Out(Signal.REINFORCE, Signal.Payload.EMPTY.withTarget(null, centre(pop, c.key())).withRole(null, 2, Double.NaN), c.key(), d.key()));
        long walk = (long) Math.ceil(c.key().blocks(d.key(), pop.rules().regionSize()) / pop.rules().speed());
        requests.add(new Request(c.key(), d.key(), now + walk, now + walk + REQUEST_TTL));
    }
}
