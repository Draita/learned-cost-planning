package lastnative.echo;

import lastnative.core.Api.Vec;
import java.util.*;

/**
 * Territorial signal vocabulary: fixed semantics, flexible payload. Each signal says which payload fields mean something
 * (so GOAP/MOA only consider relevant attachments), its default reach, lifetime in ticks and base urgency.
 * Payload content must come from the sender's own memory (FactStore/Kin): perception or earlier messages, never live state.
 */
public enum Signal {
    // hunting
    HUNT_CALL(Cat.HUNT, Scope.TERRITORY, 1200, .8, Field.TARGET, Field.AT, Field.STRATEGY, Field.COUNT),
    HUNT_JOIN(Cat.HUNT, Scope.DIRECT, 600, .6, Field.TARGET, Field.ROLE, Field.AT),
    ROLE_CLAIM(Cat.HUNT, Scope.BROADCAST, 400, .6, Field.TARGET, Field.ROLE, Field.VALUE),
    ATTACK_NOW(Cat.HUNT, Scope.BROADCAST, 100, .9, Field.TARGET, Field.AT),
    HUNT_ABORT(Cat.HUNT, Scope.BROADCAST, 400, .5, Field.TARGET, Field.OUTCOME),
    // player discoveries + predictions
    PLAYER_SEEN(Cat.PLAYER, Scope.BROADCAST, 600, .8, Field.FACTS, Field.TARGET, Field.AT, Field.HEALTH),
    PLAYER_LOST(Cat.PLAYER, Scope.BROADCAST, 600, .4, Field.FACTS, Field.TARGET, Field.AT),
    PLAYER_BASE(Cat.PLAYER, Scope.INTER, 24000, .5, Field.FACTS, Field.TARGET, Field.AT),
    PREDICTION(Cat.PLAYER, Scope.TERRITORY, 600, .6, Field.FACTS, Field.TARGET, Field.AT, Field.VALUE),
    // reinforcement
    HELP(Cat.REINFORCE, Scope.TERRITORY, 600, .9, Field.AT, Field.TARGET, Field.COUNT, Field.HEALTH),
    REINFORCE(Cat.REINFORCE, Scope.INTER, 12000, .7, Field.AT, Field.COUNT),
    // population pressure, migration, expansion
    CROWDED(Cat.POPULATION, Scope.INTER, 12000, .3, Field.COUNT, Field.VALUE),
    MIGRATE(Cat.POPULATION, Scope.TERRITORY, 12000, .5, Field.AT, Field.INTENT, Field.COUNT),
    EXPAND(Cat.POPULATION, Scope.INTER, 12000, .4, Field.AT, Field.COUNT),
    EXPEDITION(Cat.POPULATION, Scope.TERRITORY, 24000, .4, Field.AT, Field.TARGET, Field.COUNT),
    // threats
    THREAT(Cat.THREAT, Scope.BROADCAST, 600, .9, Field.FACTS, Field.TARGET, Field.AT, Field.VALUE),
    DANGER_ZONE(Cat.THREAT, Scope.TERRITORY, 24000, .6, Field.AT, Field.VALUE, Field.OUTCOME),
    // routes + strategy outcomes
    ROUTE(Cat.ROUTE, Scope.DIRECT, 12000, .3, Field.AT, Field.INTENT),
    STRATEGY_RESULT(Cat.STRATEGY, Scope.TERRITORY, 24000, .5, Field.STRATEGY, Field.OUTCOME, Field.VALUE, Field.TARGET),
    // individual vocabulary
    STATUS(Cat.SELF, Scope.DIRECT, 400, .2, Field.HEALTH, Field.INTENT, Field.AT),
    ASK(Cat.SELF, Scope.DIRECT, 400, .3, Field.TARGET, Field.INTENT),
    ACK(Cat.SELF, Scope.DIRECT, 200, .1, Field.TARGET),
    // four meaningless calls, A and B to every Echo in earshot, C and D addressed (the hunt outcome gives them whatever meaning they get); Talk never picks Cat.CALL
    CALL_A(Cat.CALL, Scope.BROADCAST, 100, .1, Field.AT),
    CALL_B(Cat.CALL, Scope.BROADCAST, 100, .1, Field.AT),
    CALL_C(Cat.CALL, Scope.BROADCAST, 100, .1, Field.AT),
    CALL_D(Cat.CALL, Scope.BROADCAST, 100, .1, Field.AT),
    // replies: E and F answer a call just heard and go to its caller only (the planner offers them for 40 ticks after the call)
    CALL_E(Cat.CALL, Scope.DIRECT, 100, .1, Field.AT),
    CALL_F(Cat.CALL, Scope.DIRECT, 100, .1, Field.AT);

    public enum Cat { HUNT, PLAYER, REINFORCE, POPULATION, THREAT, ROUTE, STRATEGY, SELF, CALL }
    /** DIRECT one Echo; BROADCAST everyone in earshot; TERRITORY members of the sender's territory (relayed);
     *  INTER the sender's territory to a neighbouring territory, carried at walking speed. */
    public enum Scope { DIRECT, BROADCAST, TERRITORY, INTER }
    public enum Field { FACTS, TARGET, AT, PREDICTION, INTENT, STRATEGY, ROLE, COUNT, VALUE, OUTCOME, HEALTH }

    public final Cat cat;
    public final Scope scope;
    public final long ttl;
    public final double urgency;
    public final Set<Field> fields;

    Signal(Cat cat, Scope scope, long ttl, double urgency, Field... fields) {
        this.cat = cat; this.scope = scope; this.ttl = ttl; this.urgency = urgency;
        this.fields = fields.length == 0 ? EnumSet.noneOf(Field.class) : EnumSet.copyOf(Arrays.asList(fields));
    }

    /** Structured payload; only fields in {@link Signal#fields} are read. Nulls/NaN mean "not attached". */
    public record Payload(List<Fact> facts, UUID target, Vec at, String intent, String strategy, String role,
                          int count, double value, String outcome, double health) {
        public static final Payload EMPTY = new Payload(List.of(), null, null, null, null, null, 0, Double.NaN, null, Double.NaN);
        public Payload withFacts(List<Fact> f) { return new Payload(List.copyOf(f), target, at, intent, strategy, role, count, value, outcome, health); }
        public Payload withTarget(UUID t, Vec a) { return new Payload(facts, t, a, intent, strategy, role, count, value, outcome, health); }
        public Payload withIntent(String i, String s) { return new Payload(facts, target, at, i, s, role, count, value, outcome, health); }
        public Payload withRole(String r, int c, double v) { return new Payload(facts, target, at, intent, strategy, r, c, v, outcome, health); }
        public Payload withOutcome(String o, double h) { return new Payload(facts, target, at, intent, strategy, role, count, value, o, h); }
    }

    /** Signals relevant to a situation category, so callers never enumerate all 22 x recipients. */
    public static List<Signal> of(Cat... cats) {
        Set<Cat> s = EnumSet.copyOf(Arrays.asList(cats));
        return Arrays.stream(values()).filter(v -> s.contains(v.cat)).toList();
    }
}
