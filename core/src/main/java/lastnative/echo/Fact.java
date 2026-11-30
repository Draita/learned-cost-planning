package lastnative.echo;

import lastnative.core.Api.Vec;
import java.util.UUID;

/**
 * One piece of knowledge with its provenance (spec 4.4). origin identifies the single observation or forecast it came from;
 * observer made it, sender handed it to the holder. Times are world game time.
 */
public record Fact(UUID origin, UUID observer, UUID sender, String kind, UUID subject, Vec at, String dim,
                   long seenTick, float confidence, float radius, long expiry, Source source, long due) {
    /** due = tick an "intent" fact plans its strike (0 = none or unknown). */
    public Fact(UUID origin, UUID observer, UUID sender, String kind, UUID subject, Vec at, String dim, long seenTick, float confidence, float radius, long expiry, Source source) {
        this(origin, observer, sender, kind, subject, at, dim, seenTick, confidence, radius, expiry, source, 0);
    }

    public Fact withDue(long due) { return new Fact(origin, observer, sender, kind, subject, at, dim, seenTick, confidence, radius, expiry, source, due); }

    public enum Source { SEEN, HEARD, TOLD, PREDICTED }

    /** Confidence kept per hop. */
    static final float RELAY = .9f;

    /** The actor's own perception or forecast. */
    public static Fact observed(UUID actor, String kind, UUID subject, Vec at, String dim, long now, float confidence,
                                float radius, long ttl, Source source) {
        return new Fact(UUID.randomUUID(), actor, actor, kind, subject, at, dim, now, confidence, radius, now + ttl, source);
    }

    /** The copy handed on: lower confidence, same expiry and origin; a forecast stays a forecast. */
    public Fact relayedBy(UUID from) {
        return new Fact(origin, observer, from, kind, subject, at, dim, seenTick, confidence * RELAY, radius, expiry,
            source == Source.PREDICTED ? Source.PREDICTED : Source.TOLD, due);
    }
}
