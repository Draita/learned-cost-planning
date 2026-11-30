package lastnative.echo;

import java.util.*;

/**
 * Sends an Echo's Talk choices and books which ones worked: a message a receiver acted on labels the Talk choice
 * behind it useful. Shared by the mod (goapmod.Session) and the Arena so both address and credit messages the same way.
 */
public final class Outbox {
    private final Comms comms;
    private final Talk talk;
    private final Map<UUID, UUID> outOf = new LinkedHashMap<>();

    public Outbox(Comms comms, Talk talk) { this.comms = comms; this.talk = talk; }

    /** One Talk choice from this sender; an inter-territory signal is addressed to the other territory, the rest to the sender's own. */
    public Comms.Sent say(UUID from, Talk.Out o, Population.Key here, Comms.Listener at, List<Comms.Listener> listeners, long now) {
        var msg = Comms.Msg.of(from, o.signal(), o.payload(), o.signal().scope == Signal.Scope.INTER ? o.toTerritory() : here, now);
        if (o.to() != null) msg = msg.to(o.to());
        var sent = comms.send(msg, at, listeners, now);
        if (sent.status() == Comms.Status.SENT) {
            outOf.put(msg.id(), o.id());
            while (outOf.size() > 512) { var it = outOf.keySet().iterator(); it.next(); it.remove(); }
        }
        return sent;
    }

    /** A receiver consumed and acted on this message: the Talk choice behind it worked. */
    public void useful(UUID msgId) {
        UUID out = outOf.remove(msgId);
        if (out != null) talk.outcome(out, true);
    }
}
