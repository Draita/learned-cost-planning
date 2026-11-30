package lastnative.goap;

import lastnative.core.Api.*;

/** Look brain: only decides where the eyes point. It never moves the creature and never competes with the hunt brain. */
public final class Gaze {
    private Gaze() {}

    /** The player if visible, else a fresh noise, else the last sighting. */
    public static Vec at(Seen now, Seen last, long seenTick, Vec heard, long heardTick) {
        if (now != null) return eye(now.pos());
        if (heard != null && (last == null || heardTick > seenTick)) return eye(heard);
        return last == null ? null : eye(last.pos());
    }

    private static Vec eye(Vec p) { return p.add(0, 1.6, 0); }
}
