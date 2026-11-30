package lastnative.arena;

import static org.junit.jupiter.api.Assertions.*;

import com.google.gson.JsonObject;
import java.util.List;
import lastnative.core.Api.*;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Body execution of the pillar-up (HUNT_CLIMB) and dig (BREAK_OBSTRUCTION) verbs, isolated from the learned model: the test forces the
 * intent on the Echo (Echo.forced) and a player stands still on a 4-high pillar. The brain still runs but its intent is ignored.
 */
@Tag("arena")
class ClimbBreakTest {
    static final int TOP = Room.FLOOR + 4; // the player's feet y: a pillar of 4 stone blocks

    private static Arena world() {
        JsonObject o = new JsonObject();
        o.addProperty("ticks", 10); o.addProperty("echoes", 1); o.addProperty("player", "idle");
        o.addProperty("pressure", false); o.addProperty("walls", 0); o.addProperty("pillars", 0);
        var t = new JsonObject(); t.addProperty("beam", 0); o.add("tune", t);
        return new Arena(ArenaConfig.of(new JsonObject(), o, "episode").withSeed(1), null);
    }

    private static int[] pillar(Arena a) {
        int px = (int) a.room.centre.x(), pz = (int) a.room.centre.z();
        for (int y = Room.FLOOR; y < TOP; y++) a.room.set(px, y, pz, Room.STONE);
        Player p = a.players.get(0);
        p.ph.tp(new Vec(px + .5, TOP, pz + .5)); p.pos = p.ph.pos();
        return new int[] {px, pz};
    }

    private static Echo echoAt(Arena a, double x, double z) {
        Echo e = a.echoes.get(0);
        e.ph.tp(new Vec(x, Room.FLOOR, z)); e.pos = e.ph.pos();
        return e;
    }

    @Test void echoPillarsUpBesideThePlayersPillar() {
        Arena a = world();
        int[] c = pillar(a);
        Player p = a.players.get(0);
        Echo e = echoAt(a, c[0] + 1.5, c[1] + .5);
        Vec base = new Vec(c[0] + 1.5, TOP, c[1] + .5);
        e.forced = new Intent(Act.HUNT_CLIMB, base, List.of(), Mode.RUN, p.pos, List.of(), null, p.id, "test: climb");
        double top = e.pos.y();
        for (long t = 1; t <= 400; t++) { p.hp = 1000; a.tick(t); top = Math.max(top, e.pos.y()); if (e.pos.y() >= TOP - .5) break; }
        assertTrue(a.m.blocksClimbed >= 3, "placed " + a.m.blocksClimbed + " blocks, y=" + e.pos.y());
        assertTrue(top >= TOP - .5, "Echo only reached y=" + top + " of " + TOP);
    }

    @Test void echoBreaksTheBlockUnderThePlayer() {
        Arena a = world();
        int[] c = pillar(a);
        Player p = a.players.get(0);
        Echo e = echoAt(a, c[0] + 1.5, c[1] + .5);
        Vec block = Vec.cell(c[0], TOP - 1, c[1]);
        e.forced = new Intent(Act.BREAK_OBSTRUCTION, block, List.of(), Mode.RUN, block, List.of(), null, p.id, "test: break");
        for (long t = 1; t <= 400 && a.room.solid(c[0], TOP - 1, c[1]); t++) { p.hp = 1000; a.tick(t); }
        assertFalse(a.room.solid(c[0], TOP - 1, c[1]), "block under the player still stands, blocksBroken=" + a.m.blocksBroken);
        assertTrue(a.m.blocksBroken >= 1);
    }

    /** The whole chain on the real brain: with verbExplore 1 every decision that offers a verb tries one, so offered -> chosen -> executed shows where it stops. */
    @Test void realBrainOffersChoosesAndExecutesVerbsAgainstAPillar() {
        JsonObject o = new JsonObject();
        o.addProperty("ticks", 10); o.addProperty("echoes", 1); o.addProperty("player", "idle");
        o.addProperty("pressure", false); o.addProperty("walls", 0); o.addProperty("pillars", 0);
        var t = new JsonObject(); t.addProperty("beam", 0); t.addProperty("verbExplore", 1); o.add("tune", t);
        Arena a = new Arena(ArenaConfig.of(new JsonObject(), o, "episode").withSeed(1), null);
        int[] c = pillar(a);
        Player p = a.players.get(0);
        Echo e = echoAt(a, c[0] + 6.5, c[1] + .5);
        StringBuilder runs = new StringBuilder(); String prev = ""; long since = 0; double maxY = 0;
        for (long k = 1; k <= 3000; k++) {
            p.hp = 1000; a.tick(k); maxY = Math.max(maxY, e.pos.y());
            String act = Arena.actOf(e);
            if (!act.equals(prev)) { if (prev.equals("HUNT_CLIMB") || prev.equals("BREAK_OBSTRUCTION")) runs.append(prev).append(" ").append(k - since).append("t y=").append(String.format("%.1f", e.pos.y())).append("; "); prev = act; since = k; }
        }
        System.out.println("PILLAR runs " + runs + " maxY " + maxY);
        long[] off = e.creature.brain().offered, cho = e.creature.chosen;
        System.out.println("PILLAR offered " + java.util.Arrays.toString(off) + " chosen " + java.util.Arrays.toString(cho)
            + " climbed " + a.m.blocksClimbed + " broken " + a.m.blocksBroken + " rocks " + a.m.rocksThrown + " y=" + e.pos.y());
        assertTrue(off[1] > 0 && off[2] > 0, "break / climb never offered against a 4-high pillar: " + java.util.Arrays.toString(off));
        assertTrue(cho[1] + cho[2] > 0, "never chosen (verbExplore 1)");
        assertTrue(a.m.blocksClimbed + a.m.blocksBroken > 0, "chosen but nothing executed");
    }
}
