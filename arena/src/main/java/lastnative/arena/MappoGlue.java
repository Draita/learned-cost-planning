package lastnative.arena;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import lastnative.arena.mappo.Net;
import lastnative.core.Api.Seen;
import lastnative.core.Api.Vec;
import lastnative.goap.HuntPlanner;

/** What the MAPPO actor may know (an Echo's own knowledge: its sight of the player, the packmates it knows) and what only the training critic sees (everything). */
final class MappoGlue {
    private MappoGlue() {}

    /** Actor-side shared observation, width Net.SN. Layout: 0 own hp, 1 player known, 2 seconds since seen, 3-4 me relative to the last known player place, 5 its distance,
     *  6-7 cos/sin of where I stand relative to the player's last known look, 8 packmates known, then 4 nearest mates x 7: present, dx dz to me, dx dz to the player place, hp, strike ETA s (-1 unknown). */
    static double[] obs(Echo e) {
        Arena a = e.a;
        double[] s = new double[Net.SN];
        s[0] = e.hp / a.eHealth();
        Seen seen = e.creature.lastSeen();
        s[2] = seen == null ? 60 : Math.min(60, e.creature.seenAge() / 20.0);
        Vec prey = seen == null ? null : seen.pos();
        if (prey != null) {
            double dx = e.pos.x() - prey.x(), dz = e.pos.z() - prey.z(), d = Math.hypot(dx, dz);
            s[1] = 1; s[3] = dx; s[4] = dz; s[5] = d;
            Vec lk = seen.look();
            double ln = lk == null ? 0 : Math.hypot(lk.x(), lk.z());
            if (d > 1e-6 && ln > 1e-6) { s[6] = (dx * lk.x() + dz * lk.z()) / (d * ln); s[7] = (lk.x() * dz - lk.z() * dx) / (d * ln); }
        }
        List<HuntPlanner.Mate> mates = e.creature.brain().mates;
        List<HuntPlanner.Mate> sorted = new ArrayList<>(mates == null ? List.of() : mates);
        sorted.sort(Comparator.comparingDouble(m -> Math.hypot(m.pos().x() - e.pos.x(), m.pos().z() - e.pos.z())));
        s[8] = sorted.size();
        for (int i = 0; i < Math.min(4, sorted.size()); i++) {
            HuntPlanner.Mate m = sorted.get(i);
            int k = 9 + 7 * i;
            s[k] = 1; s[k + 1] = m.pos().x() - e.pos.x(); s[k + 2] = m.pos().z() - e.pos.z();
            if (prey != null) { s[k + 3] = m.pos().x() - prey.x(); s[k + 4] = m.pos().z() - prey.z(); }
            s[k + 5] = m.hp(); s[k + 6] = m.strike() < 0 ? -1 : Math.max(0, m.strike() - a.clock) / 20.0;
        }
        return s;
    }

    /** Critic-only global state, width Net.CN: 8 Echoes nearest the true player x (alive, hunting, dx, dz, hp), then the player (hp, vx, vz, look x, look z, alive), round tick / 3000, live Echoes / 6. */
    static double[] critic(Arena a) {
        double[] c = new double[Net.CN];
        Player p = a.players.isEmpty() ? null : a.players.get(0);
        if (p == null) return c;
        List<Echo> live = new ArrayList<>();
        for (Echo e : a.echoes) if (e.hp > 0) live.add(e);
        live.sort(Comparator.comparingDouble(e -> Math.hypot(e.pos.x() - p.pos.x(), e.pos.z() - p.pos.z())));
        for (int i = 0; i < Math.min(8, live.size()); i++) {
            Echo e = live.get(i);
            int k = 5 * i;
            c[k] = 1; c[k + 1] = e.activity == lastnative.echo.Activity.HUNT ? 1 : 0; c[k + 2] = e.pos.x() - p.pos.x(); c[k + 3] = e.pos.z() - p.pos.z(); c[k + 4] = e.hp / a.eHealth();
        }
        c[40] = p.hp / a.c.playerHealth; c[41] = p.vel.x() * 20; c[42] = p.vel.z() * 20; c[43] = p.look().x(); c[44] = p.look().z(); c[45] = p.dead ? 0 : 1;
        c[46] = (a.clock - a.roundStart) / 3000.0; c[47] = live.size() / 6.0;
        return c;
    }
}
