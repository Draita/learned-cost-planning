package lastnative.echo;

import java.util.*;

/**
 * Per-player hunt budget (spec 4.2): concurrent hunters, warning lead, recovery after a player goes down, quiet window,
 * world cap. It only says yes or no: it holds and returns no position. Every veto is logged with owner and duration.
 */
public final class Pressure {
    public record Limits(int perPlayer, int world, long warning, long recovery, long quiet) {
        public static final Limits DEFAULT = new Limits(2, 6, 20, 300, 2400);
    }
    /** duration = ticks until the veto lifts, -1 when it depends on something other than time. */
    public record Veto(String owner, UUID player, UUID echo, long tick, long duration, String reason) {}
    static final int LOG = 200;

    private static final class Player {
        final Set<UUID> hunters = new LinkedHashSet<>();
        long recoveryUntil, quietUntil, warnedAt = -1;
        /** 0..1, how dangerous the hunters judge this player; fades out over DANGER_FADE ticks. */
        double danger; long dangerAt;
    }
    /** Extra hunters a fully dangerous player draws over perPlayer; the judgement fades over this many ticks. */
    public static final int DANGER_EXTRA = 4;
    public static final long DANGER_FADE = 2400;

    /** A hunter's own judgement of the player (deaths learned against it, armed, how hard it hits); the highest recent one counts. */
    public void danger(UUID player, double d, long now) {
        Player p = of(player);
        double cur = danger(p, now);
        if (d >= cur) { p.danger = Math.min(1, d); p.dangerAt = now; }
    }
    private static double danger(Player p, long now) { return p.danger * Math.max(0, 1 - (now - p.dangerAt) / (double) DANGER_FADE); }
    /** Per-player hunter cap: perPlayer, plus up to DANGER_EXTRA for a player that has proven dangerous (never above world). */
    private int per(Player p, long now) {
        int base = limits.perPlayer();
        return base == 0 ? 0 : Math.min(Math.max(base, limits.world()), base + (int) Math.round(DANGER_EXTRA * danger(p, now)));
    }
    public int perPlayer(UUID player, long now) { return per(of(player), now); }
    private final Map<UUID, Player> players = new HashMap<>();
    private final ArrayDeque<Veto> log = new ArrayDeque<>();
    private Limits limits;
    /**
     * Territorial zone per Echo, from its own memory: z = (d - R) / R, d = player's last known position to the Echo's
     * home (or a known player base in its territory), R = territory radius. z <= 0 core: free to attack, only respawn
     * grace and the warning lead apply. 0 < z <= 1 border: caps and quiet window scale down with z. z > 1 outside: no new
     * hunt unless provoked (hit lately) or ordered (territory HuntOrder / expedition).
     */
    private final Map<UUID, Double> zone = new HashMap<>();
    private final Set<UUID> licensed = new HashSet<>();
    /** Respawn grace inside a territory: short, so a death is not followed by spawn-camping. */
    public static final long CORE_GRACE = 200;

    /** Set every think tick by the Echo; provoked or ordered gives the core licence wherever the player is. */
    public void zone(UUID echo, double z, boolean provokedOrOrdered) {
        zone.put(echo, z);
        if (provokedOrOrdered) licensed.add(echo); else licensed.remove(echo);
    }
    /** NaN = never zoned (legacy limits). */
    private double z(UUID echo) { double z = zone.getOrDefault(echo, Double.NaN); return licensed.contains(echo) ? (Double.isNaN(z) ? 0 : Math.min(0, z)) : z; }
    private long quietEnd(Player p, double z) { return Double.isNaN(z) ? p.quietUntil : z <= 0 ? 0 : p.quietUntil - (long) (limits.quiet() * (1 - Math.min(1, z))); }
    /** Per-player cap for this Echo's zone: unlimited in the core, shrinking over the border, 0 outside. */
    private int cap(UUID echo, int per) { double z = z(echo); return Double.isNaN(z) ? per : z <= 0 ? Integer.MAX_VALUE : z > 1 ? 0 : Math.max(1, (int) Math.round(per * (1 - z))); }

    public Pressure(Limits limits) { this.limits = limits; }
    /** world 0 = Peaceful or kill switch. */
    public void limits(Limits l) { limits = l; }

    private Player of(UUID id) { return players.computeIfAbsent(id, k -> new Player()); }
    public int hunting() { return players.values().stream().mapToInt(p -> p.hunters.size()).sum(); }
    public List<Veto> vetoes() { return List.copyOf(log); }
    private final Map<UUID, Veto> lastByEcho = new HashMap<>();
    /** Observation only (research trace): the latest veto this Echo got, or null. */
    public Veto last(UUID echo) { return lastByEcho.get(echo); }

    /** Also for the other suppressors (menace, orders, cooldowns), so one encounter's silence can be explained. */
    public void veto(String owner, UUID player, UUID echo, long tick, long duration, String reason) {
        var v = new Veto(owner, player, echo, tick, duration, reason);
        lastByEcho.put(echo, v);
        log.addLast(v);
        if (log.size() > LOG) log.removeFirst();
    }

    /** May this Echo hunt this player? holdBack = DirectorHunt.watch(...) for that player. */
    public boolean request(UUID player, UUID echo, long now, boolean holdBack) {
        Player p = of(player);
        if (p.hunters.contains(echo)) return true;
        double z = z(echo);
        long grace = z <= 0 ? Math.min(p.recoveryUntil, p.recoveryUntil - limits.recovery() + CORE_GRACE) : p.recoveryUntil;
        long quiet = quietEnd(p, z);
        if (limits.world() == 0) veto("pressure", player, echo, now, -1, "disabled");
        else if (holdBack) veto("menace", player, echo, now, -1, "player watching");
        else if (now < grace) veto("pressure", player, echo, now, grace - now, "recovery");
        else if (now < quiet) veto("pressure", player, echo, now, quiet - now, "quiet window");
        else if (z > 1) veto("territory", player, echo, now, -1, "outside territory");
        else if (p.hunters.size() >= cap(echo, per(p, now))) veto("pressure", player, echo, now, -1, "player cap");
        else if (!(z <= 0) && hunting() >= limits.world()) veto("pressure", player, echo, now, -1, "world cap");
        else { p.hunters.add(echo); return true; }
        return false;
    }

    /** 0..1 for Motive.pressureBudget; with an echo, its territorial zone applies (core = full budget). */
    public double budget(UUID player, long now) { return budget(player, null, now); }
    public double budget(UUID player, UUID echo, long now) {
        Player p = of(player);
        if (limits.world() == 0 || limits.perPlayer() == 0) return 0;
        double z = echo == null ? Double.NaN : z(echo);
        if (z <= 0) return now < Math.min(p.recoveryUntil, p.recoveryUntil - limits.recovery() + CORE_GRACE) ? 0 : 1;
        if (z > 1 || now < p.recoveryUntil || now < quietEnd(p, z) || hunting() >= limits.world()) return 0;
        int per = per(p, now), cap = echo == null ? per : cap(echo, per);
        return Math.max(0, cap - p.hunters.size()) / (double) cap;
    }

    /** The player got an audible or visible cue. */
    public void warn(UUID player, long now) { Player p = of(player); if (p.warnedAt < 0) p.warnedAt = now; }
    /** Has the current encounter with this player had its audible cue yet? */
    public boolean warned(UUID player) { Player p = players.get(player); return p != null && p.warnedAt >= 0; }

    /** A strike needs to be a counted hunter and the warning lead. */
    public boolean mayStrike(UUID player, UUID echo, long now) {
        Player p = of(player);
        if (!p.hunters.contains(echo)) { veto("pressure", player, echo, now, -1, "not a hunter"); return false; }
        if (p.warnedAt < 0 || now - p.warnedAt < limits.warning()) {
            veto("pressure", player, echo, now, p.warnedAt < 0 ? -1 : p.warnedAt + limits.warning() - now, "no warning yet");
            return false;
        }
        return true;
    }

    /** The encounter ended for this Echo; when the last hunter leaves, the quiet window starts. */
    public void release(UUID player, UUID echo, long now) {
        Player p = of(player);
        if (p.hunters.remove(echo) && p.hunters.isEmpty()) { p.quietUntil = now + limits.quiet(); p.warnedAt = -1; }
    }
    public void forget(UUID echo, long now) { for (UUID player : List.copyOf(players.keySet())) release(player, echo, now); zone.remove(echo); licensed.remove(echo); }

    /** Death or respawn: no new hunts for the recovery time. */
    public void playerDown(UUID player, long now) { of(player).recoveryUntil = now + limits.recovery(); }

    /** Hunters that should now withdraw (over a cap, or the player is recovering): newest first. */
    public List<UUID> overBudget(UUID player, long now) {
        Player p = of(player);
        boolean graceCore = now < Math.min(p.recoveryUntil, p.recoveryUntil - limits.recovery() + CORE_GRACE);
        List<UUID> core = new ArrayList<>(), h = new ArrayList<>();
        for (UUID e : p.hunters) (z(e) <= 0 ? core : h).add(e);
        int per = per(p, now);
        int keep = now < p.recoveryUntil ? 0 : Math.max(0, Math.min(per, limits.world() - (hunting() - h.size())));
        List<UUID> out = new ArrayList<>(graceCore || limits.world() == 0 ? core : List.of());
        for (int i = 0; i < h.size(); i++) if (i >= keep || z(h.get(i)) > 1 || i >= cap(h.get(i), per)) out.add(h.get(i));
        Collections.reverse(out);
        return out;
    }
}
