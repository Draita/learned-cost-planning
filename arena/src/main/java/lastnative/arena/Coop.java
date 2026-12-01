package lastnative.arena;

import java.io.*;
import java.lang.reflect.*;
import java.util.*;
import lastnative.core.Api.*;
import lastnative.echo.*;
import lastnative.goap.MoaCost;
import lastnative.goap.Orders;

/**
 * Echo cooperation layer (docs/research/echo-coop.md). A territory board (last sighting of the player, heading, claims) plus a role/tactic
 * planner that acts ONLY through the real HuntBrain inputs: hint (Echo.know), Orders (staging spot as CUT_OFF / GUARD_EXIT), quietSide,
 * holdFire / passive gating, intrusion (rally), joinHunt, Comms (HELP). It never scripts the body and never reads the player's truth
 * (except the `live` ablation, flagged as a wallhack). All ideas are tokens of ArenaConfig.coop; empty = no Coop object at all.
 */
final class Coop {
    enum Role { CHASER, FLANK_L, FLANK_R, CUTTER, AMBUSH, BLOCK, DECOY, FINISH, WATCH, RESERVE, GUARD }

    static final class St {
        Role role = Role.CHASER, planned;
        Vec ord;
        boolean holdSoft, holdHard, passive, staged, alive = true, retreat;
        long restUntil, rescueUntil, rescueAt = -999, rAt;
        String side;
        Vec rspot;
    }

    static final Map<Arena, Coop> M = Collections.synchronizedMap(new WeakHashMap<>());
    static Coop of(Arena a) { return a.c.coop.isBlank() ? null : M.computeIfAbsent(a, Coop::new); }

    final Arena a;
    final ArenaConfig c;
    final Set<String> on = new HashSet<>();
    final Map<Echo, St> st = new IdentityHashMap<>();
    final boolean roleMode;
    // board
    Vec bpos, bdir, blook;
    long btick = -1_000_000, last = -1, alarmUntil, huntStart = -1, lastHunters, assignedAt = -999, retreatUntil = -9999, confuse, tokenAt, lastHelp = -999;
    UUID bprey;
    Echo seer, leader, token;
    boolean go, regroupGate;
    Set<Echo> lastSet = Collections.newSetFromMap(new IdentityHashMap<>());
    final List<Long> deaths = new ArrayList<>();
    /** learned roles: running success rate and counts, per role (snapshot-able). */
    double[] val = new double[Role.values().length], cnt = new double[Role.values().length];
    final Random rng;
    // ---- echo-side learning ideas: hcredit urgency ucb fallback persM/persA/persC/persS/persF retreat ----
    record Dec(String act, double[] x) {}
    final List<Dec> decs = new ArrayList<>();
    final Map<String, Double> bl = new HashMap<>();
    final Set<Role> usedRoles = EnumSet.noneOf(Role.class);
    boolean killIn;
    int deathsIn, hitsIn, fallbacks;
    final ArrayDeque<Double> win = new ArrayDeque<>();
    double bestWin = -9;
    Snap good;
    static final int WIN = 5;

    Coop(Arena a) {
        this.a = a; this.c = a.c; rng = new Random(c.seed * 31 + 5);
        for (String t : c.coop.split("[,+\\s]+")) if (!t.isBlank()) on.add(t);
        Arrays.fill(val, .5);
        roleMode = !Collections.disjoint(on, List.of("flank", "cutter", "ambush", "watch", "block", "guard", "reserve", "finisher", "decoy", "byDist", "byHealth", "fixed", "learned", "leader", "swap", "three", "herd", "ucb"));
        if (c.coopCap > 0 && c.pressure) {
            var l = new EchoConfig().limits();
            a.pressure.limits(new Pressure.Limits(c.coopCap, Math.max(l.world(), 2 * c.coopCap), l.warning(), l.recovery(), l.quiet()));
        }
    }

    boolean on(String t) { return on.contains(t); }
    long ttl() { return on("ttl60") ? 1200 : 600; }
    St st(Echo e) { return st.computeIfAbsent(e, k -> new St()); }
    static double flat(Vec x, Vec y) { return Math.hypot(x.x() - y.x(), x.z() - y.z()); }
    static Vec unit(double dx, double dz) { double l = Math.hypot(dx, dz); return l < 1e-9 ? new Vec(1, 0, 0) : new Vec(dx / l, 0, dz / l); }
    void count(String k) { a.m.orders.merge("coop:" + k, 1, Integer::sum); }
    Vec home() { return a.room.nests[0]; }

    // ---------------------------------------------------------------- per tick (called once, lazily, from the first Echo.control)

    void tick(long now) {
        if (now == last) return;
        last = now;
        long t0 = System.nanoTime();
        List<Echo> mem = new ArrayList<>();
        for (Echo e : a.echoes) if (e.hp > 0 && e.terr == 0) mem.add(e);
        for (Echo e : a.echoes) {
            St s = st(e);
            if (s.alive && e.hp <= 0) { s.alive = false; deaths.add(now); if (huntStart >= 0) deathsIn++; if ((on("learned") || on("ucb")) && !on("hcredit")) reward(s.role, 0); }
        }
        if (on("retreat")) for (Echo e : mem) { // (f) a hurt Echo leaves for a cell far from every player and out of their sight
            St s = st(e); Player p = a.nearestPlayer(e); double dp = p == null ? 1e9 : flat(e.pos, p.pos);
            if (!s.retreat && e.hp01() < .35 && dp < 30) { s.retreat = true; s.rspot = null; count("retreat"); }
            else if (s.retreat && (e.hp01() >= .6 || dp > 45)) { s.retreat = false; s.rspot = null; }
            if (s.retreat && (s.rspot == null || now - s.rAt > 40)) { s.rspot = retreatSpot(e); s.rAt = now; }
        }
        // ---- board: newest sighting any member made ----
        boolean fresh0 = false;
        Echo best = null;
        for (Echo e : mem) if (e.lastSeen() != null && e.seenAge(now) <= 20 && (best == null || e.seenAge(now) < best.seenAge(now))) best = e;
        if (best != null && now - best.seenAge(now) > btick) {
            Seen s = best.lastSeen();
            long t = now - best.seenAge(now);
            Vec d = new Vec(s.vel().x(), 0, s.vel().z());
            if (d.len() > .3) bdir = d.norm();
            else if (bpos != null && flat(s.pos(), bpos) > 1.5 && t - btick < 200) bdir = unit(s.pos().x() - bpos.x(), s.pos().z() - bpos.z());
            else if (bdir == null || t - btick > 200) bdir = unit(s.pos().x() - home().x(), s.pos().z() - home().z());
            bpos = s.pos(); blook = unit(s.look().x(), s.look().z()); btick = t; bprey = best.prey; seer = best;
            fresh0 = true;
            if (on("alarm")) { if (now >= alarmUntil) count("alarm"); alarmUntil = Math.max(alarmUntil, btick + c.coopAlarm); }
        }
        if ((on("live") || on("alarmLive")) && bpos != null && now - btick < ttl()) { // wallhack ablation: the true position, not a sighting
            Player p = null;
            for (Player q : a.players) if (!q.dead && !q.escaped && (p == null || q.pos.dist(bpos) < p.pos.dist(bpos))) p = q;
            if (p != null) { bdir = p.pos.dist(bpos) > .2 ? unit(p.pos.x() - bpos.x(), p.pos.z() - bpos.z()) : bdir; bpos = p.pos; btick = now; }
        }
        boolean fresh = bpos != null && bprey != null && now - btick < ttl();
        // immediate HELP on a sighting near home (one cry, then the receivers' own heard() path joins)
        if (on("help") && fresh0 && best != null && a.commsOn() && now - lastHelp > 200 && flat(bpos, home()) < a.radius[0] * .5) {
            lastHelp = now;
            a.send(Comms.Msg.of(best.uid, Signal.HELP, Signal.Payload.EMPTY.withTarget(bprey, bpos), a.keys[0], now), best, now);
        }
        // ---- board relay / alarm (every second) ----
        if (fresh && now % 20 == 0) {
            boolean alarm = on("alarm") && now < alarmUntil, feed = on("board") || on("target") || urg(now) > 1.3;
            if (alarm || feed) for (Echo e : mem) {
                if (e == seer || e.seenAge(now) <= 40) continue;
                if (alarm && e.hp01() > .3) { if (!e.hunting() || e.needs(bpos, now)) e.joinHunt(bprey, bpos, btick, now); e.objective = new Explore.Objective("hunt", bpos, .9, alarmUntil); }
                else if (feed && (c.coopRange <= 0 || seer == null || flat(seer.pos, e.pos) <= c.coopRange)) e.know(bprey, bpos, btick, now); // btick: when the board's sighting was made, so the brain's lead decays from then
            }
        }
        // ---- leader ----
        if (on("leader")) {
            Echo ld = mem.stream().min(Comparator.comparing(e -> e.uid)).orElse(null);
            if (leader != null && leader.hp <= 0 && ld != leader) { confuse = now + 300; count("leaderLost"); }
            leader = ld;
        }
        // ---- rescue: the nearest two others help an Echo that was just hit ----
        if (on("rescue")) for (Echo h : mem) {
            St hs = st(h);
            if (!h.hurtWithin(now, 5) || now - hs.rescueAt < 100 || h.prey == null) continue;
            hs.rescueAt = now;
            mem.stream().filter(o -> o != h && o.hp01() > .4).sorted(Comparator.comparingDouble(o -> o.pos.dist(h.pos))).limit(2).forEach(o -> {
                st(o).rescueUntil = now + 300; o.joinHunt(h.prey, h.pos, now); count("rescue");
            });
        }
        // (group retreat after two deaths in 30 s removed 2026-11-29 at the user's request: no forced pack retreat; fleeing comes from Activity costs)
        // ---- turns: the token holder rests after its strike ----
        if (token != null && token.recovery > 0) { st(token).restUntil = now + 100; token = null; }
        if (now % 10 == 0) plan(mem, now);
        a.cpu(Arena.Cpu.DECIDE, t0);
    }

    // ---------------------------------------------------------------- echo-side ideas

    /** (b) urgency: 1 at the start of a hunt, rising to 3x over 900 ticks; feeds intrusion, the hunt cap, the board relay, the `go` timer and the soft holds. */
    double urg(long now) { return !on("urgency") || huntStart < 0 ? 1 : 1 + 2 * Math.min(1, (now - huntStart) / 900.0); }

    /** The player went down (Arena hook): the hunt ends with its terminal reward now. */
    void killed(long now) { killIn = true; if (huntStart >= 0) { endHunt(now); resetHunt(); } }

    private void resetHunt() {
        if (on("urgency") && c.pressure) { var l = new EchoConfig().limits(); int per = c.coopCap > 0 ? c.coopCap : l.perPlayer(); a.pressure.limits(c.coopCap > 0 ? new Pressure.Limits(per, Math.max(l.world(), 2 * per), l.warning(), l.recovery(), l.quiet()) : l); }
        huntStart = -1; go = false; token = null; lastSet.clear(); for (St s : st.values()) { s.staged = false; s.ord = null; } }

    /** (a) hunt-level credit + (d) fallback. Terminal: kill + (minus .25 per Echo lost), Echo death without a kill -1, a hit but no kill (driven off) +.2, nothing (abandoned) -.2. */
    private void endHunt(long now) {
        double T = killIn ? 1 - .25 * deathsIn : deathsIn > 0 ? -1 : hitsIn > 0 ? .2 : -.2;
        count(T > .5 ? "huntWin" : T < 0 ? "huntLose" : "huntDraw");
        if (on("hcredit")) { // discounted return over the decisions of the whole hunt, trained on the advantage over a per-action baseline
            int n = decs.size();
            for (int i = 0; i < n; i++) {
                Dec d = decs.get(i);
                double g = Math.pow(c.gamma, n - 1 - i) * T, b = bl.getOrDefault(d.act, 0.0);
                bl.put(d.act, b + .1 * (g - b));
                a.hunter.learn(d.act, d.x, g > b);
            }
            for (Role r : usedRoles) reward(r, T > .5 ? 1 : T < 0 ? 0 : .4);
        }
        if (on("fallback")) {
            win.add(T); if (win.size() > WIN) win.poll();
            if (win.size() == WIN) {
                double m = win.stream().mapToDouble(d -> d).average().orElse(0);
                if (good == null || m > bestWin) { bestWin = m; good = snapshot(a.learners, this); }
                else if (m < bestWin - .5) { restore(a.learners, good, this); fallbacks++; count("fallback"); win.clear(); bestWin -= .1; }
            }
        }
        decs.clear(); usedRoles.clear(); killIn = false; deathsIn = hitsIn = 0;
    }

    /** An Echo learner outcome (Echo.learn): true = Coop took it (deferred to the end of the hunt). Also per-personality counters. */
    boolean attack(Echo e, String act, double[] x, boolean worked) {
        char pc = pers(e);
        if (act.equals("attack")) {
            if (pc != '-') { count("att:" + pc); if (worked) count("hit:" + pc); }
            if (worked && huntStart >= 0) hitsIn++;
            if ((on("learned") || on("ucb")) && !on("hcredit")) reward(st(e).role, worked ? 1 : 0);
        }
        if (on("hcredit") && huntStart >= 0) { decs.add(new Dec(act, x)); return true; }
        return false;
    }

    /** (e) per-Echo personality: A aggressive (ignores holds), C cautious (waits for company, rests when hurt), S stalker (behind, waits until unseen), F flanker. persM = mixed pack by Echo index. */
    char pers(Echo e) {
        if (on("persA")) return 'A';
        if (on("persC")) return 'C';
        if (on("persS")) return 'S';
        if (on("persF")) return 'F';
        return on("persM") ? "ACSF".charAt(Math.floorMod(a.echoes.indexOf(e), 4)) : '-';
    }

    /** (f) far from every player, covered from their sight (no clear line from the player's eye). */
    private Vec retreatSpot(Echo e) {
        Vec best = null; double bs = -1e9;
        for (int i = 0; i < 16; i++) {
            double th = 2 * Math.PI * i / 16;
            Vec v = a.room.clampIn(e.pos.add(Math.cos(th) * 14, 0, Math.sin(th) * 14));
            double dmin = 1e9; boolean cov = true;
            for (Player p : a.players) if (!p.dead && !p.escaped) { dmin = Math.min(dmin, flat(v, p.pos)); if (a.room.visualClear(v.add(0, 1.6, 0), p.truth().eye())) cov = false; }
            double sc = Math.min(dmin, 40) + (cov ? 15 : 0) - .3 * flat(v, e.pos);
            if (sc > bs) { bs = sc; best = v; }
        }
        return best;
    }

    /** Arena-side body override for a retreating Echo (scripted brain only; the real brain only goes passive: hook needed, see echo-coop.md). */
    Echo.Move retreatMove(Echo e, long now) {
        St s = st.get(e);
        if (s == null || !s.retreat || s.rspot == null) return null;
        e.windup = 0;
        if (flat(e.pos, s.rspot) < 1.5) return new Echo.Move(Act.WAIT, e.pos, new ArrayDeque<>(), Mode.FREEZE);
        if (e.issued != null && e.issued.act() == Act.INTERCEPT && e.issued.target().dist(s.rspot) < 1.5 && now % 10 != 0 && !e.issued.way().isEmpty()) return e.issued;
        return new Echo.Move(Act.INTERCEPT, s.rspot, new ArrayDeque<>(a.room.path(e.pos, s.rspot)), Mode.RUN);
    }

    void reward(Role r, double x) { int i = r.ordinal(); cnt[i]++; val[i] += .1 * (x - val[i]); }

    // ---------------------------------------------------------------- roles and staging

    private void plan(List<Echo> mem, long now) {
        List<Echo> H = new ArrayList<>();
        for (Echo e : mem) if (e.hunting()) H.add(e);
        if (H.isEmpty()) {
            if (now - lastHunters > 200 && huntStart >= 0) { endHunt(now); resetHunt(); }
            return;
        }
        lastHunters = now;
        if (huntStart < 0) huntStart = now;
        double urg = urg(now);
        if (on("urgency") && c.pressure) { // (b) Pressure licence: the per-player hunt cap grows with urgency (base = coopCap or the default)
            var l = new EchoConfig().limits(); int per = c.coopCap > 0 ? c.coopCap : l.perPlayer();
            int cap = (int) Math.ceil(per * Math.sqrt(urg));
            a.pressure.limits(new Pressure.Limits(cap, Math.max(l.world(), 2 * cap), l.warning(), l.recovery(), l.quiet()));
        }
        boolean haveT = bpos != null && bprey != null && now - btick < ttl();
        if (roleMode) assign(H, mem, now, haveT);
        Vec T = haveT ? bpos : null, home = home();
        List<Echo> act = new ArrayList<>();
        for (Echo e : H) { Role r = st(e).role; if (r != Role.GUARD && r != Role.RESERVE && r != Role.WATCH) act.add(e); }
        double atan = T == null ? 0 : Math.atan2(home.z() - T.z(), home.x() - T.x());
        if (T != null) act.sort(Comparator.comparingDouble(e -> Math.atan2(e.pos.z() - T.z(), e.pos.x() - T.x())));
        // expected pack centre, for herding
        double cx = 0, cz = 0; for (Echo e : act) { cx += e.pos.x(); cz += e.pos.z(); }
        if (!act.isEmpty()) { cx /= act.size(); cz /= act.size(); }
        // in position = within 9 blocks of the shared target
        int inPos = 0;
        if (T != null) for (Echo e : act) if (flat(e.pos, T) < 9) inPos++;
        boolean gated = on("together") || regroupGate;
        if (T != null && !go && (inPos >= Math.min(c.coopNeed, act.size()) || now - huntStart > 900 / urg)) { go = true; regroupGate = regroupGate && now < retreatUntil; if (gated) count("go"); }
        if (now < retreatUntil) go = false;
        double R = Math.max(4, c.coopRing - (now - huntStart) / 10.0);
        boolean search = on("search") && bpos != null && now - btick > 100 && now - btick < ttl();
        if (on("turns") && (token == null || token.hp <= 0 || !token.hunting() || now - tokenAt > 200)) {
            token = act.stream().filter(e -> now >= st(e).restUntil).min(Comparator.comparingDouble(e -> T == null ? 0 : flat(e.pos, T))).orElse(null);
            tokenAt = now;
        }
        int k = 0;
        for (Echo e : H) {
            St s = st(e);
            s.holdSoft = s.holdHard = s.passive = false; s.side = null;
            Vec w = null;
            if (s.planned != s.role) { s.planned = s.role; s.staged = false; s.ord = null; }
            if (now < retreatUntil) { s.passive = true; s.holdHard = true; s.ord = null; continue; }
            if (now < s.restUntil) s.passive = true;
            boolean isAct = act.contains(e);
            int slot = act.indexOf(e);
            if (search && isAct) {
                double th = 2 * Math.PI * slot / Math.max(1, act.size()) + atan;
                w = bpos.add(Math.cos(th) * (12 + 6 * (slot % 2)), 0, Math.sin(th) * (12 + 6 * (slot % 2)));
            } else if (T != null) {
                Vec dir = bdir == null ? unit(T.x() - home.x(), T.z() - home.z()) : bdir, perp = new Vec(-dir.z(), 0, dir.x());
                boolean engaged = a.m.lastStrike >= 0 && now - a.m.lastStrike < 80;
                switch (s.role) {
                    case FLANK_L, FLANK_R -> {
                        double sgn = s.role == Role.FLANK_L ? 1 : -1;
                        w = T.add(perp.mul(sgn * 11)).sub(dir.mul(3)); s.side = "behind"; s.holdSoft = !s.staged;
                    }
                    case CUTTER -> { w = T.add(dir.mul(18)); s.holdSoft = !s.staged; }
                    case BLOCK -> { w = T.add(dir.mul(9)); }
                    case AMBUSH -> {
                        Vec ed = on("herd") && !act.isEmpty() ? unit(T.x() - cx, T.z() - cz) : dir;
                        w = T.add(ed.mul(26)); s.holdSoft = flat(e.pos, T) > 8;
                    }
                    case DECOY -> {
                        Vec lk = blook == null ? dir.mul(-1) : blook;
                        w = T.add(lk.mul(9)); s.holdSoft = !engaged && act.stream().noneMatch(o -> st(o).role == Role.CHASER && flat(o.pos, T) < 7);
                    }
                    case WATCH -> { w = T.add(unit(home.x() - T.x(), home.z() - T.z()).mul(22)); s.holdHard = true; }
                    case FINISH -> s.holdHard = a.c.playerHealth - a.m.dealt > a.c.playerHealth / 2;
                    default -> { }
                }
                if (isAct && s.role != Role.AMBUSH && s.role != Role.DECOY) {
                    if (on("ring") && !go) { // closing ring from coopRing blocks
                        double th = atan + 2 * Math.PI * slot / Math.max(1, act.size());
                        w = T.add(Math.cos(th) * R, 0, Math.sin(th) * R); s.holdSoft = true;
                        if (R <= 5) go = true;
                    } else if (on("angle") && !s.staged && s.role == Role.CHASER || on("angle") && !roleMode && !s.staged) {
                        double th = atan + 2 * Math.PI * slot / Math.max(1, act.size());
                        w = T.add(Math.cos(th) * 9, 0, Math.sin(th) * 9);
                    }
                    if (gated && !go) s.holdSoft = true;
                    if (on("turns") && e != token) s.holdHard = true;
                    if (on("unseen") && blook != null && now - btick < 60) {
                        double dx = e.pos.x() - T.x(), dz = e.pos.z() - T.z(), d = Math.hypot(dx, dz);
                        if (d < 40 && d > .5 && (dx * blook.x() + dz * blook.z()) / d > Math.cos(Math.toRadians(55))) s.holdHard = true;
                    }
                }
                char pc = pers(e);
                if (pc != '-') switch (pc) { // (e) personalities act on the same inputs as the roles
                    case 'A' -> { s.holdSoft = s.holdHard = false; }
                    case 'C' -> { if (e.hp01() < .6) s.passive = true; else s.holdSoft = flat(e.pos, T) < 14 && inPos < 2 && now - huntStart < 600; }
                    case 'S' -> {
                        s.side = "behind";
                        if (blook != null && now - btick < 60) {
                            double dx = e.pos.x() - T.x(), dz = e.pos.z() - T.z(), d = Math.hypot(dx, dz);
                            if (d < 40 && d > .5 && (dx * blook.x() + dz * blook.z()) / d > Math.cos(Math.toRadians(55))) s.holdHard = true;
                        }
                    }
                    default -> { w = T.add(perp.mul((Math.floorMod(a.echoes.indexOf(e), 2) == 0 ? 1 : -1) * 11)).sub(dir.mul(3)); s.side = "behind"; s.holdSoft = !s.staged; }
                }
                if (urg > 2) s.holdSoft = false;
                if (s.role == Role.GUARD || s.role == Role.RESERVE) s.passive = true;
                if (s.ord != null && w != null && flat(e.pos, s.ord) < 6) s.staged = true;
                if (s.staged && (s.role == Role.FLANK_L || s.role == Role.FLANK_R || s.role == Role.CUTTER || s.role == Role.BLOCK || on("angle") && s.role == Role.CHASER || pc == 'F')) w = null;
                if (s.staged && s.role == Role.DECOY && !s.holdSoft) w = null;
            }
            if (w == null) s.ord = null;
            else if (s.ord == null || w.dist(s.ord) > 5) { s.ord = a.room.clampIn(w); }
            k++;
        }
    }

    private static final List<Role> FRONT = List.of(Role.FLANK_L, Role.FLANK_R, Role.CUTTER, Role.AMBUSH, Role.DECOY, Role.BLOCK, Role.FINISH, Role.WATCH);

    private void assign(List<Echo> H, List<Echo> mem, long now, boolean haveT) {
        boolean changed = lastSet.size() != H.size() || !lastSet.containsAll(H);
        Echo chaser = null; for (Echo e : H) if (st(e).role == Role.CHASER) chaser = e;
        boolean hurtChaser = on("swap") && chaser != null && chaser.hp01() < .5 && H.stream().anyMatch(o -> o.hp01() > .6);
        boolean dirty = changed || now - assignedAt >= 300 || hurtChaser;
        if (on("leader") && now < confuse) dirty = false; // the leader died: no one assigns until a new one takes over
        if (!dirty) return;
        assignedAt = now;
        lastSet.clear(); lastSet.addAll(H);
        List<Role> pool = new ArrayList<>();
        if (on("flank")) { pool.add(Role.FLANK_L); pool.add(Role.FLANK_R); }
        if (on("cutter")) pool.add(Role.CUTTER);
        if (on("ambush") || on("herd")) pool.add(Role.AMBUSH);
        if (on("decoy")) pool.add(Role.DECOY);
        if (on("block")) pool.add(Role.BLOCK);
        if (on("finisher")) pool.add(Role.FINISH);
        if (on("watch")) pool.add(Role.WATCH);
        pool.sort(Comparator.comparingInt(FRONT::indexOf));
        boolean dflt = pool.isEmpty() && !on("guard") && !on("reserve");
        if (dflt || on("three")) { pool.clear(); pool.add(Role.FLANK_L); pool.add(Role.FLANK_R); }
        Role tail = on("guard") || on("three") || dflt ? Role.GUARD : on("reserve") ? Role.RESERVE : Role.CHASER;
        List<Echo> r = new ArrayList<>(H);
        Vec ref = haveT ? bpos : home();
        Comparator<Echo> byDist = Comparator.comparingDouble(e -> flat(e.pos, ref) + (on("swap") && e.hp01() < .5 ? 15 : 0));
        if (on("byHealth")) r.sort(Comparator.comparingDouble((Echo e) -> -e.hp01()));
        else if (on("fixed") || on("three")) r.sort(Comparator.comparing((Echo e) -> e.uid));
        else r.sort(byDist);
        List<Role> seq = new ArrayList<>(); seq.add(Role.CHASER); seq.addAll(pool);
        int i = 0;
        for (Echo e : r) {
            Role role;
            if (on("reserve") && e.hp01() < .4) role = Role.RESERVE;
            else if (on("fixed")) { List<Role> all = new ArrayList<>(seq); if (tail != Role.CHASER) all.add(tail); role = all.get(Math.floorMod(a.echoes.indexOf(e), all.size())); i++; }
            else if ((on("learned") || on("ucb")) && i > 0) { List<Role> all = new ArrayList<>(pool); all.add(tail); all.add(Role.CHASER);
                double tot = Arrays.stream(cnt).sum(); // (c) ucb: value + exploration bonus for rarely tried roles, instead of epsilon-greedy
                role = on("ucb") ? all.stream().max(Comparator.comparingDouble(x -> val[x.ordinal()] + .6 * Math.sqrt(Math.log(2 + tot) / (1 + cnt[x.ordinal()])))).get()
                        : rng.nextDouble() < .2 ? all.get(rng.nextInt(all.size())) : all.stream().max(Comparator.comparingDouble(x -> val[x.ordinal()])).get(); i++; }
            else { role = i < seq.size() ? seq.get(i) : tail; i++; }
            if (st(e).role != role) count("role:" + role);
            st(e).role = role; usedRoles.add(role);
        }
        // reserve swaps in: healthy resting Echoes join the hunt
        if (on("reserve") && haveT) for (Echo e : mem) if (!e.hunting() && e.hp01() > .6 && H.size() < c.echoes) e.joinHunt(bprey, bpos, btick, now);
    }

    // ---------------------------------------------------------------- Echo hooks

    /** Called inside Echo.decide after the stock passive/holdFire: coop may only add holds and rests, never lift the stock ones (a hit always lets an Echo fight back). */
    void decide(Echo e, boolean attacked, long now) {
        St s = st.get(e);
        if (s == null) return;
        boolean engaged = a.m.lastStrike >= 0 && now - a.m.lastStrike < 80;
        if (!attacked) {
            if (s.holdHard || s.holdSoft && !engaged) { if (!e.creature.holdFire) count("holds"); e.creature.holdFire = true; }
            if (s.passive) e.creature.passive = true;
        }
        if (now < s.rescueUntil && e.creature != null) e.creature.intrusion(Math.max(e.creature.brain().intrusion, .8));
        double u = urg(now);
        if (u > 1 && e.creature != null && e.hunting() && !s.retreat) e.creature.intrusion(Math.max(e.creature.brain().intrusion, Math.min(.9, .3 * u)));
        if (s.retreat) { e.creature.holdFire = true; e.creature.passive = true; }
    }

    /** The staging order for this Echo (CUT_OFF to a spot, GUARD_EXIT for an ambush), or null to leave the director's. */
    Orders.Order order(Echo e, long now) {
        St s = st.get(e);
        if (s == null || s.ord == null || !e.hunting() || s.retreat) return null;
        return new Orders.Order(s.role == Role.AMBUSH ? Orders.Kind.GUARD_EXIT : Orders.Kind.CUT_OFF, s.ord, now + 120, now);
    }

    String side(Echo e) { St s = st.get(e); return s == null ? null : s.side; }

    // ---------------------------------------------------------------- co-evolution: snapshot / restore / frozen of the Echo-side learners

    /** Opaque copy of the Echo-side learners (hunter MoaCost, talk MoaCost, territory MoaCost, territory Bayes) and the coop role values. Fields that cannot be serialized are kept by reference and listed in shallow. */
    static final class Snap {
        final Map<String, Map<String, byte[]>> parts = new LinkedHashMap<>();
        final Map<String, Object> shared = new LinkedHashMap<>();
        final List<String> shallow = new ArrayList<>();
        double[] val, cnt;
    }

    static Snap snapshot(Arena.Learners L, Coop co) {
        Snap s = new Snap();
        Map<String, Object> src = new LinkedHashMap<>();
        src.put("hunter", L.hunter); src.put("talk", L.talk); src.put("territoryMoa", L.territoryMoa); src.put("bayes", L.bayes);
        src.forEach((k, o) -> s.parts.put(k, dump(o, k, s)));
        if (co != null) { s.val = co.val.clone(); s.cnt = co.cnt.clone(); }
        return s;
    }

    /** Puts the learners (and coop values) back exactly as snapshotted; a snapshot can be restored any number of times. */
    static void restore(Arena.Learners L, Snap s, Coop co) {
        Map<String, Object> dst = Map.of("hunter", L.hunter, "talk", L.talk, "territoryMoa", L.territoryMoa, "bayes", L.bayes);
        dst.forEach((k, o) -> load(o, s.parts.get(k), k, s));
        if (co != null && s.val != null) { co.val = s.val.clone(); co.cnt = s.cnt.clone(); }
    }

    /** frozen: the learners keep acting on what they know but learn nothing new (MoaCost FREEZE; the Echoes' Memory too). BayesLogit has no freeze: set ArenaConfig.learning=freeze for the territory Bayes arm. */
    static void freeze(Arena.Learners L, Arena arena, boolean frozen) {
        var mode = frozen ? MoaCost.Learning.FREEZE : MoaCost.Learning.LEARN;
        L.hunter.mode(mode); L.talk.mode(mode); L.territoryMoa.mode(mode);
        if (arena != null) for (Echo e : arena.echoes) if (e.memory() != null) e.memory().frozen = frozen;
    }

    private static final Set<String> SKIP = Set.of("log", "run", "header");

    private static Map<String, byte[]> dump(Object o, String name, Snap s) {
        Map<String, byte[]> out = new LinkedHashMap<>();
        for (Field f : o.getClass().getDeclaredFields()) {
            if (Modifier.isStatic(f.getModifiers()) || SKIP.contains(f.getName())) continue;
            try {
                f.setAccessible(true);
                Object v = f.get(o);
                try (var bo = new ByteArrayOutputStream(); var oo = new ObjectOutputStream(bo)) { oo.writeObject(copyable(v)); oo.flush(); out.put(f.getName(), bo.toByteArray()); }
            } catch (IOException | IllegalAccessException | RuntimeException e) {
                s.shallow.add(name + "." + f.getName());
                try { s.shared.put(name + "." + f.getName(), f.get(o)); } catch (IllegalAccessException ex) { /* skipped */ }
            }
        }
        return out;
    }

    /** Rows of the MOA journal are records; a plain list of them serializes only if they do, so give the serializer ArrayLists. */
    private static Object copyable(Object v) {
        if (v instanceof ArrayDeque<?> d) return new ArrayList<>(d);
        if (v instanceof LinkedHashSet<?> d) return new ArrayList<>(d);
        return v;
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void load(Object o, Map<String, byte[]> parts, String name, Snap s) {
        for (Field f : o.getClass().getDeclaredFields()) {
            if (Modifier.isStatic(f.getModifiers()) || SKIP.contains(f.getName())) continue;
            try {
                f.setAccessible(true);
                byte[] b = parts.get(f.getName());
                if (b == null) { Object sh = s.shared.get(name + "." + f.getName()); if (sh != null) f.set(o, sh); continue; }
                Object v;
                try (var oi = new ObjectInputStream(new ByteArrayInputStream(b))) { v = oi.readObject(); }
                if (f.getType() == ArrayDeque.class) v = new ArrayDeque((Collection) v);
                else if (f.getType() == LinkedHashSet.class) v = new LinkedHashSet((Collection) v);
                f.set(o, v);
            } catch (IOException | ReflectiveOperationException | RuntimeException e) { s.shallow.add("restore:" + name + "." + f.getName()); }
        }
    }
}
