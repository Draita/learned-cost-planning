package lastnative.arena;

import java.util.*;
import lastnative.core.Api.*;
import lastnative.core.Organism;
import lastnative.echo.*;
import lastnative.echo.Activity;
import lastnative.goap.DirectorHunt;
import lastnative.goap.HuntBrain;
import lastnative.goap.Memory;
import lastnative.nav.Nav;

/**
 * One headless Echo: the mod's own lastnative.echo.EchoBehaviour (decide, heard, talk, idle, ... verbatim) behind an Arena Host.
 * brain=real: the real HuntBrain (+ DirectorHunt) decides, as goapmod.Mind.control, and the OrganismEntity motor / BodyActions run on Phys.
 * brain=scripted: the v2 scripted hunt body standing in for HuntBrain (the HuntBrain then only carries the flags). Departures: docs/research/arena-v3.md.
 */
final class Echo extends EchoBehaviour {
    boolean oos; long oosFrom;
    static final String DIM = "minecraft:overworld";

    /** way = waypoints for the scripted body (and emptiness checks); intent = what the real motor follows. */
    record Move(Act act, Vec target, Deque<Vec> way, Mode mode, Intent intent) {
        Move(Act act, Vec target, Deque<Vec> way, Mode mode) { this(act, target, way, mode, new Intent(act, target, List.of(), mode, null, List.of(), null, null, "arena")); }
        static Move of(Intent i) {
            Deque<Vec> w = new ArrayDeque<>();
            for (Step s : i.path()) w.add(s.pos());
            return new Move(i.act(), i.target(), w, i.mode(), i);
        }
    }

    /** EchoBehaviour's view of one Arena Echo. */
    private static final class Hst implements Host {
        final Arena a; final UUID id; final int terr; Echo e; long now;
        Hst(Arena a, UUID id, int terr, long now) { this.a = a; this.id = id; this.terr = terr; this.now = now; }
        public UUID id() { return id; }
        public String dim() { return DIM; }
        public Vec home() { return e.home; }
        public long clock() { return now; }
        public boolean peaceful() { return !a.c.enabled; }
        public double drive(Drive d) { return d == Drive.AGGRESSION ? e.aggression : d == Drive.STRESS ? e.stress : e.o.d(d); }
        public void drive(Drive d, double v) { if (d == Drive.AGGRESSION) e.aggression = v; else if (d == Drive.STRESS) e.stress = v; else e.o.d(d, v); }
        public lastnative.core.Config config() { return a.cfg; }
        public WorldView world() { return a.room; }
        public HuntBrain creature() { return e.creature; }
        public Intent issued() { return e.issued == null ? null : e.issued.intent(); }
        public double health() { return e.hp01(); }
        public void heal(double hp) { e.hp = Math.min(a.eHealth(), e.hp + hp); }
        public void cry() { }
        public void signal(int which, long now) { a.signalled(which, now, e.pos); }
        public Pressure pressure() { return a.pressure; }
        public Comms comms() { return a.comms; }
        public Talk talk() { return a.talk; }
        public List<Comms.Listener> listeners() { return a.listeners(e); }
        public Comms.Sent say(Talk.Out o, long now) { return a.say(e, o, now); }
        public Population.Key territory() { return a.keys[terr]; }
        public List<Other> others() {
            List<Other> out = new ArrayList<>();
            for (Echo o : a.echoes) if (o != e && o.hp > 0) out.add(new Other(o.uid, a.keys[o.terr], o.pos, o.body().eye(), o.hp01(), o.activity.name(), DIM));
            return out;
        }
        public boolean isEcho(UUID id) { return a.echo(id) != null; }
        public int deaths(UUID prey, String side) { return a.hunter.deaths(prey, side); }
        public double aggression() { return a.territoryOn() && terr == 0 ? a.territory.aggression(a.key, now) / .35 : 1; }
        public boolean colonyAt(Vec at) { return a.licence(e, at, now); }
        public void detected() { a.m.detections++; }
        public void useful(UUID msg) { a.useful(msg); }
        public double radius() { return a.radius[terr]; }
        public long factTtl() { return e.co != null ? e.co.ttl() : FACT_TTL; }
        public void gate(boolean attacked, long now) { if (e.co != null) e.co.decide(e, attacked, now); }
        public void regroup(Vec player, long now) { if (a.territoryOn() && terr == 0) { a.territory.regroup(id, now); a.m.regroupAsks++; } }
        public lastnative.goap.MoaCost breakOffMoa() { return a.learners.breakOff; }
        public boolean holdRelease() { return a.c.holdRelease; }
    }

    final Arena a;
    final Coop co; // null = no coop switch
    final int terr;
    private final Hst host;
    private final Random rng;
    long slowUntil, bumpAt = Long.MIN_VALUE / 4;
    boolean helper;
    final Organism o = new Organism();
    // ---- body / creature stand-in ----
    Vec pos, look = new Vec(1, 0, 0), home;
    double hp, aggression, stress;
    Move issued;
    String quietSide;
    private Vec hintPos;
    private long hintTick = Long.MIN_VALUE / 4, seenTick = Long.MIN_VALUE / 4, judgeAt = Long.MIN_VALUE / 4;
    private Seen last;
    int windup, recovery;
    Percept percept;
    double damageIn; String attackerIn;
    long arrivedAt = -1, hesitateUntil, attackAt = -1;
    private boolean hesitatedWas;
    double[] attackX;
    private double lastD = -1;
    // ---- real brain / motor ----
    HuntBrain creature;
    private DirectorHunt director;
    Phys ph;
    Mode posture = Mode.WALK;
    private Intent cur;
    /** Test hook (ClimbBreakTest): when set, the body executes this intent instead of the brain's, so body execution is isolated from the learned model. */
    Intent forced;
    private Memory mem;
    Player struck;
    /** HUNT_ROCK: windup ticks left, and the target of a rock released this tick (Arena.throwRock picks it up). */
    int rockT; Player thrown;
    /** BREAK_OBSTRUCTION: ticks spent on the block; HUNT_CLIMB: blocks placed this climb and the next jump / place tick. */
    int breakT, climbed; long climbJump, climbPlace;
    int hurtT;
    /** Tools: ticks left burning, and the tick of the last in-fire damage (Tools.tick). */
    int burnT; long fireAt = -1000; boolean burnFire;
    private int idx, kinBlock, sidx; private long swimAt, wetSince; private List<Step> swim; private Vec wetFrom;
    /** In the water this long with under WET_STALL_DIST of headway = stuck (the step fails, the learner sees it). */
    static final int WET_STALL_TICKS = 100; static final double WET_STALL_DIST = 2;
    /** Within this of its target a move has arrived (think's done). */
    static final double ARRIVE = 1.2;
    private boolean bodyStuck, wasStuck;
    private int stuckT;
    private Act lastAct;
    private static final double SEPARATION = 1.2, CHARGE_FREE = 5;
    private static final int KIN_STUCK = 20;

    /** Hunter learner situation: health, distance, allies within 6 of me, behind the player. */
    double[] hx(double d) {
        int near = 0;
        for (Echo e : a.echoes) if (e != this && e.hp > 0 && e.pos.dist(pos) < 6) near++;
        return new double[] {hp01(), Math.min(1, d / 8), Math.min(1, near / 3.0), "behind".equals(quietSide) ? 1 : 0};
    }

    /** Ends the open attack trial: worked = a credited hit landed (own, or any pack hit with credit=team). */
    void resolveAttack(boolean worked) { if (attackAt >= 0) { learn("attack", attackX, worked); attackAt = -1; } }
    /** Hunter learner outcome; Coop may defer it to the end of the hunt (hcredit). */
    private void learn(String act, double[] x, boolean worked) { if (co == null || !co.attack(this, act, x, worked)) a.hunter.learn(act, x, worked); }

    Echo(Arena a, UUID uid, Vec spawn, Vec home, long now, int terr) {
        super(new Hst(a, uid, terr, now));
        host = (Hst) h; host.e = this;
        this.terr = terr;
        rng = new Random(uid.getLeastSignificantBits() ^ now);
        this.a = a; this.co = Coop.of(a); this.pos = spawn; this.home = home;
        o.id = uid.toString(); o.rng = uid.getMostSignificantBits(); o.home = home; o.pos = spawn;
        hp = a.eHealth();
        var c = a.cfg;
        mem = new Memory();
        creature = new HuntBrain(o, c, a.room, null, mem, a.tune);
        creature.budget = a.planBudget; // = Mind:188
        a.bindPolicy(this);
        if (a.real) creature.live(() -> a.liveView(creature.lastSeen()));
        if (a.real) {
            ph = new Phys(a.room, spawn, c.bodyWidth, c.entityHeight, c.stepHeight, c.jumpVelocity, c.gravity, c.airDrag);
            ph.instant = true; ph.stuckLimit = (int) c.stuckTicksLimit + 1; ph.stuckProgress = c.stuckProgress;
            creature.moa(a.hunter);
            if (!a.c.ctl.equals("blind")) director = new DirectorHunt(c);
        }
    }

    // ---- coop hooks (Coop.java) ----
    Seen lastSeen() { return last; }
    boolean hunting() { return hp > 0 && activity == Activity.HUNT; }
    Memory memory() { return mem; }
    /** = heard(PLAYER_SEEN): a told sighting becomes the hint and the prey. */
    void know(UUID player, Vec at, long seen, long now) { boolean n = needs(at, now); if (n) { hintPos = at; hintTick = now; } know(player, n, at, seen, now); }
    /** A hint resets the plan: only re-send when it moved on or went stale. */
    boolean needs(Vec at, long now) { return hintPos == null || flat(hintPos, at) > 4 || now - hintTick > 200; }
    long seenAge(long now) { return last == null ? Long.MAX_VALUE : now - seenTick; }
    double hp01() { return hp / a.eHealth(); }
    static double flat(Vec x, Vec y) { return Math.hypot(x.x() - y.x(), x.z() - y.z()); }

    /** Nearest dry floor (air with headroom on a non-liquid solid block) within 24 blocks, ring by ring; the room centre if none. */
    static Vec bank(Arena a, Vec p) {
        Room r = a.room;
        for (int d = 1; d <= 24; d++) for (int dx = -d; dx <= d; dx++) for (int dz = -d; dz <= d; dz++) {
            if (Math.max(Math.abs(dx), Math.abs(dz)) != d) continue;
            int x = p.bx() + dx, z = p.bz() + dz;
            for (int y = p.by() + 3; y >= p.by() - 3; y--)
                if (!r.solid(x, y, z) && !r.liquid(x, y, z) && !r.solid(x, y + 1, z) && r.solid(x, y - 1, z) && !r.liquid(x, y - 1, z)) return new Vec(x + .5, y, z + .5);
        }
        return r.clampIn(r.centre);
    }

    /** The scripted body has no HuntBrain hint to read: remember where the pack call pointed. */
    @Override public boolean joinHunt(UUID target, Vec at, long seen, long now) { hintPos = at; hintTick = now; return super.joinHunt(target, at, seen, now); }

    /** Mind.control: percept, EchoBehaviour.decide, creature tick, else EchoBehaviour.idle. */
    void control(long now) {
        host.now = now;
        if (co != null) co.tick(now);
        Percept p = percept;
        double dmg = damageIn; String atk = attackerIn; damageIn = 0; attackerIn = null;
        Percept q = new Percept(now, body(), p.seen(), p.heard(), List.of(), List.of(), dmg, atk, 0, p.exposed(), false, p.visibility(), p.huntSight());
        for (Seen s : q.seen()) { last = s; seenTick = now; }
        o.tick = now; o.pos = pos;
        Activity before = activity;
        long t0 = System.nanoTime();
        decide(q, q.seen(), now);
        a.cpu(Arena.Cpu.DECIDE, t0);
        track(before, now);
        t0 = System.nanoTime();
        Move out = a.real ? think(q, now) : hunt(now);
        if (out == null && creature.passive && (!a.real || creature.current() == null)) { var i = idle(q, now); out = i == null ? null : Move.of(i); }
        else if (out == null && issued == null) out = still(Act.WAIT, pos);
        if (co != null && !a.real) { var rt = co.retreatMove(this, now); if (rt != null) out = rt; } // (f) smart retreat, scripted body only
        if (out != null) { issued = out; if (a.real) retarget(out); }
        a.cpu(Arena.Cpu.BODY, t0);
    }

    /** Metrics and the learner/coop views of this tick's decision (observation only). */
    private void track(Activity before, long now) {
        if (seenNow) { if (oos) a.m.oosReacq++; oos = false; }
        else if (activity == Activity.HUNT && prey != null) { if (!oos) oosFrom = now; oos = true; a.m.oosPursue++; }
        else if (oos && before == Activity.HUNT) { a.m.oosGaveUp++; a.m.oosGiveTicks += now - oosFrom; oos = false; }
        else if (oos && !knownNow) oos = false;
        if ("judge".equals(pressureNow)) { if (now - judgeAt > 400) a.m.avoids++; judgeAt = now; }
        if (hesitateNow && !hesitatedWas) a.m.hesitations++; // the real brain's hold-off (the scripted stand-in counts its own in hunt())
        hesitatedWas = hesitateNow;
        if (activity != before && !goal.equals("none")) a.m.replans++;
        if (now % SAY == SAY / 2) a.m.talkCalls++;
        quietSide = null;
        if (activity == Activity.HUNT && prey != null && (a.real || a.c.flank)) { // scripted flank=false: Mind:118 nulls it (the real path overwrites it with the director's side)
            var holder = a.comms.claims(uid).holder(prey, "chase", now);
            if (holder != null && !holder.owner().equals(uid)) quietSide = "behind";
        }
        if (co != null && co.side(this) != null) quietSide = co.side(this);
        if (side != null) quietSide = side; // territory flank job
    }

    /** Mind.control: drives, director orders, HuntBrain.tick. */
    private Move think(Percept q, long now) {
        o.d(Drive.AGGRESSION, aggression); o.d(Drive.STRESS, stress);
        Intent cur = issued == null ? null : issued.intent();
        boolean done = cur != null && !cur.path().isEmpty() && flat(pos, cur.target()) < ARRIVE;
        var cord = co == null ? null : co.order(this, now); // a coop staging order replaces the director's (a re-sent order only extends it)
        if (director != null) {
            var dord = director.order(now, creature.lostFor(), creature.lastSeen(), creature.seenAge(), pos, DirectorHunt.exits(null), DirectorHunt.guess(null));
            creature.order(cord != null ? cord : dord);
            creature.quietSide(side != null ? side : director.orders().side()); // = Mind: a territory flank job wins
        } else { if (cord != null) creature.order(cord); creature.quietSide(quietSide); }
        if (co != null && co.side(this) != null) creature.quietSide(co.side(this));
        stuckT = bodyStuck ? stuckT + 1 : 0; // a body that stays stuck keeps failing its step (every STUCK_REPORT ticks), so the plan drops the blocked route
        Intent out = creature.tick(q, done, bodyStuck && (!wasStuck || stuckT % lastnative.goap.HuntBrain.STUCK_REPORT == 0));
        wasStuck = bodyStuck;
        if (out == null && creature.passive && creature.current() == null) return null; // idle() drives
        if (out == null) return issued == null ? new Move(Act.WAIT, pos, new ArrayDeque<>(), Mode.FREEZE) : null;
        return Move.of(out);
    }

    /** OrganismEntity.setIntent: a new intent restarts the path, and cancels the action when the act or target changed. */
    private void retarget(Move m) {
        cur = m.intent(); idx = 0;
        if (lastAct != m.act()) { windup = recovery = 0; lastAct = m.act(); }
        if (m.intent().path().isEmpty()) { bodyStuck = false; ph.still = 0; ph.stuck = false; }
    }

    Body body() {
        if (a.real) return new Body(pos, look, ph.vel(), posture, ph.ground, bodyStuck, hp, a.eHealth());
        return new Body(pos, look, Vec.ZERO, issued == null ? Mode.WALK : issued.mode(), true, false, hp, a.eHealth());
    }

    // ---- HuntBrain stand-in ----

    /** Null while passive. Chases the freshest knowledge of the prey; flanks behind when told to; strikes on wind-up when not holding fire. */
    private Move hunt(long now) {
        if (creature.passive && windup == 0) return null;
        Vec tgt = null, tlook = null;
        if (last != null && now - seenTick <= SAY) { tgt = last.pos(); tlook = last.look(); }
        else if (hintPos != null && now - hintTick < SAFE) tgt = hintPos;
        else if (prey != null) { Fact f = facts.best(prey, "player", now); if (f != null) tgt = f.at(); }
        if (tgt == null) return still(Act.INVESTIGATE_REGION, pos);
        double d = flat(pos, tgt);
        look = new Vec(tgt.x() - pos.x(), 0, tgt.z() - pos.z()).norm();
        if (windup > 0) return issued != null && issued.act() == Act.ATTACK ? issued : new Move(Act.ATTACK, tgt, new ArrayDeque<>(), Mode.WALK);
        // coop staging order (CUT_OFF spot / GUARD_EXIT ambush): the real brain walks to it while the player is unseen and drops it on sight; scripted stand-in does the same
        var cord = co == null ? null : co.order(this, now);
        if (cord != null && !(last != null && now - seenTick <= SAY)) {
            Vec g = cord.pos();
            if (flat(pos, g) > 3) {
                if (issued != null && issued.act() == Act.INTERCEPT && !issued.way().isEmpty() && issued.target().dist(g) < 1.5 && now % 10 != 0) return issued;
                return new Move(Act.INTERCEPT, g, new ArrayDeque<>(a.room.path(pos, g)), d > 8 ? Mode.RUN : Mode.WALK);
            }
            if (cord.kind() == lastnative.goap.Orders.Kind.GUARD_EXIT) return still(Act.WAIT, pos);
        }
        if (now % 100 == 0) { // hunter learner: moves count as worked on 2 blocks of progress or in range (easy, as in HuntBrain)
            if (lastD >= 0) learn("move/q", hx(d), d <= lastD - 2 || d <= a.eReach() + 2);
            lastD = d;
        }
        if (!creature.holdFire && recovery == 0 && d <= a.eReach() * .95 && now >= hesitateUntil) {
            double[] x = hx(d);
            double fa = a.hunter.factor("attack", x), fm = a.hunter.factor("move/q", x);
            if (rng.nextDouble() < Math.max(0, Math.min(.9, 1 - fa / fm))) { hesitateUntil = now + SAY; a.m.hesitations++; }
            else {
                windup = (int) a.eWindup(); a.m.attempts++; if (a.m.firstAttempt < 0) a.m.firstAttempt = now - a.roundStart;
                if (attackAt < 0) { attackAt = now; attackX = x; }
                return new Move(Act.ATTACK, tgt, new ArrayDeque<>(), Mode.WALK);
            }
        }
        Vec goalAt = tgt;
        if ("behind".equals(quietSide) && tlook != null && d > 2) goalAt = tgt.sub(new Vec(tlook.x(), 0, tlook.z()).norm().mul(2.5));
        var reserved = creature.brain().reserved;
        if (reserved != null) for (int i = 0; i < 6 && reserved.contains(Vec.cell(goalAt.bx(), Room.FLOOR, goalAt.bz())); i++) {
            double ang = Math.PI / 3 * (i + 1), dx = goalAt.x() - tgt.x(), dz = goalAt.z() - tgt.z();
            if (Math.hypot(dx, dz) < .5) { dx = pos.x() - tgt.x(); dz = pos.z() - tgt.z(); double l = Math.max(.1, Math.hypot(dx, dz)); dx *= 2.5 / l; dz *= 2.5 / l; }
            goalAt = tgt.add(dx * Math.cos(ang) - dz * Math.sin(ang), 0, dx * Math.sin(ang) + dz * Math.cos(ang));
        }
        if (creature.holdFire && d < 3) goalAt = tgt.add((pos.x() - tgt.x()) / Math.max(.1, d) * 4, 0, (pos.z() - tgt.z()) / Math.max(.1, d) * 4); // stalk at the edge until cleared
        if (issued != null && issued.act() == Act.INTERCEPT && !issued.way().isEmpty() && issued.target().dist(goalAt) < 1.5 && now % 10 != 0) return issued;
        var path = a.room.path(pos, goalAt);
        return new Move(Act.INTERCEPT, goalAt, new ArrayDeque<>(path), d > 8 ? Mode.RUN : Mode.WALK);
    }

    private static Move still(Act act, Vec at) { return new Move(act, at, new ArrayDeque<>(), Mode.FREEZE); }

    /** Body step: follow the issued way at the mode's speed; wind-up and recovery timers. Returns true when a strike lands now. */
    boolean move(long now) {
        aggression = Math.max(0, aggression - a.cfg.aggressionDecay / 20);
        stress = Math.max(0, stress - a.cfg.stressDecay / 20);
        if (a.real) return moveReal(now);
        if (recovery > 0) recovery--;
        if (windup > 0 && --windup == 0) { recovery = (int) a.eRecovery(); return true; }
        if (issued == null || issued.way().isEmpty() || windup > 0) return false;
        double v = (issued.mode() == Mode.RUN ? a.eRun() : issued.mode() == Mode.SNEAK ? a.cfg.speed(Mode.SNEAK) : a.eWalk()) / 20 * (now < slowUntil ? .5 : 1);
        Vec before = pos;
        pos = Room.advance(pos, issued.way(), v);
        Vec dir = pos.sub(before);
        if (creature.passive && dir.len() > 1e-6) look = dir.norm();
        return false;
    }

    /** OrganismEntity.motor + BodyActions on Phys. Returns true when a strike impacts a validated target now (the victim is `struck`). */
    private boolean moveReal(long now) {
        var c = a.cfg;
        if (hurtT > 0) hurtT--;
        Intent in = forced != null ? forced : cur != null ? cur : issued != null ? issued.intent() : null;
        if (in == null) in = new Intent(Act.WAIT, pos, List.of(), Mode.FREEZE, null, List.of(), null, null, "none");
        // BodyActions.attack
        boolean hold = false, strike = false;
        Player t = null;
        struck = null;
        if (in.act() == Act.ATTACK) {
            t = a.player(in.targetPlayer());
            if (windup > 0) {
                hold = true;
                if (t != null) turn(t.pos.x() - pos.x(), t.pos.z() - pos.z(), 360);
                if (--windup == 0) {
                    recovery = (int) a.eRecovery();
                    if (a.c.enabled && valid(t, a.eReach() + c.hitReachSlack)) { strike = true; struck = t; }
                }
            } else if (recovery > 0) { recovery--; hold = true; }
            else if (valid(t, a.eReach() * c.attackStartFraction)) {
                windup = Math.max(1, (int) a.eWindup()); hold = true;
                a.m.attempts++; if (a.m.firstAttempt < 0) a.m.firstAttempt = now - a.roundStart;
            }
        }
        if (in.act() == Act.HUNT_ROCK) { // BodyActions.throwRock: stand, face, wind up, release; then recover
            t = a.player(in.targetPlayer());
            hold = true;
            if (t != null) turn(t.pos.x() - pos.x(), t.pos.z() - pos.z(), 360);
            if (rockT > 0) { if (--rockT == 0) { recovery = (int) c.rockRecovery; if (t != null && !t.dead && a.room.visualClear(body().eye(), t.truth().eye())) thrown = t; else a.m.rockBlocked++; } }
            else if (recovery > 0) recovery--;
            else if (t != null) { rockT = Math.max(1, (int) c.rockWindup); a.m.rockWindups++; }
        } else { if (rockT > 0) a.m.rockCut++; rockT = 0; }
        if (in.act() == Act.BREAK_OBSTRUCTION && in.target() != null) { // BodyActions.breakBlock: in reach, stand and dig
            Vec bt = in.target(); int bx = bt.bx(), by = bt.by(), bz = bt.bz();
            if (a.room.solid(bx, by, bz) && body().eye().dist(bt.add(0, .5, 0)) <= c.reach + 1.5) { // = BodyActions.breakBlock and HuntBrain's break step (config reach)
                hold = true; turn(bt.x() - pos.x(), bt.z() - pos.z(), 360);
                double sec = a.room.breakSeconds(bx, by, bz);
                if (sec < 0 || c.echoBreakRate <= 0) breakT = 0;
                else if (++breakT >= Math.max(1, sec / c.echoBreakRate * 20)) { a.echoSet(bx, by, bz, Room.AIR); breakT = 0; a.m.blocksBroken++; }
            }
        } else breakT = 0;
        boolean pillar = false;
        if (in.act() == Act.HUNT_CLIMB) { a.m.climbTicks++; if (climbed >= c.climbMax) a.m.climbCapped++; }
        if (in.act() == Act.HUNT_CLIMB && in.target() != null && flat(pos, in.target()) < 1.2 && pos.y() < in.target().y() - .5 && climbed < c.climbMax) { // BodyActions.climb: jump, place under the feet
            hold = true; pillar = true; a.m.climbPillarTicks++;
            int x = pos.bx(), y = pos.by(), z = pos.bz();
            if (!ph.ground && !a.room.solid(x, y - 1, z) && pos.y() >= y && now >= climbPlace) { a.echoSet(x, y - 1, z, Room.STONE); climbed++; climbPlace = now + 4; a.m.blocksClimbed++; }
        }
        if (in.act() != Act.HUNT_CLIMB) climbed = 0;
        // motor
        List<Step> path = in.path();
        // deep water (head under): Nav only walks, so it plans no way out of a pit (and a brain that is waiting never tries); float up and swim out along Room.path to the target, else to the nearest bank
        // latched: at the surface ph.wet drops for a moment, and handing the body back to the Nav path there made the two controllers cancel out (bobbing in place for a whole round)
        boolean swimming = swim != null && !(ph.ground && !ph.wet) || ph.wet && a.room.liquid(pos.bx(), pos.by() + 1, pos.bz()); // stays on until the body stands on dry ground
        int idx0 = idx;
        if (swimming) {
            if (swim == null || now - swimAt >= 20) {
                Vec g = in.target();
                if (g == null) g = bank(a, pos); // a target in the water is swum to (Room.path crosses water); clampIn(pos) here kept the body bobbing on its own spot all round
                swim = new ArrayList<>(); for (Vec v : a.room.path(pos, g)) swim.add(new Step(v, Mode.WALK)); swimAt = now; sidx = 0;
            }
            path = swim; idx = sidx;
            while (idx + 1 < path.size() && flat(pos, path.get(idx).pos()) < c.reachWalkH && Math.abs(path.get(idx).pos().y() - pos.y()) < 1.5) idx++; // a bob under the surface waypoint still counts
        } else swim = null;
        while (idx < path.size() && Nav.reached(pos, path.get(idx), c)) idx++;
        if (in.act() == Act.ATTACK) // flat out: aim at the next step once this one is within a tick's reach
            while (ph.ground && idx + 1 < path.size() && path.get(idx + 1).pos().by() <= path.get(idx).pos().by() && !path.get(idx).mode().climb() && !path.get(idx + 1).mode().climb()
                    && Math.abs(path.get(idx).pos().y() - pos.y()) < c.reachWalkV && Math.abs(path.get(idx + 1).pos().y() - pos.y()) < c.reachWalkV
                    && flat(path.get(idx).pos(), pos) <= c.speed(path.get(idx).mode()) / 20.0) idx++;
        Step tgt = idx < path.size() ? path.get(idx) : null;
        if (swimming) { sidx = idx; idx = idx0; }
        // = OrganismEntity.motor: a climb run under two blocks high, on solid ground at both ends, is ordinary stepping, not a climb (without this the
        // body met every one-block step down that Nav marks as a climb with "climb lost", and an Echo beside one stood failing the same route all round)
        boolean stepping = tgt != null && tgt.mode().climb() && !posture.climb() && ordinaryRun(path, swimming ? sidx : idx, pos);
        if (tgt != null && tgt.mode().climb() && !hold && !stepping
                && !(Nav.climbContact(a.room, pos.bx(), pos.by(), pos.bz(), tgt.mode().cells()) && Nav.climbContact(a.room, tgt.pos().bx(), tgt.pos().by(), tgt.pos().bz(), tgt.mode().cells()))) {
            cur = new Intent(Act.WAIT, pos, List.of(), Mode.WALK, null, List.of(), null, null, "climb lost"); idx = 0; // the planner sees the stuck flag and replans
            bodyStuck = true; ph.vx = ph.vz = 0;
            return strike;
        }
        Mode want = tgt != null ? tgt.mode() : in.mode() != null ? in.mode() : posture;
        if (tgt == null && want.climb()) want = want.silent ? Mode.SNEAK : Mode.WALK;
        if (stepping) want = Mode.WALK;
        posture = want;
        double sp = hold || want == Mode.FREEZE || want == Mode.SIT || want == Mode.SLEEP ? 0 : eSpeed(want) / 20.0 * (now < slowUntil ? .5 : 1);
        double px = pos.x(), pz = pos.z(), ty = tgt != null ? tgt.pos().y() : pos.y();
        double hx = tgt != null ? tgt.pos().x() - px : 0, hz = tgt != null ? tgt.pos().z() - pz : 0, hd = Math.hypot(hx, hz);
        boolean climbing = want.climb(), steer = hurtT <= c.hurtStaggerTicks;
        double wx = 0, wz = 0;
        if (tgt != null && sp > 0 && hd > 1e-6) { double s = Math.min(sp, hd); wx = hx / hd * s; wz = hz / hd * s; }
        // keep apart from other Echoes (OrganismEntity: push off and slip past on opposite sides; never in the last blocks of a charge)
        boolean closing = in.act() == Act.ATTACK && in.target() != null && flat(in.target(), pos) < CHARGE_FREE;
        double kx = 0, kz = 0;
        if (!climbing && !closing) { // also standing still: two bodies that reached the same spot ease apart (STAND_PUSH), they never stand inside each other
            int me = a.echoes.indexOf(this);
            for (int i = 0; i < a.echoes.size(); i++) {
                Echo o2 = a.echoes.get(i);
                if (o2 == this || o2.hp <= 0 || Math.abs(o2.pos.y() - pos.y()) >= c.entityHeight) continue;
                double dx = px - o2.pos.x(), dz = pz - o2.pos.z(), dd = Math.max(1e-3, Math.hypot(dx, dz)), w = Math.max(0, SEPARATION - dd) / SEPARATION, side = me < i ? .5 : -.5;
                kx += (dx - side * dz) / dd * w; kz += (dz + side * dx) / dd * w;
            }
            double push = sp > 0 ? sp * .6 : a.c.standPush;
            if (kx != 0 || kz != 0) { kx *= push; kz *= push; if (sp > 0) kinBlock++; } else kinBlock = 0;
        }
        if (steer) { wx += kx; wz += kz; } else { ph.vx += kx; ph.vz += kz; }
        double climbV = Double.NaN;
        if (climbing) {
            climbV = tgt == null || sp == 0 ? 0 : Math.max(-sp, Math.min(sp, ty - pos.y()));
            if (tgt != null && !a.room.solid(tgt.pos().bx(), tgt.pos().by() - 1, tgt.pos().bz())) {
                int[] w = wall(); wx += w[0] * c.wallPush; wz += w[1] * c.wallPush;
            }
        }
        boolean jump = !climbing && ph.ground && tgt != null && sp > 0 && !want.silent && ty > pos.y() + c.jumpMinRise && ty <= pos.y() + c.jumpMaxRise && (hd < c.jumpApproach || ph.hitH) && steer;
        ph.steer = steer; ph.swimTo = tgt != null ? ty : Double.NaN;
        ph.resize(Math.min(c.entityHeight, want.height)); // the mod resizes the hitbox with the posture (OrganismEntity.getDefaultDimensions); Nav plans crawls through 2-high gaps
        if (pillar && ph.ground && now - climbJump > 3) { jump = true; climbJump = now; }
        double fall = ph.tick(wx, wz, jump, climbV);
        pos = ph.pos();
        if (fall > 0) hp -= fall;
        if (tgt != null && sp > 0) bodyStuck = ph.stuck || kinBlock > KIN_STUCK && ph.still > 0; else ph.still = 0;
        // walked to the end of its path (or given none) yet short of where the step needs it: a move or a climb not at its target (Nav gave a
        // partial route), a break with the block out of reach. The body cannot finish the step, which would otherwise stand there until a replan
        // that picks the same step again; it fails like a stuck body (OrganismEntity.motor does the same)
        if (tgt == null && !swimming && !hold && shortOf(in)) bodyStuck = true;
        // a wet stall counts only while there is somewhere to go: steps left and the goal out of reach (an Echo holding in the water, e.g. striking a swimmer, is not stuck)
        Vec goal = in.target() != null ? in.target() : path.isEmpty() ? null : path.get(path.size() - 1).pos();
        boolean going = tgt != null && goal != null && flat(pos, goal) > (in.act() == Act.ATTACK ? a.eReach() : ARRIVE);
        if ((ph.wet || swimming) && going) { // a swim that makes no headway is stuck, even though the body keeps moving
            if (wetFrom == null) { wetFrom = pos; wetSince = now; }
            else if (now - wetSince >= WET_STALL_TICKS) { if (flat(pos, wetFrom) < WET_STALL_DIST && sp > 0) bodyStuck = true; wetFrom = pos; wetSince = now; }
        } else wetFrom = null;
        // facing: the wind-up faced the target above; else the look-at point, else the direction of travel
        if (!climbing && windup == 0) {
            if (in.lookAt() != null) turn(in.lookAt().x() - pos.x(), in.lookAt().z() - pos.z(), c.faceTurnRate);
            else if (Math.hypot(ph.vx, ph.vz) > 1e-4) turn(ph.vx, ph.vz, c.walkTurnRate);
        }
        return strike;
    }

    /** = OrganismEntity.ordinaryRun: the climb steps from `from` rise under Climb.MIN_RISE above the feet and stand on solid ground at both ends. */
    private boolean ordinaryRun(List<Step> path, int from, Vec feet) {
        int top = Integer.MIN_VALUE, j = from;
        for (; j < path.size() && path.get(j).mode().climb(); j++) top = Math.max(top, path.get(j).pos().by());
        Step first = path.get(from), end = path.get(j - 1);
        return lastnative.core.Climb.ordinary(top - feet.by(), a.room.solid(first.pos().bx(), first.pos().by() - 1, first.pos().bz()), a.room.solid(end.pos().bx(), end.pos().by() - 1, end.pos().bz()));
    }

    /** The step's target is not reached where its path ends: see moveReal (= OrganismEntity.shortOf). */
    private boolean shortOf(Intent in) {
        Vec t = in.target();
        if (t == null) return false;
        return switch (in.act()) {
            case INTERCEPT, FIND_CONCEALMENT -> !in.path().isEmpty() && flat(pos, t) >= ARRIVE;
            case HUNT_CLIMB -> flat(pos, t) >= ARRIVE;
            case BREAK_OBSTRUCTION -> a.room.solid(t.bx(), t.by(), t.bz()) && body().eye().dist(t.add(0, .5, 0)) > a.cfg.reach + 1.5;
            default -> false;
        };
    }

    private boolean valid(Player t, double reach) {
        return t != null && !t.dead && pos.dist(t.pos) <= reach && a.room.visualClear(body().eye(), t.truth().eye());
    }

    private double eSpeed(Mode m) { return m == Mode.RUN && a.c.echoRun != null ? a.c.echoRun : m == Mode.WALK && a.c.echoWalk != null ? a.c.echoWalk : a.cfg.speed(m); }

    private int[] wall() {
        for (int[] d : new int[][] {{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) if (a.room.solid(pos.bx() + d[0], pos.by(), pos.bz() + d[1]) || a.room.solid(pos.bx() + d[0], pos.by() + 1, pos.bz() + d[1])) return d;
        return new int[] {0, 0};
    }

    private void turn(double dx, double dz, double maxDeg) {
        if (Math.hypot(dx, dz) < 1e-6) return;
        double now = Math.atan2(look.z(), look.x()), want = Math.atan2(dz, dx), err = ((want - now + 3 * Math.PI) % (2 * Math.PI)) - Math.PI, m = Math.toRadians(maxDeg);
        double n = now + Math.max(-m, Math.min(m, err));
        look = new Vec(Math.cos(n), 0, Math.sin(n));
    }

    /** The round's block edits were just restored: a body standing on a placed pillar or in a broken cell drops to the floor, or is lifted out of a block. */
    private Vec settled(Vec p) {
        int x = p.bx(), y = p.by(), z = p.bz();
        for (int k = 0; k < 8 && a.room.solid(x, y, z); k++) y++;
        while (y > 0 && !a.room.solid(x, y - 1, z) && p.by() - y < 64) y--;
        return y == p.by() ? p : new Vec(p.x(), y, p.z());
    }

    /** Next round: forget the raider (prey, sightings, orders); keep Memory (facts, kin) and learners. */
    void newRound() {
        resolveAttack(false);
        if (a.real) { cur = null; idx = 0; kinBlock = hurtT = 0; bodyStuck = wasStuck = false; swim = null; wetFrom = null; lastAct = null; posture = Mode.WALK; pos = settled(pos); ph.tp(pos); }
        creature = new HuntBrain(o, a.cfg, a.room, null, mem, a.tune);
        creature.budget = a.planBudget;
        a.bindPolicy(this);
        if (a.real) { creature.live(() -> a.liveView(creature.lastSeen())); creature.moa(a.hunter); }
        forgetRaider();
        last = null; hintPos = null; issued = null;
        seenTick = hintTick = judgeAt = Long.MIN_VALUE / 4;
        oos = false; windup = recovery = rockT = breakT = climbed = 0; thrown = null; percept = null; helper = false; arrivedAt = -1;
    }

    /** Death: Behaviour.end. */
    void end(long now) { host.now = now; end(); }
}
