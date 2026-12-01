package lastnative.echo;

import java.util.*;
import lastnative.core.Api.Act;
import lastnative.core.Api.Drive;
import lastnative.core.Api.Intent;
import lastnative.core.Api.Mode;
import lastnative.core.Api.Percept;
import lastnative.core.Api.Seen;
import lastnative.core.Api.Vec;
import lastnative.core.Api.WorldView;
import lastnative.core.Config;
import lastnative.goap.HuntBrain;
import lastnative.nav.Nav;

/**
 * What an Echo is doing and why: facts, messages, the hunting roll under the pressure budget, the activity selector,
 * and the exploring, withdrawing and recovering body control. Minecraft-free: the mod (goapmod.Behaviour) and the Arena
 * run this same class through a {@link Host}. Reads only the Echo's own percept. One thread per Echo set.
 */
public class EchoBehaviour {
    public static final long CONTACT = 1200, SAFE = 200, HUNGRY = 6000, FACT_TTL = 600, SAY = 20, CALL = 200, REGEN = 1200;
    public static final double HEARING = 48, TERRITORY = 64, STRIKE_ASK = HEARING; // cleared to charge as soon as it could have been heard calling
    /** Aggression an intruder inside the territory raises this Echo to. */
    public static final double INTRUDED = .9, RALLY_DRIVE = .8;
    /** Idle spots stay this close to home; a chase may go up to CHASE_MAX from home, then gives up and returns. */
    public static final double ROAM = 56, CHASE_MAX = 128;
    /** How far an Echo sees another (same as goapmod.Mind.SEEN_RANGE). */
    public static final double SEEN_RANGE = 24;
    // ---- pack costs (behaviour emerges from these, no fixed tactic) ----
    /** Kin this close that are hunting count as support for staying in a fight. */
    public static final double SUPPORT_RANGE = 16;
    /** Kin this close to the player count as fighting it (learner features, solo-engagement label). */
    public static final double ENGAGE = 8;
    /** Kin this close to the player count as attacking with me. */
    public static final double WITH_RANGE = 8;
    /** Cost of striking with nobody else at the player; falls to 0 with two kin there. Waiting raises the urge by 1 per URGE_TICKS. */
    public static final double ALONE_COST = .6, URGE_TICKS = 400;
    /** A waiting Echo (the hunt is full) holds a cut-off spot this far from the player, on the side away from the hunters. */
    public static final double CUTOFF = 10;

    /** Another Echo as this one could see it. */
    public record Other(UUID id, Population.Key territory, Vec at, Vec eye, double health, String activity, String dim) {}

    /** Everything the behaviour needs from its world: the mod wraps the entity and session, the Arena its own body and pack. */
    public interface Host {
        UUID id();
        String dim();
        Vec home();
        /** Session clock (0 when there is none). */
        long clock();
        /** The organism's own tick. */
        default long tick() { return clock(); }
        boolean peaceful();
        double drive(Drive d);
        void drive(Drive d, double v);
        Config config();
        WorldView world();
        HuntBrain creature();
        Intent issued();
        /** Health fraction 0..1 of the body (1 without a body). */
        double health();
        void heal(double hp);
        /** One audible cry at the body. */
        void cry();
        Pressure pressure();
        Comms comms();
        Talk talk();
        List<Comms.Listener> listeners();
        Comms.Sent say(Talk.Out o, long now);
        Population.Key territory();
        List<Other> others();
        boolean isEcho(UUID id);
        /** Deaths learned against this player from this side (front, side, behind). */
        int deaths(UUID prey, String side);
        /** Territory aggression relative to its neutral .35. */
        double aggression();
        boolean colonyAt(Vec at);
        default void detected() { }
        default void traceIn(String s) { }
        default void traceOut(String s) { }
        default void useful(UUID msg) { }
        /** Territory radius around home (the Arena varies it per variant). */
        default double radius() { return TERRITORY; }
        /** Ticks a sighting fact stays alive. */
        default long factTtl() { return FACT_TTL; }
        /** Called at the end of decide() once the brain's passive/holdFire flags are set: a harness may add holds, never lift them. */
        default void gate(boolean attacked, long now) { }
        /** Asks this Echo's territory to regroup the hunt (Territory.regroup); the territory decides. */
        default void regroup(Vec player, long now) { }
        /** The shared run-or-fight learner (BreakOff.ARMS x BreakOff.FEATURES); null = the fixed health threshold. */
        default lastnative.goap.MoaCost breakOffMoa() { return null; }
        /** The Echo gives signal which (0 = A .. 5 = F): the body's sound, audible to the player. Packmates are reached through Comms.call. */
        default void signal(int which, long now) { }
        /** A holder joins once the player is on top of it (false = only a hit or the strike releases it; Arena A/B). */
        default boolean holdRelease() { return true; }
    }

    protected final Host h;
    public final UUID uid;
    public final FactStore facts;
    private final Activity.Selector selector = new Activity.Selector();
    private final Activity.Opportunity opportunity = new Activity.Opportunity(200, 1);
    private final Random rng;
    public Activity activity = Activity.EXPLORE;
    /** /echo hunt and /echo at: hunt without a roll or a budget (test harness). */
    public boolean forced;
    public UUID prey;
    private boolean cleared, armed, approved;
    private long contact = Long.MIN_VALUE / 4, hurt = Long.MIN_VALUE / 4, lastHunt, called = Long.MIN_VALUE / 4;
    private long gaveUp = Long.MIN_VALUE / 4, rally = Long.MIN_VALUE / 4;
    private long sighted = Long.MIN_VALUE / 4;
    private Vec threat, avoid;
    public String strategy;
    private long avoidUntil, defeatAt = Long.MIN_VALUE / 4;
    private final List<Talk.Inbox> inbox = new ArrayList<>();
    /** How readily this Echo strikes alone, .15..5, fixed per Echo: some go in first, most wait for the pack. */
    private final double bravery;
    private long nearSince = Long.MIN_VALUE;
    /** Territory job: the side to close from at the strike (null = the director's), and the regroup requests made lately. */
    public String side;
    private double asks;
    private long askAt = Long.MIN_VALUE / 4;
    /** Trace: a regroup request went out this tick. */
    public boolean askNow;
    /** Jobs that wait at their spot until the strike (a guard waits until the player comes to it). */
    static final Set<String> HOLDS = Set.of("gather", "flank", "guard", "press");
    static final double ASK_COST = .35, PACK_PULL = .7, GUARD_JOIN = 10, PACK_NEAR = 6;
    static final long ASK_HALF = 600;
    /** Trace: support 0..1 this tick, kin at the player, and whether the strike was held for the pack. */
    public double supportNow;
    public int withNow;
    public boolean hesitateNow;
    // ---- idle plan ----
    public String goal = "none", step = "none";
    private Explore.World world;
    private List<String> steps = List.of();
    private final Map<Explore.Place, Vec> places = new EnumMap<>(Explore.Place.class);
    private int at;
    private long goalStart, stepStart;
    private Intent walking;
    public Explore.Objective objective;
    // ---- research trace: what this tick decided (observation only, never read by the decisions) ----
    public boolean seenNow, knownNow, rolledNow, colonyNow;
    public double zoneNow = Double.NaN;
    public boolean licensedNow;
    public String pressureNow = "", vetoNow = "", mayNow = "", mayReason = "", role = "";
    public boolean approved() { return approved; }
    public double rollValue() { return opportunity.lastValue; }
    public double rollChance() { return opportunity.lastChance; }
    public boolean cleared() { return cleared; }
    private String vetoAt(long now) { var v = h.pressure().last(uid); return v != null && v.tick() == now ? v.owner() + "/" + v.reason() : ""; }

    public EchoBehaviour(Host h) {
        this.h = h;
        uid = h.id();
        facts = new FactStore(uid);
        rng = new Random(uid.getLeastSignificantBits() ^ h.clock());
        lastHunt = h.clock() - HUNGRY / 2;
        bravery = .15 + .35 * new Random(uid.getMostSignificantBits()).nextDouble();
        var bm = h.breakOffMoa();
        breakOff = bm == null ? null : new BreakOff(bm, new Random(uid.getMostSignificantBits() ^ h.clock())).actor(uid);
        if (breakOff != null) selector.breakOff = s -> breakOff.decide(s, packNow, h.clock());
    }

    /** Learned run-or-fight (null = threshold), and kin at the player this tick (its feature). */
    private final BreakOff breakOff;
    private double packNow = Double.NaN;

    /** The caller reports this Echo's death: a running run-or-fight choice failed. */
    public void died() { if (breakOff != null) breakOff.died(); }

    private static boolean hunting(Kin.Entry e) { return e.activity() != null && e.activity().equalsIgnoreCase("hunt"); }
    /** Hunting kin this Echo remembers within r of a place (its own sight and what it was told). */
    private int huntingNear(Vec at, double r, long now) {
        int n = 0;
        for (var e : facts.kin().near(at, r, now, 8)) if (hunting(e)) n++;
        return n;
    }
    /** Mean position of remembered hunting kin near the player, or null. */
    private Vec huntersAt(Vec player, long now) {
        double x = 0, z = 0; int n = 0;
        for (var e : facts.kin().near(player, 24, now, 8)) if (hunting(e)) { x += e.at().x(); z += e.at().z(); n++; }
        return n == 0 ? null : new Vec(x / n, player.y(), z / n);
    }

    private static UUID id(String player) {
        try { return UUID.fromString(player); } catch (IllegalArgumentException e) { return null; }
    }

    static double flat(Vec a, Vec b) { return Math.hypot(a.x() - b.x(), a.z() - b.z()); }

    /** Perceive, tell, decide; sets the brain's flags for this tick. */
    public void decide(Percept p, List<Seen> seen, long now) {
        var creature = h.creature();
        pressureNow = vetoNow = mayNow = mayReason = "";
        rolledNow = false;
        Vec pos = p.body().pos();
        String dim = h.dim();
        for (var msg : h.comms().receive(facts, now)) heard(msg, dim, pos, now);
        Seen s = seen.stream().max(Comparator.comparingDouble(Seen::confidence)).orElse(null);
        seenNow = s != null;
        if (s != null && now - sighted > SAFE) h.detected();
        if (s != null) sighted = now;
        if (s != null && id(s.player()) != null) {
            prey = id(s.player());
            contact = now;
            threat = s.pos();
            armed = s.armed();
            facts.add(Fact.observed(uid, "player", prey, s.pos(), dim, now, (float) s.confidence(), 2, h.factTtl(), Fact.Source.SEEN), now);
        }
        // hit by a player (other attackers are "namespace:type")
        boolean hitNow = p.damage() > 0 && p.attacker() != null && p.attacker().indexOf(':') < 0;
        if (hitNow) { hurt = now; if (prey == null) prey = id(p.attacker()); contact = now; }
        if (breakOff != null) breakOff.tick(now, hitNow);
        if (now % 100 == 0) facts.expire(now);
        // an intruder near home: much more aggressive (the drive decays again once the player has left)
        Vec home = h.home();
        boolean intruder = s != null && home != null && flat(s.pos(), home) < h.radius();
        if (intruder) h.drive(Drive.AGGRESSION, Math.max(INTRUDED, h.drive(Drive.AGGRESSION)));

        boolean peaceful = h.peaceful();
        boolean known = prey != null && now - contact < CONTACT && now - gaveUp > CONTACT, attacked = now - hurt < 300;
        knownNow = known;
        var pressure = h.pressure();
        // territorial zone from memory: core = free to attack, border = capped, outside = only if provoked or ordered
        boolean ordered = now < rally || objective != null && objective.expiry() > now && (objective.kind().equals("hunt") || objective.kind().equals("expedition"));
        // U.reward2, reasons to fight outside the own territory: provoked, ordered (expedition, hunt order, a pack call for kin), or the player is at a colony
        colonyNow = threat != null && h.colonyAt(threat);
        boolean licence = now - hurt < CONTACT || ordered || colonyNow;
        if (home != null && threat != null) {
            double z = (flat(threat, home) - h.radius()) / h.radius(); // horizontal: a cliff or a fall is not distance
            pressure.zone(uid, z, licence);
            zoneNow = z; licensedNow = licence;
            creature.intrusion(Math.max(now < rally ? RALLY_DRIVE : 0, Math.min(1, 1 - z))); // core 1, fades out over the border; a pack call charges too
        } else { creature.intrusion(0); zoneNow = Double.NaN; licensedNow = false; }
        Activity before = activity;
        if (forced && !peaceful) activity = Activity.HUNT;
        else {
            // a territory job holds this Echo at its spot (no hunt of its own) until the strike; a guard goes in once the player comes
            // to it, and any holder goes in once the player is on top of it (the wait is blown: standing still only hands it free hits)
            boolean holding = holds(now) && !attacked;
            boolean onMe = h.holdRelease() && known && threat != null && flat(threat, pos) < PACK_NEAR;
            if (holding && (onMe || objective.kind().equals("guard") && known && threat != null && flat(threat, objective.target()) < GUARD_JOIN)) {
                objective = new Explore.Objective("hunt", threat, .9, objective.expiry());
                joinHunt(prey, threat, now);
                holding = false;
            }
            if (!known || peaceful || holding) approved = false;
            else if (!approved && now - hurt >= CONTACT && outmatched(pos, now)) {
                pressureNow = "judge"; pressure.veto("judge", prey, uid, now, -1, "outmatched");
                if (threat != null) { avoid = threat; avoidUntil = now + SAFE; }
            } else if (!approved) {
                // territorial predator: hunger never below half, provoked by a hit or by an intrusion
                double provoked = ((now - hurt < CONTACT ? .3 : 0) + (h.drive(Drive.AGGRESSION) >= INTRUDED / 2 ? .6 : .2) + (colonyNow || now < rally ? .4 : 0)) * Math.min(1.5, h.aggression());
                var motive = new Activity.Motive(Math.max(.5, Activity.hunger(now - lastHunt, HUNGRY)), p.body().hp(), provoked,
                    armed ? .1 : 0, pressure.budget(prey, uid, now));
                boolean rolled = opportunity.startHunt(prey, now, motive, rng::nextDouble);
                rolledNow = opportunity.lastAt == now;
                approved = rolled && pressure.request(prey, uid, now, false);
                if (rolled) { pressureNow = approved ? "allow" : "deny"; vetoNow = vetoAt(now); } else pressureNow = "roll-no";
            }
            if (known && prey != null) pressure.danger(prey, danger(p, now), now);
            supportNow = Math.min(1, huntingNear(pos, SUPPORT_RANGE, now) / 2.0);
            packNow = known && threat != null ? Math.min(1, huntingNear(threat, ENGAGE, now) / 2.0) : Double.NaN;
            creature.pack(packNow); // kin at the player: lone vs pack charge
            activity = selector.update(now, new Activity.Signals(p.body().hp(), attacked && !peaceful, approved,
                prey != null && pressure.overBudget(prey, now).contains(uid), h.issued() != null && h.issued().act() == Act.ATTACK, now - contact > SAFE, supportNow,
                known && threat != null ? flat(pos, threat) : Double.NaN));
        }
        if (activity == Activity.HUNT && !forced && !attacked && home != null && flat(pos, home) > CHASE_MAX) { gaveUp = now; approved = false; activity = Activity.EXPLORE; }
        if (before == Activity.HUNT && activity != Activity.HUNT) {
            pressure.forget(uid, now);
            lastHunt = now;
            approved = false;
        }
        if (activity != before) { steps = List.of(); walking = null; }

        if (activity == Activity.HUNT && prey != null) {
            if (!forced) pressure.request(prey, uid, now, false); // self-defence is counted too
            // the cue is given at once for a new encounter (the warning reset when the last hunter left), then every CALL ticks
            if ((now - called >= CALL || !pressure.warned(prey)) && known && threat != null && threat.dist(pos) < HEARING) { h.cry(); pressure.warn(prey, now); called = now; }
            // asked only near the target and once a second, so the veto log explains silences without filling up
            boolean near = threat != null && threat.dist(pos) < STRIKE_ASK;
            if (near && (!cleared || now % SAY == 0)) { // every tick until cleared, then once a second
                cleared = pressure.mayStrike(prey, uid, now);
                if (now % SAY == 0) { mayNow = cleared ? "ok" : "deny"; mayReason = cleared ? "" : vetoAt(now); }
            } else if (!near) cleared = false;
        } else cleared = false;
        // striking alone costs more than striking with kin at the player; waiting builds the urge, so a bold one still goes in first
        hesitateNow = false; withNow = 0;
        if (activity == Activity.HUNT && cleared && !forced && !attacked && threat != null) {
            if (nearSince == Long.MIN_VALUE) nearSince = now;
            withNow = huntingNear(threat, WITH_RANGE, now);
            double urge = bravery * Math.min(1.5, h.aggression()) * p.body().hp() + (now - nearSince) / URGE_TICKS;
            hesitateNow = urge < ALONE_COST * (1 - Math.min(1, withNow / 2.0));
        } else nearSince = Long.MIN_VALUE;
        if (activity != Activity.HUNT) side = null;
        // regroup request: the more alone and hurt in a fight, the more it is worth; each recent request makes the next dearer
        askNow = false;
        if (!peaceful && known && threat != null && (activity == Activity.HUNT || activity == Activity.WITHDRAW) && now - askAt >= SAY
            && flat(pos, threat) >= PACK_NEAR) { // already on the player: no asking, fight or withdraw on its own
            double load = asks * Math.pow(.5, (now - askAt) / (double) ASK_HALF);
            double need = (1 - supportNow) * (1.2 - p.body().hp()) + (activity == Activity.WITHDRAW ? .3 : 0);
            if (need > ASK_COST * (1 + load) * (1 + load)) { asks = load + 1; askAt = now; askNow = true; h.regroup(threat, now); }
        }
        creature.passive = peaceful || activity != Activity.HUNT;
        creature.holdFire = peaceful || !forced && !attacked && (!cleared || hesitateNow);
        if (activity == Activity.EXPLORE && known && !peaceful && threat != null) cutoff(pos, now);
        h.gate(attacked, now);

        if (now % SAY == 0 && s != null && prey != null && activity == Activity.HUNT) tell(pos, s, now); // the chase claim; everything else goes through talk
        if (before == Activity.HUNT && (activity == Activity.WITHDRAW || activity == Activity.RECOVER)) defeatAt = now;
        if (now % SAY == 0) kin(p, pos, dim, now);
        if (now % SAY == SAY / 2) talk(p, s, now);
        pack(pos, now);
    }

    /** One received message: what the sender is to me, then what it asks. Acting on it labels the sender's Talk choice useful. */
    private void heard(Comms.Msg msg, String dim, Vec pos, long now) {
        Signal sig = msg.signal();
        var pl = msg.payload();
        h.traceIn((sig != null ? sig.name() : String.valueOf(msg.type())) + (sig != null ? "@" + Math.max(0, now - (msg.expiry() - sig.ttl)) : ""));
        if (pl != null && pl.role() != null) role = pl.role();
        boolean echo = h.isEcho(msg.from());
        if (echo && sig != null) {
            boolean selfAt = sig.cat == Signal.Cat.REINFORCE || sig.cat == Signal.Cat.SELF;
            facts.kin().told(msg.from(), sig, pl, msg.fromTerritory(), selfAt && pl != null ? pl.at() : null, now);
        }
        if (sig == null || pl == null) return;
        boolean acted = false;
        switch (sig) {
            case PLAYER_SEEN, PLAYER_LOST, PREDICTION, THREAT -> {
                if (h.creature().seenAge() > SAY) for (Fact f : msg.facts()) if (f.kind().equals("player") && f.dim().equals(dim)) {
                    h.creature().hint(f.at(), Math.min(f.seenTick(), now)); prey = f.subject(); contact = Math.max(contact, Math.min(f.seenTick(), now)); acted = true; // the sighting's own time, for the hint and the contact: a relayed old place is not news (it decays and lapses like one)
                }
                if (sig == Signal.THREAT && pl.at() != null && activity != Activity.HUNT) { avoid = pl.at(); avoidUntil = now + 600; acted = true; }
            }
            case HELP, HUNT_CALL, ATTACK_NOW -> acted = strategize(sig, pl.strategy()) | pl.at() != null && pl.target() != null && h.health() > .4 + .4 * (1 - Math.min(1, h.aggression())) && joinHunt(pl.target(), pl.at(), now);
            case CALL_A, CALL_B, CALL_C, CALL_D -> { if (pl.at() != null) h.creature().heardSignal(sig.ordinal() - Signal.CALL_A.ordinal(), flat(pl.at(), pos), pl.at(), msg.from()); }
            case CALL_E, CALL_F -> { if (pl.at() != null) h.creature().heardReply(sig.ordinal() - Signal.CALL_E.ordinal(), flat(pl.at(), pos)); } // no meaning wired in: the learner features carry it
            case HUNT_ABORT -> { if (pl.target() != null && pl.target().equals(prey)) { approved = false; acted = true; } }
            case DANGER_ZONE -> { if (pl.at() != null) { avoid = pl.at(); avoidUntil = now + 1200; acted = true; } }
            case HUNT_JOIN, ROLE_CLAIM, ACK, STATUS -> { if (echo && msg.to() != null) { facts.kin().coop(msg.from(), true); acted = true; } }
            default -> { }
        }
        if (acted) h.useful(msg.id());
        if (sig == Signal.HELP || sig == Signal.HUNT_CALL || sig == Signal.ASK) inbox.add(new Talk.Inbox(msg.id(), msg.from(), sig, msg.fromTerritory()));
    }

    // ---- harness hooks (the mod does not use them) ----
    /** Where the player was last seen or told about, null before any. */
    public Vec threat() { return threat; }
    public boolean hurtWithin(long now, long window) { return now - hurt < window; }
    /** A told sighting (seen = the tick it was made) as heard(PLAYER_SEEN) takes it: optionally hints the brain, and the player becomes the prey. */
    public void know(UUID player, boolean hint, Vec at, long seen, long now) { if (hint) h.creature().hint(at, Math.min(seen, now)); prey = player; contact = now; }
    /** New raid: forgets the raider (prey, sightings, plan, orders); facts and kin memory stay. */
    public void forgetRaider() {
        prey = null; threat = null; avoid = null; objective = null; walking = null; steps = List.of(); side = null;
        contact = hurt = gaveUp = sighted = rally = Long.MIN_VALUE / 4;
        approved = cleared = false; activity = Activity.EXPLORE; goal = step = "none";
    }

    /** This Echo's judgement of the player, 0..1: deaths learned against it, armed, and how hard it is hitting me now. */
    private double danger(Percept p, long now) {
        int fallen = 0;
        for (String side : new String[] {"front", "side", "behind"}) fallen += h.deaths(prey, side);
        return Math.min(1, .15 * fallen + (armed ? .2 : 0) + (now - hurt < CONTACT ? .4 * (1 - p.body().hp()) : 0));
    }

    /**
     * The hunt is full or not for me yet: hold a spot between the player and open ground, away from the hunters, sneaking
     * there, so the player has fewer ways out and I am close when the budget frees. Never past the chase leash, never over a
     * territory order.
     */
    private void cutoff(Vec pos, long now) {
        if (objective != null && objective.expiry() > now && !objective.kind().equals("cutoff")) return;
        if (objective != null && objective.expiry() > now && now % 100 != 0) return;
        Vec from = huntersAt(threat, now);
        Vec dir = from != null ? new Vec(threat.x() - from.x(), 0, threat.z() - from.z()) : new Vec(pos.x() - threat.x(), 0, pos.z() - threat.z());
        if (dir.len() < 1e-3) return;
        Vec spot = threat.add(dir.norm().mul(CUTOFF));
        Vec home = h.home();
        if (home != null && flat(spot, home) > CHASE_MAX) return;
        boolean moved = objective == null || objective.target().dist(spot) > 4;
        objective = new Explore.Objective("cutoff", spot, .8, now + 300);
        if (moved) { steps = List.of(); walking = null; }
    }

    /** Too strong for the Echoes at hand (U.judge): deaths against this player vs kin within a call's reach. */
    private boolean outmatched(Vec pos, long now) {
        int fallen = 0;
        for (String side : new String[] {"front", "side", "behind"}) fallen += h.deaths(prey, side);
        return fallen >= Activity.JUDGE && Activity.outmatched(fallen, 1 + facts.kin().near(pos, HEARING, now, 16).size());
    }

    private boolean strategize(Signal sig, String st) { if (sig == Signal.HUNT_CALL && st != null) strategy = st; return false; }

    /** Joins a hunt on this target: the place is the last known one, and the share of the hunt budget still applies. */
    public boolean joinHunt(UUID target, Vec at, long now) { return joinHunt(target, at, now, now); }

    /** As above, with seen = the tick the place was observed (a relayed old place hints the brain as old, so its lead decays from then). */
    public boolean joinHunt(UUID target, Vec at, long seen, long now) {
        if (h.creature() == null || h.peaceful()) return false;
        prey = target; contact = now; threat = at; rally = now + CONTACT;
        h.creature().hint(at, Math.min(seen, now));
        Vec home = h.home();
        h.pressure().zone(uid, home == null ? 0 : (flat(at, home) - h.radius()) / h.radius(), true); // a pack call licenses the joiner wherever the fight is
        approved = h.pressure().request(target, uid, now, false);
        return approved;
    }

    /**
     * A territory hunt job (Territory.Role). Before the strike, gather/flank/guard walk to their spot and wait there knowing the
     * player (press waits at the pack-side staging point); bait goes in at once. At the strike everybody but a guard joins, a
     * flanker closing from its side.
     */
    public void role(Territory.Role r, UUID target, Vec at, boolean strike, long expiry, long now) {
        side = strike ? r.side() : null;
        prey = target; contact = now; threat = at;
        if (HOLDS.contains(r.move()) && (!strike || r.move().equals("guard"))) {
            boolean moved = objective == null || !objective.kind().equals(r.move()) || objective.target().dist(r.spot()) > 4;
            objective = new Explore.Objective(r.move(), r.spot(), .95, expiry);
            approved = false;
            if (moved) { steps = List.of(); walking = null; }
            return;
        }
        objective = new Explore.Objective("hunt", strike ? at : r.spot(), .9, expiry);
        joinHunt(target, at, now);
    }

    private boolean holds(long now) { return objective != null && objective.expiry() > now && HOLDS.contains(objective.kind()); }

    /** Where the pack is: this Echo's job spot while it has one, else the middle of the kin it remembers within earshot; null when it is already there. */
    private Vec packPoint(Vec pos, long now) {
        Vec at = null;
        if (objective != null && objective.expiry() > now && (HOLDS.contains(objective.kind()) || objective.kind().equals("hunt"))) at = objective.target();
        else {
            double x = 0, z = 0; int n = 0;
            for (var e : facts.kin().near(pos, HEARING, now, 8)) { x += e.at().x(); z += e.at().z(); n++; }
            if (n > 0) at = new Vec(x / n, pos.y(), z / n);
        }
        return at == null || flat(at, pos) < PACK_NEAR ? null : at;
    }

    /** What this Echo sees of other Echoes (same line of sight as it uses for players) goes into its Kin memory. */
    private void kin(Percept p, Vec pos, String dim, long now) {
        var eye = p.body().eye();
        for (Other o : h.others()) {
            if (o.id().equals(uid) || !o.dim().equals(dim)) continue;
            if (o.at().dist(pos) > SEEN_RANGE + 8 || !h.world().visualClear(eye, o.eye())) continue;
            facts.kin().observe(o.id(), o.territory(), o.at(), dim, o.health(), o.activity(), now);
        }
    }

    /** Builds this Echo's situation from its own memory and flags, lets the shared Talk choose, and sends. */
    private void talk(Percept p, Seen s, long now) {
        Vec pos = p.body().pos();
        var kin = facts.kin();
        boolean seen = s != null, hurtNow = now - hurt < 300, known = prey != null && now - contact < CONTACT;
        boolean lost = prey != null && !seen && known && now - sighted > SAFE / 2;
        boolean crowded = kin.near(pos, 24, now, 8).size() >= 4;
        String intent = h.issued() == null ? null : h.issued().act().name();
        var sit = new Talk.Situation(uid, h.territory(), pos, p.body().hp(), activity, intent, strategy, prey, facts, kin, seen, lost, hurtNow, crowded,
            now - defeatAt < 200, activity == Activity.HUNT, List.copyOf(inbox));
        inbox.clear();
        Fact rider = intent(now);
        if (rider != null && rider.at().equals(rodeAt) && rider.due() == rodeDue && now - rode < SAY * 5) rider = null; // already delivered recently
        h.comms().ride(uid, rider);
        try {
            for (var o : h.talk().choose(sit, now)) {
                var sent = h.say(o, now);
                if (rider != null && sent.status() == Comms.Status.SENT) { delivered(rider, now); rider = null; h.comms().ride(uid, null); }
                if (sent.audible() && !sent.to().isEmpty() && o.signal().urgency >= .8) h.cry();
            }
        } finally { h.comms().ride(uid, null); }
    }

    private Vec rodeAt; private long rodeDue, rode = Long.MIN_VALUE / 4;
    private void delivered(Fact f, long now) { rodeAt = f.at(); rodeDue = f.due(); rode = now; }

    /** The intent a SIGHTING carries: the spot the plan strikes from and the tick it plans to strike (aim refreshed now), else the step's target. */
    private Fact intent(long now) {
        if (h.issued() == null || activity != Activity.HUNT || prey == null) return null;
        var aim = h.creature().aim();
        Fact intent = Fact.observed(uid, "intent", uid, aim != null ? aim.spot() : h.issued().target(), h.dim(), now, 1, 1, SAY * 5, Fact.Source.SEEN);
        return aim != null ? intent.withDue(aim.strike()) : intent;
    }

    /** One audible message: the sighting, where this Echo is going, and its claim on the chase. */
    private void tell(Vec pos, Seen s, long now) {
        List<Fact> told = new ArrayList<>(facts.about(prey).stream().filter(f -> f.source() == Fact.Source.SEEN).toList());
        Fact intent = intent(now); // packmates read both the spot and the due
        if (intent != null) told.add(intent);
        var claim = activity == Activity.HUNT ? new Comms.Claim(prey, "chase", uid, s.pos().dist(pos), now + CALL) : null;
        var sent = h.comms().send(Comms.Msg.of(uid, Comms.Type.SIGHTING, told, claim, now + CALL), new Comms.Listener(uid, h.dim(), pos), h.listeners(), now);
        if (sent.audible()) h.traceOut("SIGHTING");
        if (intent != null && sent.status() == Comms.Status.SENT) delivered(intent, now);
        if (sent.audible() && !sent.to().isEmpty()) { h.cry(); h.pressure().warn(prey, now); }
    }

    /** Packmates for the planner: the spots they said they head for (reserved), who they are, where they plan to strike, who holds the chase; then a signal the plan gave goes out. */
    private void pack(Vec pos, long now) {
        var creature = h.creature();
        Set<Vec> taken = null;
        List<lastnative.goap.HuntPlanner.Mate> mates = null;
        double held = Double.NaN;
        if (activity == Activity.HUNT && prey != null) {
            Map<UUID, Fact> latest = new HashMap<>();
            for (Fact f : facts.all()) {
                if (!f.kind().equals("intent") || f.subject().equals(uid) || f.expiry() <= now) continue;
                if (taken == null) taken = new HashSet<>();
                for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) for (int z = -1; z <= 1; z++)
                    taken.add(Vec.cell(f.at().bx() + x, f.at().by() + y, f.at().bz() + z));
                latest.merge(f.subject(), f, (a, b) -> a.seenTick() >= b.seenTick() ? a : b);
            }
            var holder = h.comms().claims(uid).holder(prey, "chase", now);
            held = holder != null && !holder.owner().equals(uid) ? 1 : 0;
            // before: the one hand-set pack tactic (whoever does not hold the chase prefers cover behind the player); off now, the side is a learner feature
            if (held == 1 && creature.knob("packNudge") > 0) creature.quietSide("behind");
            mates = new ArrayList<>();
            for (var e : facts.kin().all()) {
                if (e.id().equals(uid) || !e.dim().equals(h.dim()) || now - e.seen() > MATE_FRESH || flat(e.at(), pos) > HEARING || !Activity.HUNT.name().equalsIgnoreCase(e.activity())) continue;
                Fact f = latest.get(e.id());
                mates.add(new lastnative.goap.HuntPlanner.Mate(e.at(), f == null ? null : f.at(), f == null || f.due() <= 0 ? -1 : f.due(), e.health(), e.id()));
            }
        }
        creature.brain().reserved = taken;
        creature.mates(mates, held);
        creature.allies(mates == null ? 0 : mates.size()); // the allies feature (HuntPlanner.x) was never fed
        int sg = creature.takeSignal();
        if (sg > 0) signal(sg, pos, now, creature.signalRecipients());
    }
    static final long MATE_FRESH = 200;

    /** Signal A to F: the body makes the sound; A and B reach every Echo in earshot, C and D the addressed mates, E and F (replies) only the caller. */
    private void signal(int which, Vec pos, long now, List<UUID> to) {
        h.signal(which - 1, now);
        var sig = Signal.values()[Signal.CALL_A.ordinal() + which - 1];
        h.comms().call(Comms.Msg.of(uid, sig, Signal.Payload.EMPTY.withTarget(null, pos), h.territory(), now), new Comms.Listener(uid, h.dim(), pos, h.territory()), h.listeners(), HEARING, now, to);
        h.traceOut(sig.name());
    }

    /** The body control while not hunting; null keeps the current intent. */
    public Intent idle(Percept p, long now) {
        Vec pos = p.body().pos();
        boolean resting = activity == Activity.RECOVER || activity == Activity.EXPLORE && (step.equals("rest") || step.equals("recover"));
        if ((resting || now - hurt >= SAFE) && h.health() < 1) h.heal(h.config().health / REGEN); // out of a fight: full in ~1 min
        Intent issued = h.issued();
        if (activity == Activity.RECOVER) {
            goal = step = "recover";
            return now % 100 == 0 || issued == null || issued.act() != Act.RECOVER ? still(Act.RECOVER, pos, "echo: recover") : null;
        }
        if (activity == Activity.WITHDRAW) {
            goal = step = "withdraw";
            boolean underFire = now - hurt < 40;
            if (threat == null && !underFire) return issued == null ? still(Act.FREEZE, pos, "echo: lie low") : null;
            // keep the running withdraw unless a hit just landed or its path is used up (no standing still at the end while hit)
            if (now % 40 != 0 && hurt != now && issued != null && issued.act() == Act.WITHDRAW && flat(pos, issued.target()) > 1.5) return null;
            // away from the player, pulled toward the pack (a bait falls back on the meeting spot); an unseen attacker: any way out, toward the pack
            Vec pack = packPoint(pos, now), to = pos;
            double best = -Double.MAX_VALUE;
            for (int i = 0; i < 8; i++) {
                double a = (i + (threat == null ? now / 40 : 0)) * Math.PI / 4;
                Vec v = pos.add(Math.cos(a) * 16, 0, Math.sin(a) * 16);
                double score = (threat == null ? 0 : flat(v, threat)) - (pack == null ? 0 : PACK_PULL * flat(v, pack)) - (threat == null && pack == null ? i : 0);
                if (score > best) { best = score; to = v; }
            }
            Intent out = walk(Act.WITHDRAW, pos, to, Mode.RUN, "echo: withdraw");
            return out != null ? out : still(Act.FREEZE, pos, "echo: lie low");
        }
        if (holds(now) && flat(pos, objective.target()) < 2) { // at the job spot: wait there, watching
            goal = step = objective.kind(); steps = List.of(); walking = null;
            return issued != null && issued.act() == Act.OBSERVE_FROM_COVER ? null : still(Act.OBSERVE_FROM_COVER, pos, "echo: " + objective.kind());
        }
        boolean arrived = walking != null && flat(pos, walking.target()) < 1.2;
        boolean waited = walking == null && now - stepStart >= (step.equals("watch") ? 200 : 100);
        if (!steps.isEmpty() && (arrived || waited && !step.startsWith("go-") || p.body().stuck())) {
            if (p.body().stuck()) steps = List.of();
            else if (++at >= steps.size()) {
                if (goal.equals(Explore.OBJECTIVE) && !holds(now)) objective = null; // a job spot is held until the strike
                steps = List.of();
            } else return begin(pos, p, now);
        }
        if (walking != null && issued != walking) steps = List.of(); // the brain took the body in between: choose again
        if (!steps.isEmpty() && !Explore.timedOut(goal, goalStart, now)) return issued == null ? still(Act.OBSERVE_FROM_COVER, pos, "echo: " + step) : null;
        choose(p, now);
        return steps.isEmpty() ? still(Act.WAIT, pos, "echo: idle") : begin(pos, p, now);
    }

    private void choose(Percept p, long now) {
        Vec pos = p.body().pos();
        places.clear();
        places.put(Explore.Place.COVER, around(pos, 8, now));
        Vec base = h.home() != null ? h.home() : pos; // idle spots leashed to home: after a hunt this walks back
        places.put(Explore.Place.FRONTIER, around(base, Math.min(32, ROAM), now));
        places.put(Explore.Place.ROAM, around(base, 12, now));
        places.put(Explore.Place.VIEWPOINT, around(base, 16, now));
        var heard = p.heard().stream().findFirst().orElse(null);
        if (heard != null) places.put(Explore.Place.SOUND, heard.center());
        if (objective != null && objective.expiry() > now) places.put(Explore.Place.OBJECTIVE, objective.target());
        Map<Explore.Place, Double> distance = new EnumMap<>(Explore.Place.class);
        places.forEach((k, v) -> distance.put(k, v.dist(pos)));
        world = new Explore.World(1 - h.drive(Drive.STRESS), p.body().hp(), .5, false, heard != null,
            prey == null ? 0 : facts.uncertainty(prey, "player", now), objective, false, distance, now);
        var plan = Explore.plan(world, x -> 1);
        goal = plan == null ? "none" : plan.goal().name();
        steps = plan == null ? List.of() : plan.steps().stream().map(a -> a.name()).toList();
        at = 0;
        goalStart = now;
    }

    private Intent begin(Vec pos, Percept p, long now) {
        step = steps.get(at);
        stepStart = now;
        walking = null;
        if (!step.startsWith("go-")) return still(step.equals("rest") || step.equals("recover") ? Act.REST : Act.OBSERVE_FROM_COVER, pos, "echo: " + step);
        Vec to = places.get(Explore.Place.valueOf(step.substring(3)));
        walking = walk(Act.WANDER, pos, to, goal.equals(Explore.ROAM) || goal.equals(Explore.SCOUT) ? Mode.WALK : Mode.SNEAK, "echo: " + goal);
        if (walking != null) return walking;
        steps = List.of(); // no way there: choose again
        Vec dig = Nav.digOut(h.world(), h.config(), pos, to);
        if (dig != null) return new Intent(Act.BREAK_OBSTRUCTION, dig, List.of(), Mode.WALK, dig, List.of(), null, null, "echo: dig out");
        return still(Act.WAIT, pos, "echo: no path");
    }

    private Intent walk(Act act, Vec from, Vec to, Mode mode, String why) {
        var path = Nav.huntPath(h.world(), from, to, List.of(), mode != Mode.RUN && mode != Mode.WALK, h.config()); // quiet only for a sneak: a RUN withdraw must be able to run
        if (path.steps().isEmpty()) return null;
        return new Intent(act, path.steps().get(path.steps().size() - 1).pos(), path.steps(), mode, null, List.of(), null, null, why);
    }

    /** A spot r blocks away, kept off any danger zone or threat told by kin while it is still fresh. */
    private Vec around(Vec pos, double r, long now) {
        Vec v = pos;
        for (int i = 0; i < 4; i++) {
            double a = rng.nextDouble() * Math.PI * 2;
            v = pos.add(Math.cos(a) * r, 0, Math.sin(a) * r);
            if (avoid == null || avoidUntil <= h.tick() || v.dist(avoid) > 24) break;
        }
        return v;
    }

    private static Intent still(Act act, Vec at, String why) { return new Intent(act, at, List.of(), Mode.FREEZE, null, List.of(), null, null, why); }

    /** Death, unload or admin removal: hunts and claims are released. */
    public void end() {
        h.pressure().forget(uid, h.clock());
        h.comms().forget(uid);
    }
}
