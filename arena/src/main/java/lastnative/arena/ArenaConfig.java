package lastnative.arena;

import com.google.gson.*;
import java.util.*;

/**
 * One arena variant. JSON keys = field names. EchoConfig keys (aggression, enabled) and `learning` (= `/echo mode`) keep the
 * CraftGround names so a variant can be replayed there; everything else is an arena-only switch (see docs/research/arena.md).
 */
public final class ArenaConfig {
    // ---- room and run ----
    public int width = 48, depth = 48, pillars = 6;
    public long ticks = 6000;
    /** Ticks between fresh percepts (the mod's body percept also lasts several ticks). */
    public int perceiveEvery = 4;
    public int echoes = 4, players = 1;
    /** idle | wander | flee | fighter */
    public String player = "fighter";
    // ---- v3: voxel terrain flat | forest | hills | mixed | biomes (default, with caves); Echo brain real (HuntBrain on Phys) | scripted (v2 body); ctl director | blind (no DirectorHunt) ----
    public String terrain = "biomes", brain = "real", ctl = "director";
    /** Goap Tune knob overrides for the real brain (e.g. {"beam":0} halves planning cost); empty = the mod's defaults. */
    public Map<String, Double> tune = new HashMap<>();
    // ---- stats: null = the real Config (combat.json / navigation.json); a value overrides it. Player defaults = CraftGround combat prep (iron sword + iron helmet + chestplate) ----
    public Double echoHealth, echoDamage, echoReach, echoWindup, echoRecovery, echoRun, echoWalk;
    public double playerHealth = 20, playerDamage = 6, playerReach = 3, playerArmor = 8, playerToughness = 0, playerRegen = 1 / 80.0;
    public int playerSwing = 12;
    /** fighter: turn gain and cap per tick (deg), facing cone half-angle for target choice; walk/sprint blocks/s. */
    public double playerTurnGain = .6, playerTurnMax = 40, playerCone = 70, playerWalk = 4.3, playerSprint = 5.6, playerSneak = 1.3;
    public boolean respawn = false;
    /** Human limits on the player (RealisticPlayer, configs/arena/realistic_player.json); also -Darena.realisticPlayer=true. */
    public boolean realisticPlayer = false;
    // ---- EchoConfig names (CraftGround overrides) ----
    public double aggression = .4;
    public boolean enabled = true;
    /** learn | off | freeze | cold, as `/echo mode` (Talk MoaCost + territory strategy learner). */
    public String learning = "learn";
    // ---- ablation switches (arena only) ----
    /** real Pressure limits; false = no caps, no quiet window, no warning lead, no recovery, strikes always allowed. */
    public boolean pressure = true;
    /** roll = Opportunity dice; always = every known prey is a yes; never = only provocation / self-defence hunts. */
    public String dice = "roll";
    /** bayes | moa | fixed (Territory fixedRule arm) | random | first | off (no territory step). */
    public String strategy = "bayes";
    /** normal | global (everyone in earshot) | silent (Comms.Mode.SILENT) | shuffled | off (no sends, no receives). */
    public String comms = "normal";
    public boolean talk = true, kin = true, explore = true;
    /** Territory step period; the first step falls at a seeded random phase as in the mod. */
    public long territoryEvery = 100; // = goapmod.Ecology.TERRITORY_EVERY (every 5 s; colony plans keep Territory.PLAN_EVERY)
    public double territory = 64;
    /** centre | corner | spawn: centre/corner = nest in the room; spawn = the mod today (home = activation spot, homeOffset blocks away, z ~ .5, border cap 1). */
    public String home = "centre";
    public double homeOffset = 96;
    /** false = the mod today (Mind:118 overwrites pack()'s "behind" with the director's null side); true = the side reaches the body. */
    public boolean flank = false;
    /** Hunter attack learner credit: own = only the hitter's attempt succeeds (the mod today), team = any pack hit in the window counts. */
    public String credit = "own";
    /** Keep learners across the seeds of this variant (sequential, seed order). */
    public boolean persist = false;
    /** Territory hold jobs end when the player reaches a holder (it joins, the pack strikes at once); false = only a hit or the strike ends them (A/B). */
    public boolean holdRelease = true;

    // ---- v2 (docs/research/arena-v2.md); all default to the v1 behaviour ----
    /** Terrain: wall segments, dark floor fraction (light 4: Echoes see the player later), neighbouring territories (nest 0 = centre). */
    public int walls = 0, territories = 1;
    public double dark = 0, nestSpacing = 55;
    /** Rounds mode (Campaign): one world, N player lives. Echoes, memories and learners persist; the player is a fresh raider each round. */
    public int rounds = 1;
    public long roundTicks = 3000, lootTicks = 100;
    /** Raider spawns spawnDist from the target nest (random bearing) and loots it by standing within 4 blocks for lootTicks. */
    public double spawnDist = 70;
    /** Echo population: births every birthEvery ticks per territory up to popMax (0 = `echoes`); rest = share of missing hp healed between rounds. */
    public int birthEvery = 1200, popMax = 0;
    public double rest = .6;
    /** v2 player body: sword (6 dmg, 12-tick cooldown) | axe (9, 20); foods = eat-to-heal items; shield on/off; knockback cancels an Echo wind-up. */
    public String weapon = "sword";
    public int foods = 3;
    public double eatHeal = 6;
    public boolean shield = true, kbCancel = true;
    /** smart policy: rule (hand rules) | none-learner uses rule; learner = none | java | catboost; retrain every `retrainEvery` rounds; epsilon decays from `explore` to .05. */
    public String learner = "none";
    public int retrainEvery = 10;
    public double epsilon = .2;
    /** Reward experiments: team damage offsets Echo deaths (8 hp each, cap 2, a kill clears). */
    public boolean deathOffset = false;
    /** (a) Echo-Echo soft separation and a collision penalty (bump = 10 ticks at half speed). */
    public boolean separate = false, collide = false;
    /** (b) judge: do not start a hunt (self-defence aside) while live pop < need, need grows with the Echoes lost per round. */
    public boolean judge = false;
    /** (c) none | kin | nest | all: licence to hunt outside the territory (kin hurt lately, player near the nest, + expansion on a kill). */
    public String outside = "none";
    /** (d) off | on: HELP requests between territories (reciprocity trust). */
    public String ally = "off";
    public double helpRange = 150;

    // ---- player ---- (player = "goap": PlayerGoap; see docs/research/arena-player.md)
    /** fighter | survivor | looter | turtle | mixed (one sampled per round). */
    public String personality = "mixed";
    /** config (playerDamage/Armor as set) | none | stone | iron | diamond | netherite | sample (random tier per round) | progress (tier rises with the round). */
    public String gear = "config";
    /** Scales every tier gain over the "none" tier (sword damage, armor, toughness, apples, knockback resistance). */
    public double gearPower = 0.7;
    /** Blocks the player may place per round (bridge, pillar, shelter); 0 disables building. */
    public int placeBlocks = 12;
    /** Round ends only after the raider reaches the exit with the loot (false: the round ends at the loot, as for the rule player). */
    public boolean escape = true;
    /** Feature switches (ablations): danger-aware routes, run-away goal, bridging, shelter (pillar/dig/barricade), learned micro, round-level credit learning. */
    public boolean pDanger = true, pFlee = true, pBridge = true, pShelter = true, pMicro = true, pLearn = true;
    /** More ablation switches: urgency ramp (loot/exit priority grows over a round), hit-back (always fight inside 4.5 blocks). */
    /** Goap raider reward per damage point a raised shield soaked (0 = off): blocking is learned by its outcome, never scripted. */
    public double blockReward = 0;
    public boolean pUrgency = true, pHitBack = true;
    /** PlayerGoap v2 (default false = v1, byte for byte): no hit-back / forced-run overrides (learner features instead), dig/pillar/barricade as planner actions, hand-set weights learned
     *  per world (Gaussian-perturbed scales, policy-gradient on the round return), short per-decision credit + damage credited to the decision before the Echo closed in, extra cost for damage taken with loot. */
    public boolean playerV2 = false;
    /** v2: weight-perturbation sigma and learning rate (log scale), discount per 20-tick decision of a decision's label return (short: a macro decision lasts 10-20 ticks; at .985, 91% of the label return's variance
     *  was the round's fate, shared by all its decisions and not predictable from the state), share of each damage penalty also credited to the pre-contact decision, extra cost per damage point taken while carrying loot. */
    public double pTuneSigma = .15, pTuneLr = .1, pGamma = .8, creditEngage = .5, lootHitCost = .03;
    /** v2 planner: iterative deepening to pMaxSteps macro steps, beam per later step (comma list: step 2, 3, ..; last repeats), node cap and wall clock (ms) per plan call. */
    public int pMaxSteps = 5, pNodes = 3000;
    public String pBeam = "6,4,3,2";
    public double pPlanMs = 50;
    /** personality=base: baseLeave = leaves to loot and returns | false = stays inside; baseFight = fights at the door; baseTwo = a second base to flee to; baseLogoff = ticks absent after the first quiet spell (0 = never). */
    public boolean baseLeave = true, baseFight = true, baseTwo = false;
    public int baseLogoff = 0;
    /** League: every leagueEvery rounds freeze a snapshot; a round plays a random snapshot with probability leagueP. */
    public boolean league = false;
    public int leagueEvery = 10;
    public double leagueP = .3, gamma = .97, epsDecay = .96;
    /** Frozen: greedy, no learning, no logging. */
    public boolean frozen = false;

    // ---- tools ---- (Tools.java; all default OFF = byte-identical to before; `tools` is the master switch, the rest only count when it is on)
    /** Vanilla-like tools: bow + arrows, doors / trapdoors / gates / fences (world structures and placeable), lava pools, flint and steel fire, ender pearl. PlayerGoap v2 gets them as planner actions. */
    public boolean tools = false;
    /** Per-tool switches (need tools=true): bow, structures (ruins, huts with doors, fence lines), fences (the raider may place fences and doors), lava, fire (flint and steel), pearl. */
    public boolean bow = true, structures = true, fences = true, lava = true, fire = true, pearl = true;
    /** Bow: quiver size, ticks to full draw, arrow speed (blocks/tick at full draw), aim noise (deg, gaussian), damage at the minimum / full charge. */
    public int quiver = 16, bowDraw = 20;
    public double arrowSpeed = 3, arrowNoise = 2.5, arrowMinDmg = 3, arrowMaxDmg = 10;
    /** Flint and steel uses per round, fire burn-out ticks (min, spread), in-fire damage per 10 ticks, burning damage per 20 ticks, lava damage per tick, ticks burning after contact. */
    public int fireUses = 8, fireLife = 100, fireSpread = 200, burnTicks = 100;
    public double fireDmg = 1, burnDmg = 1, lavaDmg = .5;
    /** Ender pearls per round and damage on landing. */
    public int pearls = 1;
    public double pearlDmg = 5;
    /** World generation counts, 0 = by area (lava pools surface + cave, huts/ruins, fence lines). */
    public int lavaPools = 0, huts = 0, fenceLines = 0;

    boolean bowOn() { return tools && bow; }
    boolean structOn() { return tools && structures; }
    boolean fenceOn() { return tools && fences; }
    boolean lavaOn() { return tools && lava; }
    boolean fireOn() { return tools && fire; }
    boolean pearlOn() { return tools && pearl; }

    // ---- calib ----
    /** ring = Echoes on a radius-3 ring round the nest, raider in the corner (arena default) | front = CraftGround `echo spawn n`: the fighter faces +z and the Echoes stand 8 blocks ahead at sides 0,-3,+3,-6 with home = their own spot. */
    public String spawn = "ring";
    /** Pack layout, territory 0 (no tactic, only where each Echo starts): ring = radius 3 round the nest (default, as before) | groups = 2-3 clusters
     *  anywhere on the map | scatter = each Echo alone, at least layoutSep apart | mixed = one of the three at random. Spread packs meet
     *  the player alone and only reach each other through calls, so the learners see far more call-and-answer outcomes. */
    public String layout = "ring";
    /** true = living Echoes are placed again (new random layout) at every round start, not only at world creation. */
    public boolean layoutEachRound = false;
    public double layoutSep = 24;
    /** blocks per tick an Echo standing still is eased out of another Echo (= OrganismEntity.STAND_PUSH); 0 = the old body (push only while moving). */
    public double standPush = .05;
    /** fighter: a swing lands only when the crosshair is on the hitbox (yaw error < atan((bodyWidth/2 + playerAimSlack) / dist)); a miss still spends the cooldown. Default off = every swing in reach lands. */
    public boolean playerAim = false;
    public double playerAimSlack = .1;

    // ---- tooling ----
    /** Replay: record the first N rounds of a Campaign (or the first N seeds of ArenaMain) to build/arena-replays/<run-id>/ (0 = off, zero overhead). */
    public int record = 0;

    // ---- coop ---- (Coop.java; all off by default). coop = comma list of ideas: board target alarm alarmLive ttl60 help | chaser flank cutter ambush watch block guard reserve finisher decoy |
    // byDist byHealth fixed learned leader swap three | together turns ring herd unseen search rescue regroup angle
    public String coop = "";
    /** board relay radius from the seer (0 = whole territory); hunt cap per player (0 = Pressure default); Echoes in position for `together`; ring start radius; alarm length in ticks. */
    public double coopRange = 0, coopRing = 20;
    public int coopCap = 0, coopNeed = 3;
    public long coopAlarm = 1200;
    static final String[] COOP_FIELDS = {"coop", "coopRange", "coopRing", "coopCap", "coopNeed", "coopAlarm"};

    // ---- siege ---- (Siege.java; off by default). siege = tokens: detect offer rally tactics war
    public String siege = "";
    /** Expansion starts at siegeStart; squad leaves siegeKeep Echoes home; rally = Echoes in position before the strike; WAR_CALL after siegeWar failed waves of siegePatience ticks; hold = max rally wait. */
    public int siegeStart = 60, siegeKeep = 2, siegeRally = 4, siegeWar = 2, siegePatience = 600, siegeHoldMax = 400, siegeSettleN = 1200;
    /** Worth a siege when score(best area) - score(best alternative) >= siegeWorth; donors answer HELP when trust >= siegeTrust; rally ring radius; area held within siegeAreaR of the base; alternative area score. */
    public double siegeWorth = .15, siegeTrust = .5, siegeHold = 22, siegeAreaR = 24, siegeAlt = .75;

    // ---- big ---- (BigWorld.java; docs/research/arena-big.md). A session = one world of bigSize^2 x 32, players: wander|travel|base|mine|fight|cycle
    public int bigSize = 2048, bigTerr = 10, bigEchoes = 4, bigBodies = 32, bigEvery = 1200, bigRivers = 6, bigCaves = 24, bigLogMax = 2_000_000;
    public String bigPlay = "cycle", bigBundle = "", bigLog = "", bigReplay = "";
    public double bigJitter = 0;

    public String variant = "baseline";
    public long seed = 1;

    static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();

    /** base merged with overrides (unknown keys fail). */
    static ArenaConfig of(JsonObject base, JsonObject over, String name) {
        JsonObject all = base.deepCopy();
        if (over != null) over.entrySet().forEach(e -> all.add(e.getKey(), e.getValue()));
        all.addProperty("variant", name);
        Set<String> known = new HashSet<>();
        for (var f : ArenaConfig.class.getFields()) known.add(f.getName());
        for (String k : all.keySet()) if (!known.contains(k)) throw new IllegalArgumentException("unknown arena key " + k);
        return GSON.fromJson(all, ArenaConfig.class);
    }

    ArenaConfig withSeed(long s) { ArenaConfig c = GSON.fromJson(GSON.toJson(this), ArenaConfig.class); c.seed = s; return c; }
}
