"""Frozen state pytree and static config (docs/jax-arena-spec.md section 3). All leaves are arrays of ONE world; batch with jax.vmap.
Positions are world coordinates in blocks (float), cells are int32 world coordinates (Room: x in [x0, x0+W), z in [z0, z0+D), y in [Y0, Y0+H)).
NaN means "unknown / not applicable" exactly as in Java. Ticks are int32 absolute ticks of the world clock. Do not add or rename fields
without updating the spec; modules that need private scratch keep it inside their own sub-tuple."""
import json, os
from typing import NamedTuple
import jax.numpy as jnp
from .consts import E, MS, MF, MATES, NBRK, NCHG, NTORCH, NROCK, H, NOV

class Cfg(NamedTuple):
    """Static (hashable) config: pass as a static argument to jit. Values from data/defaults.json (Java Config/Tune/ArenaConfig)."""
    W: int = 160; D: int = 160; x0: int = 176; z0: int = 176
    echoes: int = E; round_ticks: int = 3000; loot_ticks: int = 300; perceive_every: int = 5; decide_every: int = 10; flow_every: int = 20
    e_health: float = 20.0; e_damage: float = 4.0; e_reach: float = 3.2; e_windup: int = 10; e_recovery: int = 20
    speed_sneak: float = 1.6; speed_walk: float = 3.6; speed_run: float = 8.0
    player_health: float = 20.0; dmg_taken: float = 1.0; player_damage: float = 5.0; player_speed: float = 4.3; player_reach: float = 3.0
    sight_range: float = 64.0; screen_half_angle: float = 55.0; hunt_sight_range: float = 120.0
    rock_max_range: float = 16.0; rock_windup: float = 14.0; rock_recovery: float = 60.0; rock_damage: float = 2.0; rock_speed: float = 1.3; rock_gravity: float = .05
    echo_break_rate: float = 3.0; break_max: float = 80.0; climb_max: float = 6.0; strong_break_seconds: float = 240.0
    strike_range: float = 11.259; signal_range: float = 48.0; feat: float = 1.0; signal_on: float = 1.0
    quiet_risk: float = 0.0; walk_risk: float = 0.0; hidden_strike: float = 1.0; open_strike: float = 1.0; feint_chance: float = 1.0; chase_chance: float = 1.0
    signal_cost: float = 0.0; reply_cost: float = 0.0; follow_dist: float = 12.0; ambush_dist: float = 6.0; shadow_dist: float = 6.0; max_moves: int = 2
    k_spots: int = 3; echo_blocks: int = 0; place_seconds: float = 0.5; echo_charges: int = 0; charge_max: int = 0
    terrain: str = "mixed"; pillars: int = 30; walls: int = 14; dark: float = .25; tools: bool = True; territory: float = 64.0; spawn_dist: float = 50.0
    obs_version: int = 1; hidden: int = 64; gru: int = 0
    flat: bool = False        # curriculum stage 1 (jax_arena/flat.py): flat low obstacle terrain, no water, break/climb kinds masked
    omniscient: bool = False  # curriculum stage 1: no line-of-sight / light / hearing cost, Echoes always perceive the player
    hz: int = 20     # sim ticks per game second: 20 = Java parity, 10 = one sim tick covers dt = 2 game ticks (clock stays in game ticks)
    player_route: bool = False  # player moves along a flow-field route to nest (no loot) / exit (loot) instead of BC move (env.reset builds State.pflow)
    exec_cal: bool = False    # Echo execution timing calibrated to Java (calib.py: strike 9/14 ticks, 3D reach, water, pillar rate, flow max drop); False = legacy path
    max_fall: int = 0         # flow-field max drop per step (blocks); 0 = unlimited (exec_cal: calib.MAX_FALL = Java huntMaxDrop 1)
    exits: bool = False       # player-room exits for planner x spot_guards_exit / info exits_covered (exits.py flood scan); False = exits unknown-as-empty (default)
    spawn_fix: bool = False   # Echo start positions as Java layout "mixed" (env._layout: ring r=3 / 2-3 groups / scatter over the map); False = ring r 3-10 round the nest
    player_nn_v2: bool = False  # NN player on obs v2 (83 + route features, player.PO2), no scripted rules (needs the route flow, built like player_route)
    crowd: bool = False       # crowd cost on the flow field + local separation (jax_arena/crowd.py); False = bit-identical
    crowd_cost: float = 1.0   # multiplier on Java crowdCost (1.5 / wt 2 s per block into a mate's 3x3 columns)
    crowd_sep: float = 1.0    # steering blend weight of the separation push
    crowd_sep_r: float = 3.0  # separation radius (blocks)
    player_learn: bool = False  # learned player (train/ppo_player.py, preal.py): the action is decided once per env step by the driver (preal.hold) and held; human limits (FOV, reaction, aim error) apply. False = unchanged
    player_fix: bool = False  # player bug fixes (shift the BC yardstick): v1 NN player's _unstick keeps its stuck memory (env._tick no longer overwrites h with the GRU h); do_wall never walls into the player's own cell. False = unchanged
    sig_fix: bool = False     # Java signal cooldown: signal_ready = signal_on > 0 and clock - Echoes.last_sig >= 200 (last_sig = tick of the last call A..D; env._fresh builds it). False = unchanged
    throw_fix: bool = False   # Java throw: fails (step ends, no rock, no cooldown) on a tick without a current sighting or flat dist > rock_max_range + 2; rock aimed at the SEEN position; rock_cd set at windup start. False = unchanged
    replan: bool = False      # Java decision cadence (HuntBrain replan): a running non-strike action is re-decided every echo_exec.REPLAN (40) ticks, on a new sighting (>100 ticks since the last) and on damage; strikes (attack/chase) are not interrupted. False = bit-identical (decide only when the action ends)
    replan_every: int = 40    # Cfg.replan periodic re-decide interval in game ticks for a running non-strike action (echo_exec.REPLAN, Java HuntBrain). 40 = bit-identical; larger = fewer, more consequential decisions (event triggers unchanged)
    replan_arrive: bool = False  # more Java HuntBrain replan triggers on top of Cfg.replan: a heard sound after quiet (heardUnlock), a new hint (HuntBrain.hint clears the plan), a stuck walker (failed: no progress for 20 ticks ends the action). Needs replan. False = bit-identical
    player_regen: bool = False  # Java natural regeneration (ArenaConfig.playerRegen 1/80 hp per tick, food >= 18 assumed); False = bit-identical
    kernels: str = ("jax" if __import__("os").environ.get("JAX_PLATFORMS", "") == "cpu" else "warp")  # default: warp on GPU, jax when JAX_PLATFORMS=cpu (tests); "fused" = "warp" + fused candidate-feature kernels (warp_fused.py); "warp": optional NVIDIA Warp kernels for line of sight + flow-field fill (jax_arena/warp_kernels.py)
    seen_goal: bool = False    # Java HuntBrain attack/chase target: the CURRENT sighting, else lead() = last seen + vel*min(age,30); fails after LOST_CHASE=200 ticks without one (echo_exec._plan). False = steer to the true player position
    rock_fix: bool = False    # needs throw_fix. HuntBrain throw: a step with no current sighting does not end the action, it retries every tick (fail -> replan -> throw again) until a sighting arrives or the REPLAN window ends; the Echo stands, act_t holds at 0. False = the action ends at once (next decision 1-10 ticks later)
    player_iframes: bool = False  # Java Player.hurt 10-tick hurt immunity: a blow inside the window only tops up the difference to the biggest (Echo strikes and rocks; player.iframes). False = every hit lands
    player_body2: bool = False  # Java v2 player body (player.py header): shield, golden apples, strafe, knockback, stamina sprint. False = bit-identical default
    player_shield: bool = True  # body2: the player carries a shield (Gear.shield)
    player_apples: int = 1      # body2: golden apples at round start (Gear.apples: diamond 1, netherite 2)
    hint_mem: bool = False      # Java director hint (EchoBehaviour heard SIGHTING -> HuntBrain.hint): a mate's sighting relayed within signal_range is KEPT (hint_pos/tick) while this Echo's own sight is > SAY=20 ticks old; False = hint recomputed from mates in range now
    contact_gate: bool = False  # Java EchoBehaviour known = now - contact < CONTACT (1200): only an Echo with its own clue (seen / heard / hint) that recent hunts (asks the policy); others run the scripted fallback (patrol near the nest, as Java's territory/explore). False = every Echo hunts once it ever knew the player
    pack_fix: bool = False      # with contact_gate: fallback as Java non-hunt behaviour (env.pack_target): a fresh pack sighting (Territory target, any Echo < CONTACT) -> walk to the pack-side stage (Territory press stage, 10 blocks short of the player on the pack's side); none -> Explore scout (FRONTIER 32 around home). False = nest patrol
    predictor: bool = False     # Java live player predictor (predictor.py = PlayerPredictor fed by Arena.feedLive; HuntBrain liveView at STARE -> 2 live + 2 exit forecasts, extrapolated gated by STARE); exits need cfg.exits. False = bit-identical
    intrude_fix: bool = False   # planner intrusion as Java EchoBehaviour (territory zone of the pack's last known player place, home = nest, radius = territory); False = 1 while the Echo itself knows the player
    player_bow: bool = False    # Java player bow (ArenaConfig.tools/bow, PlayerGoap.shoot, Tools.shoot): stand still drawing at the nearest seen Echo, release at full draw (player.bow_tick); False = bit-identical
    bow_quiver: int = 16; bow_draw: int = 20; bow_min_d: float = 4.0; bow_max_d: float = 24.0; arrow_noise: float = 2.5; arrow_dmg: float = 10.0; arrow_speed: float = 3.0   # ArenaConfig quiver/bowDraw/arrowNoise/arrowMaxDmg/arrowSpeed; min/max_d = when the player chooses to shoot (calibrated to Java shots/round)
    player_kb_res: float = 0.0  # body2: knockback resistance (Gear.kb: netherite .1)
    director: object = False    # Java Territory pack director (director.py): gather at a meeting spot, stage, strike together; holders skip the policy. True = scripted teacher (needs contact_gate + hint_mem); "nn" = learned (NN_POLICY hook). False = bit-identical
    director_omniscient: bool = False  # director observation/target uses the TRUE player position, velocity, hp (user decision: the director may cheat; hunters keep their own last-seen obs). Implied by director="nn"
    director_full: bool = False  # director.py Territory extras (default off = old runs bit-identical): target from real sightings only (director_omniscient ignored for the scripted teacher), a timeout without any hit/death is no defeat (end-idle), defeat sites (4, 12000 ticks) cost the meeting spot, meeting spot = best of 12 angles x {18, 26} by mean pack walk / 32 + home .5 + fail sites, press job (one member stages 10 short), strike hint set once per hunt
    walk_route: bool = False    # echo_exec.avoid: walking Echoes (move kinds, strike kinds off the flow field) steer around walls/cliffs (8-heading probe + side memory) instead of straight into them; False = straight line
    route_unstick: bool = False  # player.route_act: when the route has no step (field INF / player on another layer than the field), walk the scripted fallback (straight to nest/exit, break what blocks, sidestep every 4th 40-tick window) instead of standing still
    director_gather: int = 100  # director: max ticks a hunt gathers before the strike (Java Territory.GATHER_MAX 100); > 100 = strike when half the pack is in place (< 6 of its spot) or a member is within 6 of the target (Java `found`), at the next 100-tick director step, else at the cap
    echo_memory: bool = False   # Java Echo memory (memory.py): side_deaths (team deaths by approach side, hurt credit, kill clears) + habit_* (per-Echo EWMA of the player's perch / wet / boxed-in / hurts-Echoes habits). False = constant zeros (bit-identical)
    mem_deaths: bool = True     # with echo_memory: record Echo deaths (Java MoaCost LEARN/COLD); False = side_deaths stays 0 as under the freeze yardstick
    exact_inputs: bool = False  # exact stall_seconds (hit log), may_strike (holdFire: cleared + hesitate), stared (Exposure.shown samples + current sighting), chase_held (Claims), pack (known hunting kin) (memory.apply). False = approximations of spots.py header
    pressure_caps: bool = False # Territory/Pressure caps (memory._pressure): an Echo hunts only as a counted hunter (zone cap / outside-territory / quiet window / world cap / warning lead)
    tfort_share: float = 0.0    # T-fortress maps (tfort.py): fraction of the bank's maps carrying one; the player starts in its loot room (World.tfort) and still has to reach the exit. 0 = bit-identical (no World.tfort)
    sight_bonus: float = 0.0  # trainer only (fit_fast reward_credit): reward per Echo for a direct sighting after >= SIGHT_GAP (400) ticks without one (search pays before the kill). 0 = bit-identical
    rw_team: float = .5; rw_fast: float = .5; rw_dmg: float = .003; rw_esc: float = .3   # trainer only (fit_fast reward_credit): team share of the kill, fast-kill bonus, damage pay, escape cost; defaults = the constants (bit-identical)
    dead_credit: bool = False    # trainer only (train.ppo + reward_credit): an Echo's return does not end at its death; it keeps the team outcome (kill share by its round damage, team part of escape) until the round ends. False = return cut at death (old)
    small_share: float = 0.0    # small fenced arenas inside the full-size grid (worldgen.Gen.small_arena): stratified fraction of the bank's maps (like tfort_share) gets a small_size x small_size region round the nest walled in with full-height OBSIDIAN; player spawn (World.tfort) and exit lie inside it. Beats tfort on the same map. 0 = bit-identical
    small_size: int = 32        # side of the fenced region (spawn at min(spawn_dist, .31 small_size) from the nest)
    echo_kb: bool = False       # Java Arena.knockEcho (combat2.py): a player hit pushes the Echo (Phys.knock: v/2 + dir * kb*2/3*(1-kb_resist), kb .6 / sprint 1.2) and cancels its wind-up (kbCancel). False = bit-identical
    player_sweep: bool = False  # Java sword sweep (Player.swing): a charged ground non-sprint hit also does 1 damage to every other Echo within 1 block of the target (combat2.after_player). False = bit-identical
    armor_mc: bool = False      # Java Player.hurt armour formula with player_armor / player_tough per blow (Echo strikes, rocks, blasts), replacing the dmg_taken multiplier (combat2.armor). False = dmg_taken
    player_armor: float = 8.0   # armor_mc: ArenaConfig.playerArmor
    player_tough: float = 0.0   # armor_mc: ArenaConfig.playerToughness
    kb_resist: float = 0.0      # echo_kb: Params combat.knockbackResistance
    echo_blasts: bool = False   # Java echoCharges (combat2.py): the break verb plants a charge (fuse blast_fuse ticks, radius 1.5, refill blast_refill ticks) when cheaper than hands; blast breaks blocks and hurts others (not the setter). Stock = charge_max or echo_charges or 1
    blast_fuse: int = 60        # Echo.FUSE_TICKS
    blast_refill: int = 2400    # Echo.CHARGE_REFILL
    obs_ext: bool = False       # hunter obs S gets EXT_S extra dims (obs.obs_ext: player seen-now flag, hp, relative closing / lateral speed, attack cooldown; zero unless the Echo sees the player now). A net without the extension columns ignores them. False = bit-identical
    activity: bool = False      # Java Echo activity layer (activity.py: Selector HUNT/EXPLORE/WITHDRAW/RECOVER, hurt-gated withdraw, heal, DWELL 200, CHASE_MAX give-up, outmatched, Opportunity roll); only HUNT Echoes ask the hunter policy; needs contact_gate. False = bit-identical
    mate_actions: bool = False  # extra candidate kinds hold / toward_mate / flank in the 3 spare slots (cands.py, echo_exec.py); a net without the extension ignores them only via mask, so use obs.extend_net weights. False = bit-identical

    @property
    def dt(self):
        """Game ticks per sim tick, a Python int (1 at 20 Hz: every per-tick scale is skipped, so that path is unchanged)."""
        return 20 // self.hz

    @property
    def ticks_per_step(self):
        """Sim ticks per env step: decide_every game ticks of game time, whatever the tick rate."""
        return self.decide_every // self.dt

    def check(self):
        """Static validation (run at trace time by env.reset / env.step / Cfg.load)."""
        if self.hz not in (10, 20): raise ValueError(f"Cfg.hz must be 10 or 20, got {self.hz!r}")
        if self.decide_every % self.dt: raise ValueError(f"decide_every={self.decide_every} is not a multiple of dt={self.dt} game ticks")
        if not self.flat and H < 44: raise ValueError(f"grid height {H} (JAX_ARENA_H) is only valid with Cfg.flat")
        if self.director and not (self.contact_gate and self.hint_mem): raise ValueError("Cfg.director needs contact_gate and hint_mem")
        if self.activity and not self.contact_gate: raise ValueError("Cfg.activity needs contact_gate")
        if self.rock_fix and not (self.throw_fix and self.replan): raise ValueError("Cfg.rock_fix needs throw_fix and replan")
        if self.replan_arrive and not self.replan: raise ValueError("Cfg.replan_arrive needs replan")
        return self

    @staticmethod
    def load(path=None, **over):
        """Defaults from data/defaults.json (the Java values dumped by JaxDump), then keyword overrides."""
        d = json.load(open(path or os.path.join(os.path.dirname(__file__), "data", "defaults.json")))
        c, t, a = d["config"], d["tune"], d["arena"]
        m = dict(speed_sneak=c["speedSneak"], speed_walk=c["speedWalk"], speed_run=c["speedRun"], sight_range=c["sightRange"],
                 screen_half_angle=c["screenHalfAngle"], hunt_sight_range=c["huntSightRange"], rock_max_range=c["rockMaxRange"],
                 rock_windup=c["rockWindup"], rock_recovery=c["rockRecovery"], rock_damage=c["rockDamage"], rock_speed=c["rockSpeed"],
                 rock_gravity=c["rockGravity"], echo_break_rate=c["echoBreakRate"], break_max=c["breakMax"], climb_max=c["climbMax"],
                 strong_break_seconds=c["strongBreakSeconds"], e_health=a["eHealth"], e_reach=a["eReach"],
                 strike_range=t["strikeRange"], signal_range=t["signalRange"], feat=t["feat"], signal_on=t["signalOn"],
                 quiet_risk=t["quietRisk"], walk_risk=t["walkRisk"], hidden_strike=t["hiddenStrike"], open_strike=t["openStrike"],
                 feint_chance=t["feintChance"], chase_chance=t["chaseChance"], signal_cost=t["signalCost"], reply_cost=t["replyCost"],
                 follow_dist=t["followDist"], ambush_dist=t["ambushDist"], shadow_dist=t["shadowDist"], max_moves=int(t["maxMoves"]),
                 W=d["room"]["w"], D=d["room"]["d"], x0=d["room"]["x0"], z0=d["room"]["z0"])
        m.update(over)
        return Cfg(**m).check()

class World(NamedTuple):
    base: jnp.ndarray        # u8[M, W, D, H] SHARED bank terrain (never written after reset; NOT batched: vmap in_axes None, env.WA), index [map, x-x0, z-z0, y-Y0]
    map: jnp.ndarray         # i32[]         this world's index into base
    solid: jnp.ndarray       # u32[W, D, NW] bit y of word y//32 = C.SOLID[type]; exact on every write (authoritative for passability)
    opq: jnp.ndarray         # u32[W, D, NW] same for C.OPAQUE (line of sight)
    ovl: jnp.ndarray         # i32[NOV]      block-type overlay, hash table of (cell << 8 | type), -1 empty (world.py); type = overlay hit else base
    ovl_n: jnp.ndarray       # i32[]         occupied overlay slots
    roof: jnp.ndarray        # i32[W, D]     Room.roof (top roof block y per column; light/sky)
    gh: jnp.ndarray          # i32[W, D]     Room.gh (terrain feet height per column)
    dark: jnp.ndarray        # bool[W, D]    Room.dark
    torch: jnp.ndarray       # i32[NTORCH, 3] torch cells; torch_n valid
    torch_n: jnp.ndarray     # i32[]
    nest: jnp.ndarray        # f32[3]        Room.nests[0] (= centre, territory objective / loot spot)
    exit: jnp.ndarray        # f32[3]        Room.exit (player escape point)
    brk_cell: jnp.ndarray    # i32[NBRK, 3]  blocks being broken (shared progress, coopBreak)
    brk_prog: jnp.ndarray    # f32[NBRK]     seconds of work done; slot free when brk_on is False
    brk_on: jnp.ndarray      # bool[NBRK]
    chg_cell: jnp.ndarray    # i32[NCHG, 3]  Echo block changes this round (Arena.echoChanges), restored at round end
    chg_old: jnp.ndarray     # u8[NCHG]
    chg_n: jnp.ndarray       # i32[]
    tfort: jnp.ndarray = None  # f32[3]  T-fortress player spawn (feet, world coords; NaN = this map has none); only when Cfg.tfort_share > 0 or Cfg.small_share > 0 (small maps put their spawn here too), else None

    @staticmethod
    def build(blocks, roof, gh, dark, torch, torch_n, nest, exit, brk_cell, brk_prog, brk_on, chg_cell, chg_old, chg_n, map=0):
        """One World from a dense u8[W, D, H] block grid (tests, dump rooms): base = blocks[None], map 0, bit planes packed, empty overlay."""
        from . import world as _w
        b = jnp.asarray(blocks, jnp.uint8)
        return World(base=b[None], map=jnp.int32(map), solid=_w.pack(b, _w.TAB_SOLID), opq=_w.pack(b, _w.TAB_OPAQUE),
                     ovl=jnp.full(NOV, -1, jnp.int32), ovl_n=jnp.int32(0), roof=roof, gh=gh, dark=dark, torch=torch, torch_n=torch_n, nest=nest,
                     exit=exit, brk_cell=brk_cell, brk_prog=brk_prog, brk_on=brk_on, chg_cell=chg_cell, chg_old=chg_old, chg_n=chg_n)

class Echoes(NamedTuple):
    pos: jnp.ndarray         # f32[E, 3] feet
    vel: jnp.ndarray         # f32[E, 3] blocks/tick
    yaw: jnp.ndarray         # f32[E]
    hp: jnp.ndarray          # f32[E]   (<= 0 = dead)
    alive: jnp.ndarray       # bool[E]
    # execution (echo_exec.py)
    act_kind: jnp.ndarray    # i32[E]   KINDS index of the running action (-1 none)
    act_tgt: jnp.ndarray     # f32[E, 3] its target place (spot, player, block, ledge)
    act_idx: jnp.ndarray     # i32[E]   target index in the action name (Commit identity)
    act_t: jnp.ndarray       # i32[E]   ticks since the action started
    windup: jnp.ndarray      # i32[E]   strike wind-up ticks left (0 none)
    recover: jnp.ndarray     # i32[E]   strike recovery ticks left
    rock_cd: jnp.ndarray     # f32[E]   seconds until the next throw (HuntPlanner.rockIn)
    charges: jnp.ndarray     # i32[E]   blast charges left (echoCharges)
    carried: jnp.ndarray     # i32[E]   blocks carried for build-up (echoBlocks)
    brk_slot: jnp.ndarray    # i32[E]   World.brk slot this Echo works on (-1 none)
    next_decide: jnp.ndarray # i32[E]   tick of the next decision
    # knowledge (perception.py): what Obs.build and the planner may read
    seen_pos: jnp.ndarray    # f32[E, 3] Seen.pos (feet), NaN none
    seen_look: jnp.ndarray   # f32[E, 3] Seen.look (horizontal unit), NaN none
    seen_vel: jnp.ndarray    # f32[E, 3] Seen.vel (blocks/tick)
    seen_tick: jnp.ndarray   # i32[E]   tick of the newest sighting (-1 none) -> seenAge = clock - seen_tick
    seen_direct: jnp.ndarray # bool[E]  newest clue was sight (False = heard)
    heard_pos: jnp.ndarray   # f32[E, 3] last heard place, NaN none
    heard_tick: jnp.ndarray  # i32[E]
    mate_known: jnp.ndarray  # bool[E, E] i knows j this decision (comms reach / sight), diagonal False
    strike_at: jnp.ndarray   # i32[E]   planned strike tick broadcast to mates (Mate.strike, -1 none)
    heard_sig: jnp.ndarray   # f32[E, 12] HuntPlanner.heard (per signal A..D: age s, distance, caller->prey dist), NaN none
    reply: jnp.ndarray       # f32[E, 4]  HuntPlanner.reply
    reply_ready: jnp.ndarray # bool[E]
    caller_dist: jnp.ndarray # f32[E]
    visited: jnp.ndarray     # f32[E, 8, 3] Query.visited ring buffer (Spot.fresh), NaN empty
    # actor session (obs.py: Commit + GRU)
    c_kind: jnp.ndarray      # i32[E]   Commit.kind (-1 none)
    c_name: jnp.ndarray      # i32[E]   Commit name id = kind * 64 + target index
    c_switched: jnp.ndarray  # i32[E]
    c_last: jnp.ndarray      # i32[E]   (-2**30 = never)
    gru_h: jnp.ndarray       # f32[E, G] (G = Cfg.gru, 0 allowed)
    hint_pos: object = None  # f32[E, 3] Cfg.hint_mem only: relayed sighting place (HuntBrain.hintPos), NaN none
    hint_tick: object = None # i32[E]    Cfg.hint_mem only: tick that sighting was made (HuntBrain.hintTick), -1 none
    sight_run: object = None # i32[E] Cfg.predictor only: HuntBrain.sightRun (ticks of unbroken sight, + perceive_every per refresh)
    lv_until: object = None  # i32[E] Cfg.predictor only: keepUntil (predictions live while clock < lv_until)
    lv_deep: object = None   # bool[E] Cfg.predictor only: deep stare (fade 800 instead of 400)
    lv_tick: object = None   # i32[E] Cfg.predictor only: beliefTick of the live view
    lv_pos: object = None    # f32[E, 4, 3] Cfg.predictor only: 2 live predictions (cell centres) + 2 exits, NaN none
    lv_p: object = None      # f32[E, 4] Cfg.predictor only: their p before the fade
    lv_dt: object = None     # i32[E, 4] Cfg.predictor only: forecast tick - beliefTick
    stuck: object = None     # i32[E] Cfg.replan_arrive only: consecutive ticks a walking Echo moved < 20% of its step (HuntBrain failed)
    last_sig: object = None  # i32[E] tick of the Echo's last signal A..D (HuntBrain.lastSignal), -2**30 never; only when cfg.sig_fix (else None)
    kbv: object = None       # f32[E, 2] Cfg.echo_kb / echo_blasts only: knockback push (blocks per game tick, x z), relaxes like Phys
    fuse_at: object = None   # i32[E] Cfg.echo_blasts only: tick the primed charge goes off (-1 none)
    fuse_cell: object = None # i32[E, 3] Cfg.echo_blasts only: its cell
    chg_used: object = None  # i32[E] Cfg.echo_blasts only: tick of the last charge use / refill
    act_mode: object = None  # i32[E] Cfg.activity only: 0 EXPLORE, 1 HUNT, 2 WITHDRAW, 3 RECOVER (activity.py); only HUNT Echoes are asked the policy
    act_since: object = None # i32[E] Cfg.activity only: tick of the last mode change (Selector.since)
    hurt_tick: object = None # i32[E] Cfg.activity only: tick of the last hit taken (EchoBehaviour.hurt)
    gave_up: object = None   # i32[E] Cfg.activity only: tick of the CHASE_MAX give-up
    last_hunt: object = None # i32[E] Cfg.activity only: tick the last HUNT ended (hunger)
    roll_until: object = None # i32[E] Cfg.activity only: Opportunity window end
    roll_yes: object = None  # bool[E] Cfg.activity only: the window's roll
    approved: object = None  # bool[E] Cfg.activity only: hunt approved (EchoBehaviour.approved), cleared when HUNT ends

class Players(NamedTuple):   # one player per world (P = 1); arrays keep a leading axis of 1 for later multi-player
    pos: jnp.ndarray         # f32[1, 3]
    vel: jnp.ndarray         # f32[1, 3]
    yaw: jnp.ndarray         # f32[1]   look = (-sin yaw, 0, cos yaw)
    hp: jnp.ndarray          # f32[1]
    dead: jnp.ndarray        # bool[1]
    escaped: jnp.ndarray     # bool[1]
    loot_t: jnp.ndarray      # i32[1]   ticks spent looting (>= loot_ticks then escape phase)
    sneak: jnp.ndarray       # bool[1]
    sprint: jnp.ndarray      # bool[1]
    moving: jnp.ndarray      # bool[1]
    swung: jnp.ndarray       # bool[1]  swung this tick (combat sound)
    noise_t: jnp.ndarray     # i32[1]   tick of the last break/place/eat noise
    blocks: jnp.ndarray      # i32[1]   placeable blocks in inventory
    swing_cd: jnp.ndarray    # i32[1]
    brk_slot: jnp.ndarray    # i32[1]
    h: jnp.ndarray           # f32[1, PH] player-policy recurrent state (PH = 0 allowed)
    bow: jnp.ndarray = None  # f32[1, 2] Cfg.player_bow only: arrows left, ticks drawn
    b2: jnp.ndarray = None   # f32[1, 9] Cfg.player_body2 only (None otherwise): block_t, eat_t, apples, absorb, regen_t, stamina, exhausted, kv_x, kv_z
    imm: jnp.ndarray = None  # f32[2] Cfg.player_iframes only: hurt_until tick, last_hurt (raw, pre-armour)

class Rocks(NamedTuple):
    pos: jnp.ndarray; vel: jnp.ndarray   # f32[NROCK, 3]
    owner: jnp.ndarray                    # i32[NROCK] Echo index, -1 = free slot
    age: jnp.ndarray                      # i32[NROCK]

class Flow(NamedTuple):
    dist: jnp.ndarray        # u16[W, D] seconds-to-player field in 1/flow.DSTEP s units (flow.py pack_dist/unpack_dist), 65535 = unreachable
    floor: jnp.ndarray       # u8[W, D]  feet height of the walk layer per column used by the field, stored as y - Y0 (flow.unpack_floor)
    tick: jnp.ndarray        # i32[]     tick it was computed
    ccell: object = None     # Cfg.crowd only: i32[E, 2] grid column of each Echo when the field was built (crowd.snapshot; far away = dead), for steer's own-crowd correction

class Metrics(NamedTuple):
    dealt: jnp.ndarray; taken: jnp.ndarray; echo_deaths: jnp.ndarray; kills: jnp.ndarray   # f32[] / i32[]
    ttk: jnp.ndarray; first_detect: jnp.ndarray; breach_t: jnp.ndarray; escaped_t: jnp.ndarray  # i32[] (-1 none)
    dealt_e: jnp.ndarray = jnp.zeros(E, jnp.float32)   # f32[E] melee damage dealt per Echo this round (cooperation signals; rock hits are in dealt only)
    acc: object = None        # f32[E, N] per-Echo reward accumulators (Eureka round 4: train/ppo.py + train/rewards/_credit.py maintain it, reset when a round ends); None unless a reward file defines update_acc

class State(NamedTuple):
    world: World; echoes: Echoes; players: Players; rocks: Rocks; flow: Flow; metrics: Metrics
    clock: jnp.ndarray       # i32[]
    round_start: jnp.ndarray # i32[]
    round: jnp.ndarray       # i32[]
    done: jnp.ndarray        # bool[]
    key: jnp.ndarray         # PRNGKey
    pflow: object = None     # Flow with a leading axis 2 (0 = to nest, 1 = to exit), walk-only; only when cfg.player_route (else None)
    xscan: object = None     # extra.Scan (player-room exit scan cache: Java's 100-tick FloodSpace cache); only when cfg.exits (else None)
    pred: object = None      # predictor.Pred (the player's live predictor, reset each round); only when cfg.predictor (else None)
    dir: object = None       # director.Dir (pack jobs, hunt timing, recovery); only when cfg.director (else None)
    mem: object = None       # memory.Mem (echo memory, claims, pressure); only when memory.on(cfg) (else None)

class Ctx(NamedTuple):
    """One Echo's planner context at a decision = everything HuntPlanner.x()/think() read besides the world (spots.py builds it from State;
    dump.ctx builds it from a JaxDump line for parity). Names follow the Java fields. Scalars are f32[] unless noted; NaN = Java null/NaN."""
    tick: jnp.ndarray        # i32[]  Query.tick
    here: jnp.ndarray        # f32[3] Query.from
    eye: jnp.ndarray         # f32[3] Query.eye (player eye, last known), NaN none
    look: jnp.ndarray        # f32[3] Query.look, NaN none
    prey: jnp.ndarray        # f32[3] eye - (0, 1.62, 0) (HuntPlanner.terrain), NaN none
    prey_vel: jnp.ndarray    # f32[3] HuntPlanner.preyVel, NaN none
    may_strike: jnp.ndarray  # bool[]
    sit: jnp.ndarray         # bool[5] ambush, above, fleeing, follow, pursue  (Sit.prey = prey)
    hunt_on: jnp.ndarray     # bool[] hunt != null
    hunt: jnp.ndarray        # f32[5] Hunt: dist, height, secondsSinceSeen, stared, ownHealth
    spot_pos: jnp.ndarray    # f32[MS, 3] lastSpots (after merge); spot 0 = here
    spot_conc: jnp.ndarray   # bool[MS]
    spot_exp: jnp.ndarray    # f32[MS]
    spot_sight: jnp.ndarray  # bool[MS]
    spot_fresh: jnp.ndarray  # bool[MS]
    spot_n: jnp.ndarray      # i32[]
    fc_pos: jnp.ndarray      # f32[MF, 3] Query.forecasts in order
    fc_p: jnp.ndarray        # f32[MF]
    fc_tick: jnp.ndarray     # i32[MF]
    fc_window: jnp.ndarray   # i32[MF] Actions.window(source): 600 for truth/last-seen/heard/director/order, else 100
    fc_n: jnp.ndarray        # i32[]
    m_pos: jnp.ndarray       # f32[MATES, 3] HuntPlanner.mates (xMates) in Java list order
    m_tgt: jnp.ndarray       # f32[MATES, 3] NaN none
    m_strike: jnp.ndarray    # i32[MATES] absolute tick, -1 none
    m_hp: jnp.ndarray        # f32[MATES] NaN unknown
    m_hasid: jnp.ndarray     # bool[MATES]
    m_n: jnp.ndarray         # i32[]  (-1 = mates list null)
    pack: jnp.ndarray; stall: jnp.ndarray; rock_in: jnp.ndarray; mate_seen: jnp.ndarray; chase_held: jnp.ndarray
    allies: jnp.ndarray; intrusion: jnp.ndarray; evidence_age: jnp.ndarray; caller_dist: jnp.ndarray
    side_deaths: jnp.ndarray # f32[3] front, side, back
    habit: jnp.ndarray       # f32[4] perch, wet, shelter, hurt (NaN when preyId null)
    heard: jnp.ndarray       # f32[12]
    reply: jnp.ndarray       # f32[4]
    signal_ready: jnp.ndarray; reply_ready: jnp.ndarray   # bool[]
    no_route: jnp.ndarray    # f32[3] HuntPlanner.noRoute, NaN none
    dig_breach: jnp.ndarray  # f32[4] optional override from dig/coop/charge logic: cell xyz + seconds (NaN = use terrain()'s own)
    build_seconds: jnp.ndarray  # f32[] Nav.buildRoute seconds (NaN = no build route)
    quiet_side: jnp.ndarray  # i32[] HuntPlanner.quietSide (-1 none, 0 front, 1 side, 2 back)

class Decision(NamedTuple):
    """What one Echo's actor sees at a decision (obs.py + cands.py); batch axis E inside step."""
    S: jnp.ndarray           # f32[SN]
    x: jnp.ndarray           # f32[MC, XN]  NaN = not applicable (the actor input handles NaN)
    kind: jnp.ndarray        # i32[MC]
    idx: jnp.ndarray         # i32[MC]      target index (Commit identity)
    tgt: jnp.ndarray         # f32[MC, 3]   execution target
    mask: jnp.ndarray        # bool[MC]
    commit: jnp.ndarray      # f32[MC, 3]   v2 inputs (zeros for v1)
    critic: jnp.ndarray      # f32[CN]      MappoGlue.critic (training only)
