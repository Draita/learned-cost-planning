"""Frozen constants shared by every module (docs/jax-arena-spec.md section 3). Java refs in comments. Do not edit without updating the spec."""
import os
import numpy as np

# ---- blocks (arena Room.java) ----
AIR, STONE, LOG, LEAVES, GLASS, WATER, LADDER, DOOR, TORCH = 0, 1, 2, 3, 4, 5, 6, 7, 8
LAVA, FIRE, FENCE, DOOR_O, GATE, GATE_O, TRAP, TRAP_O = 9, 10, 11, 12, 13, 14, 15, 16
BRICK, OBSIDIAN = 17, 18
NBLOCK = 19
FLOOR, Y0, H = 64, 48, 44          # Room.FLOOR, Room.Y0, Room.H
# Flat curriculum mode (jax_arena/flat.py): JAX_ARENA_H=<n < 44> shrinks the grid to y in [FLOOR-4, FLOOR-4+n) at import time (default unchanged).
if int(os.environ.get("JAX_ARENA_H", H)) != H: H = int(os.environ["JAX_ARENA_H"]); Y0 = FLOOR - 4
STRONG_SECONDS = 240.0             # Room.STRONG_SECONDS

def _tab(ids, n=NBLOCK, dtype=bool, default=0):
    t = np.full(n, default, dtype=dtype)
    for k, v in (ids.items() if isinstance(ids, dict) else ((i, 1) for i in ids)): t[k] = v
    return t

# Room.sol with pass=false (closed doors/gates/trapdoors solid). SOLID_PASS = pass=true (route planning for raiders).
SOLID = _tab([STONE, BRICK, OBSIDIAN, LOG, LEAVES, GLASS, DOOR, GATE, TRAP, FENCE])
SOLID_PASS = _tab([STONE, BRICK, OBSIDIAN, LOG, LEAVES, GLASS, FENCE])
OPAQUE = _tab([STONE, BRICK, OBSIDIAN, LOG, LEAVES, DOOR])            # Room.opaque
LIQUID = _tab([WATER, LAVA])
HAZARD = _tab([LAVA, FIRE])
TALL = _tab([FENCE, GATE])
DOORLIKE = _tab([DOOR, DOOR_O, GATE, GATE_O, TRAP, TRAP_O])
# Room.breakSeconds for solid blocks inside the breakable region (else 0 for non-solid, -1 for bedrock/outer wall)
BREAK_SECONDS = _tab({STONE: 7.5, BRICK: 7.5, OBSIDIAN: STRONG_SECONDS, LOG: 3, DOOR: 3, FENCE: 3, GATE: 3, TRAP: 3, LEAVES: .3, GLASS: .45, LADDER: .6},
                     dtype=np.float64, default=-1)
LOUDNESS = _tab({LOG: .9, DOOR: .9, DOOR_O: .9, FENCE: .9, GATE: .9, GATE_O: .9, TRAP: .9, TRAP_O: .9, LADDER: .9, LEAVES: .5}, dtype=np.float64, default=1)
ABSORB = _tab({STONE: .5, BRICK: .5, OBSIDIAN: .5, LOG: .4, DOOR: .3, FENCE: .3, GATE: .3, TRAP: .3, LEAVES: .15, GLASS: .05}, dtype=np.float64, default=0)

# ---- actor (core goap/mappo/Net.java, goap/HuntBrain.KINDS, goap/HuntSchema.NAMES) ----
KINDS = ["move/q", "move/w", "move/r", "wait", "freeze", "attack", "chase", "ambush", "shadow", "follow", "watch", "signalA", "signalB",
         "throw", "break", "climb", "feint", "signalC", "signalD", "signalE", "signalF"]
K = {n: i for i, n in enumerate(KINDS)}
NAMES = ["dist", "height", "seconds_since_seen", "stared", "hidden", "exposure", "pack", "ambush", "above", "fleeing", "own_health",
         "travel_time", "route_exposure", "cover_on_arrival", "evidence_age", "forecast_miss", "reserved",
         "side", "chase_held", "mate_seen", "mate_eta", "mate_spot_dist", "sig_a_0", "sig_a_1", "sig_b_0", "sig_b_1",
         "depth", "side_deaths", "allies", "intrusion",
         "target_perch", "target_wet", "target_unreachable", "escape_open", "escape_covered", "spot_covers_exit", "spot_guards_exit",
         "habit_perch", "habit_wet", "habit_shelter", "habit_hurt", "mate_hp", "mates_close", "spot_light", "route_loud", "stall_seconds", "rock_ready",
         "prey_dist_eye", "rock_margin", "break_seconds", "climb_height", "time_to_contact", "forecast_cover_at_spot", "spot_gain_exposure", "spot_gain_dist", "lead_blocks",
         "sig_c_0", "sig_c_1", "sig_d_0", "sig_d_1", "sig_a_caller_prey", "sig_b_caller_prey", "sig_c_caller_prey", "sig_d_caller_prey",
         "addr_count", "addr_dist", "addr_eta", "reply_e_age", "reply_e_dist", "reply_f_age", "reply_f_dist"]
X = {n: i for i, n in enumerate(NAMES)}
SN, CN, XN, NK = 37, 48, len(NAMES), len(KINDS)   # 37, 48, 71, 21
IN = SN + 2 * XN + NK                              # 200 (v1 actor input)
COMMIT = 3                                         # v2 adds 3 -> 203
SITUATION, CANDIDATE = 11, 15                      # HuntPlanner slot layout
assert XN == 71 and IN == 200
# ---- extended hunter obs / actions (Cfg.obs_ext, Cfg.mate_actions; both default off = bit-identical) ----
# New action kinds live OUTSIDE KINDS (NK stays 21, so the v1/v2 input layout is untouched): ids 21.. are all-zero in the 21-wide kind one-hot and have
# their own 3-wide one-hot in the extension block of the actor input (obs.actor_input) plus a per-kind logit offset (obs.extend_net, init bias).
XKINDS = ["hold", "toward_mate", "flank"]       # hold: stand still until a mate is within 6 (or 100 ticks); toward_mate: walk to the nearest known mate; flank: walk to the far side of the prey from the nearest mate
for _i, _n in enumerate(XKINDS): K[_n] = NK + _i
EXT_S, EXT_K = 5, len(XKINDS)                   # S extension (player seen now, hp frac, relative closing / lateral speed b/s, attack cooldown frac) + kind one-hot
EXT = EXT_S + EXT_K                             # appended after the 3 commit columns: actor input width IN + COMMIT + EXT
FLANK_R = 8.0                                   # flank target: prey + FLANK_R * unit(prey - nearest mate)

# ---- static sizes (docs spec section 3) ----
E = 6          # Echoes per world (brain_train_mixed: echoes 6, popMax 6)
MS = 28        # Spatial.MAX_SPOTS
MF = 8         # forecasts kept per Echo (Java list is usually <= 4)
MC = 32        # candidate slots per decision (Java max seen 19)
MATES = E - 1  # packmates an Echo can know
NBRK = 16      # active break-progress slots per world
NCHG = 512     # Echo block-change log per round (restored at round end, Arena.restoreEcho)
NTORCH = 64
NOV = 1024     # per-world block-type overlay slots (hash table, world.py); the solid / opaque bit planes stay exact when it overflows
NW = (H + 31) // 32   # u32 words per column in the bit planes
NROCK = 8      # rocks in flight
TPS = 20       # ticks per second

# Candidate slot layout (HuntPlanner.policed): fixed slots + a mask, so the masked softmax is static. The actor is order-invariant
# (per-candidate MLP, softmax, GRU on the mean), so slot order need not follow Java's list order; parity compares by name.
# policed() keeps only the FIRST applicable action of every non-move kind, so wait/ambush/shadow/follow/watch/feint get one slot each.
K_SPOTS = 3
SLOT_MOVE = 0                     # 9 slots: spot rank r (0..2), gait g (q,w,r) -> 3*r + g
SLOT_WAIT = 9
OTHER_KINDS = ["attack", "chase", "ambush", "shadow", "follow", "watch", "throw", "break", "climb", "feint", "signalA", "signalB", "signalE", "signalF"]
SLOT_OTHER = 10                   # 14 slots, OTHER_KINDS order
SLOT_SIGC = SLOT_OTHER + len(OTHER_KINDS)   # 24..27: signalC/m0, /m1, /m2, /near
SLOT_SIGD = SLOT_SIGC + 4                   # 28..31: signalD/m0, /m1, /m2, /near
SLOT_XACT = SLOT_SIGC + 1                   # 25..27: signalC/m1, /m2, /near are never offered (policed keeps only /m0): Cfg.mate_actions reuses them for hold / toward_mate / flank
assert SLOT_SIGD + 4 == MC
# target index carried in a candidate's name ("move/19/q" -> 19, "wait/2" -> 2, "signalC/m1" -> 1, "/near" -> 3, else 0).
# Commit (v2) "same action" = same (kind, target index), exactly Java's name equality.
