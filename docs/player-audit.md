# Player audit (lcp15)

Data: lcp15 generation-14 player journals (10.4k decisions, 28 features, 17 actions), plus a read of `arena/.../PlayerGoap.java`.

## From the journals

- Five features never change: `arrows_left`, `fire_uses_left`, `pearl_available` and `in_fence_enclosure` stay at 0, and `hazard_dist` stays at 1. This holds even in the `geared` variant. The actions `shoot`, `light_fire`, `pearl`, `fence` and `door` are never executed.
- Some actions run almost only as exploration picks. Of their uses, 99.7 % of `pillar`, 100 % of `dig`, 96 % of `barricade` and 87 % of `kite` are random picks, so the model never chooses them itself.
- Labels are uneven. `break_los` succeeds 80 % of the time and `go_cover` 88 %, against 39 % for `engage` and 44 % for `go_loot`.

## From the code (ranked)

1. **Scripted precondition.** `go_loot`, `grab_loot` and `go_exit` are forbidden while any known Echo is within 9 blocks. Memory counts, up to 90 ticks old. The player can't run for the exit under pressure, and `run_away` ignores the loot and exit.
2. **Exploration fades.** `epsilon * .96^round` reaches its .03 floor after about 60 rounds. It is also uniform, and the planner is close to deterministic. The model learns what the planner picks, not what works.
3. **Credit leaks.** Attempts stay open for 200 ticks while later decisions run. The `late` relabel turns unrelated failures into successes. Shelter and dig count as successes when no hunter even came near.
4. **No geometry.** There's no feature for an Echo standing between the player and the exit or loot. It also lacks a count of visible Echoes, the nearest Echo's hp, an hp trend, and a measure of how much nearby cover is hidden from the Echoes.
5. **The fine-movement angle feature uses world coordinates.** It is a world-frame angle, not relative to the player's facing.
6. **Information leaks.** The player learns an Echo died even when it was out of sight, and reads the hp of unseen Echoes. `in_strike` can come from stale memory. `nearest_echo` gives the same value for "none known" and "40+ blocks".
7. **Arena vs mod skew.** The player has a 160° view cone where the config sets 70°. It knows the loot and exit positions from tick 0. Its footsteps make sound even while sneaking.
8. **Missing verbs.** There's no sneak-and-listen verb and no flee toward the exit.
9. **Hand-set weights.** Cell-scoring weights, detour offsets and an urgency ramp are fixed by hand. A theta clamp of ±1 limits how far the learner can move them.
