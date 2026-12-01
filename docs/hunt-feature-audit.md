# Hunt feature audit (lcp15 gen-12, model-09)

Data: 87,639 labelled rows from 31 gen-12 hunter journals. Base success is 12.7%. The label is driven mostly by whether the player is seen (seen 49%, unseen 5%) and by the action kind. One-hot action columns carry about 4% of model-09's importance.

The journal stores only the executed action's feature vector (HuntBrain.begin). The model therefore learns which action gets executed more than which action is better in that spot.

## Constant or buggy features

| feature | issue | where |
|---|---|---|
| depth (26) | always NaN. Only set on a clone inside ranked(); the journaled x never has it | HuntPlanner.java:398, :666, :830-833; HuntBrain.java:172 |
| allies (28) | always 0. The setter HuntBrain.allies(int) has no caller; EchoBehaviour.pack() computes mates but never passes them | HuntBrain.java:328; EchoBehaviour.java:501-530 |
| route_loud (44) | always 1.0 in the Arena (Room.loudness returns 1), varies in the mod (SimWorld): train/deploy skew | Room.java:447; SimWorld.java:85 |
| spot_light (43) | only 2 values in the Arena: skew | Room.java:438-442 |
| evidence_age (14) | identical to seconds_since_seen (2) in 100% of non-null rows | HuntPlanner.java:673 vs :965 |
| hidden (4) | equals cover_on_arrival (13) in 98.7% of non-move rows | |
| candidate slots | non-move actions (86% of rows) get at=0, so the slots describe the Echo's own spot; travel_time is always 0 for them | HuntPlanner.java:662-663 |

Varying but weak:
- stared, above, fleeing: proxies for seen-ness.
- sig_*: saturate at 600 ticks.
- ambush: 67 rows. side_deaths: 396 rows.
- reserved and rock_ready: informative but rarely nonzero.

## Proposed per-action features (NaN where not applicable)

1. **prey_dist_eye**: distance to the last known eye position. It is valid while unseen, unlike `dist`, which is NaN in 82% of rows. For throw it also gives the margin to rock range.
2. **break_seconds** (break) and **climb_height** (climb). Both currently use a flat 3 s prior (Actions.java:98).
3. **time_to_contact** for attack, chase, ambush, shadow, wait: (dist - strikeRange) / run speed. For wait/j use the forecast tick and p.
4. **forecast_cover_at_spot** for move, ambush, watch, wait: sum of Forecast.p within strike range of the target. forecast_miss is currently global, not per spot.
5. **spot_gain** for move, feint, watch: exposure(to) - exposure(here), sight, and the change in distance to the prey.
6. **lead_blocks** for throw, attack, chase: player speed x (rock windup + flight time). Needs Seen.vel passed in.

## Scoring path change

- HuntPlanner.x(name) already builds one vector per action (HuntPlanner.java:659), and HuntModel.rawAll scores all 17 actions per vector.
- HuntAdvice.factor (HuntAdvice.java:107-114) averages all 17 actions at the same x. That breaks once x differs per action: it must average each action's score at its own vector (the lastX map, HuntPlanner.java:653).
- Schema: append names, bump HuntSchema.VERSION 5 to 6, extend FEATURES (HuntPlanner.java:834-837), and fill them in x(). Old journals pad NaN; the trainer needs no structural change.
- Also journal the non-executed alternatives' vectors. Otherwise per-action features still only see the executed action.
