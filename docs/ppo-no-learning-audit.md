# Why PPO does not improve the Echo hunter (JAX audit)

Started 2026-12-03 evening. Living document: each finding has a verdict and evidence. JAX only.

## Symptom
- Greedy yardstick (`scripts/gap_diag.py --greedy --hz 20 --shared-rng`, 1000 paired rounds, seed 900000, results in `jax_arena/runs/greedy/`):
  start (`runs/xact/bc4-v2x3.json`) kill .136. After 90 PPO iterations: `fix5/all` +0.5 pts (paired CI -1.2..+2.2), `fix5/opt` -1.1 pts (CI -2.9..+0.6). Both kill ~1.5 s slower (CI excludes 0).
- Sampled training kill: falls with a weak KL anchor (.235 -> .16), flat at .28 with floor .5 (`fix5/small`, kl_bc <= .007: policy frozen).
- So the training-kill fall was added sampling noise, not a worse greedy policy. But nothing improves either.

## Hypotheses

### H1. The network has little control (scripted executor caps kills): RULED OUT
`scripts/diag_control.py` replays the greedy yardstick's worlds and round keys with action overrides.
- Sanity: mode `bc` reproduces the saved greedy kills exactly (100/100 rows, diff 0.000).
- Uniform random actions: kill 0.00 (100 rounds) vs BC .14, paired CI -.21..-.08.
- Fixed `move/q`, `move/w`: kill 0.00.
The policy's choices decide whether any kill happens. Results: `runs/diag_control/`.

**But only one choice matters.** Fixed-kind overrides (pick that kind whenever offered, else uniform random), 100 rounds each:

| policy | kill | paired diff vs BC | offered |
|---|---|---|---|
| bc | .14 | 0 | |
| chase | .14 | +.00 [-.03,+.03] | 21% of decisions |
| attack | .07 | -.07 [-.14,.00] | 3% |
| every other kind (move/*, wait, hold, flank, toward_mate, feint, signals, throw, break, climb, ambush, shadow, ...) | .00 | -.14 | |

"Chase whenever chase is offered, random otherwise" equals BC. So BC's kill comes entirely from taking chase when it is available (chase is offered only when the Echo has a sighting/clue, `echo_exec.py:97`). Its other 79% of decisions add nothing over random. Every action except chase/attack is worth 0 kills on its own. This is the ceiling PPO sits at: the only kill-producing move is already taken. Confirmed at 1000 paired rounds (`runs/diag_control/chase1000/`): BC .136, chase-when-offered **.140** (diff +.004, CI -.013..+.021), attack-when-offered .046 (-.090, CI -.111..-.069).

Implication: kill gains can only come from *combinations over time* (e.g. hold until mates arrive, then chase together; flank, then chase), whose payoff is delayed and shared. That is a credit-assignment / signal problem (H3), not a bug.

### H2. Bug in the PPO decision path: NO BUG FOUND (one fixed earlier)
Traced obs -> logits -> sample -> step -> reward -> Traj -> GAE -> loss in `train/ppo.py`:
- rollout logits and loss logits use the same inputs (x rounded to f16 in both), same mask rule (`pol`), logp from the same log_softmax.
- GAE (`gae`, l.99): decision-window reward accumulation, gamma^dt, term cuts, per-Echo need. Correct.
- Loss (l.201): clipped ratio, entropy + entropy floor, forward KL(bc||pi) with stop_gradient on ref, value clip. Correct.
- GRU: rollout uses h0 every step, eval carries `gru_h`; BC net has no GRU (`gru_size`=0), so no mismatch.
- Fixed by Astra: `--trunc` bootstrapped with the critic value from before the last step and could bootstrap an Echo that died on that step (`tests/test_ppo_fixes.py`). `opt` had trunc off and stalled too, so not the cause.
- Note: training runs at hz 10, yardstick at hz 20. Sampled kill at hz 10 did not rise either, so not the cause of no-learning.

### H3. Learning signal too weak / misattributed: CONFIRMED (misattributed), fix in test
`scripts/diag_credit.py` (CPU, 16 worlds x 768 steps, sampled BC, hz 10): 131 rounds, 33 kills (25%), 74 escapes (56%), 511 Echo deaths (3.9/round), 13335 decisions of which 5800 replans (43%). Kill credit (direct, no critic) reaches 906 decisions = 7%. At kill steps 95 of 198 Echo slots are already dead.

`scripts/diag_features.py`: when chase is offered, P(chase) is BC .650, all90 .575, opt90 .542, small149 .625. **PPO pushes chase down**, the one move that kills. That matches the slower ttk in the greedy test.

Cause (design, both reward modes): GAE ends an Echo's return at its death (`ppo.py` Traj term = `done | echo_death`) and `reward_credit` zeroes dead Echoes (`r * al`). An Echo that chases, deals damage and dies before a mate lands the kill gets -.03 and no kill; an Echo that hangs back and is alive at the kill gets the team half of it. Half the slots are dead at kill time, so the learner sees "chasing loses the kill reward". Team reward (`opt`, credit off) has the same cut through the GAE term, which is why `opt` drifted off chase too.

Fix: `Cfg.dead_credit` (`--cfg-flags dead_credit`). GAE term = round end only; dead Echoes keep the kill share they earned by damage (`E x share`, round-cumulative `dealt_e`) plus the team half, and the team half of an escape; own death penalty unchanged. Tests: `tests/test_dead_credit.py` (3), old PPO tests unchanged (23 pass).

### H4. Inputs carry no usable signal: RULED OUT for BC's level
`zero_finite_x` flips the argmax on 22% of decisions, `shuffle_S` 16%, `zero_commit` 23%: the net uses its inputs. `zero_ext` has 0 effect (BC was trained without the obs_ext block; weights there are zero, PPO can learn them). 51 actor inputs have zero variance on these rollouts (unused kinds like ambush/shadow/follow/watch/climb/freeze never offered, plus fixed "missing_" flags). Dead inputs, not a cause.

## Results with the fix (runs/dc/all: fix5/all + dead_credit, 100 iters)
- Training (sampled, hz 10): kill .231 (it 0-9) -> .244-.255 from it 20 on; old fix5/all .23 -> .19. Return/round .19 -> .24. Critic EV .69-.70 (old .51). Entropy 1.48 -> 1.45.
- Greedy hz 20 yardstick vs start (1000 paired rounds): it 50 +1.1 pts (CI -0.4..+2.7), it 99 -0.3 (CI -1.9..+1.3). The significant ttk slowdown of fix5 (+1.4/+1.8 s) is gone (+0.2/+0.3 s, n.s.).
- So dead_credit stops the damage, but no greedy hz20 gain yet.

## Advantage by kind (`scripts/diag_advkind.py`, BC rollouts, 3 x 128 worlds x 604 steps, no dead_credit)
When chase is offered, chase minus other:
- credit reward: adv +.003 (se .002), MC return +.009 (se .004);
- team reward: adv **-.006 (se .002)**, MC -.002 (se .004). The team reward pushes chase down, as `opt` did.
- One decision's effect on the return is ~.01 against a return sd ~.3: each choice matters little because chase is offered again half a second later.

## Gradient signal-to-noise (`scripts/diag_gradsnr.py`, 8 batches of 512 x 128, BC)
Mean pairwise cosine .32, SNR .52 per batch (2 batches for SNR 1). Noisy but the direction is real; not the blocker.

## Open: train/test mismatch
Training: hz 10, random maps, sampled kill ~.25. Yardstick: hz 20, 8 fixed maps, greedy kill .136.
Greedy at hz 10 (1000 paired rounds vs start, `runs/dc/cmp_h10_*.txt`):
- dc99 (dead_credit): kill +0.5 pts (CI -1.5..+2.5), ttk -0.01 s, deaths -.05. No harm, no gain.
- all90 (no dead_credit): kill -1.4 (CI -3.4..+0.6), ttk +1.24 s (CI +.47..+2.0, significant).
The hz mismatch is not the cause. The sampled-kill rise in dc training is the policy getting more decisive (lower entropy), not better greedy choices.

## Next levers (signal problem)
One decision moves the return ~.01 against sd ~.3, because decisions come every 0.5 s and chase is re-offered at once.
1. Omniscient control test (`runs/dc/omni.sh`): does chase-when-offered still equal BC when every Echo sees the player? If the ceiling rises a lot, perception (not choice) caps kills.
2. Drop replan re-decisions from the loss (43% of decisions), or decide less often.
3. Longer dead_credit run with lower/no KL floor.

## Omniscient control (`runs/dc/omni.txt`, 500 paired rounds, `omniscient` flag, otherwise yardstick worlds)
- BC .048 (vs .14 in the normal world, CI -.12..-.06); chase-when-offered .034 (chase offered on 100% of decisions).
- Full sight does not raise the ceiling, it lowers it: Echoes that always see the player chase at once, one by one, and die. Kills need timing (when to commit), not more sight. That timing is a real choice PPO could learn, but in the normal world chase is offered only on a sighting, so the timing choice rarely comes up.

## Run ev (queued after dc2): levers 1-3 together
- `Cfg.replan_every` (new, default 40 = bit-identical): periodic re-decide interval of a running non-strike action. Training at 120 (6 s); event triggers (new sighting, damage) unchanged. Fewer, more consequential decisions.
- 1024 worlds per batch (was 512).
- Curriculum: stage A = 100 iters with `small_share=0.5` (half the maps are small walled arenas), stage B = 150 iters full maps. Both resume from dc2.
- Yardstick at replan 40 (as the mod runs now) and 120 (vs the start re-measured at 120, `runs/ev/start_r120.json`). If 120 wins, the Java HuntBrain replan interval must change too.

## dc2 result (300 iters total, kl .05 const)
- Training sampled kill .231 -> .273 (per-10-iter means), steady rise, no collapse.
- Greedy hz20 yardstick vs start: it 199 +1.1 pts (CI -0.7..+2.9), it 299 +0.1 (CI -1.7..+1.9). No ttk or death change.
- Reading: the sampled policy converges toward what the greedy start already does (entropy 1.48 -> 1.43); the greedy policy itself does not get better. PPO is sharpening, not discovering.
- Where real gains could come from: BC's movement choices (move/q/w/r, 79% of decisions) score the same as random. Better search movement = more sightings = chase offered more often. That credit is long-delayed (move now, sighting later, kill later). Candidate after ev: a small per-pack new-sighting reward (dense signal on the path to a kill).

## ev results (512 worlds: 1024/768 ran out of GPU memory)
- Start at replan 120 vs 40: kill -2.0 pts (CI -3.9..-0.1), deaths +.09, escapes +2.9 pts. Slower replanning hurts the untrained policy.
- Stage A (small arenas, r120, 100 it): r40 +0.2 (CI -1.4..+1.8); r120 vs start_r120 -0.2. Draw.
- Stage B (full maps, r120, 150 it): **r40 +1.7 pts (CI -0.1..+3.4)**, best so far, borderline; deaths -.06. r120 vs start_r120: kill -0.2, deaths -0.12 (CI -.20..-.04, fewer deaths).
- Trained at 6 s, played at 2 s works best: the policy learned weightier choices and the mod keeps its 2 s cadence (no Java change). Confirmation on fresh seeds queued (`runs/confirm/`).

## Confirmation of stage B (fresh seeds, `runs/confirm/`)
3000 paired rounds, seed 910000, greedy hz 20, replan 40: B kill .166 vs start .151, **+1.53 pts (CI +0.37..+2.70)**, deaths -.063 (CI -.115..-.012), hits +.60. First significant greedy gain. Installed in the mod jar (`build/evB.json`).

## Run sb (queued): sight bonus on top of B
`Cfg.sight_bonus=0.01` (reward per Echo for a fresh direct sighting after >= 400 ticks unseen), replan_every=120, resume `runs/ev/B.ck`, 512 worlds, 200 iters. `--accum 2` (2x512 per update) ran out of GPU memory at the trajectory transfer, so dropped. Evaluated vs start and vs B at r40.
- **sb result (vs B, 1000 paired rounds, r40):** it 100 kill +0.3 pts (CI -1.4..+2.0), it 200 -0.9 (CI -2.6..+0.8); ttk +0.7/+0.8 s (n.s.). vs start: +2.0 (CI +0.2..+3.8) at it 100, +0.8 at it 200, i.e. B's level. **Draw: the sight bonus adds nothing.** Dropped.

## bl: B trained 200 more iters, nothing changed (control)
vs B: it 100 kill -0.2 (CI -2.0..+1.6), it 200 +0.3 (CI -1.5..+2.2). vs start +1.5 / +2.0. **Plateau: more iterations alone add nothing at kl .05.** Next single changes: decide even less often in training (`runs/r240`, replan 240), then a weaker BC anchor (kl .01).

## r240: train at a 12 s re-decide interval (resume B, 200 iters)
vs B: it 100 kill -0.4 (CI -2.1..+1.3), it 200 -0.3 (CI -2.0..+1.4); deaths +.06 (n.s.). **Draw.** 6 s was the useful step; slower adds nothing.
Next: kl .01 (running), then a longer discount horizon (`--gamma-tick .999`, ~50 s instead of ~17 s) for the delayed team payoff (`runs/g999`).

## kl01: weaker BC anchor (kl .01, resume B, replan 120, 200 iters)
kl_bc drifts to ~.28 (vs ~.08 at kl .05): the policy moves well away from BC.
- vs B: it 100 kill +1.3 (CI -0.4..+3.1); it 200 **+1.7 (CI -0.2..+3.6)**, deaths -.13 (CI -.23..-.03), ttk +1.25 s (CI +.51..+2.0, slower).
- vs start: it 100 +3.0 (CI +1.3..+4.8); it 200 **+3.4 (CI +1.4..+5.4)**, deaths -.19 (CI -.29..-.09).
Best so far: more kills, fewer deaths, but slower kills (a more careful pack). Confirmation on 3000 fresh rounds (seed 910000) queued in `runs/confirm2/`.
- **kl01 confirmed (3000 paired rounds, seed 910000):** kill **.194** vs B .166 vs start .151. vs B **+2.8 pts (CI +1.6..+3.9)**, deaths -.18 (CI -.23..-.12), ttk +0.74 s (CI +.30..+1.19). vs start **+4.3 (CI +3.1..+5.5)**, deaths -.24, hits +1.2. New best, installed in the mod jar (`build/kl01.json`). The BC anchor at .05 was holding the policy back once the credit fix was in.

## g999: longer discount horizon (gamma .999 per tick, ~50 s) from stage B, kl .05

200 iterations resumed from B. Paired 1000-round yardstick, seed 900000:

| Iteration | vs start (kill pts, 95% range) | vs B | ttk vs B |
|---|---|---|---|
| 649 | +1.7 (-0.1..+3.6) | +0.0 (-1.8..+1.9) | +0.4 s |
| 749 | +3.2 (+1.4..+5.0) | +1.5 (-0.2..+3.3) | +1.1 s (significant) |

About the same as the looser anchor at the same point (kl01 it 200: +3.4 vs start, +1.7 vs B), so not a new best. Same pattern as kl01: more kills, slower kills, fewer deaths. Next: gamma .999 on top of kl01 (kl .01), after kl01b.

## kl01b: looser anchor, 200 more iterations (kl .01, resumed from kl01)

Paired 1000-round yardstick, seed 900000:

| Iteration | vs start | vs kl01 | ttk vs kl01 | deaths vs start |
|---|---|---|---|---|
| 849 | +4.0 (+2.0..+6.0) | +0.6 (-1.2..+2.3) | -0.5 s | -0.14 (significant) |
| 949 | +4.6 (+2.6..+6.6) | +1.2 (-0.5..+2.9) | -0.4 s | -0.12 (significant) |

Still rising, and kills got a little faster again, but not yet significant against kl01. Queued a 3000-round confirmation (seed 910000) after kg999 (gamma .999 on the kl01 base).

## kg999: gamma .999 on the kl01 base (kl .01), 200 iterations

| Iteration | vs start | vs kl01 | deaths vs kl01 |
|---|---|---|---|
| 849 | +4.5 (+2.5..+6.5) | +1.1 (-0.6..+2.8) | -0.04 |
| 949 | +4.5 (+2.6..+6.4) | +1.1 (-0.6..+2.8) | +0.10 (significant, worse) |

Same kill gain as kl01b (plain continuation, +1.2) and more Echo deaths at the end, so the longer horizon adds nothing on top of the looser anchor. Dropped. kl01b's 3000-round confirmation runs next.

### kl01b confirmation (3000 rounds, seed 910000)

Kill .202 vs kl01 .194: +0.8 (-0.3..+1.8), not significant. Hits +0.6 (significant), deaths and ttk unchanged. vs start: +5.1 (+3.9..+6.3). More iterations at kl .01 plateau too; kl01 stays in the mod. Next single change: an even looser anchor, kl .003, resumed from kl01.

## kl003: anchor .003, resumed from kl01, 200 iterations

| Iteration | vs start | vs kl01 | deaths vs kl01 | ttk vs kl01 |
|---|---|---|---|---|
| 849 | +4.9 (+3.0..+6.8) | +1.5 (-0.3..+3.2) | -0.08 | +0.4 s |
| 949 | +6.3 (+4.5..+8.1) | **+2.9 (+1.1..+4.7)** | **-0.18 (significant)** | -0.3 s |

First run since kl01 to beat it on the 1000-round yardstick, with fewer deaths and no slowdown. 3000-round confirmation (seed 910000) running.
