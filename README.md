# Learned-cost planning

A GOAP (goal-oriented action planning) agent whose action costs are learned online instead of tuned by hand. A pack of predators ("Echoes") hunts a simulated player in a headless voxel arena. The player is a planning agent too, and learns from its own outcomes. Tactics are never scripted: every behaviour comes out of the learned costs. The same code also compiles into a Minecraft 1.21.1 Fabric mod, where the Echoes hunt real players.

<p align="center"><img src="docs/figures/fig4_replay.gif" width="860"></p>
<sub>A recorded Arena round from the `lcp15` final model (showcase seed 4242), seen from above: the Echo pack hunting the simulated player.</sub>

<p align="center"><img src="docs/figures/fig9_terrain.png" width="560"></p>
<sub>The terrain of one recorded round (a 160 × 160 arena), shaded by biome and height, with water depth and tree canopies. The white line is the player's path, red lines are Echo paths (each dot is where it ended), and the purple square is the nest.</sub>

<p align="center"><img src="docs/figures/fig9_slice.png" width="860"></p>
<sub>A cross-section through the middle of the same arena: grass, dirt and stone, ponds, trees, and the caves under the surface.</sub>

## What it does

- **Plans with a search, not a policy.** Each Echo runs best-first GOAP over a set of actions (17 for the hunter, including throwing rocks, breaking blocks, pillaring up and feinting), with beam widths 8, 3 and 2. The search is resumable across ticks, so a long plan is spread over several frames.
- **Learns what each action costs.** A cost is the estimated chance that an action works in the current situation. It comes from two models, an online one and an offline one, described below.
- **Stays inside a budget.** Planning aims for 8 ms, and the whole pack shares a 10 ms per-tick budget.
- **Learns on both sides.** The simulated player uses the same agent base, the same learned-cost machinery and the same training loop.
- **Keeps cooperation unscripted.** Echoes decide what to say, to whom and when as GOAP actions, with a learned cost per message. The Arena also has scripted help calls, alliances and siege; they are switched off on purpose, because a scripted pack tactic would contradict the premise that behaviour comes from learned cost.
- **Learns what packmates are worth.** Each action's features include whether the player can see a packmate, how soon a packmate plans to strike and how close the action's spot is to a packmate's target. There is no hand-set bonus for striking together or penalty for crowding: the learners find what those are worth.
- **Learns what losses mean.** Echo deaths against a player, counted per side (front, side, behind), are a feature of every action, next to the allies at hand and how far the player has intruded. A charge from a side that has cost the pack before isn't penalised by a fixed formula; the learners decide how much it matters.

```mermaid
flowchart LR
    W[World view] --> F[Features]
    F --> A[Online learner per action<br/>MOA, ARF optional]
    F --> C[CatBoost base<br/>offline, all 17 actions in one pass]
    C --> R[Bayesian logistic residual<br/>learned in play]
    A --> K[Action cost]
    R --> K
    K --> P[Best-first GOAP search<br/>beam 8,3,2, resumable]
    P --> X[Act]
    X --> O[Outcome: success / failure]
    O -->|journal row| A
    O -->|journal row| R
    O -->|retrain per generation| C
```

<details>
<summary>How the cost is learned</summary>

Every action has an online learner (MOA). By default it prices an action by its own success rate, (wins + 1) / (tries + 2), which starts at 50 % and sharpens with evidence. The adaptive random forest (ARF) is still in the code but off (`-Dmoa.arf=true` turns it on), because it costs about 0.75 ms a row in the tick and adds nothing to the hunter while CatBoost advises. On top of that sits an offline CatBoost base model. CatBoost scores all 13 actions in a single pass, which matters for the time budget. A Bayesian logistic residual layer (`HuntAdvice`) corrects the CatBoost estimate during play, so a world can drift away from the offline model without retraining.

The training data is a journal of rows, each holding the features at decision time, the action taken and a success or failure label. Only success and failure outcomes teach the models. The Echo hunter and the Arena player share one base class (`AgentBrain`) that owns the journal row format and the outcome settling, so both sides learn through the same path.

Spawn layouts are varied so that the pack learns when another Echo's call is worth trusting from many distances. Layouts are re-placed every round: a ring, groups (2-3 clusters), scatter (at least 24 blocks apart), or mixed (one chosen at random per round).

</details>

## How it was tested

The Arena is a simplified headless voxel simulation. Rounds run on parallel worlds, and each round pits the pack against the simulated player. Kill percentage is the share of rounds in which the pack kills the player. Deaths per kill counts Echo deaths against kills, so it measures what the pack pays for a kill.

Training runs through `tools/train/train-loop.ps1`. Each generation:

1. plays N Arena rounds on parallel worlds and writes journals;
2. retrains CatBoost on all journals so far, with recency weighting (half-life of 3 generations);
3. scores the new model on held-out worlds and applies a gate: a new model ships only if its held-out log loss beats both the constant baseline and the previous model. Otherwise the previous model stays.

The player model is trained and gated the same way. The loop supports growing rounds per generation, a plateau stop (stop after N generations with no gate pass and no kill gain), and one recorded showcase replay per generation.

The held-out gate is the main safeguard here. Kill percentage is noisy and the opponent keeps changing, so a model has to win on log loss against data it never trained on before it replaces anything.

## Results

### 15 generations from scratch (`lcp15`)

Run `lcp15` starts from nothing: no CatBoost model, no player model and empty journals. It trains 15 generations of 192 rounds each (2 variants × 8 seeds × 12 rounds) against the learning player, at a recency half-life of 3 generations. Generation 0 runs on the online learners alone. From generation 1 on, each generation plays with the models that passed the gate the generation before.

**Live replays:** every generation's showcase rounds on the same three seeds, playable in the browser: [replay index](https://raw.githack.com/Draita/learned-cost-planning/main/docs/replays/index.html) ([table on GitHub](docs/replays/README.md)).

**Every generation at once.** Showcase seed 4242 played by each generation's models side by side, from gen 0 to the final model. Blue is the player, orange the Echoes. Each panel freezes on its outcome.

<p align="center"><img src="docs/figures/fig4b_generations_4242.gif" width="860"></p>

| Gen | Kill % | Loot % | Escape % | Hunter AUC | Hunter gate | Player AUC | Player gate | Hunter action gain | Player action gain |
|---:|---:|---:|---:|---:|---|---:|---|---:|---:|
| 0 | 23.4 | 52.1 | 33.3 | .790 | pass | .731 | pass | -.004 | .142 |
| 1 | 43.2 | 24.5 | 12.5 | .751 | pass | .768 | pass | .005 | .160 |
| 2 | 29.2 | 38.5 | 22.9 | .781 | kept | .769 | pass | -.002 | .158 |
| 3 | 33.3 | 38.0 | 24.0 | .771 | pass | .780 | kept | .003 | .156 |
| 4 | 30.7 | 34.9 | 21.9 | .798 | pass | .773 | pass | -.003 | .159 |
| 5 | 37.5 | 33.9 | 15.1 | .745 | kept | .763 | pass | .002 | .139 |
| 6 | 42.7 | 27.6 | 8.3 | .798 | kept | .766 | kept | .001 | .150 |
| 7 | 36.5 | 30.7 | 14.6 | .777 | pass | .778 | pass | .007 | .163 |
| 8 | 35.4 | 35.9 | 25.0 | .795 | pass | .780 | kept | .002 | .149 |
| 9 | 34.4 | 26.6 | 10.4 | .847 | pass | .775 | kept | .008 | .161 |
| 10 | 42.2 | 31.8 | 15.6 | .854 | kept | .766 | kept | .002 | .141 |
| 11 | 34.9 | 40.1 | 21.9 | .791 | kept | .770 | kept | .002 | .153 |
| 12 | 38.5 | 30.2 | 16.7 | .829 | kept | .781 | pass | .003 | .147 |
| 13 | 47.4 | 27.6 | 14.6 | .768 | kept | .770 | kept | .001 | .113 |
| 14 | 35.9 | 38.0 | 24.5 | .774 | pass | .770 | kept | .002 | .151 |

"pass" means the new model beat the constant baseline and the previous model on held-out worlds and played the next generation; "kept" means the previous model stayed. Kill % averages 32 over generations 0-4, 37 over 5-9 and 40 over 10-14, while the player also improves. The hunter model was frozen from generation 10 to 13 (`model-09` kept four times), yet the kill rate kept rising to 47 % at generation 13. That gain comes from the online journals, which learn every round on top of a fixed offline model, and from answering the player model that passed at generation 12. The hunter's action gain stays near zero for the whole run (see the action ablation below). [docs/hunt-feature-audit.md](docs/hunt-feature-audit.md) traces why and lists the fixes.

**Same world, every generation.** Each generation's models also play one round on three fixed showcase seeds (4242, 4243, 4244). These rounds never feed training or the gate, so they show how play on one map changes as the models change.

![Same-seed showcase grid](docs/figures/fig12_showcase_grid.png)
<sub>Top-down tracks on the three showcase maps for every third generation and the final model. Blue is the player, orange the Echoes, and the X marks where the round ended. Early rounds are long chases across open ground. By generation 9-12 the pack closes in near the player's start, while the player more often holds out to the time limit or escapes.</sub>

![Showcase outcome per generation](docs/figures/fig13_showcase_outcomes.png)
<sub>Round length and outcome of every showcase round. One round per seed is noisy. Use it to look at how play changes, not to score it.</sub>

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4242 | dead 1652 | dead 730 | dead 1074 | dead 826 | dead 960 | dead 1952 | dead 1768 | dead 1434 | dead 1846 | dead 530 | dead 998 | dead 634 | dead 574 | dead 726 | dead 486 | dead 2290 |
| 4243 | dead 610 | timeout | dead 488 | dead 1306 | timeout | dead 734 | dead 1264 | dead 828 | dead 1080 | dead 552 | dead 722 | dead 458 | escaped 2142 | dead 520 | dead 730 | timeout |
| 4244 | dead 2492 | dead 870 | dead 1192 | dead 1256 | dead 768 | escaped 2232 | dead 906 | dead 680 | dead 1070 | timeout | escaped 2278 | dead 1274 | timeout | dead 1102 | timeout | dead 1220 |

<sub>Outcome and ticks to the end of the round (timeout = 3000 ticks).</sub>

![Player outcomes per generation](docs/figures/fig11_player_outcomes.png)
<sub>`lcp15`: loot, escape and kill per generation.</sub>

![Kill percentage per round, per generation](docs/figures/fig1_learning_curve.png)
<sub>Kill rate per round index within each generation. Generation 0 sits lowest, at about 20 %. Late generations start at 53-60 % and fall during the generation as the player's online learner adapts.</sub>

![Generation comparison](docs/figures/fig2_gen_comparison.png)
<sub>Kill %, Echo deaths per round and Echo deaths per kill per generation.</sub>

![Hunter held-out log loss and AUC against baselines](docs/figures/fig3_catboost_heldout.png)
<sub>Hunter model on held-out worlds against the constant baseline and the previous model.</sub>

![Action-column ablation](docs/figures/fig10_action_ablation.png)
<sub>Removing the action columns drops the player model's held-out AUC by about .15. The hunter model's barely moves (gain about .00-.01).</sub>

### Cross-generation matches

Each pairing below plays the same 192 rounds (2 variants x 8 seeds x 12 rounds) plus the three showcase seeds. Only the CatBoost models differ: every arm starts with empty journals, so the online learners begin from scratch. "Gen 0" means no model (online learner only), "gen 1" means the models gen 1 played with (hunter `model-00`, player `player-model-00`), and "final" means hunter `model-14` and player `player-model-12`. With 192 rounds the standard error on kill % is about 3.5 points.

| Arm | Hunter | Player | Kill % | Loot % | Escape % | Showcase 4242 / 4243 / 4244 |
|---|---|---|---:|---:|---:|---|
| D | gen 0 | gen 0 | 35.9 | 34.4 | 17.2 | dead / escaped / escaped |
| A | gen 1 | gen 1 | 38.0 | 34.4 | 20.3 | dead / dead / dead |
| B | gen 1 | final | 34.9 | 29.7 | 10.4 | dead / dead / dead |
| C | final | final | 34.4 | 35.9 | 14.6 | dead / dead / timeout |
| E | final | gen 0 | 34.9 | 37.5 | 19.8 | dead / dead / timeout |
| F | gen 0 | final | 31.2 | 35.9 | 18.2 | dead / dead / dead |

Over 192 rounds, neither final model clearly beats its gen-0 opponent. The final hunter kills the gen-0 player 34.9 % of the time, against 35.9 % for the gen-0 hunter (arm E vs D). The final player is killed by the gen-0 hunter 31.2 % of the time, against 35.9 % for the gen-0 player (arm F vs D), which is about 1.3 standard errors. Against the gen-1 hunter the final player escapes half as often as the gen-1 player (10.4 vs 20.3 %). On the three showcase seeds the final hunter looks stronger: 2 kills and a timeout where the gen-0 hunter got 1 kill and 2 escapes. Kill rates barely move across arms (31-38 %), so within one campaign the CatBoost models change the outcome less than the online learners do. [docs/player-audit.md](docs/player-audit.md) lists the player problems behind this. They are being fixed before the next run.

### Spawn layouts

![Spawn layouts](docs/figures/fig8_spawn_layouts.png)

### 20 generations on hunt schema v6 (`lcp20v6`)

Run `lcp20v6` uses hunt schema v6: features per action, alternatives journalled, an action-advantage label and a stronger player. It runs 20 generations from scratch: 8 seeds × 12 rounds per generation, 16 threads, plateau at 3 stale generations.

- **The model now tells actions apart.** The action-ablation gain is .145-.229 per generation, against about .002 in `lcp15`. Held-out AUC stays flat at .73-.80.
- **The gate passed every generation, but mostly because of data shift.** On each new generation's data, the previous model's log loss is about .61-.66 and the new model's about .47-.56. Passing the gate means "fits the newest data better", not "plays better".
- **Kill rate per generation:** 72.4 % at gen 0, then flat between 45 and 61 %. In order: 72.4, 53.1, 52.6, 50.5, 55.2, 56.2, 55.2, 51.6, 45.8, 46.9, 55.7, 59.4, 45.3, 53.1, 60.9, 54.7, 59.9, 50.5, 52.1, 59.9. The player also learns, so this is a mixed signal.
- **Player loot:** 22.4 % at gen 0, 38 % at gen 1, then 29-45 %.
- **Speed:** from generation 19 on, journal rows are buffered per open file instead of opening the file per row, and CatBoost fits on the GPU. One generation went from about 19 min (play 427 s, train 653 s) to about 5 min (play 176 s, train 130 s).
- **Inactive MAPPO code:** generations 17-19 compiled with the MAPPO baseline code present but switched off. Behaviour should be unchanged.

**Strict frozen-player test (architecture).** The player keeps the final player model, with no online learning, no exploration and ε = 0. All arms play the same 192 rounds, and `-Decho.factorRange` sets how far the model may scale an action's cost. "Trained" means the final hunter model plus the last generation's journals. Ranges are 95 % bootstrap intervals.

| Arm | Hunter | Cost-factor clamp | Player | Kill % | Escape % |
|---|---|---|---|---:|---:|
| S0 | gen 0 | .5-1.5 | final | 62.5 | 24.5 |
| S1 | trained | off (1, 1) | final | 63.5 | 20.8 |
| S2 | trained | .5-1.5 | final | 70.3 | 17.2 |
| S3 | trained | .25-4 | final | 72.4 | 17.7 |
| S4 | gen 0 | .5-1.5 | gen 0 | 64.1 | 21.4 |
| S5 | trained | .5-1.5 | gen 0 | 67.2 | 22.9 |

- **The model's influence helps a little, not significantly:** S2 − S1 is +6.8 kill points [−2.6, +15.6].
- **Trained against untrained:** S2 − S0 is +7.8 [−1.6, +17.2].
- **Widening the clamp adds little:** S3 − S2 is +2.1 [−6.8, +10.9]. The clamp is not the main bottleneck.
- **Against the gen-0 player:** S5 − S4 is +3.1 [−6.8, +12.5].

No difference reaches significance at 192 rounds. Telling a 5-point effect apart needs about 4× the rounds.

An earlier, looser frozen test on `lcp15` kept the player's model fixed but left it learning online (ε .15). There, the final model plus journals beat the model alone by +10.4 kill points [+0.5, +19.8], and the journals alone did not help (−4.2). The hunter's gains therefore come from the model and the online journals together, not from either alone.

## Deep RL hunter: why PPO would not learn, and what fixed it

Next to the learned-cost planner, the hunter also has a neural policy trained with PPO (multi-agent, one shared network per Echo, centralised critic). The network starts from behaviour cloning and is then trained by reinforcement learning in a GPU simulator. The trained weights run in Java inside the mod, with the same inputs and action list. The simulator and trainer are in [`jax_arena/`](jax_arena/). This section is a summary of a debugging log: [`docs/ppo-no-learning-audit.md`](docs/ppo-no-learning-audit.md).

### Setup

| | |
|---|---|
| Simulator | The Arena ported to JAX: 512 worlds stepped in parallel on one GPU, 128 steps per batch, about 10M game steps per 150 training iterations |
| Policy | MLP over the Echo's situation and its offered actions (move, chase, attack, flank, hold, signal, throw, break, ...). Starts from behaviour cloning |
| Reward | Kill (worth more when fast), damage dealt, small death and time costs, escape penalty. Split per Echo by damage share plus a team part |
| Test | The greedy policy on 1000 rounds over 8 fixed maps at the mod's 20 Hz. The same worlds and random draws for both arms (paired), so each comparison has a bootstrap 95% range |

The training curve is not the test. Sampled kill rate during training can rise just because the policy becomes more decisive. Every claim below comes from the paired greedy test.

### Symptom

After the first PPO runs, the training kill rate rose while the paired test stayed flat (+0.5 kill points, range -1.2..+2.2). Some runs got worse: Echoes were about 1.5 s slower to kill, a significant change. PPO was running and stable, but the hunter was not getting better.

### Diagnosis

Each hypothesis got its own experiment.

| Hypothesis | Experiment | Verdict |
|---|---|---|
| The scripted executor caps kills, so the network has no control | Replay the test worlds with actions overridden. Random actions: 0 kills (vs .14) | **Ruled out.** The network decides whether kills happen |
| Bug in the PPO maths | Trace obs → logits → sampling → reward → GAE → loss, plus unit tests | No bug in the update itself (one bootstrap edge case fixed) |
| The inputs carry no signal | Zero or shuffle input groups and count changed decisions | **Ruled out.** 16-23% of decisions flip |
| The policy has room to improve | "Chase whenever chase is offered, random otherwise" | **Equals the trained policy** (.140 vs .136, 1000 rounds). All its kills come from one choice, and the other 79% of decisions are worth no more than random |
| More sight means more kills | Give every Echo full sight of the player | **Kills drop** (.048 vs .14). Echoes chase one by one and die. Timing matters, not perception |
| The learning signal is misattributed | Credit analysis on rollouts: who is alive and who is credited at each kill | **Confirmed.** Half the Echo slots are already dead at kill time |

The last row was the real problem. The return of an Echo ended at its death. An Echo that chased, did damage and died before a packmate landed the kill got only the death cost. An Echo that hung back got a share of the kill. The learner was taught that chasing loses reward, and PPO pushed chase down from 65% to 54-58% when offered, the one move that kills. Nothing crashed. It just quietly did not improve.

A second finding: one decision moves the return by about 0.01 against a spread of about 0.3, because Echoes decide every 2 s and chase is offered again half a second later. Each choice is almost free, so the gradient has little to work with.

### Fixes

1. **Dead credit.** An Echo's return now runs to the end of the round. Dead Echoes keep the kill share they earned by damage, plus the team part. This removed the 1.5 s slowdown.
2. **Fewer, weightier decisions in training.** During training, a running action is re-decided every 6 s instead of every 2 s. New sightings and damage still trigger a decision at once. In the mod the policy still decides every 2 s.
3. **Curriculum.** A short stage on small walled arenas, then full maps.
4. **A looser anchor.** PPO is pulled toward the behaviour-cloned start by a KL penalty. Once the credit was right, that pull (weight .05) held the policy back. At .01 the policy moves about 3x further from the start and finds better play. Loosening it again to .003, from the .01 policy, gave a second step.

### Results

Kill rate of the greedy policy against the behaviour-cloned start, paired test at 20 Hz:

| Run | Training change | Kill points vs start (95% range) | Verdict |
|---|---|---|---|
| Plain PPO | | +0.5 (-1.2..+2.2), 1.5 s slower to kill | No gain |
| Dead credit, 300 iterations | fix 1 | +0.1 (-1.7..+1.9) | Draw, slowdown gone |
| Stage A: small arenas | fixes 1-3 | +0.2 (-1.4..+1.8) | Draw |
| **Stage B: full maps** | fixes 1-3 | +1.7 (-0.1..+3.4) | Borderline |
| **Stage B, fresh seeds (3000 rounds)** | | **+1.5 (+0.4..+2.7)**, Echo deaths -0.06 per round | **Significant** |
| Looser anchor, from stage B | fixes 1-4 | +3.4 (+1.4..+5.4) | Better than B? |
| **Looser anchor, fresh seeds (3000 rounds)** | | **+4.3 (+3.1..+5.5)**, Echo deaths -0.24 per round. Against stage B: +2.8 (+1.6..+3.9) | **Significant** |
| Anchor .003, from the looser anchor | fixes 1-4 | +6.3 (+4.5..+8.1). Against the looser anchor: +2.9 (+1.1..+4.7) | Better |
| **Anchor .003, fresh seeds (3000 rounds)** | | **+5.7 (+4.5..+6.8)**, Echo deaths -0.36 per round. Against the looser anchor: +1.3 (+0.3..+2.4), deaths -0.12 | **Significant** |

The anchor-.003 policy kills in 20.7% of rounds, against 19.4% for the .01 anchor, 16.6% for stage B and 15.1% for the start: about 37% more kills than the start, while losing over a third of an Echo less per round. Its kills come about 1 s later than the start's on average: a more careful pack. It is the policy shipped in the mod.

What did not help, each tested against stage B:

- A reward for a fresh sighting of the player: +0.3 / -0.9 points, a draw.
- 200 more iterations with nothing changed: -0.2 / +0.3, a draw. More training alone has plateaued.
- Playing (not just training) at the 6 s rhythm: -2.0 points for the start policy. The slow rhythm helps learning, not play.
- Training at a 12 s rhythm instead of 6 s: -0.3, a draw. 6 s was the useful step.

Tested against the .01 anchor:

- 200 more iterations at .01: +0.8 (-0.3..+1.8) on 3000 rounds, a draw.
- A longer discount horizon (about 50 s instead of 17 s): +1.5 against stage B, and +1.1 on top of the .01 anchor, with more Echo deaths. No gain over the anchor alone.

### What this shows

- A rising training curve is not evidence. Only the paired test against fixed worlds separated real gains from sharper sampling.
- In team RL, credit that ends at death punishes the agents doing the risky work. The fix was in how returns are cut, not in the reward weights.
- The remaining gains need timing and teamwork: wait for packmates, then commit together. Those pay off late and only jointly, which is the hard case for policy gradients. The looser anchor was the biggest single gain: the cloned start had become a ceiling. Loosening it twice gave both confirmed steps since stage B. A longer discount horizon, aimed at the delayed signal directly, did not add anything.

## Design notes

- **Labels.** Hunter actions are labelled by their own outcome: the step worked or it failed. Player decisions are labelled by a short-horizon return against a per-world value estimate, because the raw round outcome mostly encodes who won the round. Trained on raw outcomes, the player model scores below a constant guess on held-out worlds (AUC .483).
- **Resumable search.** A search that runs over several ticks keeps the forecasts it started from, so a replan in between can't invalidate a half-finished search.
- **Planning clock.** The 8 ms target covers the whole decision step: setup, model scoring and search. Measuring only the search hides most of the overruns.
- **Beliefs age from the moment they're formed.** A last sighting or a heard sound keeps the tick it came from, so waiting on a stale lead runs out instead of being renewed on every replan.
- **Waiting has a price.** A passive step (wait, hold, watch) that ends with the player neither in range nor seen is labelled a failure, and standing with no plan while there is a lead is scored as a wait. Otherwise idling never enters the training data and costs nothing.
- **A strike needs a route.** A strike whose path search finds no step closer to the player counts as a failed strike.
- **One body model.** The Arena body uses the mod entity's hitbox: it shrinks to 1.4 blocks when crawling, and it reports failure for as long as it stays stuck, so a blocked route gets dropped and learned from. Spawn cells are centred and need headroom and a path out.
- **Every spawn has a way out.** The simulated player's spawn needs the same free body and path to its goal as an Echo's, and redraws otherwise. A standable pocket under a canopy used to freeze it for a whole round.
- **Water carries a route.** Nav lets a body swim at the surface (priced by its liquid danger), so a player in a pond can be reached and struck, not waited out from the bank. The player's own routes price a swim at 3x a walk, so it doesn't sit in a lake either.
- **Boxed in, dig out.** A body with nowhere to go (its head in the leaves, or under 48 reachable cells) breaks the block towards its goal, starting with its own column.
- **A failed step is dropped.** A climb that reports stuck is no longer treated as "still under way", which used to hold the stuck intent for good. Goals are tested as soon as a child node is made, so a search the clock cuts still returns the best whole plan it reached.
- **Arena workers** are daemon threads, so a world that crashes can't keep a training run alive.

## Limitations

- The Arena is a simplified voxel simulation, not Minecraft. Results there say little about how the Echoes do against real players in Minecraft.
- The shipped brain is the `lcp20v6` final: hunter CatBoost `model-19` plus the online journals of a generation-19 world.
- The kill rate is a mixed signal while the player also learns, so a flat or falling kill rate is not automatically a failure, and a rise is not automatically a win.
- The `lcp15` hunter model did not tell actions apart (action ablation gain about .001). The `lcp20v6` model does (.15-.23), but in a strict frozen-player A/B its gain (+6.8 kill points) is not yet significant at 192 rounds.
- Climbing is rarely used: the player pillars only about 1.6 times a round, so there is little to learn from.
- Echoes can spend long stretches near the player without landing a hit. Long holds remain where the scripted clan director orders an Echo to hold a spot.
- About 12 ms of plan-time tail remains from setup.
- `SiegeTest.deterministicAndSealed` fails and `HuntBrainTest.exploreTargetIsHeldAcrossReplans` is flaky under load.
- Pack talk is learned, coordinated roles are not. The Arena's scripted Coop and Siege modes (fixed roles, a fixed trust threshold for answering help) are switched off.
- Every number here comes from the Arena. In Minecraft, behaviour has only been checked by hand.

## Roadmap

- [ ] Make the hunter model action-aware: more exploration so the same situation sees different actions, and labels that score an action against the situation's baseline.
- [ ] Plateau run: train until 3 stale generations.
- [ ] Measure whether distinct pack roles (flanker, blocker, striker) emerge from the learned pack features and talk, replacing the scripted Coop and Siege modes for good.
- [ ] Remove the setup-time tail in planning.
- [ ] Loss weighting for kills.
- [ ] Player model stability across hunter generations.

## Running it

Build the mod jar (needs JDK 21):

    ./tools/release/release-echo.ps1 -BrainDir build/brain-train/<Run> -NoInstall    # bundle an existing brain and build only
    ./tools/release/release-echo.ps1 -Train                                          # train, bundle the brain, build and install the mod jar

From the repo root, in PowerShell with `$env:JAVA_HOME` pointing at a JDK 21 install:

    .\gradlew.bat test                                                                  # core unit tests + Arena tests
    .\gradlew.bat :arena:campaign --args="configs/arena/campaign.json build/arena/campaign"
    .\gradlew.bat :arena:arena    --args="configs/arena/sweep.json build/arena"         # also :arena:coevo, :arena:bigmap, :arena:big, :arena:bench
    python tools/eval/curves.py build/arena/campaign --block=10
    ./tools/train/train-loop.ps1 -Generations 6                                         # results in build/brain-train/<Run>

`-Parena.jvm="-Darena.seeds=20 -Darena.only=baseline"` passes JVM flags to the Arena tasks. Tasks run from the repo root, so config and `build/` paths are repo-relative. To rebuild the mod alone: `cd mod; .\gradlew.bat build -x test`.

In game (operator): `/echo summon`, `/echo hunt`, `/echo start`, `/echo stop`, `/echo here`, `/echo debug`, `/echo status`, `/echo reset`, `/echo mode <mode>`, `/echo dashboard`.

## Code layout

- `core/`: planner (`lastnative.goap`), learners (`lastnative.learn`), the shared agent base (`lastnative.agent`), the Echo pack agent (`lastnative.echo`), world view and navigation. Plain Java 21, no Minecraft. Unit tests in `core/src/test`.
- `arena/`: headless simulator, simulated player and experiment runners (`lastnative.arena`, `lastnative.sim`). Depends on `core`.
- `mod/`: Fabric mod with its own Loom build. Compiles `core/src/main/java`, has `/echo` commands and a dashboard on http://127.0.0.1:8766/. `mod/vendor/` holds vendored third-party sources.
- `configs/`: `arena/*.json` experiment configs, `schema/*.json` CatBoost feature schemas.
- `tools/`: `train/` (CatBoost trainer, train loop), `eval/` (aggregation, curves, comparisons), `figures/`, `release/`, plus `craftground/`, `learn/`, `replay/`, `research/`.
- `libs/`: the author's PlayerPredictor jar.
- `jax_arena/`: the JAX GPU port of the Arena and the PPO trainer for the neural hunter (see its README).
- `docs/`: `architecture.md`, the figures, and `ppo-no-learning-audit.md` (the deep-RL debugging log).

Every experiment is a config file plus one command, results go to `build/`, and figures are regenerated from results.

## License

Source First License 1.1 (the license FUTO uses for Grayjay), see `LICENSE`: free for non-commercial use, study and modification; no commercial use. The source here contains no MOA code: Gradle downloads it at build time. The built mod jar does bundle MOA (GPL-3.0), so anyone who distributes that jar does so under GPL-3.0 terms.

Dependencies:

- MOA (GPL-3.0), online learners.
- CatBoost (Apache-2.0), used for training only, from Python.
- JGOAP (MIT) and Jahmm (BSD-3-Clause) sources, vendored under `mod/vendor` with their licence files.
- Fabric API (Apache-2.0).
