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

### 15 generations from scratch (`lcp15`, latest)

Run `lcp15` starts from nothing: no CatBoost model, no player model and empty journals. It trains 15 generations of 192 rounds each (2 variants × 8 seeds × 12 rounds) against the learning player, at a recency half-life of 3 generations. Generation 0 runs on the online learners alone. From generation 1 on, each generation plays with the models that passed the gate the generation before.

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

### Verbs, escapes and hunt schema v5

Run `verbs5` continued `verbs4` for 3 generations of 64, 128 and 192 rounds, against a player that learns per decision (player schema v3). New since the earlier runs: rock throws, block breaking, pillaring and feints as actions; terrain and escape-route features (perch height, water, open and covered escape directions, the predictor's exits); stall time and rock readiness as features; per-decision trials for the player; and the player can now escape with the loot instead of the round ending at the loot.

| Generation | Rounds | Kill % | Deaths per kill | Hunter AUC | Player AUC | Player loot % | Player escape % |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 64 | 29.7 | 1.79 | .822 | .785 | 39.1 | 23.4 |
| 1 | 128 | 20.3 | 2.00 | .805 | .773 | 36.7 | 21.9 |
| 2 | 192 | 35.9 | .75 | .859 | .802 | 24.5 | 7.8 |

Every generation passed the gate for both models (better held-out log loss than the previous model). Kill % is lower than in earlier runs because the player is far stronger; it is not a like-for-like comparison.

**A/B with the player held fixed.** The `verbs4` hunter, the older `verbs3` hunter and no CatBoost model at all (online learner only) each played the same 256 rounds on unseen seeds against the same player. Kill % was 25.4, 28.5 and 30.1 (standard error about 2.8): no significant difference. The drop since the earlier runs comes from the player, mostly the armoured variant (kill % about 5-10 against it, about 50 without armour).

**Action ablation.** The trainer also fits each model without the action columns. For the player the AUC drops from about .78 to .64, so it has learned which decision helps in which situation. For the hunter it does not drop at all (gain about .001): the hunter model rates how promising a situation is, not which action to take there. Its AUC of about .8 is real but does not help the planner choose. This is the main open problem.

The sections below are earlier runs, kept for reference.

### Hunter learning curve

Run `loop30` played 2 generations of 192 rounds each. Kill percentage went from 39.1 to 43.8, and deaths per kill from .99 to .82.


### Held-out gate

Both `loop30` generations passed. Log loss on held-out worlds (lower is better):

| Generation | Model | Constant baseline | Previous model | AUC |
|---|---:|---:|---:|---:|
| 0 | **.4769** | .5118 | n/a | .688 |
| 1 | **.5002** | .5347 | .5064 | .687 |

The AUC of about .69 is modest. The model separates good from bad action choices better than a constant guess, and that is roughly all it claims.


### Player model

The simulated player learns with the same machinery. Each decision is labelled by whether its short-horizon return (discount .8 per 20-tick decision) beats a per-world value estimate of the round so far, centred per round. A longer horizon mostly measured the round's fate: at a discount of .985, 91 % of the return's variance lay between rounds and none of it was predictable from the state. The player gate scores the model out of fold on every world of the latest generation (5 world folds), with a small, strongly regularised CatBoost (depth 3, l2 100).

| Generation | Held-out log loss | Constant baseline | AUC |
|---|---:|---:|---:|
| 0 | **.674** | .696 | .59 |
| 1 | .712 | .694 | .55 |
| 2 | **.682** | .685 | .56 |

Run `player-fix-1` (3 generations of 64, 128 and 192 rounds). The model beats the constant baseline in generations 0 and 2. Generation 1, the first played under a learned player model, misses by .018: it ranks decisions (AUC .55) but its calibration loses to a constant guess.

### Hunt schema v2

Run `test3-v2` trained the hunter from scratch on hunt schema v2 over 3 generations of 64, 128 and 192 rounds. In schema v2 the hand-set packmate bonuses, the crowding penalty, the side-death charge factor and the death-count ambush and avoid goals are gone. Side deaths, allies at hand and intrusion are learner features instead.

| Generation | Rounds | Kill % | Deaths per kill | Held-out log loss | Constant baseline | Previous model | AUC | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 64 | 45.3 | 1.03 | **.5637** | .6177 | n/a | .721 | pass |
| 1 | 128 | 57.0 | .58 | **.5784** | .6444 | .6036 | .724 | pass, beats previous |
| 2 | 192 | 53.1 | .84 | **.5275** | .6369 | .5613 | .764 | pass, beats previous |

The older `loop30` hunter reached an AUC of about .69 and a kill rate of about 40-44 %. The schema v2 hunter scores higher on both, but the signal is early: 3 generations, each short, and a hunter that is still improving. Kill percentage between the two runs is also not a like-for-like comparison, since the player model differs.

### Hunter against a learning player

| Generation | Kill % | Echo deaths per round | Deaths per kill |
|---|---:|---:|---:|
| 0 | **41.4** | .34 | .81 |
| 1 | 39.8 | .23 | .59 |
| 2 | 37.0 | **.17** | **.45** |

The `loop30` hunter stays the shipped model: the `gen3` candidates beat the constant baseline but not `loop30`. The falling kill rate needs a careful reading. The first 8 rounds of each world hold at about 41-42 % kills. Later rounds fall because the player learns within the world, and the Echoes trade kills for survival, so deaths per kill drop by almost half. While both sides adapt, the kill rate alone is a mixed signal.

### Plan timing

The whole think step counts against the 8 ms clock, and CatBoost scores all actions in one pass. In earlier runs 77-89 % of plans finished inside the target. Since the terrain and escape-route features were added, a decision averages about 19 ms in training (16 Arena threads sharing the CPU) and 57 % run past 8 ms, so the setup work needs trimming again.

### Spawn layouts

![Spawn layouts](docs/figures/fig8_spawn_layouts.png)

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
- The shipped brain is the `verbs5` final model (hunt schema v5). `lcp15` (final hunter `model-14`, player `player-model-12`) has not been released into the mod yet.
- The kill rate is a mixed signal while the player also learns, so a flat or falling kill rate is not automatically a failure, and a rise is not automatically a win.
- The hunter model does not tell actions apart (action ablation gain about .001), so in a fixed-player A/B it does no better than the online learner alone.
- Climbing is rarely used: the player pillars only about 1.6 times a round, so there is little to learn from.
- Echoes can spend long stretches near the player without landing a hit. Long holds remain where the scripted clan director orders an Echo to hold a spot.
- The schema v2 hunter results rest on 3 short generations. They are an early signal, not a settled gain over `loop30`.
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
- [ ] Longer `test3-v2`-style runs to confirm the schema v2 hunter against `loop30`.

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
- `docs/`: `architecture.md` and the figures.

Every experiment is a config file plus one command, results go to `build/`, and figures are regenerated from results.

## License

MIT, see `LICENSE`. The source here contains no MOA code: Gradle downloads it at build time. The built mod jar does bundle MOA (GPL-3.0), so anyone who distributes that jar does so under GPL-3.0 terms.

Dependencies:

- MOA (GPL-3.0), online learners.
- CatBoost (Apache-2.0), used for training only, from Python.
- JGOAP (MIT) and Jahmm (BSD-3-Clause) sources, vendored under `mod/vendor` with their licence files.
- Fabric API (Apache-2.0).
