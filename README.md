# Learned-cost planning

A GOAP (goal-oriented action planning) agent whose action costs are learned online instead of tuned by hand. A pack of predators ("Echoes") hunts a simulated player in a headless voxel arena. The player is a planning agent too, and learns from its own outcomes. Tactics are never scripted: every behaviour comes out of the learned costs. The same code also compiles into a Minecraft 1.21.1 Fabric mod, where the Echoes hunt real players.

<p align="center"><img src="docs/figures/fig4_replay.gif" width="860"></p>
<sub>A recorded Arena round, seen from above: the Echo pack hunting the simulated player.</sub>

## What it does

- **Plans with a search, not a policy.** Each Echo runs best-first GOAP over a set of actions (13 for the hunter), with beam widths 8, 3 and 2. The search is resumable across ticks, so a long plan is spread over several frames.
- **Learns what each action costs.** A cost is the estimated chance that an action works in the current situation. It comes from two models, an online one and an offline one, described below.
- **Stays inside a budget.** Planning aims for 8 ms, and the whole pack shares a 10 ms per-tick budget.
- **Learns on both sides.** The simulated player uses the same agent base, the same learned-cost machinery and the same training loop.
- **Keeps cooperation unscripted.** Help calls, alliances and siege exist in the Arena as scripted behaviours and are switched off on purpose. A scripted pack tactic would contradict the premise that behaviour comes from learned cost.

```mermaid
flowchart LR
    W[World view] --> F[Features]
    F --> A[ARF per action<br/>online, MOA]
    F --> C[CatBoost base<br/>offline, all 13 actions in one pass]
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

Every action has an online adaptive random forest (ARF, from MOA). It starts neutral and updates after each outcome. On top of that sits an offline CatBoost base model. CatBoost scores all 13 actions in a single pass, which matters for the time budget. A Bayesian logistic residual layer (`HuntAdvice`) corrects the CatBoost estimate during play, so a world can drift away from the offline model without retraining.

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

### Hunter learning curve

Run `loop30` played 2 generations of 192 rounds each. Kill percentage went from 39.1 to 43.8, and deaths per kill from .99 to .82.

![Kill percentage per round, per generation](docs/figures/fig1_learning_curve.png)

![Generation comparison](docs/figures/fig2_gen_comparison.png)

### Held-out gate

Both `loop30` generations passed. Log loss on held-out worlds (lower is better):

| Generation | Model | Constant baseline | Previous model | AUC |
|---|---:|---:|---:|---:|
| 0 | **.4769** | .5118 | n/a | .688 |
| 1 | **.5002** | .5347 | .5064 | .687 |

The AUC of about .69 is modest. The model separates good from bad action choices better than a constant guess, and that is roughly all it claims.

![Hunter held-out log loss and AUC against baselines](docs/figures/fig3_catboost_heldout.png)

### Player model and the label fix

The player's first model passed in generation 0 (AUC .873), then failed in generation 1: AUC .483 with log loss .842 against .694 for a constant guess. Worse than guessing. The cause is in the next section. After the fix, run `gen3` (3 generations, 128, 256 and 384 rounds, starting from the `loop30` hunter) gave player AUC .612, .653 and .726. It beat the constant baseline in generations 1 and 2, and in generation 2 it also beat the previous model.

![Player AUC before and after the label fix](docs/figures/fig6_player_model.png)

### Hunter side of gen3

| Generation | Kill % | Echo deaths per round | Deaths per kill |
|---|---:|---:|---:|
| 0 | **41.4** | .34 | .81 |
| 1 | 39.8 | .23 | .59 |
| 2 | 37.0 | **.17** | **.45** |

The hunter candidates beat the constant baseline but not the `loop30` model, so `loop30` stayed (`kept_previous`). Kill percentage falls across generations, and that needs a careful reading. The first 8 rounds of each world stay at about 41-42 % kills. Later rounds fall because the player learns within the world, and the Echoes trade kills for survival: fewer deaths per kill. The kill rate is a mixed signal while both sides adapt.

### Plan timing

Plans over the 8 ms target went from 91-99 % of plans to 11-23 %. Two changes did it: the whole think step now counts against the clock, and CatBoost scores all actions in one pass. A tail of about 12 ms remains from setup (the spatial spot search and action building).

![Plan timing](docs/figures/fig5_plan_timing.png)

### Collisions

Echoes walked into each other. Body separation now also pushes when an Echo stands still. On the same 8x8 worlds, A/B:

| Metric | Before | After |
|---|---:|---:|
| Collision ticks | 1000 | **489** |
| Collisions | 38 | **23** |
| Kill % | 22 | **28** |
| Strikes | 4.86 | **6.52** |
| Hits | 1.84 | **2.52** |

![Collisions A/B](docs/figures/fig7_collisions.png)

### Spawn layouts

![Spawn layouts](docs/figures/fig8_spawn_layouts.png)

## A bug found along the way

The player model fell below chance in the first multi-generation run, and the cause was the labels. Each player action was labelled with the raw outcome of the round. That signal leaked who won the round, and it was very noisy, so the model learned the result of the round, not whether the action was any good. An AUC of .483 is what that looks like.

The fix has two parts. Each action is now labelled by its advantage within the round: the return, centred on the round mean, against a running per-action baseline. Repeated identical journal rows are dropped. After that the player AUC rose across generations (.612, .653, .726), as shown above.

Two more bugs cost time.

- **A 7-hour hang.** A resumed search kept stale forecast indices after the brain refreshed its forecasts, which threw an `ArrayIndexOutOfBounds`. A crashed worker then left non-daemon threads alive, so the process never exited. The search result now carries its own forecasts, and the worker pool uses daemon threads.
- **Plan timing.** Only part of the think step used to count against the 8 ms clock, which hid how many plans ran over. See the timing numbers above.

## Limitations

- The Arena is a simplified voxel simulation. Results there say little about how the Echoes would do against people.
- Only about 5 generations of training have run so far. The hunter model has not improved over `loop30` since.
- The kill rate is a mixed signal while the player also learns, so a flat or falling kill rate is not automatically a failure, and a rise is not automatically a win.
- The held-out AUC of about .69 is modest.
- About 12 ms of plan-time tail remains from setup.
- Two tests are known to be flaky: `HuntBrainTest.exploreTargetIsHeldAcrossReplans` and `SiegeTest.deterministicAndSealed`.
- Cooperation is not learned yet. Help calls are scripted in the Arena and switched off.
- Every number here comes from the Arena. In-game behaviour has only been checked by hand.

## TODO

- [ ] Plateau run: train until 3 stale generations. Results will be added here.
- [ ] Learned help calls, replacing the scripted ones.
- [ ] Remove the setup-time tail in planning.
- [ ] Loss weighting for kills.

## Running it

No release is posted yet. Build the mod jar yourself (needs JDK 21):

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
