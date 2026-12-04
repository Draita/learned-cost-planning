# JAX Arena benchmark (interim, 2026-12-01, ROUGH)

Unit: world-ticks/s (1 world-tick = 6 Echoes + 1 player, 1/20 s game time). One env.step = 10 ticks (observe + choose + flow + 10 x tick).
Machine shared during all runs: MAPPO jobs and Minecraft were using CPU, and ~9.3 of 11 GB GPU memory was held by other processes.

| Backend | Worlds | world-ticks/s | Note |
|---|---|---|---|
| CPU JAX (WSL) | 1 | ~50-80 | 0.12-0.20 s per 10-tick step, before perf fixes |
| CPU JAX (WSL) | 16 | ~70 | flow field refreshed every step (1.9 s of ~2.2 s per step) |
| CPU JAX (WSL) | 16 | ~200 (est.) | if the flow field is refreshed every 4th step (not run yet) |
| CPU JAX (WSL) | 64 / 1024 | not measured | |
| GPU 1080 Ti | 64 | 380 -> ~1,300 | before/after batching LOS + vectorising echo_exec |
| GPU 1080 Ti | 1024 | not measured | |

## Java Arena reference

Config configs/arena/brain_train_mixed.json (6 Echoes vs 1 goap player, 160x160, roundTicks 3000, plain variant), no jaxdump, separate gradle buildDir (build-jaxdump).
Measured 2026-12-02 on 16 logical cores, no MAPPO/HEAVY_RUN lock, no Minecraft running (only an idle javaw stub). Rounds ended on a player kill after ~900-1500 ticks (not 3000).
Method: ArenaMain sweep, one Arena.run() = one round per seed (JIT warm-up runs discarded by the harness); per-round `ticks` and `wall_ms` from the JSONL rows, ticks/s = sum(ticks) / sum(wall_ms) per thread, times thread count.

| Threads | Rounds | Ticks | ticks/s per thread | total ticks/s | rounds/s |
|---|---|---|---|---|---|
| 1 | 2 | 1,792 | ~194 | ~194 | ~0.22 |
| 8 | 16 | 20,154 | ~157 | ~1,260 | ~1.0 |
| 16 | 32 | 47,831 | ~124 | ~1,980 | ~1.3 |

Caveats: small samples; the single-thread figure is 2 rounds only; the GOAP "time guard cut a search short" warning fired, so decisions are host-load dependent. Per-thread speed drops with thread count (shared cores/hyperthreads). Outputs in build-jaxdump/bench/.

Speedup so far: none worth claiming. CPU JAX is about 0.5x Java or worse, GPU at 64 worlds is roughly 1-9x the Java lower bound.
Bottlenecks: flow.field every step (>50%), the 372-step LOS loop, whole-state selects in env._choose/new_round. Fixes in progress.

## GPU scaling, 2026-12-02 03:30 (random policy, jit + lax.scan, 32 steps = 320 ticks, hz=20)

GPU 1080 Ti, ~1.6 GB held by other processes. Chunk 256 worlds for observe/step, flow refresh chunk 128. Per-world state 0.73 MB + shared base terrain (4.5 MB per map).

| Worlds | world-ticks/s | Fits | Note |
|---|---|---|---|
| 512 | 10,693 | yes | earlier same-day run measured 15,147 (machine load / clocks differ) |
| 1024 | 10,659 | yes | |
| 2048 | 10,286 | yes | |
| 4096 | 9,725 | yes | 16 steps; XLA remat reports 4.0 GiB temp |

Throughput is flat from 512 up (GPU-bound), so use ~512-1024 worlds; larger only buys sample diversity. bench_env.py now frees the per-world bank and chunk parts while concatenating (4096 OOMed in the bench setup, not in the step).

## Curriculum stage-1 mode (flat / omniscient / size), 2026-12-02 04:50

`scripts/bench_env.py --worlds 1024 --steps 16 --chunk 128 [--flat] [--omniscient] [--size N]` (random masked policy, biomes terrain request; `--flat` overrides it). Flat runs use `JAX_ARENA_H=12` (grid 12 cells tall instead of 44; set per process only).
Caveats: another agent's jobs shared the GPU/CPU during these runs and a stray `profile_env.py` (~2% GPU) was alive, so absolute numbers are noisy (full mode measured 2,047 under load, 7,349 on a quieter rerun; clean-GPU full mode was ~10,600 earlier). Rounds done = 0 in all runs (16 steps = 160 ticks).

| Mode | world-ticks/s | vs full (7,349) |
|---|---|---|
| full | 7,349 | 1x |
| flat (H=12, no dig kinds) | 5,992 | ~0.8x (LOS still dominates; no gain alone) |
| flat + omniscient | 45,641 | ~6x |
| flat + omniscient + size 32 | 76,305 | ~10x |

The speedup comes from omniscient (every `world.clear` / `los.clear` returns True, no light / occlusion samples; this removes the candidate exposure, spots, perception LOS work). flat's small grid mostly helps memory and the flow volumes.

## Warp kernels (2026-12-02), `Cfg.kernels="warp"`

warp-lang **1.6.2** in ~/jaxgpu (jax 0.4.30 unchanged; 1.7+ `jax_kernel` needs jax >= 0.5, 1.6.x ships the custom-call `warp.jax_experimental`). Kernels in jax_arena/warp_kernels.py: LOS = exact DDA port over the packed opaque plane (one thread per ray); flow fill = 8 rounds x 4 opposite-direction pair scans, one thread per scan line (32 launches, no early exit). Both batch through custom_vmap into one launch per vmap (no per-ray plane copy).
Parity (tests/test_warp.py, full and JAX_ARENA_H=12, f64 and f32): LOS booleans 0 mismatches of 16000 rays; flow dist max diff 0 u16 units, floors identical. Default-path suite on CPU: 116 passed, 1 skipped.
Bench (scripts/bench_env.py --worlds 1024 --steps 8 --chunk 128 [--flat], random policy, GPU shared/loaded; the full-jax figure is below the earlier 10.7k because of load):

| Mode | jax | warp | speedup |
|---|---|---|---|
| full (160x160x44) | 7,949 | 55,758 | 7.0x |
| flat (JAX_ARENA_H=12, LOS on) | 5,143 | 27,277 | 5.3x |

## Warp profile ablation, 2026-12-02 23:30 (`PYTHONPATH=. python scripts/profile_ablate.py 256 4`, under the test GPU lock)

B = 256 worlds, 4 env steps per rollout, kernels as in `Cfg.load(terrain="biomes")`; one env.step = decide_every (10) game ticks, so world-ticks/s = B x 10 / ms-per-step x 1000 (the script prints exactly this; no steps x 2 conversion is used anywhere in this file or in bench.py / bench_env.py / profile_ablate.py). GPU 1080 Ti, shared with the other jobs (single short run, noisy). cost = full - variant.

| Variant | ms/step | world-ticks/s | cost vs full |
|---|---|---|---|
| full | 53.9 | 47,530 | |
| noflow | 18.9 | 135,145 | 34.9 ms (64.8%) |
| noobs | 48.7 | 52,606 | 5.2 ms (9.6%) |
| noperc | 46.8 | 54,701 | 7.1 ms (13.1%) |
| noexec | 23.0 | 111,155 | 30.8 ms (57.2%) |
| noplayer | 74.4 | 34,394 | -20.6 ms (-38.2%) |

Costs overlap (stubbing one stage changes what the others do), so they do not sum to 100%. noplayer being slower than full is unexplained (likely changed behaviour of the other stages with an inert player; not investigated). Flow refresh and Echo exec dominate.
