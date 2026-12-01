# MAPPO iterations log

Plan: smoke (1 gen, ~20 rounds) -> audit -> loop { 5-gen run -> audit -> fix } until clean (max ~4) -> 20-gen run.

## Iteration 0 (code only, no Arena run yet)
- Built: Policy hook in HuntPlanner, `lastnative.arena.mappo` (Net, Mappo), MappoGlue, Arena events/metrics, tools/mappo (train.py, data.py, net.py, run-mappo.ps1).
- Tests green: MappoNetTest (Java vs Python probabilities, NaN inputs, < 1e-5), test_mappo.py (GAE, torch vs numpy).
- Torch 2.14.1+cu126 works on the GTX 1080 Ti (sm_61 in arch list, CUDA matmul ok).
- Not run: smoke run, machine held by `lcp20v6 train-loop` (build/HEAVY_RUN.lock).

## Iteration 0b: behaviour-cloning warm start (code only)
- Shadow mode (`-Darena.mappo.mode=shadow`): planner decides as ever, exact actor inputs + planner's pick logged. `-Darena.moaPreload=<dir>` copies journals (model + journals = the trained hunter) into each world.
- `collect-shadow.ps1` -> `bc.py` (masked CE actor, MC-return critic) -> `run-mappo.ps1 -InitWeights` (PPO with entropy floor + decaying KL-to-BC).
- Unit tests: BC recovers a synthetic planner rule (held-out top1 >> chance), train.py end to end on fake data. No Arena run yet (lock held).
