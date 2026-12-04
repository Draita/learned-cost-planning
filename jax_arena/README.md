# JAX Arena: GPU simulator and PPO trainer for the Echo hunter

The Java Arena ported to JAX, so hundreds of worlds step in parallel on one GPU. It trains the neural hunter policy (multi-agent PPO with a centralised critic). The trained weights are exported as JSON and run in Java inside the mod, with the same inputs and action list.

The debugging story behind the current results is in [`../docs/ppo-no-learning-audit.md`](../docs/ppo-no-learning-audit.md). A summary is in the main README.

## Layout

| Path | What |
|---|---|
| `jax_arena/` | The simulator: world generation and voxel world (`worldgen.py`, `world.py`), Echo perception, memory and action execution (`perception.py`, `memory.py`, `echo_exec.py`), simulated player (`player.py`), pack director, navigation flow fields, `env.py` (one batched step). `state.py` holds `Cfg`: every fidelity fix and experiment is a flag that is off by default |
| `jax_arena/warp_*.py` | Optional NVIDIA Warp kernels for the heavy grid work (`--kernels warp`) |
| `train/ppo.py` | The PPO trainer: rollout, GAE over decision windows, clipped loss, KL anchor to the behaviour-cloned start, checkpoints |
| `train/rewards/` | Reward files. `fit_fast.py` is the current one (kill with fast bonus, damage, death, escape and time terms, with per-Echo credit) |
| `scripts/gap_diag.py` | The yardstick: greedy policy, 1000 rounds on 8 fixed maps at 20 Hz, with shared random draws so two policies can be compared pair by pair |
| `scripts/paired_compare.py` | Paired bootstrap 95% ranges between two yardstick results |
| `scripts/diag_*.py` | The diagnostics from the audit: action overrides (`diag_control`), credit (`diag_credit`), advantage by action (`diag_advkind`), gradient signal-to-noise (`diag_gradsnr`) |
| `tests/` | CPU tests (`JAX_PLATFORMS=cpu pytest`), including Java parity data |
| `runs/` | Only the weights needed to run: the behaviour-cloned start (`xact/bc4-v2x3.json`), stage B (`ev/B/weights.json`), the looser-anchor policy (`kl01/weights.json`), the anchor-.003 policy now in the mod (`kl003/weights.json`), the simulated player (`player_d2.npz`) and the learned director (`dir_nn.json`) |

## Running

Needs Linux or WSL with a CUDA GPU, Python 3.12 and `jax[cuda12]` (plus `warp-lang` for `--kernels warp`). Run from this folder with `PYTHONPATH=.`.

    JAX_PLATFORMS=cpu python -m pytest -q          # tests

The stage B recipe (trained at a 6 s re-decide interval, played at 2 s):

    LONG1=sig_fix,throw_fix,replan,player_regen,player_route,player_bow,intrude_fix,crowd,exec_cal,exits,contact_gate,pack_fix
    FL=$LONG1,seen_goal,player_iframes,hint_mem,director,obs_ext,mate_actions,walk_route,route_unstick,dead_credit
    python -m train.ppo --kernels warp --spawn-fix --hz 10 --gear iron --worlds 512 --steps 128 \
      --bc runs/xact/bc4-v2x3.json --init runs/xact/bc4-v2x3.json --reward train/rewards/fit_fast.py --pparams runs/player_d2.npz \
      --cfg-flags $FL --cfg-set replan_every=120 --kl-bc .05 --kl-decay 1 --kl-floor 0 --kl-relative --entropy .003 --fixes all \
      --iters 150 --out runs/mine --save runs/mine.ck

The curriculum in the main README ran 100 iterations with `small_share=0.5` first, then 150 on full maps, both resumed from an earlier dead-credit run.

The looser anchor resumes stage B for 200 more iterations with `--kl-bc .01` instead of `.05`, all else the same. The current best resumes that for 200 more with `--kl-bc .003`.

Compare a policy with the start:

    GF=spawn_fix,${FL%,dead_credit}
    python scripts/gap_diag.py --shared-rng --weights runs/xact/bc4-v2x3.json --greedy --hz 20 --flags $GF --worlds 100 --rounds 1000 --maps 8 --seed 900000 --out start.json
    python scripts/gap_diag.py --shared-rng --weights runs/mine/weights.json  --greedy --hz 20 --flags $GF --worlds 100 --rounds 1000 --maps 8 --seed 900000 --out mine.json
    python scripts/paired_compare.py start.json mine.json

Install a policy in the mod jar: `../tools/release/release-echo.ps1 -Mappo <weights.json>` (Windows, Minecraft closed).

GPU jobs take a lock file (`../build/GPU.lock`, `--gpu-owner`) so only one runs at a time. Leave the flag out to run without the lock.
