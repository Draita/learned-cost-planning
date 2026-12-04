#!/bin/bash
# One short GPU window for the warp-path batch (lead/test agent). Non-blocking: exits if the GPU lock is busy. Run from WSL: bash scripts/gpu_batch_warp.sh > runs/gpu_batch_warp.log 2>&1
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD; P="$HOME/jaxgpu/bin/python -u"
$P -m jax_arena.gpu_lock acquire --owner test --priority test --wait || { echo BUSY; exit 1; }
trap '$P -m jax_arena.gpu_lock release --owner test; echo "rel $(date +%T)"' EXIT; echo "acq $(date +%T)"
echo "== gpu parity"; $P -m pytest -q tests/test_warp.py tests/test_warp_fused.py tests/test_warp_flow.py tests/test_warp_blocks.py tests/test_exits.py tests/test_crowd.py 2>&1 | tail -6
echo "== e2e warp vs jax on GPU"; $P -m pytest -q tests/test_warp_e2e.py -k "default or crowd" 2>&1 | tail -4
echo "== bench"; for k in jax warp; do echo "-- $k"; $P scripts/bench_env.py --worlds 1024 --steps 8 --chunk 128 --kernels $k 2>&1 | tail -1; done
echo "== profile warp"; K=warp $P scripts/profile_ablate_k.py 1024 8 full,noflow,noexec,noobs,noperc,noplayer 2>&1 | tail -12
echo "== train 512x128"; for k in jax warp; do echo "-- $k"; $P train/ppo.py --worlds 512 --steps 128 --iters 2 --kernels $k --out /tmp/ppo_t_$k 2>&1 | grep -o "rollout_s=[0-9.]* update_s=[0-9.]*\|steps_per_s=[0-9.e+]*" | tail -4; done
