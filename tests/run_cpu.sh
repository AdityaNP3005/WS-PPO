#!/bin/bash
# All CPU checks (no GPU, no simulation), stopping at the first failure.
#   tests/run_cpu.sh        (ISAACLAB_SH=./tools/docker_isaaclab.sh for the Docker setup)
# Isaac checks need a GPU: tests/check_episode_boundaries.py, tests/check_pointcloud_obs.py, tests/check_random_posts.py
# (isaaclab.sh -p <check> --headless --enable_cameras).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export ISAACLAB_SH="${ISAACLAB_SH:-isaaclab.sh}" ISAAC_GPU_NEED_MIB=0
step() { echo "== $*"; }
py() { "$ISAACLAB_SH" -p "$@" >/dev/null; }

step "bash -n"
for f in experiments/*.sh experiments/*/*.sh tools/*.sh tests/*.sh; do bash -n "$f"; done
step "presets"
for m in ws-ppo divc-ppo ppo ppo-lag ablation-no-rnm ablation-no-rnm-no-safety ablation-three-multipliers; do
    python3 -m config.experiment --method "$m" 2>/dev/null | grep -q "^ABLATION10_ARM=" || { echo "preset failed: $m"; exit 1; }
done
step "tools/reproduce.sh --dry-run"
tools/reproduce.sh --dry-run >/dev/null
for t in check_stage2_config check_checkpoint_assets check_evaluation_fixes check_project_independence check_pipeline_sync \
         check_ppo_lag check_obstacle_blame check_region_grid check_training_plots; do
    step "tests/$t.py"
    py "tests/$t.py"
done
step "tests/check_yolo_batch.py cpu"
py tests/check_yolo_batch.py cpu
for s in experiments/q2a_lag_adam/train_lag_adam.py experiments/q2c_cost_limit/train_cost_limit.py \
         experiments/q2d_scalar_cost/train_scalar_cost.py experiments/q3_robustness/validate_q3.py \
         experiments/rnm_grid/rnm_grid.py experiments/rnm_grid/q2_grid.py; do
    step "$s --self-check"
    py "$s" --self-check
done
for s in experiments/q3_robustness/posts.py experiments/q3_robustness/rnm_noise.py; do
    step "$s (self-check)"
    py "$s"
done
echo "ALL CPU CHECKS PASSED"
