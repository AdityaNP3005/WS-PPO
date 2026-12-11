#!/bin/bash
# Every training and evaluation of the WS-PPO paper, one after another on one GPU, with the run names that
# tools/tables.py and tools/figures/ read. 39 trainings of 5M steps and one Q3 sweep.
#   tools/reproduce.sh [--dry-run] [PART...]      PART: nominal ablation multiplier limit grid q3 cells (default: all)
# Finished runs (an existing logs/<NAME>_seed<seed>.log) stop the script; delete or move them to rerun.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dry=""; [ "${1:-}" != --dry-run ] || { dry=1; shift; }
parts=("${@:-nominal ablation multiplier limit grid q3 cells}"); parts=(${parts[@]})
SEEDS=(42 44 46)
train() {  # NAME METHOD [VAR=VALUE...]
    local name=$1 method=$2; shift 2
    echo "train $name ($method${*:+, $*}) seeds ${SEEDS[*]}"
    [ -n "$dry" ] || env NAME="$name" METHOD="$method" "$@" experiments/train.sh "${SEEDS[@]}"
}
for part in "${parts[@]}"; do
    case $part in
        nominal)
            train Q1_ws-ppo_2x2 ws-ppo
            train Q1_divc-rnm_2x2 divc-ppo
            train Q1_ppo-rnm_2x2 ppo
            train Q1_ppo-lag-rnm_2x2 ppo-lag ;;
        ablation)
            train Q1_divc-lag ablation-no-rnm
            train Q2d_ws-ppo_scalar_2x2 ws-ppo Q2=scalar
            train Q1_divc-ppo ablation-no-rnm-no-safety
            train Abl_three-multipliers_2x2 ablation-three-multipliers ;;
        multiplier)
            train Q2a_ws-ppo_adam_2x2 ws-ppo Q2=adam ;;
        limit)
            train Q2c_ws-ppo_limit1.0_2x2 ws-ppo Q2=lagd1
            train Q2c_ws-ppo_limit0.01_2x2 ws-ppo Q2=lagd0p01 ;;
        grid)
            for g in 1x1 2x4 3x4 6x8; do train "Grid_ws-ppo_$g" ws-ppo GRID=$g; done ;;
        q3)
            conditions=(posts_t1 posts_t2 posts_t3 posts_t4 front_out3 front_out2 front_out1 front_in1 front_in2 front_in3
                        rnm_noise1 rnm_noise2 rnm_noise5 rnm_noise10 rnm_box5 rnm_box15 rnm_box25)
            echo "q3 WS-PPO seeds ${SEEDS[*]}: ${conditions[*]}"
            [ -n "$dry" ] && continue
            runs=""
            for s in "${SEEDS[@]}"; do  # run dir of each WS-PPO seed, from its training log
                run=$(grep -m1 -oP 'Log dir: \K\S+' "logs/Q1_ws-ppo_2x2_seed$s.log")
                run=${run#/ws_ppo/}; run=${run#"$PWD/"}
                runs+="${runs:+,}$run"
            done
            OUT_ROOT=play_outputs/Q3_ws-ppo_robustness_2x2 ARM=8 experiments/q3_robustness/run.sh "$runs" "${conditions[@]}" ;;
        cells)  # per-point nearness and RGB of env 0 for the grid figure (tools/figures/make_fig_rnm_grids.py)
            echo "cells: Grid_ws-ppo_2x4 seed 42, condition none -> play_outputs/rnm_cells/"
            [ -n "$dry" ] && continue
            run=$(grep -m1 -oP 'Log dir: \K\S+' logs/Grid_ws-ppo_2x4_seed42.log); run=${run#/ws_ppo/}; run=${run#"$PWD/"}
            source experiments/lib.sh; preset 8
            run_py experiments/rnm_grid/rnm_grid.py 2x4 q3 --q3 none --checkpoints "$run/model.zip" \
                --out-root play_outputs/rnm_cells_eval --cells play_outputs/rnm_cells ;;
        *) echo "Unknown part: $part" >&2; exit 2 ;;
    esac
done
[ -n "$dry" ] || { python3 tools/tables.py; for f in tools/figures/make_fig_*.py; do python3 "$f"; done; }
