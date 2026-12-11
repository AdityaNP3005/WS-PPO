#!/bin/bash
# Train one paper model per seed (5M steps, 128 envs), then run the deterministic validator (256 episodes).
#   NAME=Q1_ws-ppo_2x2 METHOD=ws-ppo [GRID=2x2] [Q2=adam|scalar|lagd<limit>] experiments/train.sh SEED...
# METHOD is a paper name from config/experiment.py PAPER_METHODS (ws-ppo, divc-ppo, ppo, ppo-lag, ablation-...).
# Q2 applies a mechanism control to WS-PPO: adam (SafePO multiplier update), scalar (one scalar cost), lagd0p5 (limit 0.5).
# Writes logs/<NAME>_seed<seed>.log (training log, read by tools/figures) and play_outputs/<NAME>_seed<seed>/inference/
# (validator, read by tools/tables.py). Set PLAY=1 to also record videos. Smoke runs: MAX_STEPS=20000.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
[ $# -gt 0 ] && [ -n "${NAME:-}" ] && [ -n "${METHOD:-}" ] || { sed -n '2,8p' "$0" >&2; exit 2; }
export MAX_STEPS="${MAX_STEPS:-5000000}" NUM_ENVS="${NUM_ENVS:-128}"
GRID="${GRID:-2x2}" Q2="${Q2:-}"
arm=$(python3 -c "from config.experiment import PAPER_METHODS as m; print(m['$METHOD'])" 2>/dev/null) \
    || { echo "Unknown METHOD=$METHOD" >&2; exit 2; }
preset "$arm"
mkdir -p logs
for seed in "$@"; do
    log="logs/${NAME}_seed${seed}.log" out="play_outputs/${NAME}_seed${seed}/inference"
    [ ! -e "$log" ] || { echo "Log exists: $log" >&2; exit 1; }
    echo "$(date '+%F %T') START $NAME seed $seed -> $log"
    entry=(experiments/rnm_grid/rnm_grid.py "$GRID")
    [ -z "$Q2" ] || entry=(experiments/rnm_grid/q2_grid.py "$Q2" "$GRID")
    SEED=$seed run_py "${entry[@]}" train --headless > "$log" 2>&1
    run_dir=$(grep -m1 -oP 'Log dir: \K\S+' "$log")
    [[ "$run_dir" == *_seed${seed}_policy ]] || { echo "No run dir in $log" >&2; exit 1; }
    [ "$POINT_CLOUD" = 0 ] || [[ "$run_dir" == *rnm${GRID}_seed${seed}_policy ]] || { echo "Not a ${GRID} run dir: $run_dir" >&2; exit 1; }
    # The validator restores the RNM grid from the checkpoint's agent.yaml.
    SEED=$seed run_py validate_inference.py --checkpoint "$run_dir/model.zip" --out "$out" --headless --enable_cameras >> "$log" 2>&1
    [ -z "${PLAY:-}" ] || SEED=$seed run_py play.py --checkpoint "$run_dir/model.zip" --headless --enable_cameras >> "$log" 2>&1 || true
    echo "$(date '+%F %T') END $NAME seed $seed"
done
