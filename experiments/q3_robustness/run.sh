#!/bin/bash
# Q3: the 256-episode validator on trained checkpoints under each named condition. Eval only, no training.
# One Isaac start per scene; all conditions and checkpoints run on the same env. The checkpoints of one call must share
# their model and RNM grid (the grid is restored from the first checkpoint). See validate_q3.py.
#   [ARM=8] [OUT_ROOT=play_outputs/q3] experiments/q3_robustness/run.sh RUN_DIR[,RUN_DIR...] CONDITION...
# Results: <OUT_ROOT>/<condition>/<run dir name>/inference_metrics.json
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib.sh"
[ $# -gt 1 ] || { sed -n '2,6p' "$0" >&2; exit 2; }
ARM="${ARM:-8}" runs=$1; shift
checkpoints=""
for run in ${runs//,/ }; do
    [ -f "$run/model.zip" ] || { echo "No checkpoint: $run" >&2; exit 1; }
    checkpoints+="${checkpoints:+,}$run/model.zip"
done
split_scenes "$@"
preset "$ARM"
mkdir -p logs
for scene in plain extra; do
    group=${!scene}
    [ "$POINT_CLOUD" = 1 ] || group=$(echo "$group" | tr ',' '\n' | grep -v '^rnm_' | paste -sd, -)  # no RNM, no RNM noise
    [ -n "$group" ] || continue
    log="logs/q3_arm${ARM}_${scene}_$(date +%F_%H-%M-%S).log"
    echo "$(date '+%F %T') START arm $ARM ($group) -> $log"
    run_py experiments/q3_robustness/validate_q3.py --q3 "$group" \
        --checkpoints "$checkpoints" --out-root "${OUT_ROOT:-play_outputs/q3}" > "$log" 2>&1 \
        || { echo "$(date '+%F %T') FAILED arm $ARM ($group), see $log"; continue; }  # a rerun skips finished results
    echo "$(date '+%F %T') END arm $ARM ($group)"
done
echo "$(date '+%F %T') Q3 DONE"
