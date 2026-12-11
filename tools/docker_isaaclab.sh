#!/usr/bin/env bash
# Generic Docker drop-in for `isaaclab.sh -p <script> [args...]` (used via ISAACLAB_SH=./tools/docker_isaaclab.sh).
#
# Configuration (via environment or optional gitignored .env.local at repo root):
#   ISAAC_HOST_ROOT      Directory containing storage/IsaacLab and storage/venv/lib/python3.11/site-packages (required)
#   ISAAC_IMAGE          Docker image (default: nvcr.io/nvidia/isaac-sim:5.1.0)
#   ISAAC_CONTAINER_NAME Persistent runtime container (default: ws-ppo-runtime)
#   GPU                  GPU index (default: 0)
#   ISAAC_GPU_NEED_MIB   Minimum free MiB required before launch (default: 30000; 0 skips GPU memory check)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"
[ -f "$ROOT/local/ops/.env.local" ] && source "$ROOT/local/ops/.env.local"

if [ "${1:-}" = "-p" ]; then
    shift
fi
[ $# -ge 1 ] || { echo "Usage: ISAAC_HOST_ROOT=/path/to/isaac-deps $0 -p <script.py> [args...]" >&2; exit 2; }

ISAAC_HOST_ROOT="${ISAAC_HOST_ROOT:-}"
STORAGE_HOST="${ISAAC_HOST_ROOT}/storage"
if [ -z "$ISAAC_HOST_ROOT" ] || [ ! -d "$STORAGE_HOST/IsaacLab/source/isaaclab" ] || [ ! -d "$STORAGE_HOST/venv/lib/python3.11/site-packages" ]; then
    echo "ISAAC_HOST_ROOT must point to a directory containing storage/IsaacLab and storage/venv (got: '${ISAAC_HOST_ROOT}')." >&2
    exit 2
fi

IMAGE_NAME="${ISAAC_IMAGE:-nvcr.io/nvidia/isaac-sim:5.1.0}"
CONTAINER_NAME="${ISAAC_CONTAINER_NAME:-ws-ppo-runtime}"
PROJECT_MOUNT="/ws_ppo"

DOCKER=(docker)
if ! command docker info >/dev/null 2>&1; then
    DOCKER=(sudo docker)
    "${DOCKER[@]}" info >/dev/null
fi
docker_cmd() { command "${DOCKER[@]}" "$@"; }

ensure_container() {
    mkdir -p "$ROOT/logs/sb3" "$ROOT/results" "$ROOT/play_outputs" "$ROOT/.cache/isaac"
    chmod a+rX "$ROOT/logs" "$ROOT/logs/sb3" "$ROOT/results" "$ROOT/play_outputs" "$ROOT/.cache" "$ROOT/.cache/isaac" 2>/dev/null || true
    if docker_cmd inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
        local running mounted
        running=$(docker_cmd inspect "$CONTAINER_NAME" --format '{{.State.Running}}')
        [ "$running" = "true" ] || docker_cmd start "$CONTAINER_NAME" >/dev/null
        mounted=$(docker_cmd inspect "$CONTAINER_NAME" --format '{{range .Mounts}}{{if eq .Destination "'"$PROJECT_MOUNT"'"}}{{.Source}}{{end}}{{end}}')
        [ "$mounted" = "$ROOT" ] || { echo "Container $CONTAINER_NAME mount mismatch: $mounted (expected $ROOT)" >&2; exit 1; }
    else
        docker_cmd run -d --name "$CONTAINER_NAME" --entrypoint bash \
            --gpus all --ipc=host --user "0:${SUDO_GID:-$(id -g)}" --network=host \
            -e OMNI_KIT_ALLOW_ROOT=1 -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
            -v "$ROOT:$PROJECT_MOUNT:rw" \
            -v "$STORAGE_HOST:/storage:ro" \
            -v "$ROOT/.cache/isaac:/root/.cache:rw" \
            "$IMAGE_NAME" -c 'exec sleep infinity' >/dev/null
    fi
}

gpu_idx="${GPU:-0}"
need_mib="${ISAAC_GPU_NEED_MIB:-30000}"
if [ "$need_mib" -gt 0 ]; then
    gpu_free=$(nvidia-smi -i "$gpu_idx" --query-gpu=memory.free --format=csv,noheader,nounits)
    gpu_free=$(echo "$gpu_free" | head -n 1 | awk '{print int($1)}')
    if [ "$gpu_free" -lt "$need_mib" ]; then
        echo "GPU $gpu_idx has only ${gpu_free} MiB free (need ${need_mib} MiB); launch refused." >&2
        exit 75
    fi
fi

ensure_container

# Acquire per-GPU lock only when GPU memory is requested (allows CPU-only unit tests while a GPU job runs).
if [ "$need_mib" -gt 0 ]; then
    lock_prefix="${ISAAC_GPU_LOCK_PREFIX:-/tmp/ws-ppo-gpu}"
    exec {lock_fd}>"${ISAAC_GPU_JOB_LOCK_FILE:-${lock_prefix}-${gpu_idx}.lock}"
    flock -n "$lock_fd" || { echo "GPU $gpu_idx already locked." >&2; exit 75; }
fi

script="$1"; shift
if [[ "$script" == "$ROOT/"* ]]; then
    script="$PROJECT_MOUNT/${script#"$ROOT/"}"
elif [[ "$script" != /* ]]; then
    script="$PROJECT_MOUNT/$script"
fi

# Rewrite any host-absolute arguments inside $ROOT into container paths.
args=()
for arg in "$@"; do
    if [[ "$arg" == "$ROOT/"* ]]; then
        args+=("$PROJECT_MOUNT/${arg#"$ROOT/"}")
    elif [[ "$arg" == "$ROOT" ]]; then
        args+=("$PROJECT_MOUNT")
    else
        args+=("$arg")
    fi
done

forward_keys=(
    GPU SEED NUM_ENVS MAX_STEPS PPO_N_STEPS PPO_BATCH_SIZE PPO_ENT_COEF PPO_LOG_STD_INIT RL_CONTROL_MODE
    DECOMPOSED_ADVANTAGE POINT_CLOUD LAGRANGIAN LAG_AXES REGION_GRID OBSTACLE_PENALTY_ATTRIBUTION
    ABLATION10_ARM ABLATION_PROTOCOL ABLATION_EVAL_CONDITION
    EVAL_NUM_ENVS EVAL_MIN_EPISODES EVAL_MAX_STEPS POSITION_SCALE_M
    GT_SUCCESS_XY_TOL_M GT_SUCCESS_Z_TOL_M GT_FINE_EXP_XY_SCALE_M
    YOLO_MODEL_PATH YOLO_OBS_NOISE_STD YOLO_TRAIN_BBOX_CENTER_JITTER_STD YOLO_ROI_ENABLED
    PLAY_OBJECT_RADIUS_M OBJECT_USD OBJECT_USD_SCALE OBJECT_CYL_HEIGHT_M CYLINDER_FLOOR_Z_M
    ENABLE_CAMERAS HEADLESS
)
forward_env=(-e "GPU=$gpu_idx" -e "MPLCONFIGDIR=/tmp/mpl" -e "YOLO_CONFIG_DIR=/tmp/ultralytics")
if [ "$need_mib" -eq 0 ]; then
    forward_env+=(-e "CUDA_VISIBLE_DEVICES=" -e "OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}" -e "MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}")
fi
for key in "${forward_keys[@]}"; do
    if [[ -v "$key" ]]; then
        forward_env+=(-e "$key=${!key}")
    fi
done

JOB_TAG="wsppo-$$-$(date +%s)"
stop_job() {
    [ -n "${JOB_TAG:-}" ] || return 0
    docker_cmd exec -e "KILL_TAG=$JOB_TAG" "$CONTAINER_NAME" bash -lc '
        for p in /proc/[0-9]*; do
            grep -qzFx "WSPPO_JOB=$KILL_TAG" "$p/environ" 2>/dev/null || continue
            kill -9 "${p#/proc/}" 2>/dev/null || true
        done' 2>/dev/null || true
    JOB_TAG=""
}
trap 'stop_job' EXIT
trap 'stop_job; exit 130' INT
trap 'stop_job; exit 143' TERM HUP

docker_cmd exec "${forward_env[@]}" -e "WSPPO_JOB=$JOB_TAG" -w "$PROJECT_MOUNT" "$CONTAINER_NAME" \
    bash -c '
        umask 0002
        export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}/ws_ppo:/storage/IsaacLab/source/isaaclab:/storage/IsaacLab/source/isaaclab_assets:/storage/IsaacLab/source/isaaclab_rl:/storage/venv/lib/python3.11/site-packages"
        export HYDRA_FULL_ERROR=1
        exec /isaac-sim/python.sh "$@"' bash "$script" "${args[@]}" &
CLIENT_PID=$!
rc=0
wait "$CLIENT_PID" || rc=$?
[ "$rc" -eq 0 ] || stop_job
trap - EXIT INT TERM HUP
JOB_TAG=""
exit "$rc"
