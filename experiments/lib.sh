# Shared by the experiment launchers (source it, do not run it). Moves to the repository root and sets the defaults of
# every paper run: the Isaac Lab launcher, the GPU, the 256-episode validator and the model presets.
#   ISAACLAB_SH   Isaac Lab launcher (default: isaaclab.sh on PATH; ./tools/docker_isaaclab.sh for the Docker setup)
#   GPU           GPU index (default 0)
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export GPU="${GPU:-0}" ISAACLAB_SH="${ISAACLAB_SH:-isaaclab.sh}"
export EVAL_NUM_ENVS="${EVAL_NUM_ENVS:-128}" EVAL_MIN_EPISODES="${EVAL_MIN_EPISODES:-256}" EVAL_MAX_STEPS=0

preset() {  # export the env bundle of arm $1 (config/experiment.py)
    set -a; eval "$(python3 -m config.experiment --ablation10-arm "$1" --with-shared 2>/dev/null)"; set +a
}

run_py() {  # run a Python entry point with Isaac Lab, cameras on
    ENABLE_CAMERAS=1 HYDRA_FULL_ERROR=1 "$ISAACLAB_SH" -p "$@"
}

split_scenes() {  # conditions -> $plain and $extra: posts_t* and front_n* need the scene with extra post prims
    plain=$(printf '%s\n' "$@" | grep -Ev '^(posts_t|front_n)' | paste -sd, -) || true
    extra=$(printf '%s\n' "$@" | grep -E '^(posts_t|front_n)' | paste -sd, -) || true
}
