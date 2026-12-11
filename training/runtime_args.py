"""Pre-Kit training setup: resolve PPO/DivC-PPO runtime arguments and filter noisy Isaac output.

Nothing here imports Isaac; it all runs before AppLauncher."""

import os
import threading
from pathlib import Path

from evaluation.agent_metadata import parse_agent_yaml

from config.policy import require_current_gripper_mask, validate_stage2_architecture
from config.control import require_cartesian_mode, validate_cartesian_checkpoint
from config import (
    CAMERA_DEFAULTS,
    PPO_DEFAULTS,
    CREDIT_DEFAULTS,
    RESUME_DEFAULTS,
    TRAIN_DEFAULTS,
    YOLO_DEFAULTS,
    env_bool,
    publish_yolo_env,
)
from config.env_flags import expose_gpu
from config.policy import publish_run_mode


def resolve_runtime_args(args_cli) -> None:
    """Populate args_cli + os.environ from defaults and forwarded ablation env vars.

    Mutates args_cli IN PLACE; must run BEFORE AppLauncher (sets CUDA_VISIBLE_DEVICES
    before CUDA init). Reads args_cli.checkpoint (may be None); sets everything else.
    """
    args_cli.num_envs = int(TRAIN_DEFAULTS["num_envs"])
    args_cli.max_steps = int(TRAIN_DEFAULTS["max_steps"])
    args_cli.checkpoint_interval = TRAIN_DEFAULTS["checkpoint_interval"]
    args_cli.keep_checkpoints = int(TRAIN_DEFAULTS["keep_checkpoints"])
    args_cli.checkpoint = args_cli.checkpoint or TRAIN_DEFAULTS["checkpoint"]
    if args_cli.checkpoint and os.environ.get("ABLATION_PROTOCOL"):
        raise ValueError("Matched baseline presets require fresh training; resume through the standalone entrypoint.")
    # SEED env (forwarded into the container) overrides TRAIN_DEFAULTS["seed"] so a
    # multi-seed comparison (e.g. SEED=42..46 ./run_ablation.sh 4) runs without editing
    # run_settings.py. Empty/unset/non-int → TRAIN_DEFAULTS.
    _seed_env = (os.environ.get("SEED") or "").strip()
    try:
        args_cli.seed = int(_seed_env) if _seed_env != "" else int(TRAIN_DEFAULTS["seed"])
    except ValueError:
        args_cli.seed = int(TRAIN_DEFAULTS["seed"])
        print(f"[SEED] ignoring non-integer SEED env '{_seed_env}'; using TRAIN_DEFAULTS seed={args_cli.seed}")
    # Ablation knobs: env var (forwarded by run_ablation.sh) overrides TRAIN_DEFAULTS so the
    # 4 variants can be launched without editing run_settings.py. Empty/unset → TRAIN_DEFAULTS.
    args_cli.mode = require_cartesian_mode(os.environ.get("RL_CONTROL_MODE"))
    args_cli.ppo_head = "single"  # the only actor; kept for run dir names and checkpoint metadata
    args_cli.decomposed_advantage = bool(CREDIT_DEFAULTS.get("decomposed_advantage", True))
    args_cli.lagrangian = env_bool("LAGRANGIAN", False)
    args_cli.lag_axes = int(os.environ.get("LAG_AXES") or 1)  # 3 = arm 9, one multiplier per axis
    if args_cli.checkpoint is not None:
        _agent_path = Path(args_cli.checkpoint).resolve().parent / "params" / "agent.yaml"
        if _agent_path.exists():
            try:
                with open(_agent_path, "r", encoding="utf-8") as _f:
                    _agent_text = _f.read()
                _agent_cfg_early = parse_agent_yaml(_agent_text) or {}
                if isinstance(_agent_cfg_early, dict):
                    validate_stage2_architecture(_agent_cfg_early)
                    require_current_gripper_mask(_agent_cfg_early)
                    args_cli.decomposed_advantage = bool(
                        _agent_cfg_early.get("decomposed_advantage", False)
                    )
                    if bool(_agent_cfg_early.get("lagrangian", False)) != args_cli.lagrangian:
                        # config.rewards_weights already read LAGRANGIAN: it cannot be restored from the checkpoint here.
                        raise ValueError(f"Resume needs LAGRANGIAN={int(not args_cli.lagrangian)}, as the checkpoint was trained.")
                    if _agent_cfg_early.get("reward_units") != "rate":
                        raise ValueError("Checkpoint predates the single reward-rate protocol; resume is unsupported.")
            except ValueError:
                raise
            except Exception as _exc:
                print(f"[RESUME] Failed to read checkpoint metadata: {_agent_path}: {_exc}")
    validate_cartesian_checkpoint(args_cli.checkpoint)
    if args_cli.checkpoint:
        from evaluation.checkpoint_assets import resolve_vecnormalize_path
        resolve_vecnormalize_path(args_cli.checkpoint)
    args_cli.gpu = int(TRAIN_DEFAULTS["gpu"])
    args_cli.camera_timeout_sec = float(TRAIN_DEFAULTS["camera_timeout_sec"])

    args_cli.ppo_n_steps = PPO_DEFAULTS["n_steps"]
    args_cli.ppo_batch_size = PPO_DEFAULTS["batch_size"]
    args_cli.ppo_n_epochs = PPO_DEFAULTS["n_epochs"]

    args_cli.resume_learning_rate = RESUME_DEFAULTS["learning_rate"]
    args_cli.resume_clip_range = RESUME_DEFAULTS["clip_range"]
    args_cli.resume_ent_coef = RESUME_DEFAULTS["ent_coef"]
    args_cli.resume_vf_coef = RESUME_DEFAULTS["vf_coef"]
    args_cli.resume_n_epochs = RESUME_DEFAULTS["n_epochs"]
    args_cli.resume_batch_size = RESUME_DEFAULTS["batch_size"]
    args_cli.resume_target_kl = RESUME_DEFAULTS["target_kl"]
    args_cli.resume_log_std_init = RESUME_DEFAULTS["log_std_init"]

    args_cli.camera_output_dir = CAMERA_DEFAULTS["output_dir"]
    args_cli.camera_resolution = CAMERA_DEFAULTS["resolution"]
    args_cli.camera_update_period = float(CAMERA_DEFAULTS["update_period"])

    # Honor an explicit YOLO_MODEL_PATH env override (ablation-9 per-object detector). Without this
    # the hardcoded default silently clobbers the per-object weight → the object trains with the
    # wrong (generic) detector. No silent fallback: an explicit path that is missing must fail later.
    from evaluation.checkpoint_assets import require_detector
    args_cli.yolo_model_path = require_detector(os.environ.get("YOLO_MODEL_PATH") or YOLO_DEFAULTS["model_path"])
    args_cli.yolo_conf = float(YOLO_DEFAULTS["conf"])
    args_cli.yolo_iou = float(YOLO_DEFAULTS["iou"])
    args_cli.yolo_device = YOLO_DEFAULTS["device"]
    args_cli.yolo_max_det = int(YOLO_DEFAULTS["max_det"])


    print("[SETTINGS] Runtime defaults loaded from config/")

    # Auto-scale checkpoint_interval if None (10% of max_steps, min 50K)
    if args_cli.checkpoint_interval is None:
        args_cli.checkpoint_interval = max(int(args_cli.max_steps * 0.1), 50_000)
        print(f"[INFO] checkpoint_interval auto-scaled: {args_cli.checkpoint_interval:,} steps (10% of max_steps)")
    else:
        # Warn if the interval is larger than max_steps
        if args_cli.checkpoint_interval > args_cli.max_steps:
            print(f"[WARNING] checkpoint_interval ({args_cli.checkpoint_interval:,}) > max_steps ({args_cli.max_steps:,}) → no checkpoint will be saved!")

    # Set the GPU before Isaac Sim init (CUDA_VISIBLE_DEVICES must be set before CUDA is initialised)
    expose_gpu(args_cli, "cuda:0")
    print(f"[GPU] Using GPU index {args_cli.gpu} (CUDA_VISIBLE_DEVICES={args_cli.gpu})")
    # Same env-config flags as play/validator (rl_env.env.runtime reads them on import).
    publish_run_mode(args_cli)
    print(
        f"[MODE] control_mode={args_cli.mode} | model=PPO | PPO_head={args_cli.ppo_head} | "
        f"decomposed_advantage={args_cli.decomposed_advantage} | lagrangian={args_cli.lagrangian} | lag_axes={args_cli.lag_axes}"
    )

    # Same detector settings as play/validator; also enforces object/detector consistency.
    publish_yolo_env(args_cli)
    print(
        "[YOLO] runtime config -> "
        f"model={os.environ['YOLO_MODEL_PATH']}, "
        f"device={os.environ['YOLO_DEVICE']}, "
        f"conf={os.environ['YOLO_CONF']}, iou={os.environ['YOLO_IOU']}, "
        f"max_det={os.environ['YOLO_MAX_DET']}"
    )


def _install_stream_filter(source_fd: int, target_fd: int, ignored_substrings: list[str]) -> None:
    """Filter selected lines from a stream without hiding real errors."""
    try:
        read_fd, write_fd = os.pipe()
        original_fd = os.dup(target_fd)
        os.dup2(write_fd, target_fd)
        os.close(write_fd)

        def _pump():
            with os.fdopen(read_fd, "r", errors="replace") as stream:
                for line in stream:
                    if any(token in line for token in ignored_substrings):
                        continue
                    os.write(original_fd, line.encode(errors="replace"))

        threading.Thread(target=_pump, daemon=True).start()
    except Exception:
        # If the filter fails, training continues without blocking.
        pass
