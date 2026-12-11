from __future__ import annotations

"""Single-actor PPO/DivC-PPO credit and critic settings."""

import os
from .env_flags import env_bool
from .control import validate_cartesian_metadata

CREDIT_DEFAULTS = {
    "decomposed_advantage": env_bool("DECOMPOSED_ADVANTAGE", True),
}

def validate_stage2_architecture(cfg: dict) -> None:
    """Reject removed architectures before importing/loading their policy classes."""
    validate_cartesian_metadata(cfg)
    kwargs = cfg.get("policy_kwargs", {}) or {}
    if str(cfg.get("ppo_head", cfg.get("PPO_head", "single"))).lower() != "single" or kwargs.get("dual_head_config"):
        raise ValueError("Stage 2 supports single actors only; dual-action checkpoints are unsupported.")
    if str(cfg.get("z_control_mode", "policy")).lower() != "policy":
        raise ValueError("Stage 2 requires policy-controlled XYZ; scripted-Z checkpoints are unsupported.")
    if str(cfg.get("gate_mode", "rule")).lower() == "learned":
        raise ValueError("Learned-gate checkpoints are unsupported in Stage 2.")

def require_current_gripper_mask(cfg: dict) -> None:
    """Checkpoints carry YOLO obs filtered by one gripper mask; replay/resume needs the same mask."""
    from .perception import YOLO_GRIPPER_EXCLUSION_MASK_VERSION

    saved = int(cfg.get("yolo_gripper_exclusion_mask_version", 1))
    if saved != YOLO_GRIPPER_EXCLUSION_MASK_VERSION:
        raise ValueError(f"Checkpoint was trained with gripper mask v{saved}; this branch uses "
                         f"v{YOLO_GRIPPER_EXCLUSION_MASK_VERSION}. Retrain or use the baseline branch.")


def publish_run_mode(args) -> None:
    """Export the flags rl_env.env.runtime reads when the env config is imported (train, play, validator)."""
    os.environ["RL_CONTROL_MODE"] = args.mode
