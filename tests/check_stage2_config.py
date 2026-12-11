"""CPU-only checks for the supported Stage 2 configuration boundary."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.experiment import ablation10_arm_env
from config.policy import validate_stage2_architecture
from config.control import require_cartesian_mode, validate_cartesian_checkpoint


def main():
    for arm, credit in ((1, "0"), (2, "1")):
        preset = ablation10_arm_env(arm, with_shared=True)
        assert "ASYMMETRIC_CRITIC" not in preset
        assert preset["DECOMPOSED_ADVANTAGE"] == credit
        assert not {"PPO_HEAD", "SINGLE_DECOMPOSED_ADVANTAGE"} & preset.keys()  # removed 11 Dec 2026 (refactor B3)
        assert not {"REWARD_ERROR_SOURCE", "SCALAR_CRITIC", "SHARED_RATIO"} & preset.keys()
        assert not {"DIVC_REWARD_UNITS", "PPO_REWARD_UNITS"} & preset.keys()
        assert not {"GATE_MODE", "GATE_Z_ENABLED", "Z_CONTROL_MODE"} & preset.keys()
    validate_stage2_architecture({"ppo_head": "single", "z_control_mode": "policy"})
    for unsupported in (
        {"ppo_head": "dual"},
        {"policy_kwargs": {"dual_head_config": {"enabled": True}}},
        {"z_control_mode": "script"},
        {"gate_mode": "learned"},
        {"control_mode": "joint_position"},
        {"mode": "joint"},
        {"action_dim": 4},
    ):
        try:
            validate_stage2_architecture(unsupported)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Unsupported architecture accepted: {unsupported}")
    assert require_cartesian_mode() == "cartesian"
    for mode in ("joint", "joint_position", "jointposition", "joint-position", "invalid"):
        try:
            require_cartesian_mode(mode)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Unsupported control mode accepted: {mode}")
    # Use minimal SB3 JSON fixtures: shape checks must work without loading a policy.
    import json
    import tempfile
    import zipfile
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "model.zip"
        for shape in ([3], [4], [2], None):
            with zipfile.ZipFile(checkpoint, "w") as archive:
                archive.writestr("data", json.dumps({"action_space": {"_shape": shape}}))
            try:
                validate_cartesian_checkpoint(checkpoint)
            except ValueError:
                assert shape != [3]
            else:
                assert shape == [3]
    check_gripper_mask()
    print("Stage 2 configuration checks passed: PPO, DivC-PPO, gripper mask v2")


def check_gripper_mask():
    """Mask v2 file, pixel lookup, resize, ROI bypass, missing-file failure and checkpoint mask guard."""
    import numpy as np
    import config
    from config.policy import require_current_gripper_mask
    from rl_env.perception import yolo_runtime as yr

    assert config.YOLO_GRIPPER_EXCLUSION_MASK_VERSION == 2
    full = yr._gripper_exclusion_mask(640, 640)
    assert full.shape == (640, 640) and full.dtype == bool and 0.2 < full.mean() < 0.4, full.mean()
    assert not yr._center_outside_gripper_exclusion(320, 630)   # gripper dome, bottom centre
    assert yr._center_outside_gripper_exclusion(320, 100)       # floor / scene
    assert yr._center_outside_gripper_exclusion(*config.BBOX_TARGET_CENTER_PX)  # object target stays visible
    half = yr._gripper_exclusion_mask(320, 320)
    assert half.shape == (320, 320) and abs(half.mean() - full.mean()) < 0.01
    import torch
    boxes = torch.tensor([[[310., 620, 330, 640, 0.9, 0], [300, 90, 340, 110, 0.5, 0]]])  # gripper box first
    best = yr._best_unmasked_detections(boxes, torch.ones(1, 2, dtype=torch.bool), torch.full((1, 640, 640), 0.4))
    assert best["xyxy"].tolist() == [[300, 90, 340, 110]] and best["has_det"].item() == 1
    assert abs(best["conf"].item() - 0.5) < 1e-6 and abs(best["depth"].item() - 0.4) < 1e-6
    assert yr._best_unmasked_detections(boxes[:, :1], torch.ones(1, 1, dtype=torch.bool),
                                        torch.full((1, 640, 640), 0.4))["has_det"].item() == 0
    saved_png, saved_roi = config.YOLO_GRIPPER_EXCLUSION_MASK_PNG, config.YOLO_ROI_ENABLED
    try:
        config.YOLO_ROI_ENABLED = False
        yr._gripper_exclusion_mask.cache_clear()
        assert not yr._gripper_exclusion_mask(640, 640).any()
        config.YOLO_ROI_ENABLED = True
        config.YOLO_GRIPPER_EXCLUSION_MASK_PNG = "/nonexistent/mask.png"
        yr._gripper_exclusion_mask.cache_clear()
        try:
            yr._gripper_exclusion_mask(640, 640)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Missing mask file accepted")
    finally:
        config.YOLO_GRIPPER_EXCLUSION_MASK_PNG, config.YOLO_ROI_ENABLED = saved_png, saved_roi
        yr._gripper_exclusion_mask.cache_clear()
    require_current_gripper_mask({"yolo_gripper_exclusion_mask_version": 2})
    for old in ({"yolo_gripper_exclusion_mask_version": 1}, {}):
        try:
            require_current_gripper_mask(old)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Old gripper mask checkpoint accepted: {old}")


if __name__ == "__main__":
    main()
