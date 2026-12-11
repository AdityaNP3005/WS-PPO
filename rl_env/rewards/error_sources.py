from __future__ import annotations

"""GT target geometry and the GT EE→target error used by every reward term."""

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _gt_object_top_z_w(
    env: "ManagerBasedRLEnv",
    object_cfg: SceneEntityCfg,
    object_height_m: float = 0.10,
) -> torch.Tensor:
    """Cylinder top Z in world frame. CylinderCfg root pose is at the center."""
    return env.scene[object_cfg.name].data.root_pos_w[:, 2] + 0.5 * float(object_height_m)


def _gt_target_pos_w(
    env: "ManagerBasedRLEnv",
    object_cfg: SceneEntityCfg,
    object_height_m: float = 0.10,
    clearance_above_m: float = 0.12,
) -> torch.Tensor:
    """GT hover target: cylinder XY, cylinder top + clearance in Z."""
    target = env.scene[object_cfg.name].data.root_pos_w[:, :3].clone()
    target[:, 2] = _gt_object_top_z_w(env, object_cfg, object_height_m) + float(clearance_above_m)
    return target


def gt_task_target_pos_w(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """GT hover target [N,3] of the task cylinder with the configured geometry."""
    from config.task import GT_TARGET_CLEARANCE_ABOVE_CYLINDER_M, OBJECT_CYL_HEIGHT_M

    return _gt_target_pos_w(env, SceneEntityCfg("cylinder"), OBJECT_CYL_HEIGHT_M, GT_TARGET_CLEARANCE_ABOVE_CYLINDER_M)


def gt_target_error_w(env: "ManagerBasedRLEnv", ee_body_id: int) -> torch.Tensor:
    """GT target − EE [N,3], world frame (monitor/validator/C3/play sign).

    Reward terms use the opposite sign (_gt_ee_target_error_w = EE − target).
    """
    return gt_task_target_pos_w(env) - env.scene["robot"].data.body_pos_w[:, ee_body_id]


def _gt_ee_target_error_w(
    env: "ManagerBasedRLEnv",
    ee_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,
    object_height_m: float = 0.10,
    clearance_above_m: float = 0.12,
) -> torch.Tensor:
    """GT error ee_xyz - target_xyz in world frame, metres."""
    ee_pos_w = env.scene[ee_cfg.name].data.body_pos_w[:, ee_cfg.body_ids[0]]  # type: ignore[index]
    return ee_pos_w - _gt_target_pos_w(env, object_cfg, object_height_m, clearance_above_m)
