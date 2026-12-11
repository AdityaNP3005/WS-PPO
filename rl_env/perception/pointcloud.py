"""Wrist-camera point cloud -> region features for arms 3/4 (docs/PRD_REGION_FEATURES.md).

depth -> stride grid -> drop the grown gripper mask and the YOLO object bbox -> unproject (Isaac Lab) -> world
-> drop the floor (point height in the robot base frame) and points beyond the sensor range -> EE frame (keep_mask)
-> closeness exp(-max(0, d - REGION_GRIPPER_REACH_M) / REGION_CLOSENESS_M) per point, 1 = touching the gripper
-> max per region of a REGION_ROWS x REGION_COLS split of image rows 0..REGION_IMAGE_ROWS_PX-1 (the rows below are the
gripper). VecNormalize leaves these 0-1 values unscaled.
Needs cfg.scene.wrist_camera.update_latest_camera_pose = True (set with the POINT_CLOUD flag).
"""
import torch
import torch.nn.functional as F

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, transform_points, unproject_depth

from config import YOLO_CACHE_NORM_PX
from config.perception import (
    POINT_CLOUD_FLOOR_CLEARANCE_M, POINT_CLOUD_FLOOR_IN_BASE_M, POINT_CLOUD_GRIPPER_MASK_GROW_CELLS,
    POINT_CLOUD_MAX_DEPTH_M, POINT_CLOUD_OBJECT_BOX_MARGIN, POINT_CLOUD_STRIDE, REGION_CLOSENESS_M, REGION_COLS,
    REGION_GRIPPER_REACH_M, REGION_IMAGE_ROWS_PX, REGION_ROWS,
)
from rl_env.perception.yolo_cache import _get_yolo_detection_cache
from rl_env.perception.yolo_runtime import _gripper_exclusion_mask


def keep_mask(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg):
    """(world points [N, h*w, 3], EE-frame points [N, h*w, 3], kept [N, h*w]) on the stride grid."""
    camera, robot, s = env.scene.sensors[sensor_cfg.name], env.scene[asset_cfg.name], POINT_CLOUD_STRIDE
    depth = camera.data.output["distance_to_image_plane"][..., 0][:, ::s, ::s]
    n, h, w = depth.shape
    K = camera.data.intrinsic_matrices.clone()
    K[:, :2, :] /= s  # pixel u = s*u' -> fx/s, cx/s (exact)
    # unproject_depth flattens column-major (it transposes H, W first); reorder to row-major pixel order.
    pts_w = transform_points(unproject_depth(depth, K).view(n, w, h, 3).transpose(1, 2).reshape(n, h * w, 3),
                             camera.data.pos_w, camera.data.quat_w_ros)
    ee_p, ee_q = robot.data.body_pos_w[:, asset_cfg.body_ids[0]], robot.data.body_quat_w[:, asset_cfg.body_ids[0]]
    pts_ee = quat_apply_inverse(ee_q.unsqueeze(1).expand(-1, h * w, -1), pts_w - ee_p.unsqueeze(1))
    if getattr(env, "_pointcloud_grid", None) is None:  # static per run: gripper-mask keep and grid pixels
        H, W = camera.data.output["distance_to_image_plane"].shape[1:3]
        v, u = torch.meshgrid(torch.arange(h, device=env.device) * s, torch.arange(w, device=env.device) * s, indexing="ij")
        gripper = torch.as_tensor(_gripper_exclusion_mask(H, W), device=env.device)[::s, ::s].float()[None, None]
        g = POINT_CLOUD_GRIPPER_MASK_GROW_CELLS  # the fingers settle a few px off the reset-pose mask render
        gripper = F.max_pool2d(gripper, 2 * g + 1, 1, g) > 0
        env._pointcloud_grid = (~gripper.reshape(-1), torch.stack([u.reshape(-1), v.reshape(-1)], -1).float())
    keep_px, uv = env._pointcloud_grid
    cache = _get_yolo_detection_cache(env, sensor_cfg)  # same detection the policy observation uses
    half = cache["size_norm"] * YOLO_CACHE_NORM_PX * (0.5 + POINT_CLOUD_OBJECT_BOX_MARGIN) + s
    on_object = ((uv - (cache["center_norm"] * YOLO_CACHE_NORM_PX).unsqueeze(1)).abs() <= half.unsqueeze(1)).all(-1)
    z_base = pts_w[..., 2] - robot.data.root_pos_w[:, 2:3]
    keep = (keep_px & ~(on_object & (cache["has_det"] > 0.5).unsqueeze(1)) & torch.isfinite(pts_w).all(-1)
            & (depth.reshape(n, -1) <= POINT_CLOUD_MAX_DEPTH_M)
            & (z_base > POINT_CLOUD_FLOOR_IN_BASE_M + POINT_CLOUD_FLOOR_CLEARANCE_M))
    return pts_w, pts_ee, keep


def region_features_obs(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """[N, REGION_ROWS * REGION_COLS] max closeness per image region (1 = at the gripper reach); no kept point -> 0."""
    _, pts_ee, keep = keep_mask(env, sensor_cfg, asset_cfg)
    env._pointcloud_counts = keep.sum(1)  # logged by the training monitor
    n, side = keep.shape[0], int(keep.shape[1] ** 0.5)  # square stride grid (80 for 640 px / stride 8)
    rows = REGION_IMAGE_ROWS_PX // POINT_CLOUD_STRIDE  # 60 grid rows above the gripper
    d = (pts_ee.norm(dim=-1).nan_to_num(nan=1e3, posinf=1e3) - REGION_GRIPPER_REACH_M).clamp(min=0)
    c = (torch.exp(-d / REGION_CLOSENESS_M) * keep).view(n, side, side)[:, :rows]  # dropped points -> 0
    r, k = REGION_ROWS, REGION_COLS
    return c.reshape(n, r, rows // r, k, side // k).amax(dim=(2, 4)).reshape(n, r * k)
