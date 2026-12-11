from __future__ import annotations

"""Reset-time object placement: the target object (and one of the obstacles) directly under
the gripper projection, with the configured XY/Z or fixed-radius randomization."""

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_PARKED_Z_M = -10.0  # inactive obstacles: far below the ground plane, out of reach and view


def place_cylinder_under_gripper(
    env: "ManagerBasedRLEnv",
    env_ids: torch.Tensor,
    robot_cfg: SceneEntityCfg,
    cylinder_cfg: SceneEntityCfg,
    obstacle_cfgs: list[SceneEntityCfg] | tuple = (),
    post_cfgs: list[SceneEntityCfg] | tuple = (),
    floor_z_m: float = 0.0,
    object_height_m: float = 0.10,
    clearance_m: float = 0.002,
    cylinder_floor_z_m: float = 0.0,
    x_offset_range_m: tuple[float, float] = (0.0, 0.0),
    y_offset_range_m: tuple[float, float] = (0.0, 0.0),
    z_offset_range_m: tuple[float, float] = (0.0, 0.0),
    ee_local_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radial_offset_m: float | None = None,
    anchor_xy_m: tuple[float, float] | None = None,
) -> None:
    """Place the obstacle on the floor + the cylinder on top of it, right under the gripper projection.

    - Obstacle (one of obstacle_cfgs per episode): XY = object XY, Z = floor + clearance
    - Cylinder: XY = gripper XY, Z = cylinder_floor_z_m + 0.5*height + clearance
    - anchor_xy_m set: XY = env origin + anchor instead of the gripper projection
      (the robot may start away from the object, e.g. outside the obstacle)
    """
    from isaaclab.assets import Articulation

    robot: Articulation = env.scene[robot_cfg.name]
    cylinder: RigidObject = env.scene[cylinder_cfg.name]

    ee_pos_w = robot.data.body_pos_w[env_ids, robot_cfg.body_ids[0]]  # type: ignore[index]
    ee_quat_w = robot.data.body_quat_w[env_ids, robot_cfg.body_ids[0]]  # type: ignore[index]
    target_pos_w = ee_pos_w.clone()
    if ee_local_offset_m != (0.0, 0.0, 0.0):
        offset_b = torch.tensor(ee_local_offset_m, device=env.device, dtype=target_pos_w.dtype).unsqueeze(0)
        offset_b = offset_b.repeat(target_pos_w.shape[0], 1)
        rot_mat = matrix_from_quat(ee_quat_w)
        offset_w = torch.bmm(rot_mat, offset_b.unsqueeze(-1)).squeeze(-1)
        target_pos_w = target_pos_w + offset_w
    if anchor_xy_m is not None:
        target_pos_w[:, :2] = env.scene.env_origins[env_ids, :2] + torch.tensor(
            anchor_xy_m, device=env.device, dtype=target_pos_w.dtype
        )
    if radial_offset_m is not None and float(radial_offset_m) > 0.0:
        # PLAY stress test: place the object at the FARTHEST trained distance (fixed radius),
        # but a RANDOM direction each reset — exercises the policy at the edge of its trained
        # range from every angle. Per-axis ranges above are ignored in this mode.
        ang = torch.empty((len(env_ids),), device=env.device, dtype=target_pos_w.dtype).uniform_(
            0.0, 2.0 * math.pi
        )
        target_pos_w[:, 0].add_(float(radial_offset_m) * torch.cos(ang))
        target_pos_w[:, 1].add_(float(radial_offset_m) * torch.sin(ang))
    else:
        if x_offset_range_m != (0.0, 0.0):
            target_pos_w[:, 0].add_(
                torch.empty((len(env_ids),), device=env.device, dtype=target_pos_w.dtype).uniform_(
                    float(x_offset_range_m[0]), float(x_offset_range_m[1])
                )
            )
        if y_offset_range_m != (0.0, 0.0):
            target_pos_w[:, 1].add_(
                torch.empty((len(env_ids),), device=env.device, dtype=target_pos_w.dtype).uniform_(
                    float(y_offset_range_m[0]), float(y_offset_range_m[1])
                )
            )
    z_offset = torch.zeros((len(env_ids),), device=env.device, dtype=target_pos_w.dtype)
    if z_offset_range_m != (0.0, 0.0):
        z_offset = torch.empty((len(env_ids),), device=env.device, dtype=target_pos_w.dtype).uniform_(
            float(z_offset_range_m[0]), float(z_offset_range_m[1])
        )
    target_pos_w[:, 2] = float(cylinder_floor_z_m) + 0.5 * float(object_height_m) + float(clearance_m) + z_offset

    # Place cylinder
    default_state_cyl = cylinder.data.default_root_state[env_ids].clone()
    quat_w_cyl = default_state_cyl[:, 3:7]
    pose_cyl = torch.cat([target_pos_w, quat_w_cyl], dim=-1)
    cylinder.write_root_pose_to_sim(pose_cyl, env_ids=env_ids)
    vel_w = torch.zeros((len(env_ids), 6), device=env.device, dtype=default_state_cyl.dtype)
    cylinder.write_root_velocity_to_sim(vel_w, env_ids=env_ids)

    # One obstacle per episode at the object XY (base on the floor), cycling per env; env i starts at
    # i % n so the set is balanced across envs. The others are parked far below the floor.
    if obstacle_cfgs:
        if getattr(env, "_obstacle_episode", None) is None:
            env._obstacle_episode = torch.arange(env.num_envs, device=env.device)
        active = env._obstacle_episode[env_ids] % len(obstacle_cfgs)
        env._obstacle_episode[env_ids] += 1
        if getattr(env, "_active_obstacle", None) is None:
            env._active_obstacle = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env._active_obstacle[env_ids] = active  # index into obstacle_cfgs, read by tools/play
        for index, obstacle_cfg in enumerate(obstacle_cfgs):
            obstacle: RigidObject = env.scene[obstacle_cfg.name]
            pos = target_pos_w.clone()
            pos[:, 2] = torch.where(active == index, float(floor_z_m) + float(clearance_m), _PARKED_Z_M)
            quat = obstacle.data.default_root_state[env_ids, 3:7]
            obstacle.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
            obstacle.write_root_velocity_to_sim(vel_w.clone(), env_ids=env_ids)
    if post_cfgs:
        _place_posts(env, env_ids, post_cfgs, target_pos_w[:, :2], float(floor_z_m) + float(clearance_m))


def _place_posts(env, env_ids, post_cfgs, target_xy: torch.Tensor, obstacle_root_z: float) -> None:
    """Posts around the target: post_cfgs = 5 floor posts (zones front, front, left, right, back) + the hanging top posts.

    Mode per episode (docs/PRD_RANDOM_POSTS.md section 8), env._post_mode 0 = bottom, 1 = top (env._last_post_mode keeps
    the finished episode's): bottom = 1-2 front posts (tall, just behind the lip: only the high path passes), top = no
    front post and 2-3 top posts hanging in front of the target (bottom end TOP_POST_BOTTOM_RANGE_M above the cavity
    floor: only the low path passes). 0-3 side/back posts in either mode. No floor post enters the open-gripper AABB
    above the target (+ POST_CLEARANCE_M) and side/back posts stay below the ~0.55 m EE travel height, so descending
    straight onto the target always works (tests/check_random_posts.py runs the oracle paths). Unused posts are parked
    below the floor; a floor post shorter than POST_MAX_HEIGHT_M sinks through the cavity floor.
    """
    from config.task import (GRIPPER_ENVELOPE_EE_W_M, OBSTACLE_ENCLOSURE_LOCAL_M, POST_CLEARANCE_M,
                             POST_FRONT_ACTIVE_RANGE, POST_FRONT_HEIGHT_RANGE_M, POST_HEIGHT_RANGE_M, POST_MAX_HEIGHT_M,
                             POST_MIN_GAP_M, POST_SIZE_M, POST_TOP_MODE_PROB, POST_ZONE_LIMITS_M, TOP_POST_ACTIVE_RANGE,
                             TOP_POST_BOTTOM_RANGE_M, TOP_POST_COUNT, TOP_POST_LENGTH_M, TOP_POST_ZONE_M)

    assert len(post_cfgs) == 5 + TOP_POST_COUNT, "zones are defined for 5 floor posts + the top posts"
    n, dev = len(env_ids), env.device
    u = lambda lo, hi, m=n: torch.empty(m, device=dev).uniform_(float(lo), float(hi))
    pick = lambda m, lo, hi: torch.rand(n, m, device=dev).argsort(1).argsort(1) < torch.randint(lo, hi + 1, (n, 1), device=dev)
    (gx_lo, gy_lo, _), (gx_hi, gy_hi, _) = GRIPPER_ENVELOPE_EE_W_M
    z, half, c = POST_ZONE_LIMITS_M, 0.5 * POST_SIZE_M, POST_CLEARANCE_M
    front_y = z["front_dy"]  # just behind the lip: nearer the target a tall post would touch the arm at the target
    sign = lambda m=n: torch.randint(0, 2, (m,), device=dev).float() * 2 - 1
    fdx = lambda m=n: sign(m) * u(*z["front_abs_dx"], m)
    dx = torch.stack([fdx(), fdx(), -u(-gx_lo + half + c, z["side_max"]), u(gx_hi + half + c, z["side_max"]),
                      u(-z["back_half_width"], z["back_half_width"])], 1)
    dy = torch.stack([u(*front_y), u(*front_y), u(-z["side_half_depth"], z["side_half_depth"]),
                      u(-z["side_half_depth"], z["side_half_depth"]), u(gy_hi + half + c, z["back_max"])], 1)
    for _ in range(100):  # the two front posts are the only pair whose zones overlap
        close = torch.hypot(dx[:, 0] - dx[:, 1], dy[:, 0] - dy[:, 1]) < POST_MIN_GAP_M
        if not close.any():
            break
        m = int(close.sum())
        dx[close, 1], dy[close, 1] = fdx(m), u(*front_y, m)
    if getattr(env, "_post_mode", None) is None:
        env._post_mode = torch.zeros(env.num_envs, dtype=torch.long, device=dev)
        env._last_post_mode = torch.zeros(env.num_envs, dtype=torch.long, device=dev)
    env._last_post_mode[env_ids] = env._post_mode[env_ids]
    top = torch.rand(n, device=dev) < POST_TOP_MODE_PROB
    env._post_mode[env_ids] = top.long()
    active = torch.cat([pick(2, *POST_FRONT_ACTIVE_RANGE) & ~top[:, None], pick(3, 0, 3)], 1)
    height = torch.empty(n, 5, device=dev).uniform_(*POST_HEIGHT_RANGE_M)
    height[:, :2] = torch.empty(n, 2, device=dev).uniform_(*POST_FRONT_HEIGHT_RANGE_M)  # front posts block the high path
    floor = obstacle_root_z + OBSTACLE_ENCLOSURE_LOCAL_M["floor_z"]
    center_z = torch.where(active, floor + height - 0.5 * POST_MAX_HEIGHT_M, torch.full_like(height, _PARKED_Z_M))

    # Top posts: |dx| <= abs_dx across the arm's lane, dy in the zone, centre gap >= POST_MIN_GAP_M (the later post of a
    # close pair is redrawn; a post still too close after the redraws stays parked).
    k = TOP_POST_COUNT
    t_active = pick(k, *TOP_POST_ACTIVE_RANGE) & top[:, None]
    tdx = torch.empty(n, k, device=dev).uniform_(-TOP_POST_ZONE_M["abs_dx"], TOP_POST_ZONE_M["abs_dx"])
    tdy = torch.empty(n, k, device=dev).uniform_(*TOP_POST_ZONE_M["dy"])
    earlier = torch.ones(k, k, device=dev).tril(-1).bool()
    for _ in range(200):
        gap = torch.hypot(tdx[:, :, None] - tdx[:, None], tdy[:, :, None] - tdy[:, None])
        bad = (t_active[:, :, None] & t_active[:, None] & earlier & (gap < POST_MIN_GAP_M)).any(2)
        if not bad.any():
            break
        m = int(bad.sum())
        tdx[bad] = u(-TOP_POST_ZONE_M["abs_dx"], TOP_POST_ZONE_M["abs_dx"], m)
        tdy[bad] = u(*TOP_POST_ZONE_M["dy"], m)
    t_active &= ~bad
    t_z = torch.where(t_active, floor + u(*TOP_POST_BOTTOM_RANGE_M)[:, None] + 0.5 * TOP_POST_LENGTH_M,
                      torch.full_like(tdx, _PARKED_Z_M))
    dx, dy, center_z = torch.cat([dx, tdx], 1), torch.cat([dy, tdy], 1), torch.cat([center_z, t_z], 1)
    quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(n, 4)
    for j, cfg in enumerate(post_cfgs):
        post: RigidObject = env.scene[cfg.name]
        pos = torch.stack([target_xy[:, 0] + dx[:, j], target_xy[:, 1] + dy[:, j], center_z[:, j]], 1)
        post.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
        post.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)
