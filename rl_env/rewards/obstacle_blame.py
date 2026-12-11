"""Which Cartesian action axis is to blame for a robot-obstacle contact.

Used by the obstacle_contact_x/y/z reward terms (OBSTACLE_PENALTY_ATTRIBUTION=axis); the rule and
why it is position-based, not contact-normal-based, are in docs/REWARD_DESIGN.md ("per-axis blame").

An axis is guilty when the gripper box (EE point + GRIPPER_ENVELOPE_EE_W_M) leaves the safe
corridor along that axis:
- at the front lip (gripper overlaps the lip in depth, not yet fully inside):
  below the sill top / above the top lip -> Z; beside the opening -> lateral axis.
  Depth is never guilty here: moving forward is the task.
- fully inside the cavity: past the back wall -> depth axis; past a side wall -> lateral axis;
  below the floor / above the ceiling -> Z.
No guilty axis while in contact (an arm link, or clutter inside the box) -> every axis whose
contact-force component is at least FALLBACK_FORCE_RATIO of the largest one (an oblique push
blames both axes instead of flipping between them step to step).
"""

import itertools

import torch

from config.task import GRIPPER_ENVELOPE_EE_W_M, OBSTACLE_ENCLOSURE_LOCAL_M

FALLBACK_FORCE_RATIO = 0.5


def local_blame(lo: torch.Tensor, hi: torch.Tensor, box: dict = OBSTACLE_ENCLOSURE_LOCAL_M) -> torch.Tensor:
    """lo/hi [N,3]: gripper AABB in obstacle-local metres -> [N,3] bool guilty, local axes (depth x, lateral y, z)."""
    inside = hi[:, 0] <= box["lip_inner_x"]
    at_lip = (lo[:, 0] < box["front_x"]) & ~inside
    beyond = lambda half: (hi[:, 1] > half) | (lo[:, 1] < -half)
    x = inside & (lo[:, 0] < box["back_x"])
    y = (at_lip & beyond(box["opening_half_y"])) | (inside & beyond(box["cavity_half_y"]))
    z = (at_lip & ((lo[:, 2] < box["opening_z"][0]) | (hi[:, 2] > box["opening_z"][1]))) | (
        inside & ((lo[:, 2] < box["floor_z"]) | (hi[:, 2] > box["ceiling_z"])))
    return torch.stack([x, y, z], dim=1)


def local_to_world_blame(blame_local: torch.Tensor, local_axes_w: torch.Tensor) -> torch.Tensor:
    """local_axes_w [N,3,3]: column i = obstacle local axis i in world. Move each local verdict to its world axis."""
    world_axis = local_axes_w.abs().argmax(dim=1)  # [N,3]: world axis of local axis i
    return torch.zeros_like(blame_local).scatter_(1, world_axis, blame_local)


def blame_with_fallback(blame_w: torch.Tensor, contact: torch.Tensor, force_w: torch.Tensor) -> torch.Tensor:
    """[N,3] bool: guilty world axes on contact steps; no corridor violation -> the large |force| axes."""
    magnitude = force_w.abs()
    dominant = magnitude >= FALLBACK_FORCE_RATIO * magnitude.amax(dim=1, keepdim=True)
    blame_w = torch.where(blame_w.any(dim=1, keepdim=True), blame_w, dominant)
    return blame_w & contact[:, None]


def obstacle_blame_w(env, ee_cfg) -> torch.Tensor:
    """[N,3] bool guilty world axes this step (all False without contact)."""
    from isaaclab.utils.math import quat_apply, quat_apply_inverse
    from rl_env.obstacle_contacts import obstacle_contact_now, obstacle_forces

    obstacle_cfgs = env.cfg.events.place_cylinder_under_gripper.params.get("obstacle_cfgs", ())
    n = env.num_envs
    ee = env.scene[ee_cfg.name].data.body_pos_w[:, ee_cfg.body_ids[0]]
    active = getattr(env, "_active_obstacle", None)
    active = torch.zeros(n, dtype=torch.long, device=env.device) if active is None else active
    pos = torch.stack([env.scene[c.name].data.root_pos_w for c in obstacle_cfgs], 1)[torch.arange(n), active]
    quat = torch.stack([env.scene[c.name].data.root_quat_w for c in obstacle_cfgs], 1)[torch.arange(n), active]
    # Gripper box corners -> obstacle local frame -> local AABB.
    lo_w, hi_w = (torch.tensor(v, device=env.device) for v in GRIPPER_ENVELOPE_EE_W_M)
    corners = torch.stack([torch.where(torch.tensor(s, device=env.device).bool(), hi_w, lo_w)
                           for s in itertools.product((0, 1), repeat=3)])  # [8,3]
    pts = ee[:, None] + corners[None]  # [N,8,3]
    q8 = quat[:, None].expand(n, 8, 4)
    local = quat_apply_inverse(q8.reshape(-1, 4), (pts - pos[:, None]).reshape(-1, 3)).reshape(n, 8, 3)
    blame_l = local_blame(local.min(dim=1).values, local.max(dim=1).values)
    eye = torch.eye(3, device=env.device)
    axes_w = torch.stack([quat_apply(quat, eye[i].expand(n, 3)) for i in range(3)], dim=2)  # [N,3,3]
    # Contact test and force: the hit counter's readings (stale post-reset contacts already removed).
    force_w = sum(forces.sum(dim=(1, 2)) for forces in obstacle_forces(env).values())
    return blame_with_fallback(local_to_world_blame(blame_l, axes_w), obstacle_contact_now(env), force_w)


def obstacle_contact_axis(env, axis: int, ee_cfg) -> torch.Tensor:
    """Reward term: 1.0 on contact steps where world `axis` is guilty, else 0."""
    return obstacle_blame_w(env, ee_cfg)[:, axis].float()
