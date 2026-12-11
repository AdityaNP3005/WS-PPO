"""Robot-obstacle collision counter, shared by training, play and inference.

Each obstacle has a <name>_contact ContactSensor filtered against all robot links (scene_cfg).
The monitor termination runs every control step, after physics and before resets; the
episode env's reset hands the finished episode's counts to env._last_obstacle_* and zeroes them.
- hits: control steps where contact starts (not in contact on the previous step)
- contact steps: control steps in contact
- axis steps (N,3): contact steps blamed on world x/y/z by the per-axis rule (rl_env/rewards/obstacle_blame.py)
- contact points (inference only, env._contact_point_log is a list and the sensors track contact points):
  one row per (env, robot link) in contact per step, CONTACT_POINT_FIELDS

Stale-contact guard (found 2026-10-18, .cache/probe_contact_stale.py): when a reset teleports an
obstacle (parks it or places it) while a robot link touches it, PhysX never reports the contact as
lost, so that sensor keeps returning the last force (matrix and net) every step, across episodes,
until a new real contact on that obstacle. obstacle_forces() snapshots each obstacle's reading when
an episode closes and treats a reading bit-identical to the snapshot as no contact; the first
different reading (a real contact, or the true release) clears the flag.
"""

import torch

from config.task import OBSTACLE_CONTACT_FORCE_THRESHOLD_N

# Robot links in the order of each sensor's filter_prim_paths_expr (= force_matrix_w link axis).
ROBOT_LINK_NAMES = [
    "base_link", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
] + [f"{side}_{part}" for part in ("outer_knuckle", "outer_finger", "inner_finger", "inner_knuckle")
     for side in ("left", "right")] + ["robotiq_base_link"]
# pos_l = obstacle-local frame (docs/REWARD_DESIGN.md per-axis blame box: +x = open face, z up);
# pos_o = world axes, origin at the target object (scene "cylinder" root).
# push = force the robot link exerts on the obstacle (world, N); ee_v = EE linear velocity (world, m/s).
# cam_* = the contact point in the wrist camera this step: pixel (u right, v down), depth along the optical
# axis (m, <= 0 behind the camera), the rendered distance_to_image_plane at that pixel (NaN outside), and
# push_c = push in the camera frame (ROS: x right, y down, z along the optical axis); obj_* = the target
# object's centre in the same camera (reference: YOLO sees it, so it must land inside the image).
# pre<k>_view = on a contact onset row only (link not in contact on the previous step): the same point seen
# by the wrist camera k control steps earlier (that step's pose and depth image), coded as
# PRE_CONTACT_VIEWS; NaN on other rows.
CONTACT_POINT_FIELDS = ("env", "episode", "step", "obstacle", "link", "x_w", "y_w", "z_w",
                        "x_l", "y_l", "z_l", "force_n", "blame_x", "blame_y", "blame_z", "x_o", "y_o", "z_o",
                        "push_x", "push_y", "push_z", "ee_vx", "ee_vy", "ee_vz",
                        "cam_u", "cam_v", "cam_z", "cam_depth", "push_cx", "push_cy", "push_cz",
                        "obj_u", "obj_v", "obj_z", "pre5_view", "pre10_view", "pre20_view")
PRE_CONTACT_STEPS = (5, 10, 20)
# visible: rendered surface within tol of the point; occluded: nearer surface; see_through: the rendered
# surface lies beyond the point (nothing drawn there, e.g. collision geometry without a visual mesh).
PRE_CONTACT_VIEWS = ("visible", "occluded", "see_through", "outside_fov", "behind_camera", "no_history")
PRE_CONTACT_TOL_M = 0.02  # same as evaluation.inference_run.VISIBLE_TOL_M
_HISTORY_STRIDE = 4  # depth history kept at 1/4 resolution (160x160 for the 640x640 camera)


def _counters(env):
    if getattr(env, "_obstacle_hits", None) is None:
        zeros = lambda dtype: torch.zeros(env.num_envs, dtype=dtype, device=env.device)
        env._obstacle_hits, env._obstacle_contact_steps = zeros(torch.long), zeros(torch.long)
        env._last_obstacle_hits, env._last_obstacle_contact_steps = zeros(torch.long), zeros(torch.long)
        env._obstacle_in_contact = zeros(torch.bool)
        env._obstacle_episode_serial = zeros(torch.long)
        env._obstacle_axis_steps = torch.zeros(env.num_envs, 3, dtype=torch.long, device=env.device)
        env._last_obstacle_axis_steps = torch.zeros_like(env._obstacle_axis_steps)
    return env


def _obstacle_names(env):
    """Every body the counter watches: the obstacle set, then the random posts (docs/PRD_RANDOM_POSTS.md)."""
    params = env.cfg.events.place_cylinder_under_gripper.params
    return [cfg.name for cfg in (*params.get("obstacle_cfgs", ()), *params.get("post_cfgs", ()))]


def obstacle_forces(env) -> dict[str, torch.Tensor]:
    """{obstacle name: (N, 1, links, 3) robot-link contact forces}, stale post-reset readings zeroed."""
    stale = getattr(env, "_obstacle_stale", None) or {}
    out = {}
    for name in _obstacle_names(env):
        forces = env.scene.sensors[f"{name}_contact"].data.force_matrix_w  # (N, 1, links, 3)
        if name in stale:
            snapshot, flag = stale[name]
            flag &= (forces == snapshot).flatten(1).all(dim=1)  # in place: a changed reading clears it for good
            forces = torch.where(flag[:, None, None, None], torch.zeros_like(forces), forces)
        out[name] = forces
    return out


def obstacle_contact_now(env) -> torch.Tensor:
    """(num_envs,) bool: any robot link pushes on any obstacle harder than the threshold."""
    hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for forces in obstacle_forces(env).values():
        hit |= forces.norm(dim=-1).flatten(1).amax(dim=1) > OBSTACLE_CONTACT_FORCE_THRESHOLD_N
    return hit


def obstacle_contact_monitor(env, ee_cfg=None) -> torch.Tensor:
    """Termination term that only counts; it never ends an episode.

    shortcut: samples the last physics substep of each control step, so a touch shorter than one
    substep (1/60 s) is missed; read force_matrix_w per substep if that matters.
    """
    _counters(env)
    now = obstacle_contact_now(env)
    link_was = getattr(env, "_obstacle_link_in_contact", None)  # (N, obstacles, links) previous step
    env._obstacle_hits += now & ~env._obstacle_in_contact
    env._obstacle_contact_steps += now
    env._obstacle_in_contact = now
    blame = torch.zeros(env.num_envs, 3, dtype=torch.bool, device=env.device)
    if ee_cfg is not None and _obstacle_names(env):
        from rl_env.rewards.obstacle_blame import obstacle_blame_w  # lazy: it imports this module
        blame = obstacle_blame_w(env, ee_cfg)
        env._obstacle_axis_steps += blame
    logging = isinstance(getattr(env, "_contact_point_log", None), list) and _tracks_points(env)
    if logging:
        if now.any():
            _log_contact_points(env, blame, ee_cfg, link_was)
        env._obstacle_link_in_contact = torch.stack(
            [f[:, 0].norm(dim=-1) > OBSTACLE_CONTACT_FORCE_THRESHOLD_N for f in obstacle_forces(env).values()], dim=1)
        _push_camera_history(env)
    return torch.zeros_like(now)


def _push_camera_history(env) -> None:
    """Ring buffer of the last max(PRE_CONTACT_STEPS)+1 wrist-camera poses and (decimated) depth images."""
    camera = env.scene.sensors.get("wrist_camera")
    if camera is None or "distance_to_image_plane" not in camera.data.output:
        return
    depth = camera.data.output["distance_to_image_plane"][:, ::_HISTORY_STRIDE, ::_HISTORY_STRIDE, 0]
    if getattr(env, "_cam_hist", None) is None:
        n, size = env.num_envs, max(PRE_CONTACT_STEPS) + 1
        env._cam_hist = {"depth": torch.zeros((n, size) + depth.shape[1:], dtype=torch.float16, device=env.device),
                         "pos": torch.zeros(n, size, 3, device=env.device),
                         "quat": torch.zeros(n, size, 4, device=env.device), "t": 0, "size": size}
    hist = env._cam_hist
    slot = hist["t"] % hist["size"]
    hist["depth"][:, slot] = depth.clamp(max=60000.0).half()  # fp16: no inf, far = 60 km
    hist["pos"][:, slot] = camera.data.pos_w
    hist["quat"][:, slot] = camera.data.quat_w_ros
    hist["t"] += 1


def _pre_contact_views(env, envs, pos_w) -> torch.Tensor:
    """(E, len(PRE_CONTACT_STEPS)) PRE_CONTACT_VIEWS codes of world points k steps earlier."""
    from isaaclab.utils.math import quat_apply_inverse

    hist = getattr(env, "_cam_hist", None)
    out = torch.full((len(envs), len(PRE_CONTACT_STEPS)), float(PRE_CONTACT_VIEWS.index("no_history")),
                     device=pos_w.device)
    camera = env.scene.sensors.get("wrist_camera")
    if hist is None or camera is None:
        return out
    k_mat = camera.data.intrinsic_matrices[envs]
    h, w = hist["depth"].shape[2:]
    for j, k in enumerate(PRE_CONTACT_STEPS):
        if k > hist["t"]:
            continue
        slot = (hist["t"] - k) % hist["size"]  # this step is not pushed yet: t-k is k steps ago
        p_cam = quat_apply_inverse(hist["quat"][envs, slot], pos_w - hist["pos"][envs, slot])
        uvw = torch.einsum("eij,ej->ei", k_mat, p_cam)
        z = p_cam[:, 2]
        u, v = uvw[:, 0] / z / _HISTORY_STRIDE, uvw[:, 1] / z / _HISTORY_STRIDE
        inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        rendered = hist["depth"][envs, slot, v.clamp(0, h - 1).long(), u.clamp(0, w - 1).long()].float()
        code = torch.where(rendered < z - PRE_CONTACT_TOL_M, 1.0, torch.where(rendered > z + PRE_CONTACT_TOL_M, 2.0, 0.0))
        code = torch.where(inside, code, torch.where(z > 0, 3.0, 4.0))
        # The frame must belong to this episode (episode_length_buf counts this episode's steps).
        out[:, j] = torch.where(env.episode_length_buf[envs] > k, code, float(PRE_CONTACT_VIEWS.index("no_history")))
    return out


def _tracks_points(env) -> bool:
    return all(env.scene.sensors[f"{n}_contact"].data.contact_pos_w is not None for n in _obstacle_names(env))


def _log_contact_points(env, blame, ee_cfg=None, link_was=None) -> None:
    """Append one CONTACT_POINT_FIELDS row per (env, robot link) pushing on an obstacle this step."""
    from isaaclab.utils.math import quat_apply_inverse

    for k, (name, forces) in enumerate(obstacle_forces(env).items()):
        magnitude = forces[:, 0].norm(dim=-1)  # (N, links)
        envs, links = torch.nonzero(magnitude > OBSTACLE_CONTACT_FORCE_THRESHOLD_N, as_tuple=True)
        if envs.numel() == 0:
            continue
        # Average contact point of that link pair (NaN if PhysX reported no point).
        pos_w = env.scene.sensors[f"{name}_contact"].data.contact_pos_w[envs, 0, links]
        body = env.scene[name].data
        pos_l = quat_apply_inverse(body.root_quat_w[envs], pos_w - body.root_pos_w[envs])
        pos_o = pos_w - env.scene["cylinder"].data.root_pos_w[envs]
        push = forces[envs, 0, links]  # force_matrix_w = force on the obstacle (sensor body) from the link
        ee_v = (env.scene[ee_cfg.name].data.body_lin_vel_w[envs, ee_cfg.body_ids[0]] if ee_cfg is not None
                else torch.full_like(pos_w, float("nan")))
        cam = _camera_view(env, envs, pos_w, push, env.scene["cylinder"].data.root_pos_w[envs])
        onset = torch.ones_like(envs, dtype=torch.bool) if link_was is None else ~link_was[envs, k, links]
        pre = torch.full((len(envs), len(PRE_CONTACT_STEPS)), float("nan"), device=pos_w.device)
        if onset.any():
            pre[onset] = _pre_contact_views(env, envs[onset], pos_w[onset])
        ids = torch.stack([envs, env._obstacle_episode_serial[envs], env.episode_length_buf[envs],
                           torch.full_like(envs, k), links], dim=1)
        env._contact_point_log.append(torch.cat(
            [ids.float(), pos_w, pos_l, magnitude[envs, links, None], blame[envs].float(), pos_o, push, ee_v, cam, pre],
            dim=1).cpu())


def _camera_view(env, envs, pos_w, push_w, obj_w) -> torch.Tensor:
    """(E,10) [u, v, depth along the optical axis, rendered depth at that pixel, push in camera frame,
    object u, v, depth] in each env's wrist camera; NaN without a camera, rendered depth NaN outside."""
    from isaaclab.utils.math import quat_apply_inverse

    out = torch.full((len(envs), 10), float("nan"), device=pos_w.device)
    camera = env.scene.sensors.get("wrist_camera")
    if camera is None or "distance_to_image_plane" not in camera.data.output:
        return out
    data = camera.data
    def project(points):
        p_cam = quat_apply_inverse(data.quat_w_ros[envs], points - data.pos_w[envs])  # ROS: x right, y down, z fwd
        uvw = torch.einsum("eij,ej->ei", data.intrinsic_matrices[envs], p_cam)
        return uvw[:, 0] / p_cam[:, 2], uvw[:, 1] / p_cam[:, 2], p_cam[:, 2]

    u, v, z = project(pos_w)
    depth_img = data.output["distance_to_image_plane"]  # (N, H, W, 1)
    h, w = depth_img.shape[1:3]
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ui, vi = u.clamp(0, w - 1).long(), v.clamp(0, h - 1).long()
    rendered = torch.where(inside, depth_img[envs, vi, ui, 0], torch.full_like(z, float("nan")))
    push_c = quat_apply_inverse(data.quat_w_ros[envs], push_w)
    out[:] = torch.cat([torch.stack([u, v, z, rendered], dim=1), push_c, torch.stack(project(obj_w), dim=1)], dim=1)
    return out


def close_obstacle_episode(env, env_ids) -> None:
    """Before reset: keep the finished episode's counts in env._last_obstacle_*, start from zero."""
    _counters(env)
    env._last_obstacle_hits[env_ids] = env._obstacle_hits[env_ids]
    env._last_obstacle_contact_steps[env_ids] = env._obstacle_contact_steps[env_ids]
    env._last_obstacle_axis_steps[env_ids] = env._obstacle_axis_steps[env_ids]
    env._obstacle_axis_steps[env_ids] = 0
    env._obstacle_hits[env_ids] = 0
    env._obstacle_contact_steps[env_ids] = 0
    env._obstacle_in_contact[env_ids] = False
    env._obstacle_episode_serial[env_ids] += 1
    # The reset about to run teleports the obstacles: snapshot the readings PhysX will keep repeating.
    if getattr(env, "_obstacle_stale", None) is None:
        env._obstacle_stale = {}
    for name in _obstacle_names(env):
        forces = env.scene.sensors[f"{name}_contact"].data.force_matrix_w
        snapshot, flag = env._obstacle_stale.setdefault(
            name, (torch.zeros_like(forces), torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)))
        snapshot[env_ids] = forces[env_ids]
        flag[env_ids] = forces[env_ids].norm(dim=-1).flatten(1).amax(dim=1) > 0
