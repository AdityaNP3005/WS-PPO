"""PRD random posts P1 and section 8 T2 (docs/PRD_RANDOM_POSTS.md): placement, solvability, post contacts, obs1-5.

1. Placement, every env over --rounds full resets: floor-post zones, heights, gaps, clear of the open-gripper AABB
   above the target and of the object; mode rules (bottom: 1-2 front posts, no top post; top: no front post, 2-3
   hanging top posts in their zone); top mode share ~POST_TOP_MODE_PROB.
2. Oracle paths (GT, no policy) at EE 0.543 m (fingertips 3 cm above the tallest side/back post), half the envs on a
   solving path: bottom = around the front posts in the POST_DETOUR_DX_M lane, top = straight under the top posts;
   then descend: stay-20 in the 1 mm band with no robot-obstacle contact in every scene. The other half takes the path
   the other mode needs (bottom straight into the front posts, top over the front-post zone at EE 0.693 m), which must
   never solve the scene; touches are reported. A scripted over-the-posts path stalls short of some targets without
   any contact (docs/VALIDATION.md 2026-11-05), so it is not used to prove the bottom mode.
3. Contact: post0 placed in front of the left fingers (an open gripper straddles a centred post) at a height the
   fingertips cannot clear; move forward above the sill:
   the post sensor, the hit counter and the per-axis blame (force fallback, y) all register; no box contact.
   3b: the same for a top post hung low enough to touch at the 0.543 m travel height.
4. After a reset the counter starts clean (stale-contact guard covers the posts).
Also reports the YOLO detection rate with posts (start pose and along the oracle path) and saves env 0 views.
Usage: isaaclab.sh -p tests/check_random_posts.py --headless --enable_cameras [--num-envs=64] [--rounds=4]
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: F401  (before Kit: its cv2 dir on sys.path shadows `config`)
from isaaclab.app import AppLauncher

opt = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
NUM_ENVS, ROUNDS = int(opt.get("num-envs", 64)), int(opt.get("rounds", 4))
from types import SimpleNamespace
from config.training import PLAY_DEFAULTS
from evaluation.inference_bootstrap import apply_runtime_defaults, configure_inference_detector, configure_inference_device
_rt = SimpleNamespace(mode="cartesian")
apply_runtime_defaults(_rt, PLAY_DEFAULTS)
configure_inference_device(_rt)
configure_inference_detector(_rt)
sys.argv = [sys.argv[0], "--headless", "--enable_cameras"]
import argparse
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
app = AppLauncher(parser.parse_args()).app

import cv2
import torch

import rl_env  # noqa: F401
from config import CARTESIAN_ACTION_DEFAULTS
from config.task import (
    GRIPPER_ENVELOPE_EE_W_M, GT_SUCCESS_XY_TOL_M, GT_SUCCESS_Z_TOL_M, OBJECT_CYL_RADIUS_M, OBSTACLE_ENCLOSURE_LOCAL_M,
    OBSTACLE_EVAL_USDS, OBSTACLE_TRAIN_USDS, POST_CLEARANCE_M, POST_HEIGHT_RANGE_M, POST_MAX_HEIGHT_M, POST_MIN_GAP_M,
    POST_DETOUR_DX_M, POST_FRONT_ACTIVE_RANGE, POST_FRONT_HEIGHT_RANGE_M, POST_SIZE_M, POST_TOP_MODE_PROB, POST_ZONE_LIMITS_M,
    SCRIPTED_STAY_STEPS_REQUIRED, TOP_POST_ACTIVE_RANGE, TOP_POST_BOTTOM_RANGE_M, TOP_POST_LENGTH_M, TOP_POST_ZONE_M,
)
from config.task import OBSTACLE_CONTACT_FORCE_THRESHOLD_N
from rl_env.env import UR10eEnvCfg
from rl_env.env.factory import make_isaac_env
from rl_env.env.runtime import EE_LINK_NAME
from rl_env.env.scene_cfg import POST_NAMES, TOP_POST_NAMES, set_obstacles
from rl_env.obstacle_contacts import obstacle_contact_now, obstacle_forces
from rl_env.project_config import TRAIN_ENV_ID
from rl_env.rewards.error_sources import gt_target_error_w
from rl_env.success_metrics import per_axis_in_band
from isaaclab.managers import SceneEntityCfg

OUT = Path("play_outputs/check_random_posts")
OUT.mkdir(parents=True, exist_ok=True)
cfg = UR10eEnvCfg()
set_obstacles(cfg, OBSTACLE_TRAIN_USDS + OBSTACLE_EVAL_USDS)
boxes = [c.name for c in cfg.events.place_cylinder_under_gripper.params["obstacle_cfgs"]]
env = make_isaac_env(cfg, TRAIN_ENV_ID, num_envs=NUM_ENVS, seed=0, device="cuda:0")
e = env.unwrapped
scene, dev = e.scene, e.device
ee = SceneEntityCfg("robot", body_names=[EE_LINK_NAME])
ee.resolve(scene)
ee_id = ee.body_ids[0]
step_m = float(CARTESIAN_ACTION_DEFAULTS["position_scale_m"][0])
fails = []


def check(ok, text):
    print(("[PASS] " if ok else "[FAIL] ") + text, flush=True)
    if not ok:
        fails.append(text)


def posts():
    """[N, 5, 3] post centres, [N, 5] active, target [N, 3], active box root z [N]."""
    pos = torch.stack([scene[n].data.root_pos_w for n in POST_NAMES], 1)
    root_z = torch.stack([scene[b].data.root_pos_w[:, 2] for b in boxes], 1).amax(1)  # the placed box (others parked)
    return pos, pos[..., 2] > -5.0, scene["cylinder"].data.root_pos_w, root_z


def ee_pos():
    return scene["robot"].data.body_pos_w[:, ee_id]


# 1. Placement rules.
(gx_lo, gy_lo, _), (gx_hi, gy_hi, _) = GRIPPER_ENVELOPE_EE_W_M
half, c, z = 0.5 * POST_SIZE_M, POST_CLEARANCE_M, POST_ZONE_LIMITS_M
eps = 1e-4
rule_bad, scenes, top_scenes = 0, 0, 0
first_touch, first_touch_ex = {}, []
right_ok, swap_touch, det_start, det_path = [], [], [], []
per_mode = {0: [0, 0], 1: [0, 0]}  # mode -> [clean right-path scenes, scenes]
swap_mode = {0: [0, 0, 0], 1: [0, 0, 0]}  # mode -> [clean other-path scenes, touched, scenes]
per_box = {b: [0, 0] for b in boxes}
for rnd in range(ROUNDS):
    env.reset()
    zero = torch.zeros(env.action_space.shape, device=dev)
    env.step(zero)  # render once after the reset
    pos, act, tgt, root_z = posts()
    top_pos = torch.stack([scene[n].data.root_pos_w for n in TOP_POST_NAMES], 1)
    t_act = top_pos[..., 2] > -5.0
    mode = e._post_mode.clone()
    floor = root_z + OBSTACLE_ENCLOSURE_LOCAL_M["floor_z"]
    d = pos[..., :2] - tgt[:, None, :2]
    dx, dy = d[..., 0], d[..., 1]
    top = pos[..., 2] + 0.5 * POST_MAX_HEIGHT_M - floor[:, None]
    ok = torch.ones(NUM_ENVS, dtype=torch.bool, device=dev)
    fy, fx = z["front_dy"], z["front_abs_dx"]
    zone = [(dx.abs() >= fx[0] - eps) & (dx.abs() <= fx[1] + eps) & (dy >= fy[0] - eps) & (dy <= fy[1] + eps)] * 2 + [
        (dx <= gx_lo - half - c + eps) & (dx >= -z["side_max"] - eps) & (dy.abs() <= z["side_half_depth"] + eps),
        (dx >= gx_hi + half + c - eps) & (dx <= z["side_max"] + eps) & (dy.abs() <= z["side_half_depth"] + eps),
        (dx.abs() <= z["back_half_width"] + eps) & (dy >= gy_hi + half + c - eps) & (dy <= z["back_max"] + eps)]
    for k in range(5):
        ok &= ~act[:, k] | zone[k][:, k]
    lo_h = torch.tensor([POST_FRONT_HEIGHT_RANGE_M[0]] * 2 + [POST_HEIGHT_RANGE_M[0]] * 3, device=dev)
    hi_h = torch.tensor([POST_FRONT_HEIGHT_RANGE_M[1]] * 2 + [POST_HEIGHT_RANGE_M[1]] * 3, device=dev)
    ok &= (~act | ((top >= lo_h - eps) & (top <= hi_h + eps))).all(1)
    gap = (pos[:, :, None, :2] - pos[:, None, :, :2]).norm(dim=-1) + torch.eye(5, device=dev) * 9
    ok &= ~(act[:, :, None] & act[:, None, :] & (gap < POST_MIN_GAP_M - eps)).any((1, 2))
    inside_x = (dx + half > gx_lo - c + eps) & (dx - half < gx_hi + c - eps)
    inside_y = (dy + half > gy_lo - c + eps) & (dy - half < gy_hi + c - eps)
    ok &= ~(act & inside_x & inside_y).any(1)
    ok &= ~(act & (d.norm(dim=-1) < OBJECT_CYL_RADIUS_M + half)).any(1)
    # Mode rules: bottom = 1-2 front posts and no top post; top = no front post, 2-3 top posts in their zone.
    n_front, n_top = act[:, :2].sum(1), t_act.sum(1)
    lo_f, hi_f = POST_FRONT_ACTIVE_RANGE
    lo_t, hi_t = TOP_POST_ACTIVE_RANGE
    ok &= torch.where(mode == 0, (n_front >= lo_f) & (n_front <= hi_f) & (n_top == 0),
                      (n_front == 0) & (n_top >= lo_t) & (n_top <= hi_t))
    td = top_pos[..., :2] - tgt[:, None, :2]
    t_bottom = top_pos[..., 2] - 0.5 * TOP_POST_LENGTH_M - floor[:, None]
    t_zone = ((td[..., 0].abs() <= TOP_POST_ZONE_M["abs_dx"] + eps) & (td[..., 1] >= TOP_POST_ZONE_M["dy"][0] - eps)
              & (td[..., 1] <= TOP_POST_ZONE_M["dy"][1] + eps) & (t_bottom >= TOP_POST_BOTTOM_RANGE_M[0] - eps)
              & (t_bottom <= TOP_POST_BOTTOM_RANGE_M[1] + eps))
    ok &= (~t_act | t_zone).all(1)
    t_gap = (top_pos[:, :, None, :2] - top_pos[:, None, :, :2]).norm(dim=-1) + torch.eye(len(TOP_POST_NAMES), device=dev) * 9
    ok &= ~(t_act[:, :, None] & t_act[:, None, :] & (t_gap < POST_MIN_GAP_M - eps)).any((1, 2))
    rule_bad += int((~ok).sum())
    scenes += NUM_ENVS
    top_scenes += int(mode.sum())
    det_start.append(float((e._yolo_detection_cache["has_det"].reshape(-1) > 0.5).float().mean()))
    if rnd == 0:  # env 0 views of this scene
        from evaluation.scene_cameras import create_scene_cameras, read_scene_cameras
        cams = create_scene_cameras(e)
        for _ in range(10):
            e.sim.render()
        for name, frame in read_scene_cameras(cams, app, 30.0).items():
            cv2.imwrite(str(OUT / f"scene_{name}_env0.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(OUT / "wrist_env0.png"),
                    cv2.cvtColor(scene["wrist_camera"].data.output["rgb"][0, ..., :3].cpu().numpy(), cv2.COLOR_RGB2BGR))

    # 2. Oracle paths at EE 0.543 m (fingertips 3 cm over the tallest side/back post). Even envs take a path that solves
    # their mode: bottom = around the front posts in the POST_DETOUR_DX_M lane (proves solvability; the policy may
    # also go over them), top = straight under the top posts. Odd envs take the path the other mode's policy would
    # use: bottom = straight (into the front posts), top = over the front-post zone at EE 0.693 m (fingertips 3 cm over
    # a 0.45 m front post), which must never solve the scene.
    swap = torch.arange(NUM_ENVS, device=dev) % 2 == 1
    detour = (mode == 0) & ~swap
    high = (mode == 1) & swap
    stage = torch.where(detour, 0, 2)  # 0: sideways, 1: forward in the lane, 2: over the target, 3: down
    streak = torch.zeros(NUM_ENVS, dtype=torch.long, device=dev)
    success = torch.zeros(NUM_ENVS, dtype=torch.bool, device=dev)
    touched = torch.zeros(NUM_ENVS, dtype=torch.bool, device=dev)
    box_id = torch.stack([scene[b].data.root_pos_w[:, 2] > -5.0 for b in boxes], 1).float().argmax(1)
    for t in range(205):
        err = gt_target_error_w(e, ee_id)  # target - EE
        goal = tgt[:, :2].clone()  # the waypoint of each env's stage
        goal[:, 0] = torch.where(stage <= 1, tgt[:, 0] + POST_DETOUR_DX_M, goal[:, 0])
        goal[:, 1] = torch.where(stage == 0, ee_pos()[:, 1], goal[:, 1])
        werr = goal - ee_pos()[:, :2]
        stage = torch.where((werr.norm(dim=1) < 0.003) & (stage < 3), stage + 1, stage)
        crossing = ee_pos()[:, 1] < tgt[:, 1] - 0.15
        hold_z = floor + torch.where(high & crossing, 0.693, 0.543)
        far = stage < 3
        a = torch.clamp(err / step_m, -1.0, 1.0)
        a[:, :2] = torch.where(far[:, None], torch.clamp(werr / step_m, -1.0, 1.0), a[:, :2])
        a[:, 2] = torch.where(far, torch.clamp((hold_z - ee_pos()[:, 2]) / step_m, -1.0, 1.0), a[:, 2])
        _, _, term, trunc, _ = env.step(a)
        now = obstacle_contact_now(e)
        first = now & ~touched & ~swap
        if first.any():  # what the right path touches first: body, robot link, phase, EE offset from the target
            from rl_env.obstacle_contacts import ROBOT_LINK_NAMES
            for name, f in obstacle_forces(e).items():
                mag = f[:, 0].norm(dim=-1)  # (N, links)
                for i in torch.nonzero(first & (mag.amax(1) > OBSTACLE_CONTACT_FORCE_THRESHOLD_N)).flatten().tolist():
                    key = (name if name.startswith("post") else "box", ROBOT_LINK_NAMES[int(mag[i].argmax())],
                           "far" if bool(far[i]) else "descend", "top" if int(mode[i]) else "bottom")
                    first_touch[key] = first_touch.get(key, 0) + 1
                    if len(first_touch_ex) < 8:
                        first_touch_ex.append((t, key, [round(float(v), 3) for v in (-err[i]).tolist()]))
        touched |= now
        streak = torch.where(per_axis_in_band(gt_target_error_w(e, ee_id), GT_SUCCESS_XY_TOL_M, GT_SUCCESS_Z_TOL_M),
                             streak + 1, torch.zeros_like(streak))
        success |= streak >= SCRIPTED_STAY_STEPS_REQUIRED
        det_path.append(float((e._yolo_detection_cache["has_det"].reshape(-1) > 0.5).float().mean()))
        assert not bool((term | trunc).any()), "an episode ended during the oracle path"
    for tag, sel in (("right path failed", ~swap & ~(success & ~touched)), ("straight path solved bottom", swap & (mode == 0) & success & ~touched)):
        for i in torch.nonzero(sel).flatten().tolist()[:12]:
            print(f"[DIAG] {tag}: env {i} {boxes[int(box_id[i])]} front posts (dx, dy, top) "
                  f"{[(round(float(dx[i, k]), 3), round(float(dy[i, k]), 3), round(float(top[i, k]), 3)) for k in range(2) if act[i, k]]}", flush=True)
    right_ok.append((success & ~touched)[~swap])
    swap_touch.append(torch.stack([~(success & ~touched), touched], 1)[swap])
    for m_id in (0, 1):
        sel = swap & (mode == m_id)
        swap_mode[m_id][0] += int((success & ~touched & sel).sum())
        swap_mode[m_id][1] += int((touched & sel).sum())
        swap_mode[m_id][2] += int(sel.sum())
    for m_id in (0, 1):
        sel = ~swap & (mode == m_id)
        per_mode[m_id][0] += int((success & ~touched & sel).sum())
        per_mode[m_id][1] += int(sel.sum())
    for i, b in enumerate(boxes):
        sel = ~swap & (box_id == i)
        per_box[b][0] += int((success & ~touched & sel).sum())
        per_box[b][1] += int(sel.sum())

check(rule_bad == 0, f"placement rules hold in {scenes - rule_bad}/{scenes} scenes (floor-post zones/heights/gaps, "
      f"clear of the gripper AABB and the object; bottom: {POST_FRONT_ACTIVE_RANGE} front posts, no top post; "
      f"top: no front post, {TOP_POST_ACTIVE_RANGE} top posts in zone {TOP_POST_ZONE_M}, bottom end {TOP_POST_BOTTOM_RANGE_M})")
check(abs(top_scenes / scenes - POST_TOP_MODE_PROB) < 0.1, f"top mode in {top_scenes}/{scenes} scenes (p {POST_TOP_MODE_PROB})")
solved = torch.cat(right_ok)
check(bool(solved.all()), f"oracle on a solving path (bottom around the front posts, top under the top posts): stay-20 "
      f"without contact in {int(solved.sum())}/{len(solved)} scenes; bottom {per_mode[0][0]}/{per_mode[0][1]}, "
      f"top {per_mode[1][0]}/{per_mode[1][1]}; per obstacle {[(b, f'{s}/{n}') for b, (s, n) in per_box.items()]}")
blocked = torch.cat(swap_touch)
check(bool(blocked[:, 0].all()), f"the other mode's path never solves the scene: {int(blocked[:, 0].sum())}/{len(blocked)}; "
      f"bottom straight: solved {swap_mode[0][0]}, touched {swap_mode[0][1]}/{swap_mode[0][2]}; "
      f"top over: solved {swap_mode[1][0]}, touched {swap_mode[1][1]}/{swap_mode[1][2]}")
print(f"[INFO] right-path first contacts (body, link, phase, mode): {sorted(first_touch.items(), key=lambda kv: -kv[1])}", flush=True)
print(f"[INFO] examples (step, key, EE - target m): {first_touch_ex}", flush=True)
print(f"[INFO] YOLO detection rate with posts: start pose {sum(det_start) / len(det_start):.3f}, "
      f"along the oracle path {sum(det_path) / len(det_path):.3f}", flush=True)

# 3. Contact on a post: post0 straight ahead (tall), others parked; move forward with the fingertips above the sill
# but below the post top.
env.reset()
env.step(torch.zeros(env.action_space.shape, device=dev))
pos, act, tgt, root_z = posts()
floor = root_z + OBSTACLE_ENCLOSURE_LOCAL_M["floor_z"]
for k, name in enumerate(POST_NAMES + TOP_POST_NAMES):
    p = torch.stack([tgt[:, 0] - 0.09, tgt[:, 1] - 0.18, floor + 0.5 * POST_MAX_HEIGHT_M], 1) if k == 0 else \
        torch.stack([tgt[:, 0], tgt[:, 1], torch.full_like(floor, -10.0)], 1)
    scene[name].write_root_pose_to_sim(torch.cat([p, torch.tensor([1.0, 0, 0, 0], device=dev).expand(NUM_ENVS, 4)], 1))
travel_z = floor + 0.20 + 0.213  # fingertips 20 cm above the cavity floor: over the sill, below the 30 cm post top
hits0 = e._obstacle_hits.clone()
post_force = torch.zeros(NUM_ENVS, dtype=torch.bool, device=dev)
box_force = torch.zeros(NUM_ENVS, dtype=torch.bool, device=dev)
for t in range(120):
    err = gt_target_error_w(e, ee_id)
    a = torch.zeros(env.action_space.shape, device=dev)
    dz = travel_z - ee_pos()[:, 2]
    a[:, 2] = torch.clamp(dz / step_m, -1.0, 1.0)
    a[:, 0] = torch.clamp(err[:, 0] / step_m, -1.0, 1.0)
    a[:, 1] = torch.where(dz.abs() < 0.01, torch.ones_like(dz), torch.zeros_like(dz))
    env.step(a)
    f = obstacle_forces(e)
    post_force |= f["post0"].norm(dim=-1).flatten(1).amax(1) > OBSTACLE_CONTACT_FORCE_THRESHOLD_N
    box_force |= torch.stack([f[b].norm(dim=-1).flatten(1).amax(1) for b in boxes], 1).amax(1) > OBSTACLE_CONTACT_FORCE_THRESHOLD_N
axis = e._obstacle_axis_steps
check(bool(post_force.all()) and bool((e._obstacle_hits > hits0).all()),
      f"driving into post0: post sensor force in {int(post_force.sum())}/{NUM_ENVS} envs, hit counter up in "
      f"{int((e._obstacle_hits > hits0).sum())}/{NUM_ENVS}; box contact in {int(box_force.sum())} envs")
check(bool((axis[:, 1] > 0).float().mean() > 0.9),
      f"blame on world y (force fallback) in {int((axis[:, 1] > 0).sum())}/{NUM_ENVS} envs; "
      f"x {int((axis[:, 0] > 0).sum())}, z {int((axis[:, 2] > 0).sum())}")

# 3b. Contact on a top post: post_top0 hanging on the target line with its bottom end 0.45 m above the floor, others
# parked; the 0.543 m travel height passes under a real top post but not under this one.
env.reset()
env.step(torch.zeros(env.action_space.shape, device=dev))
pos, act, tgt, root_z = posts()
floor = root_z + OBSTACLE_ENCLOSURE_LOCAL_M["floor_z"]
for k, name in enumerate(POST_NAMES + TOP_POST_NAMES):
    p = torch.stack([tgt[:, 0], tgt[:, 1] - 0.26, floor + 0.45 + 0.5 * TOP_POST_LENGTH_M], 1) if name == TOP_POST_NAMES[0] \
        else torch.stack([tgt[:, 0], tgt[:, 1], torch.full_like(floor, -10.0)], 1)
    scene[name].write_root_pose_to_sim(torch.cat([p, torch.tensor([1.0, 0, 0, 0], device=dev).expand(NUM_ENVS, 4)], 1))
hits0 = e._obstacle_hits.clone()
axis0 = e._obstacle_axis_steps.clone()
top_force = torch.zeros(NUM_ENVS, dtype=torch.bool, device=dev)
for t in range(120):
    err = gt_target_error_w(e, ee_id)
    a = torch.zeros(env.action_space.shape, device=dev)
    dz = floor + 0.543 - ee_pos()[:, 2]
    a[:, 2] = torch.clamp(dz / step_m, -1.0, 1.0)
    a[:, 0] = torch.clamp(err[:, 0] / step_m, -1.0, 1.0)
    a[:, 1] = torch.where(dz.abs() < 0.01, torch.ones_like(dz), torch.zeros_like(dz))
    env.step(a)
    top_force |= obstacle_forces(e)[TOP_POST_NAMES[0]].norm(dim=-1).flatten(1).amax(1) > OBSTACLE_CONTACT_FORCE_THRESHOLD_N
blamed = (e._obstacle_axis_steps - axis0).sum(1) > 0
check(bool(top_force.all()) and bool((e._obstacle_hits > hits0).all()) and bool(blamed.all()),
      f"driving into {TOP_POST_NAMES[0]}: sensor force in {int(top_force.sum())}/{NUM_ENVS} envs, hit counter up in "
      f"{int((e._obstacle_hits > hits0).sum())}/{NUM_ENVS}, blamed on an axis in {int(blamed.sum())}/{NUM_ENVS} "
      f"(x {int(((e._obstacle_axis_steps - axis0)[:, 0] > 0).sum())}, y {int(((e._obstacle_axis_steps - axis0)[:, 1] > 0).sum())}, "
      f"z {int(((e._obstacle_axis_steps - axis0)[:, 2] > 0).sum())})")

# 4. A reset starts the counter clean.
env.reset()
for _ in range(5):
    env.step(torch.zeros(env.action_space.shape, device=dev))
check(int(e._obstacle_contact_steps.sum()) == 0, f"after reset: contact steps {int(e._obstacle_contact_steps.sum())} "
      "(stale post contacts filtered)")
print("[RESULT]", "FAIL: " + "; ".join(fails) if fails else "all random-post checks passed", flush=True)
env.close()
app.close()
sys.exit(1 if fails else 0)
