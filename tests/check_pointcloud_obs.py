"""Checks for the arm 3/4 region-feature observation (docs/PRD_RANDOM_POSTS.md P2) on the eval obstacles.

Policy obs = the 12D vector + REGION_FEATURE_DIM (3 x 4, image rows 0-479) max region closeness (Box), term order and
widths, region values against a per-region reference loop, range/finite, no kept point inside the grown gripper mask,
on the GT object or the floor, change when the EE moves, no stale features after a step reset, SB3 wrapper Box + terminal_observation, no robot
self-points near the EE in an empty scene (the right-finger leak of R1), floor calibration constant, timing.
Usage: isaaclab.sh -p tests/check_pointcloud_obs.py --headless --enable_cameras [--num-envs=16]
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: F401  (before Kit: its cv2 dir on sys.path shadows `config`)
from isaaclab.app import AppLauncher

opt = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
NUM_ENVS = int(opt.get("num-envs", 16))
os.environ["POINT_CLOUD"] = "1"
# Same pre-Kit setup as the validator: GPU exposure and the YOLO detector/conf/iou/device.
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

import numpy as np
import torch

import rl_env  # noqa: F401
from config.perception import (
    POINT_CLOUD_FLOOR_IN_BASE_M, POINT_CLOUD_STRIDE, REGION_CLOSENESS_M, REGION_COLS, REGION_FEATURE_DIM,
    REGION_GRIPPER_REACH_M, REGION_IMAGE_ROWS_PX, REGION_ROWS,
)
from config.task import OBJECT_CYL_HEIGHT_M, OBJECT_CYL_RADIUS_M, OBSTACLE_EVAL_USDS
from rl_env.env import UR10eEnvCfg
from rl_env.env.episode_env import Sb3VecEnvWrapper
from rl_env.env.factory import make_isaac_env
from rl_env.env.scene_cfg import set_obstacles
from rl_env.perception import pointcloud as pc
from rl_env.perception.yolo_runtime import _gripper_exclusion_mask
from rl_env.project_config import TRAIN_ENV_ID

R2 = REGION_FEATURE_DIM
cfg = UR10eEnvCfg()
set_obstacles(cfg, OBSTACLE_EVAL_USDS)
assert cfg.scene.wrist_camera.update_latest_camera_pose and cfg.observations.policy.region_features is not None
obstacles = [c.name for c in cfg.events.place_cylinder_under_gripper.params["obstacle_cfgs"]]
env = make_isaac_env(cfg, TRAIN_ENV_ID, num_envs=NUM_ENVS, seed=0, device="cuda:0")
e = env.unwrapped
scene, robot = e.scene, e.scene["robot"]
names = e.observation_manager.active_terms["policy"]
term = e.observation_manager._group_obs_term_cfgs["policy"][names.index("region_features")]
sensor_cfg, asset_cfg = term.params["sensor_cfg"], term.params["asset_cfg"]
zero = torch.zeros(env.action_space.shape, device=e.device)
fails = []


def check(ok, text):
    print(("[PASS] " if ok else "[FAIL] ") + text, flush=True)
    if not ok:
        fails.append(text)


def reference(pts_ee, keep):
    """Independent loop over the 80x80 grid: max exp(-max(0, d - reach) / lambda) per region of the top
    REGION_IMAGE_ROWS_PX image rows, REGION_ROWS x REGION_COLS split; no kept point -> 0."""
    n, side = keep.shape[0], int(keep.shape[1] ** 0.5)
    d = torch.relu(pts_ee.norm(dim=-1).nan_to_num(nan=1e3, posinf=1e3) - REGION_GRIPPER_REACH_M)
    c = torch.exp(-d / REGION_CLOSENESS_M).view(n, side, side)
    k = keep.view(n, side, side)
    ch, cw = REGION_IMAGE_ROWS_PX // POINT_CLOUD_STRIDE // REGION_ROWS, side // REGION_COLS
    out = torch.zeros(n, R2, device=keep.device)
    for i in range(REGION_ROWS):
        for j in range(REGION_COLS):
            m = k[:, i * ch:(i + 1) * ch, j * cw:(j + 1) * cw].reshape(n, -1)
            v = c[:, i * ch:(i + 1) * ch, j * cw:(j + 1) * cw].reshape(n, -1)
            out[:, i * REGION_COLS + j] = (v * m).amax(1)
    return out


floor = float((scene.env_origins[:, 2] - robot.data.root_pos_w[:, 2]).abs().max())
check(abs(floor - POINT_CLOUD_FLOOR_IN_BASE_M) < 1e-3, f"floor in base frame {floor:.4f} m = POINT_CLOUD_FLOOR_IN_BASE_M")
dims = [d[0] for d in e.observation_manager.group_obs_term_dim["policy"]]
check(names[-1] == "region_features" and dims == [3, 3, 3, 3, R2],
      f"policy terms {list(zip(names, dims))}: the 12D vector first, then {R2} region features")
obs, _ = env.reset()
for _ in range(3):
    obs, *_ = env.step(zero)
pol = obs["policy"]
region = pol[:, 12:]
check(tuple(pol.shape) == (NUM_ENVS, 12 + R2) and bool(torch.isfinite(pol).all()), f"policy obs {tuple(pol.shape)}, finite")
check(bool(((region >= 0) & (region <= 1)).all()), f"region features in [0, 1], max {float(region.max()):.2e} at the start pose")
pts_w, pts_ee, keep = pc.keep_mask(e, sensor_cfg, asset_cfg)
check(torch.equal(region, pc.region_features_obs(e, sensor_cfg, asset_cfg)), "obs region part == region_features_obs (no noise)")
check(float((region - reference(pts_ee, keep)).abs().max()) < 1e-6, "region_features_obs == independent per-region loop")
counts = keep.sum(1)
print(f"[INFO] kept points min/median {int(counts.min())}/{int(counts.median())}; regions > 0.01: "
      f"{float((region > 0.01).float().sum(1).mean()):.1f}/{R2} per env on average", flush=True)

# Nothing from the (grown) gripper mask, the GT target object or the floor.
H, W = scene["wrist_camera"].data.output["distance_to_image_plane"].shape[1:3]
s = POINT_CLOUD_STRIDE
gmask = torch.as_tensor(_gripper_exclusion_mask(H, W), device=e.device)[::s, ::s].reshape(-1)
grown = ~e._pointcloud_grid[0]
check(int((keep & grown).sum()) == 0 and bool((grown >= gmask).all()) and int(grown.sum()) > int(gmask.sum()),
      f"no kept point inside the grown gripper mask ({int(gmask.sum())} -> {int(grown.sum())} grid cells)")
rows = REGION_IMAGE_ROWS_PX // s
top = grown.view(H // s, W // s)[:rows]
full = top.reshape(REGION_ROWS, rows // REGION_ROWS, REGION_COLS, W // s // REGION_COLS).all(3).all(1).reshape(-1)
check(bool((region[:, full] == 0).all()) and float(top.float().mean()) < 0.15,
      f"{int(full.sum())} regions fully inside the gripper mask are 0; regions use image rows 0-{REGION_IMAGE_ROWS_PX - 1}, "
      f"{100 * float(top.float().mean()):.1f} % of their grid cells masked (rows below: "
      f"{100 * float(grown.view(H // s, W // s)[rows:].float().mean()):.1f} %)")
o = scene["cylinder"].data.root_pos_w.unsqueeze(1)
on_obj = ((pts_w[..., :2] - o[..., :2]).norm(dim=-1) <= OBJECT_CYL_RADIUS_M + 0.01) \
    & (pts_w[..., 2] <= o[..., 2] + 0.5 * OBJECT_CYL_HEIGHT_M + 0.01) & (pts_w[..., 2] >= o[..., 2] - 0.5 * OBJECT_CYL_HEIGHT_M)
det = e._yolo_detection_cache["has_det"] > 0.5
check(int((keep & on_obj)[det].sum()) == 0, f"no GT-object point kept where YOLO detects ({int(det.sum())}/{NUM_ENVS} envs, "
      f"{int(on_obj[det].sum())} object points before the drop)")
on_floor = (pts_w[..., 2] - scene.env_origins[:, 2:3]).abs() < 0.01
check(int((keep & on_floor).sum()) == 0 and int(on_floor.sum()) > 0, f"no floor point kept ({int(on_floor.sum())} floor points before)")

# Features follow the EE, and a step reset does not carry the old episode's view.
before = region.clone()
for _ in range(10):
    obs, *_ = env.step(torch.ones_like(zero) * torch.tensor([0.0, 1.0, 0.0], device=e.device))
moved = (obs["policy"][:, 12:] - before).abs().amax(1)
# Closeness is small for the far start-pose view, so test for change, not for a size.
check(bool((moved > 0).all()), f"moving the EE changes every env's region features (min max-diff {float(moved.min()):.2e})")
for step in range(400):
    prev = obs["policy"][:, 12:].clone()
    obs, _, term_, trunc, _ = env.step(zero)
    done = term_ | trunc
    if bool(done.any()):
        fresh = pc.region_features_obs(e, sensor_cfg, asset_cfg)
        check(torch.equal(obs["policy"][done, 12:], fresh[done]) and bool((obs["policy"][done, 12:] != prev[done]).any()),
              f"step reset at step {step}: {int(done.sum())} envs get the re-rendered view, not the old episode's")
        break
else:
    check(False, "no episode ended within 400 steps")

# SB3 wrapper: plain Box, terminal_observation is the pre-reset 12 + region vector.
vec = Sb3VecEnvWrapper(env)
check(vec.observation_space.shape == (12 + R2,), f"SB3 observation_space {vec.observation_space}")
vobs = vec.reset()
check(np.array_equal(vobs, e.obs_buf["policy"].cpu().numpy()), "SB3 obs == policy group")
for step in range(400):
    vobs, _, dones, infos = vec.step(np.zeros((NUM_ENVS, 3), dtype=np.float32))
    if dones.any():
        i = int(np.nonzero(dones)[0][0])
        term_obs = infos[i]["terminal_observation"]
        check(term_obs.shape == (12 + R2,) and np.array_equal(term_obs, e._terminal_policy_observation[i].cpu().numpy())
              and not np.array_equal(term_obs[12:], vobs[i, 12:]),
              f"step {step}: terminal_observation keeps the pre-reset region features")
        break
else:
    check(False, "no episode ended within 400 wrapper steps")

for _ in range(3):  # timing of the term alone (render/physics excluded)
    pc.region_features_obs(e, sensor_cfg, asset_cfg)
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(20):
    pc.region_features_obs(e, sensor_cfg, asset_cfg)
torch.cuda.synchronize()
print(f"[TIMING] region_features_obs {NUM_ENVS} envs: {1e3 * (time.perf_counter() - t) / 20:.2f} ms per call", flush=True)

# Empty scene (object and obstacles parked below the floor): only the robot is left, nothing may sit near the EE.
for name in ["cylinder", *obstacles]:
    pose = scene[name].data.root_state_w[:, :7].clone(); pose[:, 2] = -20.0
    scene[name].write_root_pose_to_sim(pose)
for _ in range(3):
    env.step(zero)
_, pts_ee, keep = pc.keep_mask(e, sensor_cfg, asset_cfg)
near = keep & (pts_ee.norm(dim=-1) < 0.3)
check(int(near.sum()) == 0, f"empty scene: kept points within 0.3 m of the EE {int(near.sum())} (robot self-points; v2 mask alone leaked 11)")
print("[RESULT]", "FAIL: " + "; ".join(fails) if fails else "all region-feature obs checks passed", flush=True)
env.close()
app.close()
sys.exit(1 if fails else 0)
