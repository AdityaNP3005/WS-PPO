"""Build the wrist-camera gripper exclusion mask (v2) from a depth render of the open gripper.

Object and obstacles are parked below the floor, so the wrist camera sees only the gripper and the
floor. Gripper pixels are those nearer than --max-depth; the mask is that set dilated by --margin px,
written as a 0/255 PNG. Only the open gripper is used: the policy always acts with the gripper held
open (JOINT_SETPOINT_ONLY_TARGETS), and the closed fingers of the scripted grasp cover the image
centre where the target object is seen. Without --write the tool only reports and draws overlays.

Usage: isaaclab.sh -p tools/gripper_mask.py --headless --enable_cameras <out_dir> [--max-depth=0.30] [--margin=4] [--write=<png>]
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: F401  (before Kit: its cv2 dir on sys.path shadows `config`)
from isaaclab.app import AppLauncher

args = sys.argv[1:]
out_dir = Path(args[0] if args and not args[0].startswith("--") else "play_outputs/gripper_mask")
opt = dict(a[2:].split("=", 1) for a in args if a.startswith("--") and "=" in a)
MAX_DEPTH = float(opt.get("max-depth", 0.30))  # 2026-11-02 render: gripper <= 0.22 m, floor 0.686 m
MARGIN = int(opt.get("margin", 4))
WRITE = opt.get("write")
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("GPU", "0")  # like training's expose_gpu: Kit only runs on cuda:0
sys.argv = [sys.argv[0], "--headless", "--enable_cameras"]
import argparse
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
app = AppLauncher(parser.parse_args()).app

import cv2
import numpy as np

import rl_env  # noqa: F401  (registers the Gym IDs)
from rl_env.env import UR10eEnvCfg
from rl_env.env.factory import make_isaac_env
from rl_env.perception.yolo_runtime import _gripper_exclusion_mask
from rl_env.project_config import TRAIN_ENV_ID

cfg = UR10eEnvCfg()
obstacles = [c.name for c in cfg.events.place_cylinder_under_gripper.params["obstacle_cfgs"]]
env = make_isaac_env(cfg, TRAIN_ENV_ID, num_envs=1, seed=0, device="cuda:0")
env.reset()
e = env.unwrapped
scene, camera = e.scene, e.scene["wrist_camera"]
for name in ["cylinder", *obstacles]:  # park everything except the robot far below the floor
    pose = scene[name].data.root_state_w[:, :7].clone()
    pose[:, 2] = -20.0
    scene[name].write_root_pose_to_sim(pose)
for _ in range(10):
    e.sim.render()
camera.update(e.step_dt, force_recompute=True)
depth = np.nan_to_num(camera.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy(), nan=np.inf, posinf=np.inf)
rgb = camera.data.output["rgb"][0, ..., :3].cpu().numpy()

out_dir.mkdir(parents=True, exist_ok=True)
gripper = depth < MAX_DEPTH
gap = depth[(depth >= MAX_DEPTH) & np.isfinite(depth)]
print(f"[DEPTH] gripper px {int(gripper.sum())}, max gripper depth {depth[gripper].max():.3f} m, "
      f"nearest non-gripper depth {gap.min() if gap.size else float('inf'):.3f} m", flush=True)
assert gap.size == 0 or depth[gripper].max() < MAX_DEPTH < gap.min()
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MARGIN + 1, 2 * MARGIN + 1))
v2 = cv2.dilate(gripper.astype(np.uint8), kernel) > 0
v1 = _gripper_exclusion_mask(*depth.shape)
print(f"[MASK] current mask: {int(v1.sum())} px, gripper px it misses {int((gripper & ~v1).sum())}, "
      f"scene px it hides {int((v1 & ~gripper).sum())}", flush=True)
print(f"[MASK] v2 (+{MARGIN}px): {int(v2.sum())} px, gripper px it misses {int((gripper & ~v2).sum())}, "
      f"scene px it hides {int((v2 & ~gripper).sum())}", flush=True)
assert not (gripper & ~v2).any()
bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
overlay = bgr.copy()
overlay[v1 & ~v2] = (0, 0, 255)    # red: hidden only by the current mask (scene pixels lost)
overlay[v2 & ~v1] = (0, 255, 255)  # yellow: hidden only by v2 (gripper pixels the current mask leaks)
overlay[v1 & v2] = (255, 0, 0)     # blue: both
cv2.imwrite(str(out_dir / "rgb_open.png"), bgr)
cv2.imwrite(str(out_dir / "overlay_current_vs_v2.png"), cv2.addWeighted(overlay, 0.45, bgr, 0.55, 0))
if WRITE:
    Path(WRITE).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(WRITE, v2.astype(np.uint8) * 255)
    print(f"[MASK] wrote {WRITE}", flush=True)
env.close()
app.close()
