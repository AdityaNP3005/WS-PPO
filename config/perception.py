from __future__ import annotations

"""Tunable perception knobs: camera, YOLO, cache normalization, and visual target.

TUNABLE — edit values here. No fixed-library code lives in this module; the YOLO
runtime/cache implementation reads these constants from `config`.
"""

import os

from config.env_flags import env_bool, env_float, env_str
from rl_env.project_config import ASSETS_ROOT

# Wrist camera prim already in the USD (pose untouched); YOLO is calibrated at this size.
CAMERA_PRIM_PATH = "/World/envs/env_.*/ur10e/ur10e/wrist_3_link/rsd455/RSD455/Camera_OmniVision_OV9782_Color"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 640

CAMERA_DEFAULTS = {
    "resolution": f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}",
    "update_period": 0.0,
    "output_dir": None,
}

# Scene debug cameras for env 0 (training-start probe images, play videos, tools/scene_snapshot).
# name -> (anchor, eye offset, look-at offset) in metres; anchor "env" = env origin, "object" =
# object root when the cameras are created. Not observed by the policy (only the wrist camera is).
# wide: whole robot + obs1. close: through obs1's open face from the +x side, so the arm coming
# in from -y does not hide the object.
SCENE_CAMERA_VIEWS = {
    "wide": ("env", (4.4, -4.4, 3.0), (-0.25, 0.45, 0.5)),
    "close": ("object", (1.0, -0.72, 1.25), (0.0, 0.0, -0.02)),
}
SCENE_CAMERA_RESOLUTION = (1280, 720)

# `device="auto"` means: follow the selected process GPU. When --gpu 1 masks the
# process to physical GPU 1, YOLO should use local cuda:0 inside that process.
# Deployable weights are project-local; never fall back to another research run.
YOLO_DEFAULTS = {
    "model_path": f"{ASSETS_ROOT}/yolo/weights/best.pt",
    "conf": 0.25,
    "iou": 0.45,
    "device": "auto",
    "max_det": 1,
}



def publish_yolo_env(args) -> None:
    """Export the resolved detector settings for the YOLO cache (train, play, validator).

    The detector must match the task object; a mismatched model is a hard error.
    """
    from config.experiment import assert_object_yolo_consistent
    from config.task import OBJECT_USD

    assert_object_yolo_consistent(OBJECT_USD, str(args.yolo_model_path))
    os.environ["YOLO_MODEL_PATH"] = str(args.yolo_model_path)
    os.environ["YOLO_CONF"] = str(args.yolo_conf)
    os.environ["YOLO_IOU"] = str(args.yolo_iou)
    os.environ["YOLO_DEVICE"] = str(args.yolo_device)
    os.environ["YOLO_MAX_DET"] = str(args.yolo_max_det)

# Single source of truth for YOLO cache normalization.
# Must match CAMERA_WIDTH above and the max expected EE-to-target depth.
# The YOLO cache writes using these; train and play read them back.
YOLO_CACHE_NORM_PX: float = 640.0   # images are 640 px wide
YOLO_CACHE_NORM_DEPTH_M: float = 0.5  # max EE-to-cylinder depth ≈ 0.50 m

# Training-only bbox-center augmentation, in normalized-pixel units. For a
# 640px frame, sigma=0.01 is 6.4px. The actor sees the same sampled center in
# both its raw detection and signed-error terms; clean detector cache/rewards
# remain untouched. Values <= 0 disable the augmentation.
YOLO_TRAIN_BBOX_CENTER_JITTER_STD: float = max(
    0.0,
    env_float("YOLO_TRAIN_BBOX_CENTER_JITTER_STD", 0.0),
)

# Robust depth: percentile taken inside the detection bbox (10th = near surface).
YOLO_DEPTH_PERCENTILE: float = 0.10

# ── Visual target (SINGLE SOURCE) ──
# Used by BOTH the deployable YOLO-error observation AND the vision reward
# (variants 1 & 2). Defined here so the two can never drift apart — edit the
# depth/center ONCE here.
BBOX_TARGET_CENTER_PX: tuple[float, float] = (320.0, 400.0)
BBOX_TARGET_DEPTH_M: float = 0.19

# ── Full-frame gripper exclusion (SINGLE SOURCE) ──
# Detection stays active across the whole image except the pixels of the open gripper. The mask
# (v2, 2026-11-02) is a 640x640 0/255 PNG made by tools/gripper_mask.py from a depth render of the
# open gripper (+4 px margin); it is resized (nearest) to the live image size. A bbox is rejected
# when its CENTER lies on a masked pixel; masked depth pixels are ignored. The policy always acts with
# the gripper open, so the closed scripted-grasp pose is deliberately not part of the mask.
# Set YOLO_ROI_ENABLED=0 to bypass the filter.
YOLO_ROI_ENABLED: bool = env_bool("YOLO_ROI_ENABLED", True)
YOLO_GRIPPER_EXCLUSION_MODE: str = "full_frame_gripper_exclusion"
YOLO_GRIPPER_EXCLUSION_MASK_VERSION: int = 2
YOLO_GRIPPER_EXCLUSION_MASK_PNG: str = f"{ASSETS_ROOT}/masks/gripper_exclusion_v2.png"


# Wrist-camera point cloud -> region features for arms 3/4 (POINT_CLOUD=1, docs/PRD_REGION_FEATURES.md,
# rl_env/perception/pointcloud.py).
POINT_CLOUD_STRIDE: int = 8                 # 640x640 depth -> 80x80 grid
POINT_CLOUD_OBJECT_BOX_MARGIN: float = 0.25  # YOLO object bbox enlarged 25 % per side (+1 grid cell) is dropped
POINT_CLOUD_MAX_DEPTH_M: float = 3.0        # sensor range only
POINT_CLOUD_FLOOR_IN_BASE_M: float = 0.0     # floor height in the robot base frame: one calibration constant
POINT_CLOUD_FLOOR_CLEARANCE_M: float = 0.01
POINT_CLOUD_GRIPPER_MASK_GROW_CELLS: int = 1  # mask v2 grown 1 grid cell: 11 right-finger edge points leak past it
# Regions (docs/PRD_RANDOM_POSTS.md): 3 rows x 4 columns over image rows 0-479 only. Rows 480-639 are 82-100 % gripper
# (mask v2; grown grid 93-100 %), so they carry no scene information. Max closeness per region, 0 when no point kept.
# Grid rows x columns: 2 x 2 is the WS-PPO paper setting; the grid study uses 1x1, 2x4, 3x4 and 6x8.
# Replay restores the grid of the checkpoint (evaluation/checkpoint_assets.py); a nonempty REGION_GRID overrides it.
REGION_IMAGE_ROWS_PX: int = 480
REGION_GRID: str = env_str("REGION_GRID", "2x2")
REGION_ROWS, REGION_COLS = map(int, REGION_GRID.lower().split("x"))
if (REGION_IMAGE_ROWS_PX // POINT_CLOUD_STRIDE) % REGION_ROWS or (CAMERA_WIDTH // POINT_CLOUD_STRIDE) % REGION_COLS:
    raise ValueError(f"REGION_GRID={REGION_GRID} must divide the 60 x 80 point grid")
REGION_FEATURE_DIM: int = REGION_ROWS * REGION_COLS
# closeness = exp(-max(0, d - reach) / 20 cm): 0.61 at 10 cm past the fingertips, 0.37 at 20 cm, 0.14 at 40 cm.
# 5 cm (R2b) gave ~0 for a post 17-30 cm away, so the policy could not see it before it touched.
REGION_CLOSENESS_M: float = 0.20
# The EE frame (robotiq_base_link) sits 6 cm from the camera; the open gripper spans 4-22 cm from it, fingertips at
# ~21 cm (measured 2026-11-03). Distances are counted from this reach so 1 = touching the gripper, not the camera.
REGION_GRIPPER_REACH_M: float = 0.21
