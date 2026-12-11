"""One-shot camera probe + YOLO sanity image, run once before training starts.

Stages, in order: env sensor config, reset, scene wide/close views (_save_scene_views), arm to
the probe pose above the object + cached YOLO read, snapshot export (_save_camera_snapshot),
detector gate (_assert_yolo_detection), reset back to the start pose.

Reads the env's own wrist camera and YOLO cache right after reset (exactly what the
policy observes), saves an RGB/depth snapshot, a YOLO-annotated image and debug
scene wide/close views, and aborts training when the camera is blank or nothing is detected.
"""

import json
import os
import time

import numpy as np
import torch

from isaaclab.managers import SceneEntityCfg

from config import CAMERA_HEIGHT, CAMERA_WIDTH, YOLO_CACHE_NORM_DEPTH_M, YOLO_CACHE_NORM_PX
from evaluation.camera_capture import draw_cached_detection
from evaluation.scene_cameras import create_scene_cameras, destroy_scene_cameras, read_scene_cameras
from rl_env.camera_utils import configure_camera_sensor, training_rgb_uint8
from rl_env.perception.yolo_cache import _get_yolo_detection_cache


def _configure_env_camera_sensor(env_cfg, args_cli) -> None:
    width, height = configure_camera_sensor(
        env_cfg, args_cli.camera_resolution, args_cli.camera_update_period, "Env"
    )
    if width * height >= CAMERA_WIDTH * CAMERA_HEIGHT and args_cli.num_envs > 64:
        print(
            "[WARNING] High num_envs with 640-class RGB+depth+YOLO can still exhaust RTX resources; "
            "set CAMERA_DEFAULTS['update_period'] or CAMERA_DEFAULTS['resolution'] in config/perception.py after recalibrating YOLO detection."
        )


def _print_intrinsics(wrist_cam, width: int, height: int) -> None:
    """TiledCamera intrinsics, so the YOLO dataset generator can be calibrated to match."""
    try:
        k0 = wrist_cam.data.intrinsic_matrices[0]
        fx, fy = float(k0[0, 0]), float(k0[1, 1])
        cx, cy = float(k0[0, 2]), float(k0[1, 2])
        fov_h = 2 * np.degrees(np.arctan(width / (2 * fx)))
        fov_v = 2 * np.degrees(np.arctan(height / (2 * fy)))
        focal_mm_ref = 1.93
        print(
            f"[CAMERA] TiledCamera intrinsics env_0: "
            f"fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}  "
            f"FoV_H={fov_h:.1f}° FoV_V={fov_v:.1f}°"
        )
        print(
            f"[CAMERA] Dataset generator: use --focal_mm 1.93 "
            f"--h_aperture_mm {focal_mm_ref * width / fx:.4f} --v_aperture_mm {focal_mm_ref * height / fy:.4f}"
        )
    except Exception as e:
        print(f"[CAMERA] Could not read TiledCamera intrinsics: {e}")


def setup_training_camera(log_dir: str, env, args_cli, simulation_app) -> None:
    """Probe the env wrist camera + YOLO cache; training does not start if either fails."""
    try:
        import cv2
    except Exception as e:
        raise RuntimeError("cv2 is not available, cannot save camera images") from e

    scene_env = env.unwrapped if hasattr(env, "unwrapped") else env
    wrist_cam = scene_env.scene["wrist_camera"]
    width, height = int(wrist_cam.cfg.width), int(wrist_cam.cfg.height)
    output_dir = args_cli.camera_output_dir or os.path.join(log_dir, "camera_probe")
    os.makedirs(output_dir, exist_ok=True)
    _print_intrinsics(wrist_cam, width, height)

    env.reset()
    _save_scene_views(scene_env, simulation_app, args_cli.camera_timeout_sec, output_dir, cv2)
    _move_arm_to_probe_pose(scene_env)
    print(f"[CAMERA] Reading wrist_camera env_0 @ {width}x{height} at the probe pose above the object...")
    # RTX needs a few rendered frames after reset before the wrist view is current:
    # re-render, re-read the sensor and refill the cache until YOLO sees the object.
    deadline = time.time() + float(args_cli.camera_timeout_sec)
    while True:
        scene_env.sim.render()
        wrist_cam.update(scene_env.step_dt, force_recompute=True)
        scene_env._yolo_detection_cache = {}
        cache = _get_yolo_detection_cache(scene_env, SceneEntityCfg("wrist_camera"))
        if float(cache["has_det"][0]) > 0.5 or time.time() > deadline:
            break
    rgb = wrist_cam.data.output["rgb"][0].detach().cpu().numpy()
    depth = wrist_cam.data.output["distance_to_image_plane"][0].detach().cpu().numpy()
    if rgb.size == 0 or int(rgb.max()) == 0:
        raise RuntimeError("The wrist camera has not produced a frame after reset; training aborted.")

    rgb_u8, rgb_path = _save_camera_snapshot(rgb, depth, output_dir, cv2)
    _assert_yolo_detection(rgb_u8, cache, rgb_path, output_dir, args_cli, cv2)
    env.reset()  # back to the configured start pose before learning


def _move_arm_to_probe_pose(scene_env) -> None:
    """Place every arm at CAMERA_PROBE_ARM_JOINT_POS (wrist camera above the object)."""
    from config.task import CAMERA_PROBE_ARM_JOINT_POS
    from rl_env.env.runtime import JOINT_NAMES_EXPR

    robot = scene_env.scene["robot"]
    arm_ids = robot.find_joints(JOINT_NAMES_EXPR, preserve_order=True)[0]
    joint_pos = robot.data.joint_pos.clone()
    joint_pos[:, arm_ids] = torch.tensor(CAMERA_PROBE_ARM_JOINT_POS, device=joint_pos.device)
    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
    robot.set_joint_position_target(joint_pos)
    scene_env.scene.write_data_to_sim()
    scene_env.sim.forward()


def _save_scene_views(scene_env, simulation_app, timeout_sec, output_dir, cv2) -> None:
    """scene_wide.png / scene_close.png from the debug scene cameras (failures only warn)."""
    try:
        cameras = create_scene_cameras(scene_env)
    except Exception as e:
        print(f"[CAMERA] ⚠ Scene camera setup failed: {e}")
        return
    for name, frame in read_scene_cameras(cameras, simulation_app, timeout_sec).items():
        path = os.path.join(output_dir, f"scene_{name}.png")
        if frame is None:
            print(f"[CAMERA] ⚠ scene_{name} is empty: the camera has not produced a valid frame.")
            continue
        cv2.imwrite(path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"[CAMERA] ✔ Scene view saved: {path}")
    destroy_scene_cameras(cameras)


def _save_camera_snapshot(rgb, depth, output_dir, cv2):
    rgb_u8 = training_rgb_uint8(rgb)
    if rgb_u8 is None or rgb_u8.size == 0:
        raise RuntimeError("Failed to read RGB from the camera; training aborted.")

    rgb_path = os.path.join(output_dir, "camera_rgb.png")
    depth_path = os.path.join(output_dir, "camera_depth.png")
    cv2.imwrite(rgb_path, cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))

    center_depth = 0.0
    if depth is not None and np.size(depth) > 0:
        depth_arr = np.asarray(depth).astype(np.float32)
        if depth_arr.ndim == 3 and depth_arr.shape[-1] == 1:
            depth_arr = depth_arr[:, :, 0]
        h, w = depth_arr.shape[:2]
        center_depth = float(depth_arr[h // 2, w // 2])
        finite_mask = np.isfinite(depth_arr) & (depth_arr > 0.0)
        if np.any(finite_mask):
            finite_depth = depth_arr[finite_mask]
            d_min = float(np.percentile(finite_depth, 2.0))
            d_max = float(np.percentile(finite_depth, 98.0))
            if d_max - d_min > 1e-6:
                clipped = np.clip(depth_arr, d_min, d_max)
                norm = ((clipped - d_min) / (d_max - d_min) * 255.0).astype(np.uint8)
                norm[~finite_mask] = 0
            else:
                norm = np.zeros_like(depth_arr, dtype=np.uint8)
        else:
            norm = np.zeros_like(depth_arr, dtype=np.uint8)
        depth_vis = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
        cv2.imwrite(depth_path, depth_vis)

    print(
        f"[CAMERA] ✔ Ready | center_depth={center_depth:.4f}m | "
        f"rgb_saved=True | depth_saved={depth is not None}"
    )

    return rgb_u8, rgb_path


def _assert_yolo_detection(rgb_u8, cache, rgb_path, output_dir, args_cli, cv2):
    detections = []
    if float(cache["has_det"][0]) > 0.5:
        cx, cy = (cache["center_norm"][0] * YOLO_CACHE_NORM_PX).tolist()
        w, h = (cache["size_norm"][0] * YOLO_CACHE_NORM_PX).tolist()
        detections = [{
            "confidence": float(cache["conf"][0]),
            "bbox_xyxy": [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h],
            "bbox_center_px": [cx, cy],
            "bbox_size_px": [w, h],
            "depth_m": float(cache["depth_norm"][0, 0]) * YOLO_CACHE_NORM_DEPTH_M,
        }]

    ann_path = os.path.join(output_dir, "yolo_annotated.png")
    json_path = os.path.join(output_dir, "yolo_detections.json")
    cv2.imwrite(ann_path, cv2.cvtColor(draw_cached_detection(rgb_u8, cache), cv2.COLOR_RGB2BGR))

    payload = {
        "ok": True,
        "source": "env YOLO cache (same values as the policy observation)",
        "model_path": args_cli.yolo_model_path,
        "image_size": {"width": int(rgb_u8.shape[1]), "height": int(rgb_u8.shape[0])},
        "count": len(detections),
        "detections": detections,
        "raw_path": rgb_path,
        "annotated_path": ann_path,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[YOLO] ✔ Detections saved: {ann_path} | {json_path}")
    if not detections:
        raise RuntimeError(
            "YOLO startup probe detected no object on the wrist camera; "
            f"see {ann_path}. Training aborted so the policy does not learn from empty observations."
        )
