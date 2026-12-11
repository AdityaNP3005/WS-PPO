"""
Play a checkpoint in Isaac Sim with one environment and record videos.

    isaaclab.sh -p play.py --checkpoint logs/sb3/Isaac-UR10e-WS-PPO-v0/<run>/model.zip [--num_episodes 3]

Output: play_outputs/<run start>_<method>/play/
    camera_<timestamp>.mp4, camera_det_<timestamp>.mp4   wrist camera, without and with YOLO boxes
    scene_wide_<timestamp>.mp4, scene_close_<timestamp>.mp4   scene cameras
"""

# ─── 1. Parse arguments BEFORE importing Isaac Sim ────────────────────────────────
import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

# Force rl_env to be imported from this repository, not from another checkout on sys.path
for _m in list(sys.modules):
    if _m == "rl_env" or _m.startswith("rl_env."):
        del sys.modules[_m]


from rl_env.project_config import (
    ASSETS_ROOT,
    PLAY_ENV_ID,
    VIDEO_ROOT,
    log_base,
)
from config import PLAY_DEFAULTS
from evaluation.inference_bootstrap import (
    apply_runtime_defaults, load_checkpoint_context, apply_checkpoint_model,
    configure_inference_device, configure_inference_detector, load_inference_policy,
)


parser = argparse.ArgumentParser(description="Evaluate the RL UR10e model with video output.")
parser.add_argument(
    "--checkpoint",
    type=str,
    default=None,
    help="Override PLAY_DEFAULTS checkpoint. If both are empty, find the newest model.zip.",
)

AppLauncher.add_app_launcher_args(parser)

# ── Inject headless+cameras BEFORE parse_args() ──────────────────────────────
# AppLauncher needs BOTH: headless=True AND enable_cameras=True
# so that _offscreen_render=True → PARTIAL_RENDERING → rgb_array can render.
if not bool(PLAY_DEFAULTS["no_video"]):
    os.environ.setdefault("ENABLE_CAMERAS", "1")
    os.environ.setdefault("HEADLESS", "1")
    if "--enable_cameras" not in sys.argv:
        sys.argv.append("--enable_cameras")
    if "--headless" not in sys.argv:
        sys.argv.append("--headless")

args_cli = parser.parse_args()

# config.training selected/restored this exact path before perception/task froze.
args_cli.checkpoint = PLAY_DEFAULTS["checkpoint"]
args_cli.num_episodes = int(PLAY_DEFAULTS["num_episodes"])
args_cli.video_length = int(PLAY_DEFAULTS["video_length"])
from config.env_flags import env_int
args_cli.seed = env_int("SEED", int(PLAY_DEFAULTS["seed"]))
args_cli.no_video = bool(PLAY_DEFAULTS["no_video"])
args_cli.no_camera_det = bool(PLAY_DEFAULTS["no_camera_det"])
args_cli.real_time = bool(PLAY_DEFAULTS["real_time"])
apply_runtime_defaults(args_cli, PLAY_DEFAULTS)
print("[SETTINGS] Play defaults loaded from config/training.py", flush=True)

_candidate_checkpoint = args_cli.checkpoint
_checkpoint_context = load_checkpoint_context(_candidate_checkpoint)
_checkpoint_agent_cfg_early = _checkpoint_context.agent
vecnorm_path = _checkpoint_context.normalizer
apply_checkpoint_model(args_cli, _checkpoint_context)

print(f"[MODE] checkpoint PPO_head={args_cli.ppo_head}", flush=True)
_RUN_DEVICE = configure_inference_device(args_cli)
print(
    f"[MODE] play control_mode={args_cli.mode} | PPO_head={args_cli.ppo_head}",
    flush=True,
)

configure_inference_detector(args_cli)
print(
    f"[GPU] play device={args_cli.device} | "
    f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<all>')}",
    flush=True,
)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ─── 2. Import after Isaac Sim is active ───────────────────────────────────────
import time
import torch
import numpy as np
from datetime import datetime

# ─── 3. Register custom task ─────────────────────────────────────────────────
import rl_env  # noqa: F401
from rl_env.env import (
    UR10eEnvCfg_PLAY,
    GT_TARGET_CLEARANCE_ABOVE_CYLINDER_M,
    GT_SUCCESS_XY_TOL_M,
    SCRIPTED_STAY_STEPS_REQUIRED,
    SCRIPTED_STAY_Z_TOL_M,
)
from rl_env.perception.yolo_cache import _get_yolo_detection_cache
from rl_env.env_ids import find_body_id
from rl_env.rewards.error_sources import gt_target_error_w
from rl_env.perception.yolo_runtime import _draw_gripper_exclusion
from rl_env.policy import AxisActorCriticPolicy  # noqa: F401
from rl_env.env.factory import make_isaac_env
from isaaclab.managers import SceneEntityCfg

ENV_ID     = PLAY_ENV_ID
LOG_BASE   = log_base()
VIDEO_BASE = VIDEO_ROOT
os.makedirs(VIDEO_BASE, exist_ok=True)



# ─── 4. Resolve checkpoint ───────────────────────────────────────────────────
checkpoint_path = _candidate_checkpoint
if checkpoint_path is None:
    print(f"[ERROR] No model.zip in {LOG_BASE}.", flush=True)
    simulation_app.close()
    sys.exit(1)

checkpoint_dir = os.path.dirname(checkpoint_path)
checkpoint_tag = os.path.basename(checkpoint_dir)

print(f"[INFO] Checkpoint : {checkpoint_path}", flush=True)
print(f"[INFO] VecNorm    : {'OK' if os.path.exists(vecnorm_path) else 'not found'}", flush=True)

# ─── 5. Output dir ───────────────────────────────────────────────────────────
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
from evaluation.validation_contract import evaluation_root
_play_output = str(evaluation_root(checkpoint_path) / "play")
from evaluation.play_attempt import start_play_attempt, finish_play_attempt
_play_status = start_play_attempt(
    checkpoint_path, _play_output, args_cli.seed, args_cli.num_episodes,
    args_cli.video_length, not args_cli.no_video,
)
# Register the directory with error cleanup only after this attempt owns it.
video_dir = _play_output
print(f"[INFO] Output dir : {video_dir}", flush=True)

# ─── 6. Build environment with the same safe USD patching as training ──────────
# STAGE 2 TODO: replace/review the inherited centering -> scripted grip ->
# straight-lift flow when implementing approach/extraction. Review controller,
# weld, orientation and collision checks: docs/STAGE2_PLAY_TODO.md (former audit #8).
env_cfg = UR10eEnvCfg_PLAY()
print(
    "[INFO] Validation-aligned grip trigger: "
    f"xy_tol={GT_SUCCESS_XY_TOL_M:.4f}m, z_tol={SCRIPTED_STAY_Z_TOL_M:.4f}m, "
    f"target_clearance={GT_TARGET_CLEARANCE_ABOVE_CYLINDER_M:.4f}m",
    flush=True,
)
base_env = make_isaac_env(
    env_cfg, ENV_ID, num_envs=1, seed=args_cli.seed, device=_RUN_DEVICE,
    camera=(args_cli.camera_resolution, args_cli.camera_update_period, "Play"),
)
print(f"[GPU] env_cfg.sim.device={env_cfg.sim.device}", flush=True)
PLAY_CAMERA_WIDTH, PLAY_CAMERA_HEIGHT = env_cfg.scene.wrist_camera.width, env_cfg.scene.wrist_camera.height

# ─── 8. SB3 wrapper + frozen VecNormalize + model (shared with the validator) ─
_env_device = str(base_env.unwrapped.device)
_model_device = "cuda" if _env_device.startswith("cuda") else "cpu"
print(f"[INFO] Model type : PPO (checkpoint dir: {checkpoint_tag})", flush=True)
print(f"[INFO] Torch runtime: version={torch.__version__} | file={torch.__file__}", flush=True)
env, model = load_inference_policy(
    base_env, checkpoint_path, vecnorm_path,
    seed=args_cli.seed, device=_model_device, simulation_app=simulation_app,
)
print(f"[INFO] Model loaded | device={_model_device} | env_device={_env_device} | obs={model.observation_space.shape}", flush=True)


def _get_scripted_phase0() -> int:
    """Return scripted grip/lift phase for env_0, or 0 before the controller initializes."""
    try:
        isaac_env = base_env.unwrapped
        phase = getattr(isaac_env, "_scripted_grasp_phase", None)
        if phase is None:
            return 0
        return int(phase[0].detach().cpu().item())
    except Exception:
        return 0


def _get_stay_debug_text() -> str:
    """Summarize GT stay condition for scripted grip trigger in env_0."""
    try:
        isaac_env = base_env.unwrapped
        phase = _get_scripted_phase0()
        stay_count_t = getattr(isaac_env, "_scripted_stay_count", None)
        stay_count = int(stay_count_t[0].detach().cpu().item()) if stay_count_t is not None else 0

        robot = isaac_env.scene["robot"]
        body_id = getattr(isaac_env, "_play_gt_debug_ee_body_id", None)
        if body_id is None:
            body_id = find_body_id(robot, env_cfg.actions.arm_action.body_name)
            if body_id is None:
                return f"phase={phase} stay={stay_count}/{SCRIPTED_STAY_STEPS_REQUIRED} gt_body=?"
            setattr(isaac_env, "_play_gt_debug_ee_body_id", body_id)

        # EE − target (reward sign) for env_0.
        err = (-gt_target_error_w(isaac_env, body_id)[0]).detach().float()
        xy_ok = bool((err[0].abs() <= float(GT_SUCCESS_XY_TOL_M)) and (err[1].abs() <= float(GT_SUCCESS_XY_TOL_M)))
        z_ok = bool(err[2].abs() <= float(SCRIPTED_STAY_Z_TOL_M))
        return (
            f"phase={phase} stay={stay_count}/{SCRIPTED_STAY_STEPS_REQUIRED} "
            f"gt_err=({float(err[0]):+.4f},{float(err[1]):+.4f},{float(err[2]):+.4f})m "
            f"xy<={GT_SUCCESS_XY_TOL_M:.4f} {'Y' if xy_ok else 'N'} | "
            f"z<={SCRIPTED_STAY_Z_TOL_M:.4f} {'Y' if z_ok else 'N'}"
        )
    except Exception as e:
        return f"stay_debug=unavailable({e})"


_action_freeze_announced = False

# Fail fast if action-space mismatch (e.g., a checkpoint trained with a different action dim).
try:
    if getattr(env.action_space, "shape", None) != getattr(model.action_space, "shape", None):
        print(f"[ERROR] Action space mismatch: env={env.action_space} vs model={model.action_space}", flush=True)
        simulation_app.close()
        sys.exit(1)
except Exception:
    pass

# ─── 10. Helper capture frame (non-blocking, skipped on failure) ────────────────
import traceback as _traceback

# Wrist camera capture (raw + YOLO-overlay).
_CAM_SENSOR_CFG = SceneEntityCfg("wrist_camera")
camera_frames: list[np.ndarray] = []
camera_det_frames: list[np.ndarray] = []
from evaluation.camera_capture import _to_uint8_rgb, draw_cached_detection
from evaluation.scene_cameras import create_scene_cameras, read_scene_cameras
_scene_cameras: dict = {}
scene_frames: dict[str, list[np.ndarray]] = {}


def _capture_scene_cameras() -> None:
    for name, frame in read_scene_cameras(_scene_cameras).items():
        if frame is not None:
            scene_frames.setdefault(name, []).append(frame)

_camera_sensor_warned = False


def _dump_camera_intrinsics() -> None:
    """Persist the REAL wrist-camera intrinsics (fx,fy,cx,cy) to assets/yolo/camera_intrinsics.json.

    This is the authoritative source (IsaacLab TiledCamera.data.intrinsic_matrices) that the YOLO
    dataset generator (extract_dataset_from_usd.py) must match — the standalone generator otherwise
    hardcodes focal/aperture and drifts from the true deploy camera. Written once per play run.
    """
    out_path = os.path.join(ASSETS_ROOT, "yolo", "camera_intrinsics.json")
    try:
        sensor = base_env.unwrapped.scene.sensors.get("wrist_camera")
        if sensor is None:
            return
        K = sensor.data.intrinsic_matrices[0].detach().cpu().numpy()
        payload = {
            "fx": float(K[0, 0]), "fy": float(K[1, 1]),
            "cx": float(K[0, 2]), "cy": float(K[1, 2]),
            "width": int(PLAY_CAMERA_WIDTH), "height": int(PLAY_CAMERA_HEIGHT),
            "source": "IsaacLab TiledCamera.data.intrinsic_matrices",
        }
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[CAMERA] Real wrist-camera intrinsics dumped → {out_path}: {payload}", flush=True)
    except Exception as e:
        print(f"[CAMERA] Could not dump wrist-camera intrinsics: {e}", flush=True)


def _capture_wrist_camera() -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (raw_rgb, det_rgb) from the env wrist camera; det_rgb draws the policy's YOLO cache."""
    global _camera_sensor_warned
    raw_env = base_env.unwrapped
    try:
        raw_rgb = _to_uint8_rgb(raw_env.scene.sensors["wrist_camera"].data.output["rgb"][0].detach().cpu().numpy())
    except Exception as e:
        if not _camera_sensor_warned:
            print(f"[CAMERA] wrist_camera read failed; camera video skipped: {e}", flush=True)
            _camera_sensor_warned = True
        return None, None
    if raw_rgb is None or raw_rgb.size == 0 or raw_rgb.max() <= 0:
        return None, None
    if args_cli.no_camera_det:
        return raw_rgb, None
    try:
        det_rgb = draw_cached_detection(raw_rgb, _get_yolo_detection_cache(raw_env, _CAM_SENSOR_CFG))
    except Exception as e:
        if not _camera_sensor_warned:
            print(f"[CAMERA] YOLO overlay unavailable: {e}", flush=True)
            _camera_sensor_warned = True
        # Keep the detection video continuous: raw view + exclusion overlay, no box.
        det_rgb = _draw_gripper_exclusion(raw_rgb.copy())
    return raw_rgb, det_rgb


# ─── 11. Eval loop ───────────────────────────────────────────────────────────
dt = base_env.unwrapped.step_dt

ep_rewards, ep_lengths, ep_success, ep_obstacles = [], [], [], []
ep_hits, ep_contact_steps = [], []  # whole robot vs obstacle (rl_env/obstacle_contacts.py)
_completed_play_episodes = 0

print(f"\n{'='*60}", flush=True)
print(f"  EVALUATION | {args_cli.num_episodes} ep | max {args_cli.video_length} steps/ep", flush=True)
print(f"  Model    : {checkpoint_tag}", flush=True)
print(f"  Video    : {'SKIP (--no_video)' if args_cli.no_video else 'frame manual (non-blocking)'}", flush=True)
print(f"{'='*60}\n", flush=True)

print("[INFO] Reset env...", flush=True)
obs = env.reset()
print("[INFO] Reset OK.", flush=True)
_dump_camera_intrinsics()
if not args_cli.no_video:
    # Created after reset so the close view is anchored on the placed object (first episode).
    try:
        _scene_cameras = create_scene_cameras(base_env.unwrapped)
    except Exception as e:
        print(f"[CAMERA] Scene cameras unavailable; scene videos skipped: {e}", flush=True)
_capture_scene_cameras()

cam_rgb, cam_det = _capture_wrist_camera()
if cam_rgb is not None:
    camera_frames.append(cam_rgb)
if cam_det is not None:
    camera_det_frames.append(cam_det)

for ep in range(args_cli.num_episodes):
    ep_reward, ep_steps = 0.0, 0
    ep_done = False
    ep_success_flag = False

    # Read at episode start: the auto-reset inside the final step already picks the next obstacle.
    _obstacle_cfgs = env_cfg.events.place_cylinder_under_gripper.params["obstacle_cfgs"]
    ep_obstacles.append(_obstacle_cfgs[int(base_env.unwrapped._active_obstacle[0])].name if _obstacle_cfgs else "none")
    print(f"[EP {ep+1}/{args_cli.num_episodes}] start... obstacle={ep_obstacles[-1]}", flush=True)

    while not ep_done and simulation_app.is_running():
        t0 = time.time()

        with torch.inference_mode():
            actions, _ = model.predict(obs, deterministic=True)

        # Once scripted grip/lift starts, the policy must stop sending arm deltas.
        # The env-side scripted controller holds the stable stay pose during grip
        # and then performs IK lift; letting PPO keep acting here causes camera
        # shake before the gripper has fully closed.
        phase0 = _get_scripted_phase0()
        if phase0 >= 1:
            actions = np.zeros_like(actions)
            if not _action_freeze_announced:
                print("[SCRIPTED] play action freeze active: policy arm deltas disabled", flush=True)
                _action_freeze_announced = True

        obs, rewards, dones, infos = env.step(actions)

        ep_reward += float(rewards[0])
        ep_steps  += 1

        _capture_scene_cameras()

        cam_rgb, cam_det = _capture_wrist_camera()
        if cam_rgb is not None:
            camera_frames.append(cam_rgb)
        if cam_det is not None:
            camera_det_frames.append(cam_det)

        # In this play cfg the only non-timeout termination is scripted lift success.
        # Sb3VecEnvWrapper exposes termination vs. timeout through this standard flag.
        if dones[0] and infos and isinstance(infos[0], dict):
            ep_success_flag = not bool(infos[0].get("TimeLimit.truncated", False))

        if dones[0] or ep_steps >= args_cli.video_length:
            ep_done = True

        if args_cli.real_time:
            s = dt - (time.time() - t0)
            if s > 0: time.sleep(s)

        # Progress print every 30 steps.
        if ep_steps % 30 == 0:
            _dbg = _get_stay_debug_text()
            print(
                f"  step {ep_steps:>3}/{args_cli.video_length} | rew={ep_reward:+.3f} | "
                f"frames={len(camera_frames)} | {_dbg}",
                flush=True,
            )

    if ep_done:
        _completed_play_episodes += 1
    ep_rewards.append(ep_reward)
    ep_lengths.append(ep_steps)
    ep_success.append(ep_success_flag)
    # A done step already moved the counts to _last_*; an episode cut by video_length is still live.
    _raw = base_env.unwrapped
    ep_hits.append(int((_raw._last_obstacle_hits if dones[0] else _raw._obstacle_hits)[0]))
    ep_contact_steps.append(int((_raw._last_obstacle_contact_steps if dones[0] else _raw._obstacle_contact_steps)[0]))

    status = "SUCCESS" if ep_success_flag else "timeout"
    print(f"[EP {ep+1}] {status} | {ep_obstacles[-1]} | reward={ep_reward:+.3f} | steps={ep_steps} | "
          f"obstacle hits={ep_hits[-1]} (contact steps={ep_contact_steps[-1]})", flush=True)

    # A done step already auto-reset the env (and advanced the obstacle); reset only when the
    # episode was cut by video_length, or the obstacle cycle would skip one.
    if ep < args_cli.num_episodes - 1 and not dones[0]:
        obs = env.reset()

# ─── 12. Encode video ────────────────────────────────────────────────────────
from evaluation.video import write_mp4

_encoded_videos = []
camera_video_path = None
if camera_frames:
    print(f"[INFO] Encoding {len(camera_frames)} wrist camera frames → mp4...", flush=True)
    try:
        import imageio
        camera_video_path = os.path.join(video_dir, f"camera_{timestamp}.mp4")
        write_mp4(imageio, camera_video_path, camera_frames, fps=30)
        _encoded_videos.append(camera_video_path)
        print(f"[INFO] Wrist camera OK: {camera_video_path}", flush=True)
    except Exception as e:
        print(f"[WARNING] Wrist camera encode failed: {e}", flush=True)
else:
    print("[WARNING] No wrist camera frames (sensor unavailable or not ready yet).", flush=True)

camera_det_video_path = None
if camera_det_frames:
    print(f"[INFO] Encoding {len(camera_det_frames)} wrist camera det frames → mp4...", flush=True)
    try:
        import imageio
        camera_det_video_path = os.path.join(video_dir, f"camera_det_{timestamp}.mp4")
        write_mp4(imageio, camera_det_video_path, camera_det_frames, fps=30)
        _encoded_videos.append(camera_det_video_path)
        print(f"[INFO] Wrist camera det OK: {camera_det_video_path}", flush=True)
    except Exception as e:
        print(f"[WARNING] Wrist camera det encode failed: {e}", flush=True)
else:
    print("[INFO] camera_det: skip (no detection boxes / no detections).", flush=True)

scene_video_paths = {}
for name, frames in scene_frames.items():
    print(f"[INFO] Encoding {len(frames)} scene_{name} frames → mp4...", flush=True)
    try:
        import imageio
        path = os.path.join(video_dir, f"scene_{name}_{timestamp}.mp4")
        write_mp4(imageio, path, frames, fps=30)
        _encoded_videos.append(path)
        scene_video_paths[name] = path
        print(f"[INFO] Scene {name} OK: {path}", flush=True)
    except Exception as e:
        print(f"[WARNING] Scene {name} encode failed: {e}", flush=True)

# ─── 13. Summary ─────────────────────────────────────────────────────────────
print(f"\n{'─'*50}", flush=True)
print("  SUMMARY", flush=True)
print(f"  Success : {sum(ep_success)}/{args_cli.num_episodes}", flush=True)
print(f"  Reward  : {np.mean(ep_rewards):+.3f} ± {np.std(ep_rewards):.3f}", flush=True)
print(f"  Steps   : {np.mean(ep_lengths):.1f} avg", flush=True)
print(f"  Hits    : {sum(ep_hits)} robot-obstacle hits | {sum(h > 0 for h in ep_hits)}/{len(ep_hits)} episodes", flush=True)
if camera_video_path: print(f"  Camera  : {camera_video_path}", flush=True)
if camera_det_video_path: print(f"  Cam+Det : {camera_det_video_path}", flush=True)
for name, path in scene_video_paths.items(): print(f"  Scene {name:<5}: {path}", flush=True)
print(f"  CamCfg  : {PLAY_CAMERA_WIDTH}x{PLAY_CAMERA_HEIGHT} | update_period={args_cli.camera_update_period:.4f}s", flush=True)
print(f"{'─'*50}\n", flush=True)

summary_path = os.path.join(video_dir, "eval_summary.txt")
with open(summary_path, "w") as f:
    f.write(f"Checkpoint  : {checkpoint_path}\n")
    f.write(f"Timestamp   : {timestamp}\n")
    f.write(f"Seed        : {args_cli.seed}\n")
    f.write(f"Episodes    : {args_cli.num_episodes}\n")
    f.write(f"Obstacles   : {', '.join(ep_obstacles)}\n")
    if camera_video_path: f.write(f"Wrist camera: {camera_video_path}\n")
    if camera_det_video_path: f.write(f"Cam+Det     : {camera_det_video_path}\n")
    for name, path in scene_video_paths.items(): f.write(f"Scene {name:<6}: {path}\n")
    f.write(f"Camera config: {PLAY_CAMERA_WIDTH}x{PLAY_CAMERA_HEIGHT} | update_period={args_cli.camera_update_period:.4f}s\n")
    f.write(f"\n{'─'*40}\n")
    f.write(f"{'EP':>4}  {'Reward':>10}  {'Steps':>6}  {'OK':>4}  {'Hits':>4}\n{'─'*40}\n")
    for i, (r, l, s, h) in enumerate(zip(ep_rewards, ep_lengths, ep_success, ep_hits)):
        f.write(f"{i+1:>4}  {r:>+10.3f}  {l:>6}  {'✔' if s else '✘':>4}  {h:>4}\n")
    f.write(f"{'─'*40}\n")
    f.write(f"{'AVG':>4}  {np.mean(ep_rewards):>+10.3f}  {np.mean(ep_lengths):>6.1f}  "
            f"{sum(ep_success)}/{args_cli.num_episodes}  {sum(ep_hits):>4}\n")
    f.write("Hits = whole robot (arm + gripper) vs obstacle contact onsets; the target object is not counted.\n")
print(f"[INFO] Summary: {summary_path}", flush=True)

# ─── 13b. Training-performance plots ─────────────────────────────────────────
# Render paper-standard figures from the checkpoint's TensorBoard scalars next to
# the eval outputs. checkpoint_dir holds PPO_*/events.out.tfevents.*. Guarded so a
# plotting failure never aborts the eval run.
try:
    from evaluation.training_plots import generate_training_plots
    plots_dir = os.path.join(video_dir, "training_plots")
    generate_training_plots(checkpoint_dir, plots_dir, title=checkpoint_tag)
    print(f"[INFO] Training plots: {plots_dir}", flush=True)
except Exception as e:
    print(f"[PLOTS][WARN] training plot generation skipped: {e}", flush=True)
    _traceback.print_exc()

# ─── 14. Cleanup ─────────────────────────────────────────────────────────────
_play_status = finish_play_attempt(
    video_dir, _play_status, _completed_play_episodes, ep_lengths,
    {**{f"scene_{name}": len(frames) for name, frames in scene_frames.items()},
     "camera": len(camera_frames), "camera_detection": len(camera_det_frames)}, _encoded_videos,
)
if not _play_status["play_complete"]:
    try:
        env.close()
    finally:
        simulation_app.app.post_uncancellable_quit(2)
        try:
            simulation_app.close(wait_for_replicator=False)
        finally:
            sys.exit(2)
env.close()
print("[INFO] Closing the simulator...", flush=True)
simulation_app.close()
print("[INFO] Done.", flush=True)
