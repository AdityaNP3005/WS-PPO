"""Rebuild the saved Stage 2 environment/model before deterministic inference."""


def setup():
    """
    Parallel deterministic INFERENCE validation — UR10e centering.

    Runs the checkpoint DETERMINISTICALLY (exploration noise OFF) in many parallel
    envs until ≥ --min_episodes episodes have finished, then measures the GT error
    distribution (E_xy / E_z / norm), stable success (20 consecutive steps),
    precision-hold, and the BIAS vs JITTER split. One-step reach is still recorded as a diagnostic.

    This complements the TRAINING metrics (stochastic rollout, noise ON, from TensorBoard)
    with INFERENCE metrics (deterministic): the precision of the model when actually deployed.

    The GT formulas (target/EE/error, success tolerance) copy EXACTLY
    `training/callbacks/monitor_stats.py::_accumulate_gt_stats` so the numbers compare like for like.

    Run:
        isaaclab.sh -p validate_inference.py --checkpoint logs/sb3/Isaac-UR10e-WS-PPO-v0/<run>/model.zip

    Output → <play_outputs>/<run start>_<method>/inference/ (next to play/):
        inference_metrics.json   ← full statistics (mean/std/median/p90/p95, bias/jitter)
        validation_summary.txt   ← table with the two metric sets side by side (Training vs Inference)
        hist_exy.png             ← E_xy histogram (bias vs scatter, visually)
    """

    # ─── 1. Parse arguments BEFORE importing Isaac Sim ────────────────────────────────
    import argparse
    import os
    import sys

    from isaaclab.app import AppLauncher

    _SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _SCRIPT_DIR not in sys.path:
        sys.path.insert(0, _SCRIPT_DIR)

    # Force rl_env to be imported from this repository, not from another checkout on sys.path
    for _m in list(sys.modules):
        if _m == "rl_env" or _m.startswith("rl_env."):
            del sys.modules[_m]

    from rl_env.project_config import PLAY_ENV_ID, log_base

    from config import PLAY_DEFAULTS
    from evaluation.inference_bootstrap import (
        apply_runtime_defaults, load_checkpoint_context, apply_checkpoint_model,
        configure_inference_device, configure_inference_detector, load_inference_policy,
    )

    from evaluation.validation_contract import (
        positive_int, nonnegative_int, evaluation_context, create_evaluation_directory, atomic_json,
    )
    from config.training import VALIDATION_DEFAULTS
    from evaluation.checkpoint_contract import METHODS, require_normalizer_method

    parser = argparse.ArgumentParser(description="Parallel deterministic inference validation for the UR10e.")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Override PLAY_DEFAULTS checkpoint; if both are empty, use the newest model.zip.")
    parser.add_argument("--seed", type=nonnegative_int, default=None, help="Explicit evaluation seed.")
    parser.add_argument("--method", choices=tuple(METHODS), default=None, help="Require the matching new-protocol baseline.")
    parser.add_argument("--num_envs", type=positive_int, default=positive_int(VALIDATION_DEFAULTS["num_envs"]),
                        help="Number of parallel envs (default 128, proven safe in training).")
    parser.add_argument("--min_episodes", type=positive_int, default=positive_int(VALIDATION_DEFAULTS["min_episodes"]),
                        help="Stop after at least N finished episodes (default 256).")
    parser.add_argument("--max_steps", type=nonnegative_int, default=nonnegative_int(VALIDATION_DEFAULTS["max_steps"]),
                        help="Safety cap on the number of steps (0 = auto: ceil(min_ep/num_envs+2)*280).")
    parser.add_argument("--out", type=str, default=None,
                        help="Output folder. Empty → <play_outputs>/<run start>_<method>/inference/.")
    AppLauncher.add_app_launcher_args(parser)

    # Cameras MUST be on: the policy is vision-conditioned (YOLO obs from wrist_camera).
    os.environ.setdefault("ENABLE_CAMERAS", "1")
    os.environ.setdefault("HEADLESS", "1")
    if "--enable_cameras" not in sys.argv:
        sys.argv.append("--enable_cameras")
    if "--headless" not in sys.argv:
        sys.argv.append("--headless")

    args_cli = parser.parse_args()

    # ── Defaults from PLAY_DEFAULTS (device, YOLO, camera), same as play.py ──
    from config.env_flags import env_int
    args_cli.seed = args_cli.seed if args_cli.seed is not None else env_int("SEED", int(PLAY_DEFAULTS["seed"]))
    args_cli.seed = nonnegative_int(args_cli.seed)
    apply_runtime_defaults(args_cli, PLAY_DEFAULTS)
    print("[SETTINGS] Validation defaults loaded from config/training.py", flush=True)

    # Reuse the path restored by config.training before perception/task froze.
    args_cli.checkpoint = PLAY_DEFAULTS["checkpoint"]
    _candidate_checkpoint = args_cli.checkpoint
    if _candidate_checkpoint is None:
        print(f"[ERROR] No model.zip in {log_base()}.", flush=True)
        sys.exit(1)

    _checkpoint_context = load_checkpoint_context(
        _candidate_checkpoint, matched_validation=True, method=args_cli.method)
    _checkpoint_agent_cfg_early = _checkpoint_context.agent
    _matched_method = _checkpoint_context.method
    vecnorm_path = _checkpoint_context.normalizer
    apply_checkpoint_model(args_cli, _checkpoint_context)
    _RUN_DEVICE = configure_inference_device(args_cli)
    print(
        f"[MODE] control_mode={args_cli.mode} | PPO_head={args_cli.ppo_head}",
        flush=True,
    )

    configure_inference_detector(args_cli)

    checkpoint_path = _candidate_checkpoint
    _validation_context = evaluation_context(checkpoint_path, args_cli.seed, args_cli.num_envs)
    _validation_context["comparison_protocol"] = _checkpoint_agent_cfg_early.get("comparison_protocol", "historical")
    _validation_context["method"] = _matched_method or "historical"
    _validation_context["reward_error_source"] = "gt"
    out_dir = create_evaluation_directory(checkpoint_path, args_cli.out)
    _validation_context['eval_id'] = os.path.basename(out_dir)
    atomic_json(os.path.join(out_dir, "validation_status.json"), {
        **_validation_context, "validation_complete": False, "reason": "pending",
        "episodes_requested": args_cli.min_episodes, "episodes_completed": 0,
    })

    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    # ─── 2. Import after Isaac Sim is active ───────────────────────────────────────
    import rl_env  # noqa: F401
    from rl_env.env import PLAY_OBJECT_FARTHEST_RADIUS_M, UR10eEnvCfg
    from rl_env.env.factory import make_isaac_env

    ENV_ID = PLAY_ENV_ID

    # ─── 3. Output dir ───────────────────────────────────────────────────────────
    checkpoint_tag = os.path.basename(os.path.dirname(checkpoint_path))

    print(f"[INFO] Checkpoint : {checkpoint_path}", flush=True)
    print(f"[INFO] Output dir : {out_dir}", flush=True)

    # ─── 4. Build env (mirror train_ur10e.py, parallel num_envs) ──────────────────
    env_cfg = UR10eEnvCfg()
    from config.task import OBSTACLE_EVAL_USDS
    from rl_env.env.scene_cfg import set_obstacles
    set_obstacles(env_cfg, OBSTACLE_EVAL_USDS)  # inference uses obstacles unseen in training
    for key, sensor_cfg in vars(env_cfg.scene).items():  # contact points: inference only (training cost)
        if key.endswith("_contact") and sensor_cfg is not None:
            sensor_cfg.track_contact_points = True
            # Buffer = this x num_envs points; the default 4 overflowed at the sill (16 links pressing)
            # and the overflow crashes Isaac Lab's unpacking with a CUDA index assert.
            sensor_cfg.max_contact_data_count_per_prim = 256
    # Contact-vs-camera projection needs the wrist camera's current pose; by default Isaac Lab only
    # refreshes camera.data.pos_w/quat_w_ros at reset (the arm moves, the camera with it).
    env_cfg.scene.wrist_camera.update_latest_camera_pose = True
    print(f"[OBSTACLES] inference set (cycled per env/episode): {[os.path.basename(p) for p in OBSTACLE_EVAL_USDS]}", flush=True)

    # OOD placement (Ablation 11 `ood_r*`): push the object to a FIXED radius, random direction.
    # This is the TRAIN cfg (not UR10eEnvCfg_PLAY, which forces num_envs=1 + scripted grasp), so
    # the radial_offset_m that assembly.py sets on the PLAY cfg never reached us — the whole
    # ood_* family silently measured the nominal ±0.04 square. ponytail: applied ONLY when the
    # env var is explicitly set; the constant's default (0.04) would switch every nominal run
    # from uniform-square to fixed-radius ring and break comparability with past results.
    if os.environ.get("PLAY_OBJECT_RADIUS_M", "").strip():
        env_cfg.events.place_cylinder_under_gripper.params["radial_offset_m"] = PLAY_OBJECT_FARTHEST_RADIUS_M
        print(f"[OOD] object placement radius = {PLAY_OBJECT_FARTHEST_RADIUS_M:.4f} m "
              f"(fixed radius, random direction)", flush=True)

    base_env = make_isaac_env(
        env_cfg, ENV_ID, num_envs=args_cli.num_envs, seed=args_cli.seed, device=_RUN_DEVICE,
        camera=(args_cli.camera_resolution, args_cli.camera_update_period, "Validator"),
    )
    isaac_env = base_env.unwrapped

    _model_device = "cuda" if _RUN_DEVICE.startswith("cuda") else "cpu"
    env, model = load_inference_policy(
        base_env, checkpoint_path, vecnorm_path,
        seed=args_cli.seed, device=_model_device, simulation_app=simulation_app,
    )
    require_normalizer_method(env, model, _matched_method, isaac_env.step_dt)
    _validation_context["normalizer_class"] = type(env).__name__
    _validation_context["value_head_outputs"] = int(model.policy.value_net.out_features)
    print("[INFO] Single-actor model loaded", flush=True)

    # Runtime objects only; run() imports its own modules/constants.
    return {
        '_validation_context': _validation_context,
        'args_cli': args_cli,
        'checkpoint_path': checkpoint_path,
        'checkpoint_tag': checkpoint_tag,
        'env': env,
        'env_cfg': env_cfg,
        'isaac_env': isaac_env,
        'model': model,
        'out_dir': out_dir,
        'simulation_app': simulation_app,
    }
