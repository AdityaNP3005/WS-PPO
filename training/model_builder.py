"""Build single-actor PPO and DivC-PPO models."""

import math
import os

import numpy as np
from stable_baselines3 import PPO

from isaaclab.utils.io import dump_yaml

from rl_env.policy import AxisActorCriticPolicy, CostCriticPolicy, DivCPPO, PPOLag
from config import PPO_DEFAULTS
from config.training import LAG_DEFAULTS, SAFEPO_LAG_DEFAULTS


def build_agent_snapshot_cfg(
    cfg: dict,
    *,
    args_cli,
    obs_dim,
) -> dict:
    def _plain(value):
        if isinstance(value, dict):
            return {str(k): _plain(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return [_plain(v) for v in value]
        if isinstance(value, list):
            return [_plain(v) for v in value]
        return value

    snap = _plain(dict(cfg))
    snap["policy_kwargs"] = _plain(dict(cfg.get("policy_kwargs", {})))
    snap["ppo_head"] = args_cli.ppo_head
    snap["control_mode"] = "cartesian"
    snap["action_dim"] = 3
    snap["decomposed_advantage"] = bool(args_cli.decomposed_advantage)
    snap["lagrangian"] = bool(args_cli.lagrangian)
    snap["lag_axes"] = int(args_cli.lag_axes)
    snap["value_head_outputs"] = 2 if args_cli.lagrangian else 1  # PPO-Lag: reward critic + cost critic
    snap["num_envs"] = int(args_cli.num_envs)
    snap["max_steps_requested"] = int(args_cli.max_steps)
    snap["reward_error_source"] = "gt"
    snap["reward_units"] = "rate"  # learner reward = weighted reward rate (per-step / step_dt)
    if os.environ.get("ABLATION_PROTOCOL"):
        snap["comparison_protocol"] = os.environ["ABLATION_PROTOCOL"]
    arm = (os.environ.get("ABLATION10_ARM") or "").strip()
    snap["ablation10_arm"] = int(arm) if arm else None
    snap["obs_dim"] = obs_dim
    from config.env_flags import env_bool
    if env_bool("POINT_CLOUD", False):  # replay restores the grid from here (evaluation/checkpoint_assets.py)
        from config.perception import REGION_GRID
        snap["region_grid"] = REGION_GRID
    snap["z_control_mode"] = "policy"  # explicit compatibility metadata
    # Persist the TRAINING OBJECT (ablation-9 & any OBJECT_USD run) so a manual replay
    # (play.py) spawns the SAME object at the SAME height/floor + loads the SAME per-object
    # YOLO — without needing the OBJECT_*/YOLO_MODEL_PATH env vars re-set. play.py restores these
    # from agent.yaml before config is imported. Empty object_usd → the default primitive cylinder.
    from config.task import (
        CYLINDER_FLOOR_Z_M,
        OBJECT_CYL_HEIGHT_M,
        OBJECT_USD,
        OBJECT_USD_SCALE,
    )

    snap["object_usd"] = str(OBJECT_USD)
    snap["object_usd_scale"] = float(OBJECT_USD_SCALE)
    snap["object_cyl_height_m"] = float(OBJECT_CYL_HEIGHT_M)
    snap["cylinder_floor_z_m"] = float(CYLINDER_FLOOR_Z_M)
    snap["yolo_model_path"] = os.environ.get("YOLO_MODEL_PATH", "")
    # Record filter provenance only. Replay always uses the current canonical mask;
    # old checkpoint rectangle geometry must never override it.
    from config import (
        YOLO_GRIPPER_EXCLUSION_MASK_VERSION,
        YOLO_GRIPPER_EXCLUSION_MODE,
        YOLO_ROI_ENABLED,
        YOLO_TRAIN_BBOX_CENTER_JITTER_STD,
    )

    snap["yolo_roi_enabled"] = bool(YOLO_ROI_ENABLED)
    snap["yolo_detection_filter_mode"] = str(YOLO_GRIPPER_EXCLUSION_MODE)
    snap["yolo_gripper_exclusion_mask_version"] = int(YOLO_GRIPPER_EXCLUSION_MASK_VERSION)
    # Training provenance only: replay intentionally stays clean unless C3 sets
    # YOLO_OBS_NOISE_STD explicitly.
    snap["yolo_train_bbox_center_jitter_std"] = float(YOLO_TRAIN_BBOX_CENTER_JITTER_STD)
    return snap


def apply_ppo_head_runtime(
    model_obj,
    env_obj,
    *,
    args_cli,
) -> None:
    policy = getattr(model_obj, "policy", None)
    policy_axis_cfg = getattr(policy, "decomposed_config", None) or {}
    loaded_decomposed = bool(policy_axis_cfg.get("decomposed_advantage", False))
    requested_decomposed = bool(args_cli.decomposed_advantage)
    if loaded_decomposed != requested_decomposed:
        raise RuntimeError(
            "Cannot switch decomposed_advantage while resuming: the value head and rollout buffer differ. "
            "Replay the checkpoint as-is or start fresh training."
        )



def build_training_config(env, env_cfg, args_cli, params_dir):
    """Assemble the PPO/DivCPPO run config from the env + ablation flags.

    Auto-scales n_steps/batch_size, derives observation dimensions, picks the policy + algo class, prints the training
    banner and dumps params/agent.yaml. Returns the pieces main() needs downstream.
    Behaviour byte-identical to the old inline block.
    """
    _net_arch = PPO_DEFAULTS["net_arch"]

    # Auto-scale n_steps & batch_size from num_envs so the rollout stays manageable.
    # Important: SB3 only shows ep_rew_mean once an episode has finished.
    # An episode in this env is about 210 steps; with n_steps=64, ep_rew_mean only appears
    # after roughly ceil(210/64)=4 verbose/updates.
    if args_cli.num_envs <= 64:
        _n_steps = 256
        _batch_size = 1024
    elif args_cli.num_envs <= 128:
        _n_steps = 256
        _batch_size = 2048
    elif args_cli.num_envs <= 256:
        _n_steps = 256
        _batch_size = 4096
    else:  # 512+ envs
        _n_steps = 128
        _batch_size = 4096

    if args_cli.ppo_n_steps is not None:
        _n_steps = max(int(args_cli.ppo_n_steps), 8)
    if args_cli.ppo_batch_size is not None:
        _batch_size = max(int(args_cli.ppo_batch_size), 1)
    _ppo_n_epochs = max(int(args_cli.ppo_n_epochs), 1) if args_cli.ppo_n_epochs is not None else 3

    _rollout = _n_steps * args_cli.num_envs
    _batch_size = min(_batch_size, _rollout)
    print(f"[INFO] Auto-scaled n_steps={_n_steps}, batch_size={_batch_size} for num_envs={args_cli.num_envs}")
    print(f"[INFO] Rollout size = {_rollout:,} steps | n_epochs={_ppo_n_epochs}")
    if _rollout % _batch_size != 0:
        print(
            f"[WARNING] PPO rollout ({_rollout}) is not divisible by batch_size ({_batch_size}); "
            "SB3 will use a truncated last minibatch."
        )

    try:
        _episode_steps_est = int(math.ceil(float(env_cfg.episode_length_s) / (float(env_cfg.sim.dt) * float(env_cfg.decimation))))
    except Exception:
        _episode_steps_est = None
    if _episode_steps_est:
        _updates_until_ep_rew = max(1, int(math.ceil(_episode_steps_est / max(_n_steps, 1))))
        print(
            f"[INFO] Episode horizon ~= {_episode_steps_est} env steps; "
            f"ep_rew_mean appears after ~{_updates_until_ep_rew} PPO verbose/update(s)."
        )
        if _updates_until_ep_rew > 1:
            print(
                "[INFO] To get ep_rew_mean on every verbose, set PPO_DEFAULTS['n_steps']=256 "
                "and batch_size 2048/4096 in config/training.py."
            )

    obs_shape = getattr(getattr(env, "observation_space", None), "shape", None)
    obs_dim = int(np.prod(obs_shape)) if obs_shape is not None else 0

    policy_kwargs = {
        "net_arch": _net_arch,
        "log_std_init": PPO_DEFAULTS["log_std_init"],
    }
    decomposed_config = {"decomposed_advantage": bool(args_cli.decomposed_advantage)}
    policy_class = "MlpPolicy"
    if args_cli.decomposed_advantage:
        if args_cli.mode != "cartesian":
            raise RuntimeError("Decomposed advantage requires a 3D Cartesian action space.")
        policy_class = AxisActorCriticPolicy
        policy_kwargs["decomposed_config"] = decomposed_config

    ppo_cfg = {
        "seed": args_cli.seed,
        "n_steps": _n_steps,
        "batch_size": _batch_size,
        "n_epochs": _ppo_n_epochs,
        "learning_rate": PPO_DEFAULTS["learning_rate"],
        "gamma": PPO_DEFAULTS["gamma"],
        "gae_lambda": PPO_DEFAULTS["gae_lambda"],
        "clip_range": PPO_DEFAULTS["clip_range"],
        "target_kl": PPO_DEFAULTS.get("target_kl", None),
        "ent_coef": PPO_DEFAULTS["ent_coef"],
        "vf_coef": PPO_DEFAULTS["vf_coef"],
        "max_grad_norm": PPO_DEFAULTS["max_grad_norm"],
        "policy_kwargs": policy_kwargs,
    }

    agent_cfg = ppo_cfg
    # DivCPPO owns the optional XYZ buffer/train path; stock single runs stay SB3 PPO.
    algo_cls = DivCPPO if args_cli.decomposed_advantage else PPO
    if args_cli.lagrangian:  # arms 5-8 (docs/PRD_PPO_LAG.md)
        algo_cls, policy_class = PPOLag, CostCriticPolicy
        policy_kwargs["decomposed_config"] = decomposed_config
        # The value loss is the mean over two critics: doubling keeps each critic at the arm 1-4 weight.
        lag = LAG_DEFAULTS if args_cli.decomposed_advantage else SAFEPO_LAG_DEFAULTS
        ppo_cfg.update(lag, vf_coef=2 * PPO_DEFAULTS["vf_coef"], lag_axes=args_cli.lag_axes)

    _rollout = ppo_cfg["n_steps"] * args_cli.num_envs
    print("[INFO] ┌─ Training Config (PPO) ─────────────────────")
    print(f"[INFO] │  num_envs   = {args_cli.num_envs}")
    print(f"[INFO] │  n_steps    = {ppo_cfg['n_steps']}")
    print(f"[INFO] │  rollout    = n_steps × num_envs = {_rollout:,}")
    print(f"[INFO] │  batch_size = {ppo_cfg['batch_size']:,}")
    print(f"[INFO] │  n_epochs   = {ppo_cfg['n_epochs']}  →  {_rollout // ppo_cfg['batch_size'] * ppo_cfg['n_epochs']} gradient steps/update")
    print(f"[INFO] │  PPO_head   = {args_cli.ppo_head}")
    print(f"[INFO] │  obs_dim    = {obs_dim} (actor and critic)")
    print(
        "[INFO] │  advantage  = "
        f"decomposed_xyz={args_cli.decomposed_advantage} "
        f"({'reward + cost critics' if args_cli.lagrangian else 'scalar value head'}) algo={algo_cls.__name__}"
    )
    print("[INFO] └────────────────────────────────────────────────")

    dump_yaml(os.path.join(params_dir, "agent.yaml"), build_agent_snapshot_cfg(agent_cfg, args_cli=args_cli, obs_dim=obs_dim))

    return {
        "agent_cfg": agent_cfg,
        "algo_cls": algo_cls,
        "policy_class": policy_class,
        "obs_dim": obs_dim,
    }
