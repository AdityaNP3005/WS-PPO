"""Reward + termination wiring. Weights/scales: config/rewards_weights.py; math: rl_env/rewards/.

Term names are stable: TensorBoard tags and rl_env/policy/axis_rewards.py key on them.
"""

import isaaclab.envs.mdp as mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import config.rewards_weights as rw
from config.task import (
    GT_SUCCESS_XY_TOL_M,
    GT_SUCCESS_Z_TOL_M,
    GT_TARGET_CLEARANCE_ABOVE_CYLINDER_M,
    OBJECT_CYL_HEIGHT_M,
    YOLO_CONFIDENCE_THRESHOLD_PENALTY,
)
from rl_env.control.scripted_grasp import scripted_lift_success_termination
from rl_env.obstacle_contacts import obstacle_contact_monitor, obstacle_contact_now
from rl_env.env.runtime import (
    EE_LINK_NAME,
    JOINT_NAMES_ACTION_EXPR,
    JOINT_NAMES_CLAMP_EXPR,
)
from rl_env.rewards.obstacle_blame import obstacle_contact_axis
from rl_env.rewards.safety_terms import action_rate_l2_axis, joint_limit_clamp_penalty, yolo_no_detection_penalty
from rl_env.rewards.target_terms import (
    target_abs_penalty,
    target_alive_penalty,
    target_exp_reward,
    target_idle_penalty,
    target_progress_reward,
    target_stay_reward,
    target_success_once_bonus,
)


def gt_target_params(ee: bool = True, **extra) -> dict:
    """Fresh EE/object entities + GT hover-target geometry for the reward terms."""
    params = {"ee_cfg": SceneEntityCfg("robot", body_names=[EE_LINK_NAME])} if ee else {}
    params.update(
        object_cfg=SceneEntityCfg("cylinder"),
        object_height_m=OBJECT_CYL_HEIGHT_M,
        clearance_above_m=GT_TARGET_CLEARANCE_ABOVE_CYLINDER_M,
    )
    params.update(extra)
    return params


def _target_params(**overrides) -> dict:
    """Target-term params: GT target geometry; term-specific values on top."""
    return gt_target_params(**overrides)


def _target_term(func, weight: float, **params) -> RewTerm:
    return RewTerm(func=func, weight=weight, params=_target_params(**params))


def _axis_term(func, weight: float, axis: str, scale_m: float) -> RewTerm:
    """Single-axis target term; the scale goes to the param that axis reads."""
    return _target_term(func, weight, active_axes=axis, **{"z_scale_m" if axis == "z" else "xy_scale_m": scale_m})


_BAND = dict(xy_tol_m=GT_SUCCESS_XY_TOL_M, z_tol_m=GT_SUCCESS_Z_TOL_M)
_IDLE = dict(
    idle_xy_threshold_m=GT_SUCCESS_XY_TOL_M,
    idle_z_threshold_m=GT_SUCCESS_Z_TOL_M,
    idle_action_threshold=rw.IDLE_ACTION_THRESHOLD,
    action_term_name="arm_action",
)


@configclass
class RewardsCfg:
    """Per-axis shaping over the GT EE→target error (see docs/REWARD_DESIGN.md)."""

    # Best-so-far progress per axis.
    penalty_x = _axis_term(target_progress_reward, rw.W_PROGRESS_X, "x", rw.PROGRESS_X_SCALE_M)
    penalty_y = _axis_term(target_progress_reward, rw.W_PROGRESS_Y, "y", rw.PROGRESS_Y_SCALE_M)
    penalty_z = _axis_term(target_progress_reward, rw.W_PROGRESS_Z, "z", rw.PROGRESS_Z_SCALE_M)
    # Bounded normalized distance per axis.
    abs_x = _axis_term(target_abs_penalty, rw.W_ABS_X, "x", rw.ABS_X_SCALE_M)
    abs_y = _axis_term(target_abs_penalty, rw.W_ABS_Y, "y", rw.ABS_Y_SCALE_M)
    abs_z = _axis_term(target_abs_penalty, rw.W_ABS_Z, "z", rw.ABS_Z_SCALE_M)
    # Exponential, coarse scale: far-field pull.
    exp_x_coarse = _axis_term(target_exp_reward, rw.W_EXP_COARSE_X, "x", rw.EXP_COARSE_X_SCALE_M)
    exp_y_coarse = _axis_term(target_exp_reward, rw.W_EXP_COARSE_Y, "y", rw.EXP_COARSE_Y_SCALE_M)
    exp_z_coarse = _axis_term(target_exp_reward, rw.W_EXP_COARSE_Z, "z", rw.EXP_COARSE_Z_SCALE_M)
    # Exponential, fine scale: precision in the last few cm.
    exp_x = _axis_term(target_exp_reward, rw.W_EXP_FINE_X, "x", rw.EXP_FINE_X_SCALE_M)
    exp_y = _axis_term(target_exp_reward, rw.W_EXP_FINE_Y, "y", rw.EXP_FINE_Y_SCALE_M)
    exp_z = _target_term(target_exp_reward, rw.W_EXP_FINE_Z, active_axes="z", z_scale_m=rw.EXP_FINE_Z_SCALE_M,
                         xy_gate_m=rw.EXP_FINE_Z_XY_GATE_M)
    # Off target while the axis action is ~zero.
    gt_idle_x = _target_term(target_idle_penalty, rw.W_IDLE, active_axes="x", **_IDLE)
    gt_idle_y = _target_term(target_idle_penalty, rw.W_IDLE, active_axes="y", **_IDLE)
    gt_idle_z = _target_term(target_idle_penalty, rw.W_IDLE, active_axes="z", **_IDLE)
    # Target band (all three axes): first entry, staying, time pressure outside it.
    success_once = _target_term(target_success_once_bonus, rw.W_SUCCESS_ONCE, **_BAND)
    stay_xy = _target_term(target_stay_reward, rw.W_STAY, **_BAND)
    alive_penalty = _target_term(target_alive_penalty, rw.W_ALIVE, **_BAND)
    # Safety / smoothness.
    no_detection_penalty = RewTerm(
        func=yolo_no_detection_penalty,
        weight=rw.W_NO_DET,
        params={"sensor_cfg": SceneEntityCfg("wrist_camera"), "conf_threshold": YOLO_CONFIDENCE_THRESHOLD_PENALTY},
    )
    action_rate_x = RewTerm(func=action_rate_l2_axis, weight=rw.W_ACTION_RATE, params={"axis": 0})
    action_rate_y = RewTerm(func=action_rate_l2_axis, weight=rw.W_ACTION_RATE, params={"axis": 1})
    action_rate_z = RewTerm(func=action_rate_l2_axis, weight=rw.W_ACTION_RATE, params={"axis": 2})
    joint_limit_clamp = RewTerm(
        func=joint_limit_clamp_penalty,
        weight=rw.W_JOINT_CLAMP,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES_CLAMP_EXPR),
            "max_deviation": rw.JOINT_MAX_DEVIATION_RAD,
            "action_term_name": "arm_action",
            "action_joint_names": JOINT_NAMES_ACTION_EXPR,
        },
    )
    # Robot-obstacle contact: the same per-step test as the hit counter (contact steps), not per hit,
    # so pressing against the obstacle keeps costing. One weight; OBSTACLE_PENALTY_ATTRIBUTION picks
    # who pays it (UR10eEnvCfg drops the other set): shared = every axis stream (ablation),
    # axis = only the guilty axes, full weight each (rl_env/rewards/obstacle_blame.py).
    obstacle_contact_penalty = RewTerm(func=obstacle_contact_now, weight=rw.W_OBSTACLE_CONTACT * rw.SHARED_TERM_SCALE)
    obstacle_contact_x = RewTerm(func=obstacle_contact_axis, weight=rw.W_OBSTACLE_CONTACT,
                                 params={"axis": 0, "ee_cfg": SceneEntityCfg("robot", body_names=[EE_LINK_NAME])})
    obstacle_contact_y = RewTerm(func=obstacle_contact_axis, weight=rw.W_OBSTACLE_CONTACT,
                                 params={"axis": 1, "ee_cfg": SceneEntityCfg("robot", body_names=[EE_LINK_NAME])})
    obstacle_contact_z = RewTerm(func=obstacle_contact_axis, weight=rw.W_OBSTACLE_CONTACT,
                                 params={"axis": 2, "ee_cfg": SceneEntityCfg("robot", body_names=[EE_LINK_NAME])})


@configclass
class TerminationsCfg:
    """Episode ends after a successful lift or an episode time-out."""

    lift_success = DoneTerm(func=scripted_lift_success_termination)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # Never terminates: counts robot-obstacle hits every step (rl_env/obstacle_contacts.py),
    # plus contact steps per blamed world axis (same rule as obstacle_contact_x/y/z).
    obstacle_contact = DoneTerm(func=obstacle_contact_monitor,
                                params={"ee_cfg": SceneEntityCfg("robot", body_names=[EE_LINK_NAME])})


def _print_reward_terms() -> None:
    print("[env_cfg] Reward terms (GT error):")
    for name, term in vars(RewardsCfg()).items():
        off = term.weight == 0 or (
            name.startswith("obstacle_contact_")
            and (name == "obstacle_contact_penalty") != (rw.OBSTACLE_PENALTY_ATTRIBUTION == "shared"))
        print(f"[env_cfg]   [{'OFF ' if off else 'USED'}] {name:<22} weight={float(term.weight):>9g} | {term.func.__name__}")


_print_reward_terms()
