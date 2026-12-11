from __future__ import annotations

"""Map IsaacLab's weighted reward terms into deployable Cartesian XYZ streams."""

import math
from collections.abc import Sequence

import torch

from rl_env.env_wrappers import find_isaac_env


AXIS_REWARD_TERMS = (
    frozenset(("penalty_x", "abs_x", "exp_x_coarse", "exp_x", "gt_idle_x", "action_rate_x", "obstacle_contact_x")),
    frozenset(("penalty_y", "abs_y", "exp_y_coarse", "exp_y", "gt_idle_y", "action_rate_y", "obstacle_contact_y")),
    frozenset(("penalty_z", "abs_z", "exp_z_coarse", "exp_z", "gt_idle_z", "action_rate_z", "obstacle_contact_z")),
)
# Present only in some configs: obstacle_contact_x/y/z (axis attribution).
OPTIONAL_AXIS_TERMS = frozenset(("obstacle_contact_x", "obstacle_contact_y", "obstacle_contact_z"))
SHARED_REWARD_TERMS = frozenset(
    # obstacle_contact_penalty: OBSTACLE_PENALTY_ATTRIBUTION=shared only (the ablation of per-axis blame).
    ("success_once", "stay_xy", "alive_penalty", "no_detection_penalty", "joint_limit_clamp", "obstacle_contact_penalty")
)
REQUIRED_REWARD_TERMS = frozenset().union(*(terms - OPTIONAL_AXIS_TERMS for terms in AXIS_REWARD_TERMS))
KNOWN_REWARD_TERMS = frozenset().union(*AXIS_REWARD_TERMS, SHARED_REWARD_TERMS)


def validate_reward_terms(term_names: Sequence[str]) -> None:
    names = frozenset(str(name) for name in term_names)
    unknown = sorted(names - KNOWN_REWARD_TERMS)
    missing = sorted(REQUIRED_REWARD_TERMS - names)
    if unknown or missing:
        raise RuntimeError(
            "Decomposed advantage reward mapping mismatch: "
            f"unknown={unknown or []}, missing={missing or []}"
        )


def decompose_step_reward(term_names: Sequence[str], step_reward: torch.Tensor) -> torch.Tensor:
    """Return [num_envs, 3]; shared terms are copied in full to every axis."""
    validate_reward_terms(term_names)
    if step_reward.ndim != 2 or step_reward.shape[1] != len(term_names):
        raise RuntimeError(
            f"Invalid RewardManager step reward shape {tuple(step_reward.shape)} for {len(term_names)} terms"
        )
    by_name = {str(name): step_reward[:, idx] for idx, name in enumerate(term_names)}
    shared = sum((by_name[name] for name in SHARED_REWARD_TERMS if name in by_name), start=torch.zeros_like(step_reward[:, 0]))
    streams = [shared + sum((by_name[name] for name in terms if name in by_name), start=torch.zeros_like(shared))
               for terms in AXIS_REWARD_TERMS]
    return torch.stack(streams, dim=1)


def reward_scene_env(vec_env):
    """IsaacLab env owning the RewardManager behind an SB3 env/wrapper chain."""
    env = find_isaac_env(vec_env, required_attrs=("reward_manager", "num_envs"))
    if env is None:
        raise RuntimeError("could not resolve the IsaacLab environment owning reward_manager")
    return env


def manager_step_reward(env) -> tuple[tuple[str, ...], torch.Tensor]:
    """(term names, [N, terms] weighted step reward) from the env's RewardManager."""
    manager = getattr(env, "reward_manager", None)
    terms = tuple(getattr(manager, "_term_names", ()) or ())
    step_reward = getattr(manager, "_step_reward", None)
    if not torch.is_tensor(step_reward):
        raise RuntimeError("RewardManager._step_reward is unavailable")
    return terms, step_reward
