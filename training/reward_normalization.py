"""Scalar PPO learner units with the same per-step return RMS as DivC.

The environment still returns per-step scalar rewards. Only the reward presented
to the scalar learner is converted to a rate, before normalization and clipping.
DivC continues using its existing collector and ordinary VecNormalize unchanged.
Arms 3/4 use the *StateOnly* variants: only the 12D state is standardized, the region features keep their 0-1 scale.
"""
import math

from stable_baselines3.common.vec_env import VecNormalize


class PpoRewardVecNormalize(VecNormalize):
    def __init__(self, venv, *, step_dt, **kwargs):
        self.reward_step_dt = float(step_dt)
        if not math.isfinite(self.reward_step_dt) or self.reward_step_dt <= 0:
            raise ValueError("Scalar PPO reward conversion requires positive finite step_dt")
        super().__init__(venv, **kwargs)

    def normalize_reward(self, reward):
        # step_wait updates ret_rms from the unmodified environment reward first.
        # Inference disables norm_reward and receives the original env reward.
        if self.norm_reward:
            reward = reward / self.reward_step_dt
        return super().normalize_reward(reward)


STATE_DIM = 12  # the policy's 12D state; later columns are the arm 3/4 region features


class _StateOnlyObsNorm:
    """Standardize only the 12D state. Region features are already 0-1 (1 = touching the gripper); standardizing
    their near-zero variance turned them into a 0-or-clip(10) switch (docs/PRD_REGION_FEATURES.md, R2b)."""

    def _normalize_obs(self, obs, obs_rms):
        out = super()._normalize_obs(obs, obs_rms)
        out[..., STATE_DIM:] = obs[..., STATE_DIM:]
        return out

    def _unnormalize_obs(self, obs, obs_rms):
        out = super()._unnormalize_obs(obs, obs_rms)
        out[..., STATE_DIM:] = obs[..., STATE_DIM:]
        return out


class StateOnlyVecNormalize(_StateOnlyObsNorm, VecNormalize):
    pass


class PpoRewardStateOnlyVecNormalize(_StateOnlyObsNorm, PpoRewardVecNormalize):
    pass
