from __future__ import annotations

"""PPO-Lagrangian on SB3 PPO / DivC-PPO: port of SafePO ppo_lag.py (docs/PRD_PPO_LAG.md).

Robot-obstacle contact steps are a cost with a limit instead of a reward penalty:
advantage = (standardized A_r - lambda * centred A_c) / (1 + lambda), lambda updated once per rollout.
"""

import copy
from collections import deque
from functools import partial

import numpy as np
import torch as th
from stable_baselines3.common.type_aliases import RolloutBufferSamples
from stable_baselines3.common.vec_env import VecEnvWrapper
from torch import nn

from rl_env.env_wrappers import find_isaac_env
from rl_env.policy.axis_policy import AxisActorCriticPolicy
from rl_env.policy.axis_rollout_buffer import AxisRolloutBuffer
from rl_env.policy.divc_ppo import DivCPPO


class CostColumn(VecEnvWrapper):
    """Per-step obstacle cost from the contact counters (rl_env/obstacle_contacts.py); the reward is untouched."""

    def __init__(self, venv, source=None):
        super().__init__(venv)
        self.source = source or find_isaac_env(venv, required_attrs=("reward_manager", "num_envs"))
        self._prev = 0
        self.ep_costs: list[list[float]] = []  # [total, x, y, z] contact steps of the episodes finished since the last lambda update

    def reset(self):
        self._prev = 0
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        env = self.source
        now = th.cat([env._obstacle_contact_steps[:, None], env._obstacle_axis_steps], dim=1)
        last = th.cat([env._last_obstacle_contact_steps[:, None], env._last_obstacle_axis_steps], dim=1)
        done = th.as_tensor(dones, device=now.device, dtype=th.bool)
        # A finished episode's counters were moved to _last_* and zeroed before this read.
        cost = (th.where(done[:, None], last, now) - self._prev).cpu().numpy().astype(np.float32)
        self._prev = now
        self.ep_costs += last[done].tolist()
        self.reward_cost = np.column_stack([rewards, cost[:, 0]]).astype(np.float32)  # PPO-Lag streams
        self.cost_axes = cost[:, 1:]  # DivC-Lag: contact steps blamed on x/y/z
        return obs, rewards, dones, infos


class _Cat(nn.Module):
    def __init__(self, *modules):
        super().__init__()
        self.parts = nn.ModuleList(modules)

    def forward(self, x):
        return th.cat([part(x) for part in self.parts], dim=1)


class CostCriticPolicy(AxisActorCriticPolicy):
    """Separate reward and cost critics (own trunk and head each); values are (B, 2) = [V_r, V_c]."""

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        extractor = self.mlp_extractor
        critics = [nn.Sequential(copy.deepcopy(extractor.value_net), nn.Linear(extractor.latent_dim_vf, 1))
                   for _ in range(2)]
        for trunk, head in critics:  # SB3's orthogonal gains; also makes the two copies independent
            trunk.apply(partial(self.init_weights, gain=np.sqrt(2)))
            head.apply(partial(self.init_weights, gain=1))
        # Every SB3/DivC value path is value_net(mlp_extractor critic latent): put both critics in the latent.
        extractor.value_net = _Cat(*critics)
        self.value_net = nn.Identity()
        self.value_net.out_features = 2
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class LagRolloutBuffer(AxisRolloutBuffer):
    """Streams: K reward columns then K cost columns (K = 1 PPO-Lag, 3 DivC-Lag)."""

    def __init__(self, *args, axis_dim: int = 2, **kwargs):
        self.axis_dim = axis_dim
        super().__init__(*args, **kwargs)

    def add(self, obs, action, reward, episode_start, value, log_prob) -> None:
        if self.axis_dim == 2:  # PPO-Lag: joint log-prob of the three independent action axes
            log_prob = log_prob.sum(dim=1)
        super().add(obs, action, reward, episode_start, value, log_prob)

    def reset(self) -> None:
        super().reset()
        self.log_probs = self.log_probs[..., : self.axis_dim // 2]

    def combine(self, lam) -> None:  # float, or (K,) array: one multiplier per axis
        """SafePO: standardize A_r, centre A_c (both over the rollout), then mix. Returns stay per stream."""
        k = self.axis_dim // 2
        adv_r, adv_c = self.advantages[..., :k], self.advantages[..., k:]
        adv_r = (adv_r - adv_r.mean(axis=(0, 1))) / (adv_r.std(axis=(0, 1)) + 1e-8)
        self.advantages = (adv_r - lam * (adv_c - adv_c.mean(axis=(0, 1)))) / (1 + lam)

    def _get_samples(self, batch_inds, env=None):
        s = super()._get_samples(batch_inds)
        k = self.axis_dim // 2
        # One target per critic: the mean over its K streams has the same gradient as K broadcast targets.
        old_values, returns = (th.stack([x[:, :k].mean(dim=1), x[:, k:].mean(dim=1)], dim=1)
                               for x in (s.old_values, s.returns))
        if k == 1:  # stock PPO.train(): flat value targets in the order of values.flatten()
            return RolloutBufferSamples(s.observations, s.actions, old_values.flatten(), s.old_log_prob.flatten(),
                                        s.advantages.flatten(), returns.flatten())
        return s._replace(old_values=old_values, returns=returns)


class PPOLag(DivCPPO):
    """PPO-Lag (decomposed_advantage off) and DivC-Lag (on): one multiplier on contact steps per episode.

    lag_axes=3 (arm 9, DivC only): one multiplier per action axis on the contact steps blamed on that axis,
    each against cost_limit / 3.
    safepo=True (PPO-Lag baselines, arms 5 and 7): SafePO's own multiplier update, Adam on the unclipped excess of
    Jc = mean over the episodes ending this rollout of the last-50-episode average cost. DivC-Lag keeps the clipped step.
    """

    safepo = False  # class default: checkpoints saved before the flag existed load as the clipped step

    def __init__(self, *args, cost_limit: float = 0.0, lag_init: float = 0.0, lag_lr: float = 0.0, lag_axes: int = 1,
                 safepo: bool = False, **kwargs):
        self.cost_limit, self.lag_init, self.lag_lr = float(cost_limit), float(lag_init), float(lag_lr)
        self.lag_axes = int(lag_axes)
        decomposed = ((kwargs.get("policy_kwargs") or {}).get("decomposed_config") or {}).get("decomposed_advantage")
        assert self.lag_axes == 1 or (self.lag_axes == 3 and decomposed), "per-axis multipliers need DivC"
        self.safepo = bool(safepo)
        assert not (self.safepo and decomposed), "the SafePO update is for the PPO-Lag baselines only"
        kwargs.update(rollout_buffer_class=LagRolloutBuffer, rollout_buffer_kwargs={"axis_dim": 6 if decomposed else 2},
                      normalize_advantage=False)  # combine() already normalized, as SafePO does
        super().__init__(*args, **kwargs)

    @staticmethod
    def _wrap_env(env, verbose: int = 0, monitor_wrapper: bool = True):
        return CostColumn(DivCPPO._wrap_env(env, verbose, monitor_wrapper))

    def _setup_model(self) -> None:
        super()._setup_model()
        if not hasattr(self, "lag_opt"):  # load() restores the pickled optimizer (lambda) first
            shape = () if self.lag_axes == 1 else (self.lag_axes,)
            # DivC-Lag: plain step, not Adam: with ~150 updates Adam never forgets the early cost (~70) and the step
            # shrinks 26x. PPO-Lag (safepo) keeps SafePO's Adam.
            optimizer = th.optim.Adam if self.safepo else th.optim.SGD
            self.lag_opt = optimizer([th.nn.Parameter(th.full(shape, self.lag_init))], lr=self.lag_lr)
        if self.safepo and not hasattr(self, "cost_window"):  # load() restores the pickled window first
            self.cost_window = deque(maxlen=50)

    @property
    def lag(self) -> th.Tensor:
        return self.lag_opt.param_groups[0]["params"][0]

    def _own_rollouts(self) -> bool:
        return True

    def _axis_rewards(self) -> np.ndarray:
        if not self._decomposed():
            return self.env.reward_cost.copy()
        return np.concatenate([super()._axis_rewards(), self.env.cost_axes], axis=1)

    def train(self) -> None:
        costs = self.env.ep_costs
        per_axis = self.lag_axes > 1
        if costs:
            mean = np.mean(costs, axis=0)  # [total, x, y, z]
            if self.safepo:  # SafePO logs the 50-episode average at every episode end and updates on their mean
                averages = [self.cost_window.append(row[0]) or np.mean(self.cost_window) for row in costs]
                excess = np.mean(averages) - self.cost_limit
            else:
                excess = (mean[1:] if per_axis else mean[0]) - self.cost_limit / self.lag_axes
                excess = np.clip(excess, -1.0, 1.0)  # early cost is ~70: without the clip lambda jumps 2.4 per update
            self.lag_opt.zero_grad()
            (-self.lag * th.as_tensor(excess, dtype=th.float32)).sum().backward()
            self.lag_opt.step()
            self.lag.data.clamp_(min=0.0)
            self.logger.record("train/ep_cost", float(mean[0]))
            for axis, value in zip("xyz", mean[1:] if per_axis else ()):
                self.logger.record(f"train/ep_cost_{axis}", float(value))
            costs.clear()
        lam = self.lag.detach().numpy() if per_axis else self.lag.item()
        self.logger.record("train/lagrangian", float(np.mean(lam)))
        for axis, value in zip("xyz", lam if per_axis else ()):
            self.logger.record(f"train/lagrangian_{axis}", float(value))
        self.rollout_buffer.combine(lam)
        super().train()
