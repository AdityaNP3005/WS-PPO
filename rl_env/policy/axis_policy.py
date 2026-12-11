from __future__ import annotations

"""AxisActorCriticPolicy: SB3 ActorCriticPolicy plus per-axis log-probs for DivC-PPO."""

from typing import Any, Optional

import torch as th

from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import PyTorchObs


class AxisActorCriticPolicy(ActorCriticPolicy):
    """Actor and critic see the same observation; adds XYZ-wise log-prob outputs.

    The value head stays SB3's scalar head; AxisRolloutBuffer uses it as the baseline of all three axes.
    """

    def __init__(self, *args, decomposed_config: Optional[dict[str, Any]] = None, **kwargs):
        self.decomposed_config = dict(decomposed_config or {})
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(decomposed_config=dict(self.decomposed_config))
        return data

    def _latents(self, obs: PyTorchObs) -> tuple[th.Tensor, th.Tensor]:
        features = self.extract_features(obs)
        if self.share_features_extractor:
            return self.mlp_extractor(features)
        pi_features, vf_features = features
        return self.mlp_extractor.forward_actor(pi_features), self.mlp_extractor.forward_critic(vf_features)

    def forward_decomposed(
        self, obs: th.Tensor, deterministic: bool = False
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        latent_pi, latent_vf = self._latents(obs)
        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob_axes = distribution.distribution.log_prob(actions)
        return actions.reshape((-1, *self.action_space.shape)), values, log_prob_axes

    def evaluate_actions_decomposed(
        self, obs: PyTorchObs, actions: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        latent_pi, latent_vf = self._latents(obs)
        distribution = self._get_action_dist_from_latent(latent_pi)
        return (
            self.value_net(latent_vf),
            distribution.distribution.log_prob(actions),
            distribution.distribution.entropy(),
        )
