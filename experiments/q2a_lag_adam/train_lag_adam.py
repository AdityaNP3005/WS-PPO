"""Q2a control: train arm 8 (WS-PPO, DivC-Lag-RNM) with Adam on the raw cost excess instead of the clipped SGD step.

The clip on the cost excess belongs to WS-PPO's SGD step (user, 22 November 2026), so Adam runs on the raw excess, as in
SafePO. Everything else stays WS-PPO: start 0.2, per-rollout Jc, cost limit and PPO settings. The wrapper swaps the
optimizer and drops the clip at runtime, then runs train_ur10e.py unchanged. Run directories get the tag "_lagadam".
  train:      launched by experiments/train.sh with Q2=adam
  self-check: isaaclab.sh -p experiments/q2a_lag_adam/train_lag_adam.py --self-check   (CPU, no Isaac)
"""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class _NoClip:
    """numpy for rl_env/policy/ppo_lag.py with np.clip as identity: its only np.clip is the excess clip of the SGD step."""
    def __getattr__(self, name):
        import numpy
        return getattr(numpy, name)

    @staticmethod
    def clip(a, *_args, **_kwargs):
        return a


def patch():
    import torch as th
    from rl_env.policy import ppo_lag
    from rl_env.policy.ppo_lag import PPOLag
    from training import run_artifacts

    setup, name = PPOLag._setup_model, run_artifacts.run_dir_name

    def _setup_model(self):
        setup(self)
        if isinstance(self.lag_opt, th.optim.SGD):  # fresh model; load() already restored the pickled Adam
            assert self.lag_axes == 1 and not self.safepo, "Q2a compares the single WS-PPO multiplier only"
            self.lag_opt = th.optim.Adam([th.nn.Parameter(th.full((), self.lag_init))], lr=self.lag_lr)

    PPOLag._setup_model = _setup_model
    ppo_lag.np = _NoClip()
    run_artifacts.run_dir_name = lambda args, stamp: run_artifacts.lag_variant(name(args, stamp), "adam")


def self_check():
    import tempfile
    import torch as th
    sys.path.insert(0, str(ROOT / "tests"))  # a bare "tests" package name clashes inside the Isaac Python
    from check_ppo_lag import fake_isaac, make_model
    from rl_env.policy.ppo_lag import PPOLag
    from training import run_artifacts

    import numpy as np
    from rl_env.policy.divc_ppo import DivCPPO

    patch()
    DivCPPO._axis_rewards = lambda self: np.random.randn(self.n_envs, 3).astype(np.float32)  # no RewardManager here
    model = make_model(True, fake_isaac(contact_prob=0.9))
    assert isinstance(model.lag_opt, th.optim.Adam) and not model.safepo and abs(model.lag.item() - 0.2) < 1e-6
    from rl_env.policy import ppo_lag
    assert ppo_lag.np.clip(70.0, -1.0, 1.0) == 70.0 and ppo_lag.np.mean([1, 3]) == 2  # excess unclipped, rest is numpy
    model.learn(total_timesteps=1)  # one rollout, one update: positive excess, first Adam step is +lr whatever its size
    assert abs(model.lag.item() - (0.2 + 0.035)) < 1e-5, model.lag.item()
    with tempfile.TemporaryDirectory() as tmp:
        model.save(f"{tmp}/m.zip")
        loaded = PPOLag.load(f"{tmp}/m.zip", device="cpu")
    assert isinstance(loaded.lag_opt, th.optim.Adam) and not loaded.safepo and loaded.lag.item() == model.lag.item()
    args = type("A", (), {"ppo_head": "single", "decomposed_advantage": True, "lagrangian": True, "lag_axes": 1, "seed": 44})
    assert run_artifacts.run_dir_name(args, "T") == "T_PPO_single_sym_decomposed_lagadam_seed44_policy"
    print("self-check OK: Adam on the unclipped excess, save/load, run tag")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        self_check()
    else:
        from isaaclab.app import AppLauncher

        launch = AppLauncher.__init__

        def launch_then_patch(self, *args, **kwargs):  # torch/SB3 must not load before Isaac starts
            launch(self, *args, **kwargs)
            patch()

        AppLauncher.__init__ = launch_then_patch
        sys.argv[0] = str(ROOT / "train_ur10e.py")
        runpy.run_path(sys.argv[0], run_name="__main__")
