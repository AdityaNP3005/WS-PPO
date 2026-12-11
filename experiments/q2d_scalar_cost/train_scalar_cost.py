"""Q2d control: train arm 8 (DivC-Lag-RNM) with one scalar cost instead of the per-axis cost.

In the main code a contact step is charged only to the action axes blamed for it (rl_env/rewards/obstacle_blame.py).
Here every axis is charged with every contact step, as SafePO's scalar cost would be: no blame. The multiplier,
its clipped step, the cost limit and the episode cost Jc are unchanged. This wrapper swaps the cost columns at
runtime and then runs train_ur10e.py unchanged. Run directories get the tag "_lagscalar".
  train:      launched by experiments/train.sh with Q2=scalar
  self-check: isaaclab.sh -p experiments/q2d_scalar_cost/train_scalar_cost.py --self-check
"""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def patch():
    import numpy as np
    from rl_env.policy.ppo_lag import CostColumn
    from training import run_artifacts

    step_wait, name = CostColumn.step_wait, run_artifacts.run_dir_name

    def scalar_step_wait(self):
        out = step_wait(self)
        self.cost_axes = np.repeat(self.reward_cost[:, 1:2], 3, axis=1)  # total contact step on x, y and z
        return out

    CostColumn.step_wait = scalar_step_wait
    run_artifacts.run_dir_name = lambda args, stamp: run_artifacts.lag_variant(name(args, stamp), "scalar")


def self_check():
    import numpy as np
    sys.path.insert(0, str(ROOT / "tests"))  # a bare "tests" package name clashes inside the Isaac Python
    from check_ppo_lag import fake_isaac, make_model
    from training import run_artifacts

    blamed = make_model(True, fake_isaac(contact_prob=0.9, axis_prob=(0.0, 1.0, 0.0))).env
    blamed.reset()
    blamed.step(np.zeros((blamed.num_envs, 3), dtype=np.float32))
    assert blamed.reward_cost[:, 1].sum() > 0 and blamed.cost_axes[:, [0, 2]].sum() == 0  # main code: only y is charged
    patch()
    env = make_model(True, fake_isaac(contact_prob=0.9, axis_prob=(0.0, 1.0, 0.0))).env
    env.reset()
    env.step(np.zeros((env.num_envs, 3), dtype=np.float32))
    assert env.cost_axes.shape == (env.num_envs, 3) and env.reward_cost[:, 1].sum() > 0
    assert (env.cost_axes == env.reward_cost[:, 1:2]).all()  # control: x, y and z all carry the total
    args = type("A", (), {"ppo_head": "single", "decomposed_advantage": True, "lagrangian": True, "lag_axes": 1, "seed": 44})
    assert run_artifacts.run_dir_name(args, "T") == "T_PPO_single_sym_decomposed_lagscalar_seed44_policy"
    print("self-check OK: scalar cost on all axes, run tag")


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
