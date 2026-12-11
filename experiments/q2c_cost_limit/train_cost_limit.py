"""Q2c sweep: train arm 8 (DivC-Lag-RNM) with another cost limit. The multiplier update stays the clipped step.

The main code keeps cost_limit 0.1 in config/training.py. This wrapper changes LAG_DEFAULTS at runtime and
then runs train_ur10e.py unchanged. Run directories get a tag such as "_lagd0p5" for limit 0.5.
  train:      launched by experiments/train.sh with Q2=lagd<limit>, e.g. lagd0p5
  self-check: /isaac-sim/python.sh experiments/q2c_cost_limit/train_cost_limit.py --self-check   (CPU, no Isaac)
"""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def set_limit(limit):
    from config.training import LAG_DEFAULTS
    assert limit > 0 and limit != LAG_DEFAULTS["cost_limit"], "the nominal limit is the main code, run it there"
    LAG_DEFAULTS["cost_limit"] = limit  # same dict object training/model_builder.py reads


def tag_runs(limit):  # needs SB3, so only after Isaac starts
    from training import run_artifacts
    name, tag = run_artifacts.run_dir_name, f"d{limit:g}".replace(".", "p")
    run_artifacts.run_dir_name = lambda args, stamp: run_artifacts.lag_variant(name(args, stamp), tag)


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        from config import training
        set_limit(0.5)
        assert training.LAG_DEFAULTS == {"cost_limit": 0.5, "lag_init": 0.2, "lag_lr": 0.035}
        assert "from config.training import LAG_DEFAULTS" in (ROOT / "training/model_builder.py").read_text()
        try:
            tag_runs(0.5)
            from training import run_artifacts
            args = type("A", (), {"ppo_head": "single", "decomposed_advantage": True, "lagrangian": True, "lag_axes": 1, "seed": 44})
            assert run_artifacts.run_dir_name(args, "T") == "T_PPO_single_sym_decomposed_lagd0p5_seed44_policy"
            print("self-check OK: cost limit and run tag")
        except ModuleNotFoundError as error:
            print(f"self-check OK: cost limit (run tag not checked: {error})")
    else:
        i = sys.argv.index("--cost-limit")
        limit = float(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        set_limit(limit)
        from isaaclab.app import AppLauncher

        launch = AppLauncher.__init__

        def launch_then_tag(self, *args, **kwargs):
            launch(self, *args, **kwargs)
            tag_runs(limit)

        AppLauncher.__init__ = launch_then_tag
        sys.argv[0] = str(ROOT / "train_ur10e.py")
        runpy.run_path(sys.argv[0], run_name="__main__")
