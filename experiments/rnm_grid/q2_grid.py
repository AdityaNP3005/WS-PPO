"""Q2 at another RNM grid: the Q2a/Q2c/Q2d training wrappers with REGION_GRID set, main code unchanged.

The Q2 patch is applied (cost limit before Isaac, the rest when Isaac starts) and REGION_GRID selects the grid; the run
tag comes out as e.g. "..._lagadam_rnm2x2_seed42_policy". Training only: play and the validator restore the grid from
the checkpoint.
  python ... q2_grid.py VARIANT GRID train [train_ur10e.py args]    VARIANT: adam | scalar | lagd<limit>, e.g. lagd0p5
  self-check (no Isaac): isaaclab.sh -p experiments/rnm_grid/q2_grid.py --self-check
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
WRAPPER = {"adam": "q2a_lag_adam/train_lag_adam.py", "scalar": "q2d_scalar_cost/train_scalar_cost.py",
           "lagd": "q2c_cost_limit/train_cost_limit.py"}


def load(variant):
    """The Q2 wrapper module and the function to run once Isaac is up."""
    key = "lagd" if variant.startswith("lagd") else variant
    spec = spec_from_file_location(f"q2_{key}", ROOT / "experiments" / WRAPPER[key])
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)  # the wrappers only define functions outside __main__
    if key != "lagd":
        return mod.patch
    limit = float(variant[4:].replace("p", "."))
    mod.set_limit(limit)  # plain config dict, safe before Isaac
    return lambda: mod.tag_runs(limit)


def self_check():
    import os
    os.environ.update(REGION_GRID="2x2", POINT_CLOUD="1")
    from config.training import LAG_DEFAULTS
    from training import run_artifacts

    args = type("A", (), {"ppo_head": "single", "decomposed_advantage": True, "lagrangian": True, "lag_axes": 1, "seed": 44})
    base = run_artifacts.run_dir_name
    for variant, tag in (("adam", "lagadam"), ("scalar", "lagscalar"), ("lagd0p5", "lagd0p5")):
        run_artifacts.run_dir_name = base
        load(variant)()
        name = run_artifacts.run_dir_name(args, "T")
        assert name == f"T_PPO_single_sym_decomposed_{tag}_rnm2x2_seed44_policy", name
    assert LAG_DEFAULTS["cost_limit"] == 0.5
    print("self-check OK: adam, scalar and cost-limit patches stack with the 2x2 grid tag")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        self_check()
        sys.exit(0)
    after_launch = load(sys.argv.pop(1))
    import os
    os.environ["REGION_GRID"] = sys.argv.pop(1)  # GRID, before any config import
    assert sys.argv.pop(1) == "train", "q2_grid.py trains only"
    from isaaclab.app import AppLauncher

    launch = AppLauncher.__init__

    def launch_then_patch(self, *args, **kwargs):  # torch/SB3 must not load before Isaac starts
        launch(self, *args, **kwargs)
        after_launch()

    AppLauncher.__init__ = launch_then_patch
    sys.argv[0] = str(ROOT / "train_ur10e.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
