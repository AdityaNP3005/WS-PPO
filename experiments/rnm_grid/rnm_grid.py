"""RNM grid study: train, play, validate or run Q3 with another region grid (rows x columns).

Since 11 Dec 2026 the grid is plain config: `REGION_GRID` (config/perception.py, default 2x2, the paper setting).
This wrapper only sets REGION_GRID from its first argument and runs the entry point. The run dir gets the grid tag
from training/run_artifacts.py ("_lagrnm<R>x<C>" for DivC-Lag/PPO-Lag, "_rnm<R>x<C>" before "_seed" otherwise).
Replay without the wrapper also works: the validator restores the grid from the checkpoint's agent.yaml.
  python ... rnm_grid.py GRID train    [train_ur10e.py args]
  python ... rnm_grid.py GRID play     --checkpoint <model.zip> --headless --enable_cameras
  python ... rnm_grid.py GRID validate --checkpoint <model.zip>
  python ... rnm_grid.py GRID q3       --q3 <conditions> --checkpoints <model.zip> --out-root <dir>   (one checkpoint)
  add --cells DIR to save env 0 per-point closeness + RGB (cells.py) for grid figures
  self-check (no Isaac): isaaclab.sh -p experiments/rnm_grid/rnm_grid.py 6x8 --self-check
"""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ENTRY = {"train": "train_ur10e.py", "play": "play.py", "validate": "validate_inference.py",
         "q3": "experiments/q3_robustness/validate_q3.py"}


def self_check():
    """Config reads the grid, the run dir carries its tag, and the pooled values are the max over each cell block."""
    import torch
    from config.perception import REGION_COLS, REGION_FEATURE_DIM, REGION_ROWS
    from training import run_artifacts

    grid = os.environ["REGION_GRID"]
    assert f"{REGION_ROWS}x{REGION_COLS}" == grid and REGION_FEATURE_DIM == REGION_ROWS * REGION_COLS
    n, rows, side = 2, 60, 80
    c = torch.rand(n, rows, side)
    pooled = c.reshape(n, REGION_ROWS, rows // REGION_ROWS, REGION_COLS, side // REGION_COLS).amax(dim=(2, 4))
    h, w = rows // REGION_ROWS, side // REGION_COLS
    assert torch.equal(pooled[0, 0, 0], c[0, :h, :w].max()) and torch.equal(pooled[1, -1, -1], c[1, rows - h:, side - w:].max())
    os.environ["POINT_CLOUD"] = "1"
    args = type("A", (), {"ppo_head": "single", "decomposed_advantage": True, "lagrangian": True, "lag_axes": 1, "seed": 42})
    assert run_artifacts.run_dir_name(args, "x") == f"x_PPO_single_sym_decomposed_lagrnm{grid}_seed42_policy"
    args.lagrangian = False
    assert run_artifacts.run_dir_name(args, "x") == f"x_PPO_single_sym_decomposed_rnm{grid}_seed42_policy"
    print(f"self-check OK: {grid} grid, {REGION_FEATURE_DIM} values, run dir tag")


if __name__ == "__main__":
    if len(sys.argv) > 1 and "x" in sys.argv[1] and not sys.argv[1].startswith("-"):
        os.environ["REGION_GRID"] = sys.argv.pop(1)  # before any config import
    if "--self-check" in sys.argv:
        os.environ.setdefault("REGION_GRID", "2x2")
        self_check()
        sys.exit(0)
    mode = sys.argv.pop(1)
    cells = None  # --cells DIR: also save env 0's per-point closeness and RGB (cells.py), for grid figures
    if "--cells" in sys.argv:
        i = sys.argv.index("--cells")
        cells = sys.argv.pop(i + 1)
        sys.argv.pop(i)
    # argv[0] first: importing config runs bootstrap_{training,inference}_assets, which read --checkpoint only when
    # argv[0] is train_ur10e.py / play.py / validate_inference.py (evaluation/checkpoint_assets.py).
    sys.argv[0] = str(ROOT / ENTRY[mode])
    if cells:
        from isaaclab.app import AppLauncher

        launch = AppLauncher.__init__

        def launch_then_capture(self, *args, **kwargs):  # torch/SB3 must not load before Isaac starts
            launch(self, *args, **kwargs)
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import cells as cell_capture
            from rl_env.perception import pointcloud
            cell_capture.install(pointcloud, cells)

        AppLauncher.__init__ = launch_then_capture
    runpy.run_path(sys.argv[0], run_name="__main__")
