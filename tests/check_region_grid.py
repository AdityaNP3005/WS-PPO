"""CPU checks for the RNM grid as config (refactor B1, docs/PRD_WSPPO_REFACTOR.md): observation width per grid, grid
restore on replay, and run dir names identical to the paper runs. Each case runs in a fresh process because config
reads REGION_GRID once at import."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def child(code, **env):
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": f"{ROOT}:{os.environ.get('PYTHONPATH', '')}", **env})
    if out.returncode:
        raise AssertionError(out.stderr[-2000:])
    return out.stdout.strip()


def check_dims():
    for grid, width in (("1x1", 13), ("2x2", 16), ("2x4", 20), ("3x4", 24), ("6x8", 60)):
        got = child("from config.perception import REGION_FEATURE_DIM as d; print(12 + d)", REGION_GRID=grid)
        assert got == str(width), (grid, got)
    assert child("from config.perception import REGION_GRID as g; print(g)", REGION_GRID="") == "2x2"  # paper default
    try:
        child("import config.perception", REGION_GRID="7x3")
    except AssertionError as error:
        assert "must divide" in str(error)
    else:
        raise AssertionError("7x3 must be refused")
    print("[OK] observation width per grid, default 2x2, bad grid refused")


def check_restore():
    from evaluation.checkpoint_assets import restore_region_grid

    cases = [({"region_grid": "1x1", "obs_dim": 13}, "", "1x1"), ({"obs_dim": 16}, "", "2x2"), ({"obs_dim": 24}, "", "3x4"),
             ({"obs_dim": 60}, "", "6x8"), ({"obs_dim": 12}, "", None), ({"obs_dim": 16}, "3x4", "3x4")]
    for data, preset, expected in cases:
        os.environ.pop("REGION_GRID", None)
        if preset:
            os.environ["REGION_GRID"] = preset
        restore_region_grid(data)
        assert os.environ.get("REGION_GRID") == expected, (data, preset, os.environ.get("REGION_GRID"))
    os.environ.pop("REGION_GRID", None)
    try:
        restore_region_grid({"obs_dim": 19})
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown RNM width must be refused")
    print("[OK] grid restored from region_grid or obs_dim, explicit REGION_GRID wins, unknown width refused")


def check_run_names():
    # (arm flags, point cloud, grid) -> tag of an existing run dir in logs/sb3 (paper runs, 2x2 unless named).
    code = """
import json, sys
from training.run_artifacts import run_dir_name
a = json.loads(sys.argv[1]); A = type("A", (), dict(ppo_head="single", seed=42, **a))
print(run_dir_name(A, "T"))"""
    cases = [
        (dict(decomposed_advantage=False, lagrangian=False, lag_axes=1), "1", "2x2", "T_PPO_single_sym_rnm2x2_seed42_policy"),
        (dict(decomposed_advantage=True, lagrangian=False, lag_axes=1), "1", "2x2", "T_PPO_single_sym_decomposed_rnm2x2_seed42_policy"),
        (dict(decomposed_advantage=False, lagrangian=True, lag_axes=1), "1", "2x2", "T_PPO_single_sym_lagrnm2x2_seed42_policy"),
        (dict(decomposed_advantage=True, lagrangian=True, lag_axes=1), "1", "2x2", "T_PPO_single_sym_decomposed_lagrnm2x2_seed42_policy"),
        (dict(decomposed_advantage=True, lagrangian=True, lag_axes=3), "1", "2x2", "T_PPO_single_sym_decomposed_lagxyz_rnm2x2_seed42_policy"),
        (dict(decomposed_advantage=True, lagrangian=True, lag_axes=1), "1", "1x1", "T_PPO_single_sym_decomposed_lagrnm1x1_seed42_policy"),
        (dict(decomposed_advantage=True, lagrangian=True, lag_axes=1), "0", "2x2", "T_PPO_single_sym_decomposed_lag_seed42_policy"),
        (dict(decomposed_advantage=True, lagrangian=False, lag_axes=1), "0", "2x2", "T_PPO_single_sym_decomposed_seed42_policy"),
    ]
    for flags, point_cloud, grid, expected in cases:
        out = subprocess.run([sys.executable, "-c", code, json.dumps(flags)], cwd=ROOT, capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": f"{ROOT}:{os.environ.get('PYTHONPATH', '')}",
                                  "POINT_CLOUD": point_cloud, "REGION_GRID": grid})
        assert out.returncode == 0, out.stderr[-2000:]
        assert out.stdout.strip().splitlines()[-1] == expected, (flags, out.stdout)
    from training.run_artifacts import lag_variant
    assert lag_variant("T_PPO_single_sym_decomposed_lagrnm2x2_seed42_policy", "adam") == "T_PPO_single_sym_decomposed_lagadam_rnm2x2_seed42_policy"
    assert lag_variant("T_PPO_single_sym_decomposed_lag_seed42_policy", "d0p5") == "T_PPO_single_sym_decomposed_lagd0p5_seed42_policy"
    print("[OK] run dir names match the paper runs for arms 3, 4, 6, 7, 8, 9 and the 1x1 grid; Q2 tags")


if __name__ == "__main__":
    check_dims()
    check_restore()
    check_run_names()
    print("[RESULT] region grid checks passed")
