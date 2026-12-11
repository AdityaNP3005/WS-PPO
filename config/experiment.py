from __future__ import annotations

"""Model presets of the WS-PPO paper (env-var bundles per arm) and the object/detector consistency guard."""

SHARED_ENV = {"RL_CONTROL_MODE": "cartesian"}
# PPO and DivC-PPO, both with the symmetric critic and the GT reward; arms 3/4 add wrist-camera
# point-cloud region features (POINT_CLOUD=1, docs/PRD_REGION_FEATURES.md).
ABLATION10_ARM_TABLE = {
    1: {"label": "PPO", "decomposed_advantage": False, "point_cloud": False, "color": "#9aa0a6"},
    2: {"label": "DivC-PPO", "decomposed_advantage": True, "point_cloud": False, "color": "#8c564b"},
    3: {"label": "PPO + region features", "decomposed_advantage": False, "point_cloud": True, "color": "#e377c2"},
    4: {"label": "DivC-PPO + region features", "decomposed_advantage": True, "point_cloud": True, "color": "#17becf"},
    # Arms 5-8 = arms 1-4 with obstacle contact as a Lagrangian cost instead of a reward penalty (docs/PRD_PPO_LAG.md).
    5: {"label": "PPO-Lag", "decomposed_advantage": False, "point_cloud": False, "lagrangian": True, "color": "#1f77b4"},
    6: {"label": "DivC-Lag", "decomposed_advantage": True, "point_cloud": False, "lagrangian": True, "color": "#ff7f0e"},
    7: {"label": "PPO-Lag + region features", "decomposed_advantage": False, "point_cloud": True, "lagrangian": True,
        "color": "#2ca02c"},
    8: {"label": "DivC-Lag + region features", "decomposed_advantage": True, "point_cloud": True, "lagrangian": True,
        "color": "#d62728"},
    # Arm 9 = arm 8 with one multiplier per action axis, each on the contact steps blamed on its axis.
    9: {"label": "DivC-Lag per-axis + region features", "decomposed_advantage": True, "point_cloud": True,
        "lagrangian": True, "lag_axes": 3, "color": "#9467bd"},
}
ABLATION10_ORDER = [1, 2, 3, 4, 5, 6, 7, 8, 9]

# Paper names -> arm. Every RNM model uses the 2x2 grid (config/perception.py REGION_GRID).
PAPER_METHODS = {
    "ws-ppo": 8,                      # WS-PPO
    "divc-ppo": 4,                    # DivC-PPO with RNM
    "ppo": 3,                         # PPO with RNM, shared reward terms 3x
    "ppo-lag": 7,                     # PPO-Lag with RNM, SafePO multiplier update
    "ablation-no-rnm": 6,             # WS-PPO without RNM
    "ablation-no-rnm-no-safety": 2,   # DivC-PPO without RNM
    "ablation-three-multipliers": 9,  # one multiplier per axis
}


def ablation10_arm_env(arm, *, with_shared=False):
    arm = int(arm)
    decomposed = "1" if ABLATION10_ARM_TABLE[arm]["decomposed_advantage"] else "0"
    env = {**(SHARED_ENV if with_shared else {}), "DECOMPOSED_ADVANTAGE": decomposed,
           "ABLATION_PROTOCOL": "single_actor_legacy_v3"}
    # Always explicit: an inherited POINT_CLOUD=1 must not turn an arm 1/2 run into a point-cloud model.
    env["POINT_CLOUD"] = "1" if ABLATION10_ARM_TABLE[arm]["point_cloud"] else "0"
    env["LAGRANGIAN"] = "1" if ABLATION10_ARM_TABLE[arm].get("lagrangian") else "0"
    env["LAG_AXES"] = str(ABLATION10_ARM_TABLE[arm].get("lag_axes", 1))
    env["ABLATION10_ARM"] = str(arm)
    return env

def ablation10_arm_label(arm):
    return ABLATION10_ARM_TABLE[int(arm)]["label"]

from rl_env.project_config import ASSETS_ROOT as _ASSETS

# The paper object is the primitive orange cylinder (empty OBJECT_USD) with its detector best.pt. The cube, hexprism and
# plusprism of the Stage 1 object study are archived in _arsip/config/object9.py; their assets stay in assets/.
CYLINDER_DETECTOR = f"{_ASSETS}/yolo/weights/best.pt"


def assert_object_yolo_consistent(object_usd: str, yolo_model_path: str) -> None:
    """Abort training if the primitive cylinder would run with another detector.

    A shape trained with the wrong detector gives a blind actor in XY and a large error (the ablation-9 root-cause bug).
    No silent fallback: a mismatch raises SystemExit before the Isaac env is built. Custom USD objects are unchecked.
    """
    from pathlib import Path
    from rl_env.project_config import local_asset_path
    if (object_usd or "").strip():
        return  # custom object: nothing to assert
    expected = str(Path(local_asset_path(CYLINDER_DETECTOR)).resolve())
    yolo = str(Path(local_asset_path(yolo_model_path.strip())).resolve()) if (yolo_model_path or "").strip() else ""
    if yolo != expected:
        raise SystemExit(
            f"[FATAL] object/YOLO mismatch: the primitive cylinder requires YOLO_MODEL_PATH={expected}, "
            f"but got '{yolo or '<unset>'}'. Refusing to train with a mismatched detector (no fallback)."
        )


def _main(argv):
    import argparse
    parser = argparse.ArgumentParser(description="WS-PPO paper presets: prints KEY=VALUE lines for `export $(...)`")
    parser.add_argument("--method", choices=sorted(PAPER_METHODS), help="paper model name (includes shared settings)")
    parser.add_argument("--with-shared", action="store_true")
    parser.add_argument("--label", action="store_true")
    parser.add_argument("--ablation10-arm", type=int, choices=ABLATION10_ORDER)
    parser.add_argument("--ablation10-arms", action="store_true")
    args = parser.parse_args(argv)
    if args.ablation10_arms:
        print(" ".join(map(str, ABLATION10_ORDER)))
        return 0
    if args.method:
        args.ablation10_arm, args.with_shared = PAPER_METHODS[args.method], True
    if args.ablation10_arm is not None:
        if args.label:
            print(ablation10_arm_label(args.ablation10_arm))
            return 0
        env = ablation10_arm_env(args.ablation10_arm, with_shared=args.with_shared)
    else:
        parser.error("choose --method or --ablation10-arm")
    for key, value in env.items():
        print(f"{key}={value}")
    return 0

if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv[1:]))
