"""Minimum-sample contract for deterministic inference."""
import argparse
import hashlib
import json
import os
import math
from pathlib import Path
import tempfile


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer (0 = auto)")
    return number


def completion_status(requested, completed, steps, max_steps):
    complete = completed >= requested
    return {
        "validation_complete": complete,
        "episodes_requested": requested,
        "episodes_completed": completed,
        "steps_run": steps,
        "max_steps": max_steps,
        "exit_code": 0 if complete else 2,
        "reason": "minimum_met" if complete else "minimum_not_met",
    }


def file_digest(path):
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".status-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
            file.write("\n")
        os.chmod(temporary, 0o664)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def evaluation_context(checkpoint, seed, num_envs):
    """Port DualHeadPPO's exact model/statistics and condition provenance."""
    from evaluation.checkpoint_assets import resolve_vecnormalize_path
    from evaluation.provenance import checkpoint_identity, source_identity, runtime_assets
    checkpoint = str(Path(checkpoint).resolve())
    stats = resolve_vecnormalize_path(checkpoint)
    return {
        'schema_version': 2,
        **checkpoint_identity(checkpoint),
        'source': source_identity(),
        'runtime_assets': runtime_assets(),
        'evaluation_seed': int(seed), 'deterministic': True,
        "checkpoint": checkpoint, "checkpoint_sha256": file_digest(checkpoint),
        "normalizer": stats, "normalizer_sha256": file_digest(stats),
        "seed": int(seed), "num_envs": int(num_envs),
        "condition": os.environ.get("ABLATION_EVAL_CONDITION") or "nominal",
        "overrides": {key: os.environ.get(key, "") for key in (
            "YOLO_OBS_NOISE_STD", "PLAY_OBJECT_RADIUS_M", "POSITION_SCALE_M",
            "OBJECT_USD", "OBJECT_USD_SCALE", "OBJECT_CYL_HEIGHT_M",
            "CYLINDER_FLOOR_Z_M", "YOLO_MODEL_PATH",
            "YOLO_CONF", "YOLO_IOU", "YOLO_DEVICE", "YOLO_MAX_DET", "YOLO_ROI_ENABLED")},
    }


def require_unchanged_assets(context):
    for path, digest in (("checkpoint", "checkpoint_sha256"), ("normalizer", "normalizer_sha256")):
        if file_digest(context[path]) != context[digest]:
            raise ValueError(f"Evaluation asset changed during inference: {context[path]}")


def require_valid_metrics(metrics):
    """Apply the primary-data gate from the matched DualHeadPPO evaluator contract."""
    if not metrics.get("validation_complete") or metrics["episodes_completed"] < metrics["episodes_requested"]:
        raise ValueError("Incomplete inference metrics cannot be published as complete")
    measured = metrics["inference_deterministic"]
    for key in ("E_xy_mm", "E_z_mm", "norm_mm"):
        if not all(math.isfinite(float(value)) and float(value) >= 0 for value in measured[key].values()):
            raise ValueError(f"Invalid primary inference metric: {key}")
    for key in ("success_rate", "success_collision_free_rate", "reach_rate", "near_fail_rate", "stay20_rate"):
        if not math.isfinite(float(measured[key])) or not 0 <= float(measured[key]) <= 1:
            raise ValueError(f"Invalid inference rate: {key}")


def evaluation_root(checkpoint):
    """play_outputs/<run start>_<method>[_<N>_steps]/: play and inference of one model share it."""
    import re
    from rl_env.project_config import VIDEO_ROOT
    from evaluation.provenance import checkpoint_identity
    model = Path(checkpoint)
    method = checkpoint_identity(model).get('method_id') or 'policy'
    started = re.match(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", model.parent.name)
    name = f"{started.group(0) if started else model.parent.name}_{method}"
    if model.stem != "model":  # periodic checkpoints keep a distinct folder
        name += "_" + model.stem.removeprefix("model_")
    return Path(VIDEO_ROOT) / name


def create_evaluation_directory(checkpoint, output=None, kind="inference"):
    """evaluation_root(checkpoint)/<kind>/; a non-empty one is kept, never overwritten."""
    if output is None:
        output = evaluation_root(checkpoint) / kind
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Preserving existing evaluation artifacts: {output}; move/delete it (validate also accepts --out).")
    output.mkdir(parents=True, exist_ok=True)
    return str(output)
