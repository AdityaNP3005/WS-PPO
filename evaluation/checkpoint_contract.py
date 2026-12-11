"""Require the assigned matched checkpoint (PPO or DivC-PPO) before evaluating it."""
import json
import os
import math
from pathlib import Path
import zipfile

from config.policy import validate_stage2_architecture
from evaluation.provenance import ARMS, METHODS

PROTOCOL = "single_actor_legacy_v3"


def require_checkpoint_method(checkpoint, metadata, method=None):
    """Historical replay remains available without a matched-method request."""
    if method is None and os.environ.get("ABLATION_PROTOCOL") == PROTOCOL:
        arm = os.environ.get("ABLATION10_ARM", "")
        method = next((name for name, row in METHODS.items() if str(row[0]) == arm), None)
        if method is None:
            raise ValueError("Matched evaluation requires a known ABLATION10_ARM or explicit --method")
    if method is None:
        if metadata.get("comparison_protocol") != PROTOCOL:
            return None
        method = next((name for name, row in METHODS.items() if row[0] == metadata.get("ablation10_arm")), None)
        if method is None:
            raise ValueError("Matched checkpoint has an unknown baseline arm")
    arm, decomposed = METHODS[method]
    validate_stage2_architecture(metadata)
    if metadata.get("asymmetric_critic"):
        raise ValueError("Asymmetric-critic checkpoints are unsupported on this branch")
    lagrangian = bool(ARMS[arm].get("lagrangian"))  # arms 5-8: reward critic + cost critic
    expected = {"comparison_protocol": PROTOCOL, "ablation10_arm": arm, "decomposed_advantage": decomposed,
                "value_head_outputs": 2 if lagrangian else 1, "reward_units": "rate"}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Wrong {method} checkpoint: {key}={metadata.get(key)!r}, expected {value!r}")
    if metadata.get("reward_error_source") != "gt":  # vision-reward checkpoints predate 2026-10-20
        raise ValueError(f"Wrong {method} checkpoint: reward_error_source={metadata.get('reward_error_source')!r}")
    with zipfile.ZipFile(checkpoint) as archive:
        data = json.loads(archive.read("data"))
    if ("cost_limit" in data) != lagrangian or bool(metadata.get("lagrangian", False)) != lagrangian:
        raise ValueError(f"Wrong {method} checkpoint: Lagrangian model/metadata mismatch")
    kwargs = data.get("policy_kwargs", {})
    credit = kwargs.get("decomposed_config", {})
    if bool(credit.get("decomposed_advantage", False)) != decomposed:
        raise ValueError("Saved model credit mode disagrees with checkpoint metadata")
    if kwargs.get("actor_obs_dim") is not None:
        raise ValueError("Saved actor mask (asymmetric critic) is unsupported")
    if (data.get("action_space") or {}).get("_shape") != [3]:
        raise ValueError(f"Wrong {method} action_space shape")
    from config.perception import REGION_FEATURE_DIM
    width = 12 + REGION_FEATURE_DIM if ARMS[arm]["point_cloud"] else 12  # 12D state + region features (Box)
    obs_ok = (data.get("observation_space") or {}).get("_shape") == [width]
    if not obs_ok:
        raise ValueError(f"Wrong {method} observation_space shape")
    if data.get("lag_axes", 1) != ARMS[arm].get("lag_axes", 1) or metadata.get("lag_axes", 1) != ARMS[arm].get("lag_axes", 1):
        raise ValueError(f"Wrong {method} checkpoint: lag_axes model/metadata mismatch")
    if set(credit) - {"decomposed_advantage"}:  # removed credit ablations (weights, shared ratio, 3-head, ...)
        raise ValueError(f"Unsupported credit options in checkpoint: {sorted(set(credit) - {'decomposed_advantage'})}")
    return method


def require_normalizer_method(normalizer, model, method, step_dt=None):
    if method is None:
        return
    decomposed = METHODS[method][1]
    from stable_baselines3.common.vec_env import VecNormalize
    from training.reward_normalization import PpoRewardStateOnlyVecNormalize, PpoRewardVecNormalize, StateOnlyVecNormalize
    region = ARMS[METHODS[method][0]]["point_cloud"]  # region arms standardize only the 12D state
    if decomposed:
        expected = StateOnlyVecNormalize if region else VecNormalize
    else:
        expected = PpoRewardStateOnlyVecNormalize if region else PpoRewardVecNormalize
    if type(normalizer) is not expected:
        raise ValueError(f"Matched {method} requires {expected.__name__}, got {type(normalizer).__name__}")
    if not decomposed:
        saved_dt = float(normalizer.reward_step_dt)
        if not math.isfinite(saved_dt) or saved_dt <= 0:
            raise ValueError("Saved scalar reward step_dt is invalid")
        if step_dt is not None and not math.isclose(saved_dt, float(step_dt), rel_tol=1e-9):
            raise ValueError("Scalar reward step_dt differs from the current environment")
    heads = 2 if ARMS[METHODS[method][0]].get("lagrangian") else 1
    if model.policy.value_net.out_features != heads:
        raise ValueError(f"Matched {method} requires {heads} actual value output(s)")
