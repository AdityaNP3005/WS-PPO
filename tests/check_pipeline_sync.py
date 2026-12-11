"""CPU checks for matched reward units, the two native methods, and artifact identity."""
from pathlib import Path
import json
import sys
import tempfile
import copy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config.experiment import ablation10_arm_env, ABLATION10_ARM_TABLE, ABLATION10_ORDER
from evaluation.checkpoint_contract import require_checkpoint_method, require_normalizer_method, PROTOCOL
from evaluation.validation_contract import (
    atomic_json, create_evaluation_directory, evaluation_context, require_unchanged_assets,
)
from rl_env.policy import AxisActorCriticPolicy, CostCriticPolicy, DivCPPO, PPOLag
from evaluation.provenance import METHODS, checkpoint_identity
from config.perception import REGION_FEATURE_DIM
from training.reward_normalization import (
    STATE_DIM, PpoRewardStateOnlyVecNormalize, PpoRewardVecNormalize, StateOnlyVecNormalize,
)


class RewardEnv(gym.Env):
    action_space = gym.spaces.Box(-1, 1, (3,), dtype=np.float32)

    def __init__(self, width=12):
        self.observation_space = gym.spaces.Box(-1, 1, (width,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.index = 0
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        rates = (3., -6., 12000., .2, 9., -30.)
        reward = rates[self.index % len(rates)] / 30
        self.index += 1
        return np.zeros(self.observation_space.shape, dtype=np.float32), reward, False, False, {}


def check_scalar_units():
    ordinary = VecNormalize(DummyVecEnv([RewardEnv]), gamma=.99)
    matched = PpoRewardVecNormalize(DummyVecEnv([RewardEnv]), step_dt=1/30, gamma=.99)
    for env in (ordinary, matched):
        env.reset()
    saw_clipping = False
    for _ in range(12):
        _, scalar, _, _ = ordinary.step(np.zeros((1, 3)))
        _, rate, _, _ = matched.step(np.zeros((1, 3)))
        np.testing.assert_allclose(matched.ret_rms.mean, ordinary.ret_rms.mean)
        np.testing.assert_allclose(matched.ret_rms.var, ordinary.ret_rms.var)
        assert matched.ret_rms.count == ordinary.ret_rms.count
        raw = ordinary.get_original_reward()
        expected = np.clip(raw * 30 / np.sqrt(ordinary.ret_rms.var + ordinary.epsilon), -10, 10)
        np.testing.assert_allclose(rate, expected, rtol=1e-6)
        saw_clipping |= bool(np.any(np.abs(rate) == 10))
    assert saw_clipping, "Fixture must exercise conversion BEFORE clipping"
    for dt in (0, -1, float("nan"), float("inf")):
        base = DummyVecEnv([RewardEnv])
        try:
            PpoRewardVecNormalize(base, step_dt=dt)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid dt accepted: {dt}")
        finally:
            base.close()
    for env in (ordinary, matched):
        env.close()


def check_serialization_and_identity():
    assert ABLATION10_ORDER == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    for base, lag in ((1, 5), (2, 6), (3, 7), (4, 8)):  # arms 5-8 = arms 1-4 + LAGRANGIAN=1
        assert ablation10_arm_env(lag, with_shared=True) == {**ablation10_arm_env(base, with_shared=True),
                                                             "LAGRANGIAN": "1", "ABLATION10_ARM": str(lag)}
        assert ablation10_arm_env(base, with_shared=True)["LAGRANGIAN"] == "0"  # explicit, never inherited
    assert ablation10_arm_env(9, with_shared=True) == {**ablation10_arm_env(8, with_shared=True),  # arm 9 = arm 8 + LAG_AXES=3
                                                       "LAG_AXES": "3", "ABLATION10_ARM": "9"}
    assert ablation10_arm_env(8, with_shared=True)["LAG_AXES"] == "1"
    names = {arm: name for name, (arm, _) in METHODS.items()}
    for base, pc in ((1, 3), (2, 4), (5, 7), (6, 8)):  # region arms = base arm + POINT_CLOUD=1
        assert ablation10_arm_env(pc, with_shared=True) == {**ablation10_arm_env(base, with_shared=True),
                                                            "POINT_CLOUD": "1", "ABLATION10_ARM": str(pc)}
        assert ablation10_arm_env(base, with_shared=True)["POINT_CLOUD"] == "0"  # explicit, never inherited
    cases = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for arm in ABLATION10_ORDER:
            row = ABLATION10_ARM_TABLE[arm]
            decomposed, region, lagrangian = row["decomposed_advantage"], row["point_cloud"], bool(row.get("lagrangian"))
            heads = 2 if lagrangian else 1
            assert METHODS[names[arm]] == (arm, decomposed)
            preset = ablation10_arm_env(arm, with_shared=True)
            assert not {"DIVC_REWARD_UNITS", "PPO_REWARD_UNITS"} & preset.keys()
            assert not {"SCALAR_CRITIC", "DECOMPOSED_AXIS_WEIGHTS", "SHARED_RATIO", "AXIS_CREDIT_PERMUTATION",
                        "REWARD_ERROR_SOURCE"} & preset.keys()
            width = 12 + REGION_FEATURE_DIM if region else 12  # region arms: state + region features (Box)
            env = DummyVecEnv([lambda width=width: RewardEnv(width)])
            if region:  # only the 12D state is standardized (as training/resume.py)
                env = StateOnlyVecNormalize(env) if decomposed else PpoRewardStateOnlyVecNormalize(env, step_dt=1/30)
            else:
                env = VecNormalize(env) if decomposed else PpoRewardVecNormalize(env, step_dt=1/30)
            kwargs = {"net_arch": {"pi": [16], "vf": [16]}}
            if decomposed:
                kwargs["decomposed_config"] = {"decomposed_advantage": True}
            algorithm = DivCPPO if decomposed else PPO
            policy = AxisActorCriticPolicy if decomposed else "MlpPolicy"
            extra = {}
            if lagrangian:  # as training/model_builder.py
                algorithm, policy, extra = PPOLag, CostCriticPolicy, {"cost_limit": 1.0, "lag_init": 0.2, "lag_lr": 0.035,
                                                                     "lag_axes": row.get("lag_axes", 1)}
                if not decomposed:  # PPO-Lag baselines run SafePO's multiplier update
                    extra.update(lag_init=0.001, safepo=True)
                kwargs["decomposed_config"] = {"decomposed_advantage": decomposed}
            model = algorithm(policy, env, n_steps=4, batch_size=4, n_epochs=1, policy_kwargs=kwargs, device="cpu", seed=42,
                              **extra)
            path = root / f"arm{arm}"
            path.mkdir()
            model.save(path / "model.zip")
            env.save(path / "vecnormalize.pkl")
            restored_env = VecNormalize.load(str(path / "vecnormalize.pkl"), DummyVecEnv([lambda width=width: RewardEnv(width)]))
            restored_env.training = False
            restored_env.norm_reward = False
            # Production inference loads PPO for action prediction, including DivCPPO saves.
            restored = PPO.load(path / "model.zip", env=restored_env, device="cpu")
            metadata = {"comparison_protocol": PROTOCOL, "ablation10_arm": arm, "ppo_head": "single",
                        "decomposed_advantage": decomposed,
                        "value_head_outputs": heads, "reward_units": "rate", "reward_error_source": "gt",
                        "lagrangian": lagrangian, "lag_axes": row.get("lag_axes", 1)}
            method = names[arm]
            assert checkpoint_identity(path / "model.zip")["method_id"] == method
            assert require_checkpoint_method(path / "model.zip", metadata, method) == method
            require_normalizer_method(restored_env, restored, method)
            swapped = (VecNormalize(DummyVecEnv([lambda width=width: RewardEnv(width)])) if decomposed
                       else PpoRewardVecNormalize(DummyVecEnv([lambda width=width: RewardEnv(width)]), step_dt=1/30))
            if not region:
                swapped = (StateOnlyVecNormalize(swapped.venv) if decomposed
                           else PpoRewardStateOnlyVecNormalize(swapped.venv, step_dt=1/30))
            try:  # state-only normalizer on a 12D arm and the other way round
                require_normalizer_method(swapped, restored, method)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{type(swapped).__name__} accepted for {method}")
            for key, wrong in (("comparison_protocol", "old"), ("ablation10_arm", 99),
                               ("value_head_outputs", 3), ("reward_error_source", "vision"), ("asymmetric_critic", True),
                               ("reward_units", "legacy_rate")):
                invalid = copy.deepcopy(metadata)
                invalid[key] = wrong
                try:
                    require_checkpoint_method(path / "model.zip", invalid, method)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"Wrong {key} was accepted")
            if arm == 9:  # per-axis and shared multipliers are never mixed up
                for checkpoint, meta, name in ((root / "arm8" / "model.zip", metadata, method),
                                               (path / "model.zip", {**metadata, "ablation10_arm": 8, "lag_axes": 1}, names[8])):
                    try:
                        require_checkpoint_method(checkpoint, meta, name)
                    except ValueError as error:
                        assert "lag_axes" in str(error), error
                    else:
                        raise AssertionError(f"{checkpoint} accepted as {name}")
            penalty = min(arm - 4, 4)  # arm 9 is a Lag form of arm 4
            if lagrangian:  # a Lag checkpoint is never accepted as its penalty arm, nor the other way round
                base_meta = {**metadata, "ablation10_arm": penalty, "value_head_outputs": 1, "lagrangian": False}
                for checkpoint, meta, name in ((root / f"arm{penalty}" / "model.zip", metadata, method),
                                               (path / "model.zip", base_meta, names[penalty])):
                    try:
                        require_checkpoint_method(checkpoint, meta, name)
                    except ValueError as error:
                        assert "Lagrangian" in str(error), error
                    else:
                        raise AssertionError(f"{checkpoint} accepted as {name}")
                try:
                    require_normalizer_method(restored_env, PPO.load(root / f"arm{penalty}" / "model.zip", device="cpu"), method)
                except ValueError as error:
                    assert "value output" in str(error), error
                else:
                    raise AssertionError("One-critic model accepted for a Lag method")
            if region:  # obs width separates region arms from 12D arms even with otherwise valid metadata
                flat = 6 if arm == 9 else arm - 2  # the 12D arm of the same learner
                base_method = names[flat]
                base_meta = {**metadata, "ablation10_arm": flat, "lag_axes": 1}
                for checkpoint, meta, name in ((root / f"arm{flat}" / "model.zip", metadata, method),
                                               (path / "model.zip", base_meta, base_method)):
                    try:
                        require_checkpoint_method(checkpoint, meta, name)
                    except ValueError as error:
                        assert "observation_space shape" in str(error), error
                    else:
                        raise AssertionError(f"{checkpoint} accepted as {name}")
            obs = np.linspace(-.5, .5, width, dtype=np.float32)[None]
            action = model.predict(obs, deterministic=True)[0]
            np.testing.assert_allclose(restored.predict(obs, deterministic=True)[0], action)
            assert restored.policy.value_net.out_features == heads
            restored_env.reset()
            _, reward, _, _ = restored_env.step(np.zeros((1, 3)))
            np.testing.assert_allclose(reward, [.1])
            context = evaluation_context(path / "model.zip", 44, 2)
            require_unchanged_assets(context)
            result = create_evaluation_directory(path / "model.zip", root / f"eval{arm}")
            atomic_json(Path(result) / "validation_status.json", {**context, "reason": "pending"})
            try:
                create_evaluation_directory(path / "model.zip", result)
            except FileExistsError:
                pass
            else:
                raise AssertionError("Repeated evaluation overwrote an existing attempt")
            (path / "vecnormalize.pkl").write_bytes(b"changed stats")
            try:
                require_unchanged_assets(context)
            except ValueError:
                pass
            else:
                raise AssertionError("Normalizer mutation accepted")
            restored_env.close()
            env.close()
            cases.append(arm)
        ordinary = VecNormalize(DummyVecEnv([RewardEnv]))
        ordinary.save(str(root / "old.pkl"))
        old = VecNormalize.load(str(root / "old.pkl"), DummyVecEnv([RewardEnv]))
        assert type(old) is VecNormalize
        old.close()
        ordinary.close()
    return cases


class VarEnv(gym.Env):
    """Varying 12D state (offset 3, scale 2) + REGION_FEATURE_DIM region values in [0, 1], as arms 3/4 emit."""
    action_space = gym.spaces.Box(-1, 1, (3,), dtype=np.float32)
    observation_space = gym.spaces.Box(-np.inf, np.inf, (STATE_DIM + REGION_FEATURE_DIM,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(5)
        return self._obs(), {}

    def _obs(self):
        return np.concatenate([self.rng.normal(3, 2, STATE_DIM), self.rng.uniform(0, 1, REGION_FEATURE_DIM)]).astype(np.float32)

    def step(self, action):
        return self._obs(), 0.1, False, False, {}


def check_state_only_normalization():
    """R2b: StateOnly normalizers standardize the 12D state and pass the region features through, also after load."""
    for cls, kw in ((StateOnlyVecNormalize, {}), (PpoRewardStateOnlyVecNormalize, {"step_dt": 1 / 30})):
        env = cls(DummyVecEnv([VarEnv]), **kw)
        plain = (VecNormalize if cls is StateOnlyVecNormalize else PpoRewardVecNormalize)(DummyVecEnv([VarEnv]), **kw)
        o, p = env.reset(), plain.reset()
        for _ in range(30):
            o, *_ = env.step(np.zeros((1, 3))); p, *_ = plain.step(np.zeros((1, 3)))
        raw = env.get_original_obs()
        np.testing.assert_array_equal(o[:, STATE_DIM:], raw[:, STATE_DIM:])          # region: untouched
        np.testing.assert_array_equal(o[:, :STATE_DIM], p[:, :STATE_DIM])            # state: same as the plain class
        assert not np.allclose(o[:, :STATE_DIM], raw[:, :STATE_DIM])
        np.testing.assert_allclose(env.unnormalize_obs(o), raw, rtol=1e-5, atol=1e-5)  # roundtrip
        with tempfile.TemporaryDirectory() as directory:
            env.save(f"{directory}/vn.pkl")
            loaded = VecNormalize.load(f"{directory}/vn.pkl", DummyVecEnv([VarEnv]))
        assert type(loaded) is cls
        np.testing.assert_array_equal(loaded.normalize_obs(raw), env.normalize_obs(raw))
        for e in (env, plain, loaded):
            e.close()


def main():
    check_scalar_units()
    check_state_only_normalization()
    cases = check_serialization_and_identity()
    report = {"passed": True, "arms": cases, "device": "cpu",
              "checks": ["identical scalar return RMS", "rate conversion before clipping", "two native policy roundtrips",
                         "scalar value width", "inference unnormalized rewards",
                         "model/stats hashes", "output collision", "stats mutation rejection", "old normalizer class",
                         "arms 3/4 Box 12 + region features, wrong obs width rejected",
                         "state-only normalizer for arms 3/4 (region untouched, roundtrip, swapped class rejected)"]}
    print(json.dumps(report, indent=2))
    if len(sys.argv) > 1:
        atomic_json(sys.argv[1], report)


if __name__ == "__main__":
    main()
