"""Regression checks for evaluation samples and actual SB3 checkpoint retention."""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.validation_contract import positive_int, nonnegative_int, completion_status


def main():
    for parse, values in ((positive_int, (0, -1)), (nonnegative_int, (-1,))):
        for value in values:
            try:
                parse(value)
            except argparse.ArgumentTypeError:
                pass
            else:
                raise AssertionError(f"Invalid sample argument accepted: {value}")
    assert nonnegative_int(0) == 0 and positive_int(2) == 2
    assert completion_status(2, 0, 1, 1)["exit_code"] == 2
    assert not completion_status(2, 1, 210, 210)["validation_complete"]
    assert completion_status(2, 2, 210, 280)["validation_complete"]

    import gymnasium as gym
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from training.run_artifacts import SmartCheckpointCallback
    from evaluation.checkpoint_assets import resolve_vecnormalize_path

    class Toy(gym.Env):
        observation_space = gym.spaces.Box(-1, 1, (3,), dtype=np.float32)
        action_space = gym.spaces.Box(-1, 1, (3,), dtype=np.float32)
        def reset(self, *, seed=None, options=None):
            return np.zeros(3, dtype=np.float32), {}
        def step(self, action):
            return np.zeros(3, dtype=np.float32), float(-np.sum(action**2)), False, False, {}

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        legacy = root / "model_4_stepszip.zip"
        legacy.write_bytes(b"preserve legacy artifact")
        final = root / "model.zip"
        final.write_bytes(b"preserve final model")
        env = VecNormalize(DummyVecEnv([Toy]))
        model = PPO("MlpPolicy", env, n_steps=4, batch_size=4, n_epochs=1, device="cpu", seed=7)
        callback = SmartCheckpointCallback(keep_last_n=2, save_freq=4, save_path=directory,
                                           name_prefix="model", save_vecnormalize=True)
        model.learn(16, callback=callback)
        for step in (4, 8):
            assert not (root / f"model_{step}_steps.zip").exists()
            assert not (root / f"model_{step}_steps_vecnormalize.pkl").exists()
        for step in (12, 16):
            path = root / f"model_{step}_steps.zip"
            pair = root / f"model_{step}_steps_vecnormalize.pkl"
            assert path.is_file() and pair.is_file()
            assert resolve_vecnormalize_path(path) == str(pair)
            loaded_env = VecNormalize.load(str(pair), DummyVecEnv([Toy]))
            PPO.load(path, env=loaded_env, device="cpu")
            loaded_env.close()
        assert legacy.read_bytes() == b"preserve legacy artifact"
        assert final.read_bytes() == b"preserve final model"
        env.close()
        # Existing canonical files must not be overwritten by a new callback.
        occupied = root / "collision_4_steps.zip"
        occupied.write_bytes(b"preserve occupied checkpoint")
        model = PPO("MlpPolicy", DummyVecEnv([Toy]), n_steps=4, batch_size=4, n_epochs=1, device="cpu")
        callback = SmartCheckpointCallback(keep_last_n=2, save_freq=4, save_path=directory, name_prefix="collision")
        try:
            model.learn(4, callback=callback)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing checkpoint was overwritten")
        assert occupied.read_bytes() == b"preserve occupied checkpoint"
    print("PASS sample contract;4 actual SB3 saves retain2 matching pairs;load pairs;preserve old files")


if __name__ == "__main__":
    main()
