"""Check local import closure and native policy serialization without Isaac/GPU."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REMOVED = ('rl_env.dual_head_policy', 'rl_env.policy.dual_head_ppo',
           'rl_env.policy.config_schema', 'rl_env.run_settings',
           'rl_env.env_cfg', 'rl_env.cartesian_actions',
           'rl_env.policy.asymmetric', 'rl_env.obs_layout', 'config.reward_units')


def main():
    sources = list(ROOT.glob('*.py'))
    packages = ('config', 'rl_env', 'training', 'evaluation', 'tools')
    for package in packages:
        sources.extend((ROOT/package).rglob('*.py'))
    for source in sources:
        tree = ast.parse(source.read_text())
        for node in ast.walk(tree):
            modules = ([node.module] if isinstance(node, ast.ImportFrom) and not node.level
                       else [n.name for n in node.names] if isinstance(node, ast.Import) else [])
            for module in modules:
                if not module:
                    continue
                assert module not in REMOVED, (source, module)
                if module.split('.')[0] in packages:
                    path = ROOT.joinpath(*module.split('.'))
                    assert path.with_suffix('.py').is_file() or (path/'__init__.py').is_file(), (source, module)
    for module in REMOVED:
        assert importlib.util.find_spec(module) is None, module

    import gymnasium as gym
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from rl_env.policy import AxisActorCriticPolicy, DivCPPO
    from rl_env.project_config import TRAIN_ENV_ID, PLAY_ENV_ID, local_asset_path
    import rl_env.policy as policy
    assert not hasattr(policy, 'DualHeadPPO')
    assert DivCPPO.__module__ == 'rl_env.policy.divc_ppo'
    assert DivCPPO.__name__ == 'DivCPPO'
    for task in (TRAIN_ENV_ID, PLAY_ENV_ID):
        assert 'WS-PPO' in task
        assert gym.spec(task).kwargs['env_cfg_entry_point'].startswith('rl_env.env.assembly:')
    assert 'Isaac-UR10e-Reach-Custom-v1' not in gym.registry
    asset = ROOT/'assets/yolo/weights/best.pt'
    assert local_asset_path('/ws_ppo/assets/yolo/weights/best.pt') == str(asset)
    assert local_asset_path('/unsobs_stage2/assets/yolo/weights/best.pt') == str(asset)  # checkpoints trained before the release

    class Toy(gym.Env):
        observation_space = gym.spaces.Box(-1, 1, (12,), dtype=np.float32)
        action_space = gym.spaces.Box(-1, 1, (3,), dtype=np.float32)
        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(12, dtype=np.float32), {}
        def step(self, action):
            return np.zeros(12, dtype=np.float32), 0., False, False, {}

    cases = []
    with tempfile.TemporaryDirectory() as directory:
        variants = [('ppo', PPO, 'MlpPolicy', {}),
                    ('divc-ppo', DivCPPO, AxisActorCriticPolicy, {'decomposed_config': {'decomposed_advantage': True}})]
        observation = np.linspace(-.5, .5, 12, dtype=np.float32)[None]
        for name, algorithm, actor_critic, kwargs in variants:
            model = algorithm(actor_critic, Toy(), n_steps=4, batch_size=4, n_epochs=1,
                              policy_kwargs=kwargs, device='cpu', seed=42)
            action, _ = model.predict(observation, deterministic=True)
            path = Path(directory)/f'{name}.zip'
            model.save(path)
            replay = algorithm.load(path, env=Toy(), device='cpu')
            np.testing.assert_allclose(replay.predict(observation, deterministic=True)[0], action)
            if name != 'ppo':
                with torch.no_grad():
                    width = replay.policy.predict_values(torch.as_tensor(observation)).shape[-1]
                assert width == 1
            replay.get_env().close()
            model.get_env().close()
            cases.append(name)
    print(json.dumps({'source_files': len(sources), 'removed_modules': list(REMOVED),
                      'canonical_tasks': [TRAIN_ENV_ID, PLAY_ENV_ID],
                      'policy_save_load_and_masking': cases, 'passed': True}, indent=2))


if __name__ == '__main__':
    main()
