"""Isaac regression for terminal bootstrap and reset YOLO; run with cameras enabled."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # bind project config before Kit adds cv2/config.py to sys.path
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument('--report', required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app


def run():
    import json
    import types
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecNormalize
    import rl_env
    from rl_env.env import UR10eEnvCfg
    from rl_env.env.episode_env import UR10eEpisodeEnv
    from rl_env.project_config import TRAIN_ENV_ID
    from rl_env.env.factory import make_isaac_env
    from rl_env.env.episode_env import Sb3VecEnvWrapper
    from rl_env.policy.axis_policy import AxisActorCriticPolicy
    import rl_env.perception.yolo_cache as yc

    cfg = UR10eEnvCfg()
    cfg.episode_length_s = 4 * cfg.sim.dt * cfg.decimation
    base = make_isaac_env(cfg, TRAIN_ENV_ID, num_envs=3, device=args.device)
    e = base.unwrapped
    assert isinstance(e, UR10eEpisodeEnv)
    wrapped = Sb3VecEnvWrapper(base)
    report = {'project': str(ROOT), 'num_envs': 3, 'cases': [], 'training': []}
    try:
        calls = []
        detector = yc._get_yolo_model()
        class DetectorProbe:
            predictor = property(lambda _: detector.predictor)  # the cache reads the batch boxes there
            def predict(self, images, **kwargs):
                calls.append({'step': e.common_step_counter,
                              'lengths': e.episode_length_buf.tolist(),
                              # the YOLO cache passes an RGB BCHW 0-1 tensor; keep HWC 0-255 copies as before
                              'images': [(im.permute(1, 2, 0) * 255).round().byte().cpu().numpy() for im in images]})
                return detector.predict(images, **kwargs)
        yc._get_yolo_model = lambda: DetectorProbe()
        wrapped.reset()
        action = np.zeros((3, 3), dtype=np.float32)
        # A normal step reuses reward-filled YOLO cache within that control step.
        before = len(calls)
        wrapped.step(action)
        assert len(calls) == before + 1, (before, len(calls))
        report['cases'].append('one detector batch per non-reset step')

        # Controlled physical pose before reset, while reset restores configured
        # joints/object placement. Env0 times out, env1 terminates, env2 continues.
        object_asset = e.scene['cylinder']
        pose = object_asset.data.root_state_w[:, :7].clone()
        pose[:, 0] += .06
        # The Stage 2 start pose (outside obs1) cannot see the object, so put the arm in the
        # Stage 1 pose above it; reset must restore the configured start pose and anchor.
        from config.task import CAMERA_PROBE_ARM_JOINT_POS
        from rl_env.env.runtime import JOINT_NAMES_EXPR
        robot = e.scene['robot']
        arm_ids = robot.find_joints(JOINT_NAMES_EXPR, preserve_order=True)[0]
        joint_pos = robot.data.joint_pos.clone()
        joint_pos[:, arm_ids] = torch.tensor(CAMERA_PROBE_ARM_JOINT_POS, device=e.device)
        robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
        robot.set_joint_position_target(joint_pos)
        object_asset.write_root_pose_to_sim(pose)
        e.scene.write_data_to_sim()
        e.sim.forward()
        e.sim.render()
        e.scene.sensors['wrist_camera'].update(0., force_recompute=True)
        manager = e.termination_manager
        original_compute = manager.compute
        def mixed_compute():
            original_compute()
            manager._truncated_buf[:] = torch.tensor([True, False, False], device=e.device)
            manager._terminated_buf[:] = torch.tensor([False, True, False], device=e.device)
            return manager.dones
        manager.compute = mixed_compute
        observed = []
        original_group = e.observation_manager.compute_group
        def probe_group(name, update_history=False):
            value = original_group(name, update_history=update_history)
            if name == 'policy':
                observed.append((e.episode_length_buf.clone(), value.detach().clone(),
                                 object_asset.data.root_pos_w.clone()))
            return value
        e.observation_manager.compute_group = probe_group
        before = len(calls)
        obs, rewards, dones, infos = wrapped.step(action)
        manager.compute = original_compute
        e.observation_manager.compute_group = original_group
        assert dones.tolist() == [True, True, False]
        assert infos[0]['TimeLimit.truncated'] and not infos[1]['TimeLimit.truncated']
        assert 'terminal_observation' not in infos[2]
        pre = next(value for lengths, value, pos in observed if lengths[0] > 0)
        post = next(value for lengths, value, pos in observed if lengths[0] == 0)
        for idx in (0, 1):
            np.testing.assert_allclose(infos[idx]['terminal_observation'], pre[idx].cpu().numpy())
        np.testing.assert_allclose(obs, post.cpu().numpy())
        assert not np.allclose(infos[0]['terminal_observation'][-6:], obs[0, -6:])
        assert len(calls) == before + 2, (before, len(calls))
        terminal_camera, reset_camera = calls[-2:]
        assert terminal_camera['step'] == reset_camera['step']
        assert terminal_camera['lengths'][0] > 0 and reset_camera['lengths'][:2] == [0, 0]
        image_delta = np.mean(np.abs(terminal_camera['images'][0].astype(float) - reset_camera['images'][0].astype(float)))
        assert image_delta > .01, image_delta
        report['mixed_reset_image_mean_difference'] = float(image_delta)
        report['mixed_terminal_gt'] = infos[0]['terminal_observation'][-6:].tolist()
        report['mixed_reset_gt'] = obs[0, -6:].tolist()
        report['cases'] += ['mixed timeout/termination/continuing', 'pre-reset terminal copy independent of reset',
                            'same-counter reset reruns real YOLO on refreshed camera']
        # Explicit resets must also discard cached detection at the same counter.
        before = len(calls)
        wrapped.reset()
        assert len(calls) == before + 1
        assert e._terminal_policy_observation is None
        report['cases'].append('explicit reset invalidates cache and clears terminal data')

        norm = VecNormalize(wrapped, norm_obs=True, norm_reward=False, training=False)
        norm.obs_rms.mean[:] = np.linspace(-.1, .1, obs.shape[1])
        norm.obs_rms.var[:] = .25
        # Check the standard non-fast info conversion as well.
        wrapped.fast_variant = False
        e.episode_length_buf[:] = e.max_episode_length - 1
        normalized, _, dones, infos = norm.step(action)
        assert dones.all()
        raw_terminal = e._terminal_policy_observation.cpu().numpy()
        np.testing.assert_allclose(infos[0]['terminal_observation'], norm.normalize_obs(raw_terminal)[0])
        np.testing.assert_allclose(normalized, norm.normalize_obs(e.obs_buf['policy'].cpu().numpy()))
        saved = infos[0]['terminal_observation'].copy()
        norm.step(action)
        np.testing.assert_array_equal(infos[0]['terminal_observation'], saved)
        wrapped.fast_variant = True
        report['cases'] += ['VecNormalize transforms real terminal and reset separately',
                            'non-fast info conversion and stable terminal copies']

        variants = [('ppo', PPO, 'MlpPolicy', {})]
        from rl_env.policy.divc_ppo import DivCPPO
        variants.append(('per-axis', DivCPPO, AxisActorCriticPolicy,
                         {'decomposed_config': {'decomposed_advantage': True}}))

        class BootstrapCheck(BaseCallback):
            def __init__(self):
                super().__init__(); self.expected = []; self.timeouts = 0; self.true_terminals = 0
            def _on_training_start(self):
                # The first rollout step contains a timeout, a true termination
                # with timeout also set, and a continuing environment.
                def once():
                    manager.compute = original_compute
                    mixed_compute()
                    manager._truncated_buf[1] = True
                    return manager.dones
                manager.compute = once
            def _on_rollout_start(self):
                self.expected = []
            def _on_step(self):
                local = self.locals
                reward = local.get('axis_rewards', local['rewards']).copy()
                for idx, info in enumerate(local['infos']):
                    if local['dones'][idx] and info.get('TimeLimit.truncated', False):
                        terminal = info['terminal_observation']
                        raw = e._terminal_policy_observation[idx].cpu().numpy()
                        np.testing.assert_allclose(terminal, norm.normalize_obs(raw))
                        assert not np.allclose(terminal[-6:], local['new_obs'][idx, -6:])
                        tensor = self.model.policy.obs_to_tensor(terminal)[0]
                        bootstrap = self.model.policy.predict_values(tensor)[0].detach().cpu().numpy()
                        reset_tensor = self.model.policy.obs_to_tensor(local['new_obs'][idx])[0]
                        wrong_value = self.model.policy.predict_values(reset_tensor)[0].detach().cpu().numpy()
                        assert np.max(np.abs(bootstrap - wrong_value)) > 1e-4
                        if reward.ndim == 1:
                            bootstrap = bootstrap.item()
                        reward[idx] += self.model.gamma * bootstrap
                        self.timeouts += 1
                    elif local['dones'][idx]:
                        self.true_terminals += 1
                self.expected.append(reward)
                return True
            def _on_rollout_end(self):
                expected = np.stack(self.expected)
                actual = self.model.rollout_buffer.rewards
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        for label, algo, policy, kwargs in variants:
            model = algo(policy, norm, policy_kwargs={'net_arch': [16, 16], **kwargs},
                         n_steps=8, batch_size=12, n_epochs=1, device='cpu', seed=42)
            # A known critic isolates which state supplies the bootstrap. The
            # real rollout collector and optimizer still execute on real Isaac.
            width = model.policy.value_net.out_features
            def known_value(self, tensor, width=width):
                value = tensor[:, -3:-2] * 3. + 2.
                return value.repeat(1, width)
            model.policy.predict_values = types.MethodType(known_value, model.policy)
            callback = BootstrapCheck()
            model.learn(total_timesteps=24, callback=callback)
            assert callback.timeouts >= 3 and callback.true_terminals == 1 and model._n_updates == 1
            report['training'].append({'algorithm': label, 'transitions': model.num_timesteps,
                                       'updates': model._n_updates, 'verified_timeout_bootstraps': callback.timeouts,
                                       'verified_true_terminals_without_bootstrap': callback.true_terminals})
            print('PASS bootstrap + optimizer', label, flush=True)
        Path(args.report).write_text(json.dumps(report, indent=2) + '\n')
        print('PASS episode boundaries:', json.dumps(report), flush=True)
    finally:
        wrapped.close()


if __name__ == '__main__':
    try:
        run()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        app.app.post_uncancellable_quit(2)
        raise
    finally:
        app.close(wait_for_replicator=False)
