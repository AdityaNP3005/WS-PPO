"""CPU checks for the PPO-Lag port (docs/PRD_PPO_LAG.md block L1). No Isaac needed."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnvWrapper

from rl_env.policy.axis_rollout_buffer import AxisRolloutBuffer
from rl_env.policy.divc_ppo import DivCPPO
from rl_env.policy.ppo_lag import CostColumn, CostCriticPolicy, LagRolloutBuffer, PPOLag

OBS = gym.spaces.Box(-1, 1, (12,), dtype=np.float32)
ACT = gym.spaces.Box(-1, 1, (3,), dtype=np.float32)


class FakeEnv(gym.Env):
    observation_space, action_space = OBS, ACT

    def __init__(self, horizon=5):
        self.horizon = horizon

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return OBS.sample(), {}

    def step(self, action):
        self.t += 1
        return OBS.sample(), float(np.random.randn()), False, self.t >= self.horizon, {}


class FakeIsaac(VecEnvWrapper):
    """The contact counters of rl_env/obstacle_contacts.py, moved to _last_* and zeroed when an episode ends."""
    reward_manager = None

    def __init__(self, venv, contact_prob, axis_prob=(0.6, 0.6, 0.6)):
        super().__init__(venv)
        self.contact_prob, self.axis_prob = contact_prob, th.tensor(axis_prob)
        zeros = lambda *shape: th.zeros(self.num_envs, *shape, dtype=th.long)
        self._obstacle_contact_steps, self._last_obstacle_contact_steps = zeros(), zeros()
        self._obstacle_axis_steps, self._last_obstacle_axis_steps = zeros(3), zeros(3)
        self.true_cost, self.true_axes, self.true_episodes, self.true_axis_episodes = [], [], [], []

    def reset(self):
        self._obstacle_contact_steps[:] = 0
        self._obstacle_axis_steps[:] = 0
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        contact = th.rand(self.num_envs) < self.contact_prob
        axes = contact[:, None] & (th.rand(self.num_envs, 3) < self.axis_prob)
        self._obstacle_contact_steps += contact
        self._obstacle_axis_steps += axes
        self.true_cost.append(contact.numpy().astype(np.float32))
        self.true_axes.append(axes.numpy().astype(np.float32))
        done = th.as_tensor(dones)
        self.true_episodes += self._obstacle_contact_steps[done].tolist()
        self.true_axis_episodes += self._obstacle_axis_steps[done].tolist()
        self._last_obstacle_contact_steps[done] = self._obstacle_contact_steps[done]
        self._last_obstacle_axis_steps[done] = self._obstacle_axis_steps[done]
        self._obstacle_contact_steps[done] = 0
        self._obstacle_axis_steps[done] = 0
        return obs, rewards, dones, infos


def fake_isaac(contact_prob=0.5, horizon=5, n=3, **kwargs):
    return FakeIsaac(DummyVecEnv([lambda: FakeEnv(horizon)] * n), contact_prob, **kwargs)


def check_cost_column():
    isaac = fake_isaac()
    env = CostColumn(isaac)
    assert env.source is isaac
    env.reset()
    saw_terminal_cost = False
    for _ in range(23):  # horizon 5: four episode ends per env
        _, rewards, dones, _ = env.step(np.zeros((3, 3), dtype=np.float32))
        assert rewards.shape == (3,)  # the reward handed to callbacks is unchanged
        np.testing.assert_array_equal(env.reward_cost[:, 0], rewards.astype(np.float32))
        np.testing.assert_array_equal(env.reward_cost[:, 1], isaac.true_cost[-1])
        np.testing.assert_array_equal(env.cost_axes, isaac.true_axes[-1])
        saw_terminal_cost |= bool((dones & (isaac.true_cost[-1] > 0)).any())
    assert saw_terminal_cost, "fixture must put a contact on a terminal step"
    assert [row[0] for row in env.ep_costs] == isaac.true_episodes and len(env.ep_costs) == 12
    assert [row[1:] for row in env.ep_costs] == isaac.true_axis_episodes


def _fill(buffers, streams, values, starts, last, dones):
    """streams/values: per buffer (T, N, cols) arrays."""
    for buf, rew, val in zip(buffers, streams, values):
        buf.reset()
        for t in range(rew.shape[0]):
            log_prob = th.zeros(rew.shape[1], 3) if isinstance(buf, AxisRolloutBuffer) else th.zeros(rew.shape[1])
            buf.add(np.zeros((rew.shape[1], 12), np.float32), np.zeros((rew.shape[1], 3), np.float32),
                    rew[t] if rew.shape[2] > 1 else rew[t, :, 0], starts[t], th.as_tensor(val[t]), log_prob)
    for buf, val in zip(buffers, last):
        buf.compute_returns_and_advantage(th.as_tensor(val), dones)


def check_gae():
    rng = np.random.default_rng(0)
    T, N = 8, 3
    starts = (rng.random((T, N)) < 0.3).astype(np.float32)
    dones = np.array([True, False, False])
    v_rc, last_rc = rng.normal(size=(T, N, 2)).astype(np.float32), rng.normal(size=(N, 2)).astype(np.float32)
    make = lambda cls, **kw: cls(T, OBS, ACT, device="cpu", gamma=0.99, gae_lambda=0.95, n_envs=N, **kw)

    # K = 1 (PPO-Lag): each stream equals SB3's own buffer fed that stream and that critic.
    rc = rng.normal(size=(T, N, 2)).astype(np.float32)
    lag, stock_r, stock_c = make(LagRolloutBuffer, axis_dim=2), make(RolloutBuffer), make(RolloutBuffer)
    _fill([lag, stock_r, stock_c], [rc, rc[..., :1], rc[..., 1:]], [v_rc, v_rc[..., :1], v_rc[..., 1:]],
          starts, [last_rc, last_rc[:, 0], last_rc[:, 1]], dones)
    for col, stock in enumerate((stock_r, stock_c)):
        np.testing.assert_allclose(lag.advantages[..., col], stock.advantages, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(lag.returns[..., col], stock.returns, rtol=1e-5, atol=1e-6)
    assert lag.log_probs.shape == (T, N, 1)

    # K = 3 (DivC-Lag): reward streams equal today's AxisRolloutBuffer, cost streams use V_c the same way.
    rc6 = rng.normal(size=(T, N, 6)).astype(np.float32)
    lag6, axis_r, axis_c = make(LagRolloutBuffer, axis_dim=6), make(AxisRolloutBuffer), make(AxisRolloutBuffer)
    _fill([lag6, axis_r, axis_c], [rc6, rc6[..., :3], rc6[..., 3:]], [v_rc, v_rc[..., :1], v_rc[..., 1:]],
          starts, [last_rc, last_rc[:, :1], last_rc[:, 1:]], dones)
    np.testing.assert_array_equal(lag6.advantages[..., :3], axis_r.advantages)
    np.testing.assert_array_equal(lag6.advantages[..., 3:], axis_c.advantages)
    assert lag6.log_probs.shape == (T, N, 3)
    # Arms 2/4 regression: one critic column is still broadcast unchanged to the three axes.
    one = rng.normal(size=(N, 1)).astype(np.float32)
    np.testing.assert_array_equal(axis_r._axes(one), np.broadcast_to(one, (N, 3)))

    # combine(): SafePO formula; lambda = 0 leaves the standardized reward advantage.
    for buf, k in ((lag, 1), (lag6, 3)):
        adv_r, adv_c, returns = buf.advantages[..., :k].copy(), buf.advantages[..., k:].copy(), buf.returns.copy()
        std_r = (adv_r - adv_r.mean((0, 1))) / (adv_r.std((0, 1)) + 1e-8)
        buf.combine(0.0)
        np.testing.assert_allclose(buf.advantages, std_r, rtol=1e-6)
        buf.advantages = np.concatenate([adv_r, adv_c], axis=2)
        buf.combine(2.0)
        np.testing.assert_allclose(buf.advantages, (std_r - 2.0 * (adv_c - adv_c.mean((0, 1)))) / 3.0, rtol=1e-5)
        assert buf.advantages.shape == (T, N, k)
        np.testing.assert_array_equal(buf.returns, returns)
        flat_ret, flat_adv = buf.swap_and_flatten(returns), buf.swap_and_flatten(buf.advantages)
        batch = next(buf.get(T * N))
        order = [int(np.flatnonzero((flat_adv[:, 0] == a).ravel())[0]) for a in batch.advantages.reshape(T * N, -1)[:, 0].numpy()]
        target = np.stack([flat_ret[order, :k].mean(1), flat_ret[order, k:].mean(1)], axis=1)
        if k == 1:  # stock PPO.train(): everything flat, value targets interleaved [V_r, V_c] per sample
            assert batch.advantages.shape == batch.old_log_prob.shape == (T * N,) and batch.returns.shape == (2 * T * N,)
            np.testing.assert_allclose(batch.returns.numpy().reshape(-1, 2), target, rtol=1e-6)
        else:
            assert batch.advantages.shape == batch.old_log_prob.shape == (T * N, 3) and batch.returns.shape == (T * N, 2)
            np.testing.assert_allclose(batch.returns.numpy(), target, rtol=1e-5, atol=1e-6)


def make_model(decomposed, isaac, **kwargs):
    policy_kwargs = {"net_arch": {"pi": [16], "vf": [16, 8]}, "decomposed_config": {"decomposed_advantage": decomposed}}
    settings = dict(n_steps=16, batch_size=16, n_epochs=2, cost_limit=0.5, lag_init=0.2, lag_lr=0.035)
    model = PPOLag(CostCriticPolicy, isaac, policy_kwargs=policy_kwargs, device="cpu", seed=0, **{**settings, **kwargs})
    assert isinstance(model.env, CostColumn) and model.env.source is isaac
    return model


def check_policy():
    policy = make_model(False, fake_isaac()).policy
    obs = th.as_tensor(np.stack([OBS.sample() for _ in range(5)]))
    reward_critic, cost_critic = policy.mlp_extractor.value_net.parts
    assert policy.value_net.out_features == 2 and policy.predict_values(obs).shape == (5, 2)
    assert policy.forward(obs)[1].shape == policy.forward_decomposed(obs)[1].shape == (5, 2)
    assert policy.evaluate_actions(obs, th.zeros(5, 3))[0].shape == (5, 2)
    assert not th.equal(reward_critic[0][0].weight, cost_critic[0][0].weight), "critics must not start identical"
    for column, own, other in ((0, reward_critic, cost_critic), (1, cost_critic, reward_critic)):
        policy.zero_grad()
        policy.predict_values(obs)[:, column].sum().backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in own.parameters())
        assert all(p.grad is None or p.grad.abs().sum() == 0 for p in other.parameters()), "critics share parameters"
    optimized = {id(p) for group in policy.optimizer.param_groups for p in group["params"]}
    assert optimized == {id(p) for p in policy.parameters()}


def check_learn_and_multiplier():
    DivCPPO._axis_rewards = lambda self: np.random.randn(self.n_envs, 3).astype(np.float32)  # no RewardManager here
    for decomposed in (False, True):
        isaac = fake_isaac(contact_prob=0.9)
        model = make_model(decomposed, isaac)
        assert model.rollout_buffer.axis_dim == (6 if decomposed else 2) and not model.normalize_advantage
        before = [p.detach().clone() for p in model.policy.parameters()]
        raw, bootstrapped = [], []  # streams before and after the time-out bootstrap in the rollout loop
        collect, add = model._axis_rewards, model.rollout_buffer.add
        model._axis_rewards = lambda: raw.append(collect()) or raw[-1].copy()
        model.rollout_buffer.add = lambda obs, act, rew, *rest: bootstrapped.append(rew.copy()) or add(obs, act, rew, *rest)
        model.learn(96)  # two rollouts of 16 steps x 3 envs, time-outs (bootstrap) every 5 steps
        del model._axis_rewards  # the spy is not part of the saved model
        diff = np.stack(bootstrapped) - np.stack(raw)  # gamma * [V_r, V_c] of the terminal observation
        timed_out = np.abs(diff).sum(axis=2) > 0
        assert timed_out.sum() == 18 and (diff[timed_out] != 0).all(), "time-out must bootstrap reward AND cost streams"
        k = diff.shape[2] // 2
        for part in (diff[..., :k], diff[..., k:]):  # one critic value for all of its streams (float32 rounding)
            np.testing.assert_allclose(part, np.broadcast_to(part[..., :1], part.shape), atol=1e-5)
        after = list(model.policy.parameters())
        assert all(th.isfinite(p).all() for p in after)
        for critic in model.policy.mlp_extractor.value_net.parts:
            ids = {id(p) for p in critic.parameters()}
            assert any(id(p) in ids and not th.equal(p, b) for p, b in zip(after, before)), "a critic did not train"
        logged = model.logger.name_to_value
        assert {"train/lagrangian", "train/ep_cost"} <= logged.keys(), sorted(logged)
        assert abs(logged["train/ep_cost"] - np.mean(isaac.true_episodes[-len(isaac.true_episodes) // 2:])) < 1.5
        # Excess is clipped to 1: exactly +lr per update while episode cost (~4.5) exceeds the limit (0.5).
        np.testing.assert_allclose(model.lag.item(), 0.2 + 2 * 0.035, atol=1e-4)

        with tempfile.TemporaryDirectory() as directory:  # resume keeps lambda; play loads PPO
            path = Path(directory) / "model.zip"
            model.save(path)
            resumed = PPOLag.load(path, env=fake_isaac(contact_prob=0.9), device="cpu")
            assert resumed.lag.item() == model.lag.item() and (resumed.cost_limit, resumed.lag_lr) == (0.5, 0.035)
            assert isinstance(resumed.lag_opt, th.optim.SGD)
            resumed.learn(48, reset_num_timesteps=False)
            np.testing.assert_allclose(resumed.lag.item(), 0.2 + 3 * 0.035, atol=1e-4)
            played = PPO.load(path, device="cpu")
            obs = np.stack([OBS.sample() for _ in range(4)])
            np.testing.assert_array_equal(played.predict(obs, deterministic=True)[0], model.predict(obs, deterministic=True)[0])

    safe = make_model(False, fake_isaac(contact_prob=0.0), lag_init=0.03)  # zero cost: -lr * limit = -0.0175 per update
    safe.learn(96)
    assert safe.lag.item() == 0.0, "lambda must fall while under the limit and stop at zero"
    waiting = make_model(False, fake_isaac(contact_prob=0.9, horizon=1000))
    waiting.learn(48)
    assert waiting.lag.item() == np.float32(0.2) and "train/ep_cost" not in waiting.logger.name_to_value


def check_per_axis_multiplier():
    """Arm 9: one multiplier per action axis, each driven only by the contact steps blamed on its axis."""
    DivCPPO._axis_rewards = lambda self: np.random.randn(self.n_envs, 3).astype(np.float32)  # no RewardManager here
    try:
        make_model(False, fake_isaac(), lag_axes=3)
    except AssertionError:
        pass
    else:
        raise AssertionError("per-axis multipliers accepted without DivC")
    isaac = fake_isaac(contact_prob=0.9, axis_prob=(1.0, 0.0, 0.0))  # every contact is blamed on x only
    model = make_model(True, isaac, lag_axes=3)
    assert model.lag.shape == (3,)
    mixed = []
    combine = model.rollout_buffer.combine

    def spy(lam):
        buffer = model.rollout_buffer
        adv_r, adv_c = buffer.advantages[..., :3].copy(), buffer.advantages[..., 3:].copy()
        combine(lam)
        std = (adv_r - adv_r.mean(axis=(0, 1))) / (adv_r.std(axis=(0, 1)) + 1e-8)
        for k in range(3):  # axis k is mixed with its own multiplier and its own cost advantage
            expected = (std[..., k] - lam[k] * (adv_c[..., k] - adv_c[..., k].mean())) / (1 + lam[k])
            np.testing.assert_allclose(buffer.advantages[..., k], expected, rtol=1e-5, atol=1e-6)
        mixed.append(np.array(lam))

    model.rollout_buffer.combine = spy
    model.learn(96)  # two updates: x is over its limit (0.5 / 3) by more than the clip, y and z are at zero cost
    del model.rollout_buffer.combine
    lam = model.lag.detach().numpy()
    down = 0.035 * 0.5 / 3  # zero cost: the step is lr times the per-axis limit
    np.testing.assert_allclose(lam, [0.2 + 2 * 0.035, 0.2 - 2 * down, 0.2 - 2 * down], atol=1e-4)
    assert len(mixed) == 2 and mixed[-1].shape == (3,)
    logged = model.logger.name_to_value
    assert {f"train/{name}_{axis}" for name in ("lagrangian", "ep_cost") for axis in "xyz"} <= logged.keys(), sorted(logged)
    assert logged["train/ep_cost_y"] == logged["train/ep_cost_z"] == 0 and logged["train/ep_cost_x"] == logged["train/ep_cost"]
    np.testing.assert_allclose(logged["train/lagrangian"], lam.mean(), atol=1e-6)
    with tempfile.TemporaryDirectory() as directory:  # resume keeps the three multipliers
        path = Path(directory) / "model.zip"
        model.save(path)
        resumed = PPOLag.load(path, env=fake_isaac(contact_prob=0.9, axis_prob=(1.0, 0.0, 0.0)), device="cpu")
        assert resumed.lag_axes == 3 and th.equal(resumed.lag, model.lag)
        resumed.learn(48, reset_num_timesteps=False)
        np.testing.assert_allclose(resumed.lag.detach().numpy(), [0.2 + 3 * 0.035, 0.2 - 3 * down, 0.2 - 3 * down],
                                   atol=1e-4)
        PPO.load(path, device="cpu").predict(np.stack([OBS.sample() for _ in range(4)]), deterministic=True)


def check_safepo_multiplier():
    """PPO-Lag baselines (arms 5, 7): SafePO's Adam on the unclipped excess of the 50-episode average cost."""
    from collections import deque
    from config.training import SAFEPO_LAG_DEFAULTS

    assert SAFEPO_LAG_DEFAULTS == {"cost_limit": 0.1, "lag_init": 0.001, "lag_lr": 0.035, "safepo": True}
    try:
        make_model(True, fake_isaac(), safepo=True)
        raise AssertionError("DivC-Lag must keep the clipped step")
    except AssertionError as error:
        assert "baselines only" in str(error), error
    model = make_model(False, fake_isaac(contact_prob=0.9), safepo=True, lag_init=0.001)
    assert isinstance(model.lag_opt, th.optim.Adam)
    model.learn(48)  # one update, cost (~4.5) above the limit (0.5): Adam's first step is exactly +lr
    np.testing.assert_allclose(model.lag.item(), 0.001 + 0.035, atol=1e-6)
    assert 0 < len(model.cost_window) <= 50

    # Jc: 50-episode window of zeros, then episodes costing 50 and 100 -> window means 1.0 and 3.0 -> Jc 2.0.
    model.cost_window = deque([0.0] * 50, maxlen=50)
    model.env.ep_costs[:] = [[50.0, 0, 0, 0], [100.0, 0, 0, 0]]
    model.lag_opt = th.optim.SGD([th.nn.Parameter(th.zeros(()))], lr=1.0)  # spy: lambda moves by the raw excess
    policy_step, DivCPPO.train = DivCPPO.train, lambda self: None  # only the multiplier update is under test
    try:
        model.train()
    finally:
        DivCPPO.train = policy_step
    np.testing.assert_allclose(model.lag.item(), 2.0 - 0.5, atol=1e-6)  # 1.5 > 1: no clip
    assert list(model.cost_window)[-2:] == [50.0, 100.0] and not model.env.ep_costs

    with tempfile.TemporaryDirectory() as directory:  # resume keeps Adam and the window
        model = make_model(False, fake_isaac(contact_prob=0.9), safepo=True, lag_init=0.001)
        model.learn(96)
        path = Path(directory) / "model.zip"
        model.save(path)
        resumed = PPOLag.load(path, env=fake_isaac(contact_prob=0.9), device="cpu")
        assert resumed.safepo and isinstance(resumed.lag_opt, th.optim.Adam) and resumed.lag.item() == model.lag.item()
        assert list(resumed.cost_window) == list(model.cost_window) and resumed.cost_window.maxlen == 50
        resumed.learn(48, reset_num_timesteps=False)
        assert resumed.lag.item() > model.lag.item()


if __name__ == "__main__":
    th.manual_seed(0)
    np.random.seed(0)
    for check in (check_cost_column, check_gae, check_policy, check_learn_and_multiplier,
                  check_per_axis_multiplier, check_safepo_multiplier):
        check()
        print(f"[OK] {check.__name__}", flush=True)
    print("PPO-Lag checks passed", flush=True)
