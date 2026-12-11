# WS-PPO

Code for the paper

> **WS-PPO: Safe RL for Millimeter Arm Positioning with an Eye-in-Hand Depth Camera**
> Aditya Nugraha Putra, Van-Linh Nguyen. National Chung Cheng University.

A UR10e arm starts outside an enclosure where its eye-in-hand camera cannot see the target. It must enter past
randomized posts and hold its tool point within 1 mm of a small cylinder on every axis. WS-PPO (Workspace-Sensing PPO)
builds on DivC-PPO, which gives each Cartesian axis its own reward stream, advantage and clipped probability ratio:
- The observation adds a **Region Nearness Map (RNM)**: the largest nearness exp(-max(0, d - 0.21 m) / 0.20 m) of the
  wrist depth points in each of 2 x 2 image regions, where d is the distance from the end-effector frame.
- Obstacle contact becomes a **per-axis collision cost** on the action axes that caused it, kept below a limit by one
  Lagrange multiplier with a clipped update step ([docs/REWARD_DESIGN.md](docs/REWARD_DESIGN.md)).

| Nominal evaluation (3 seeds, 256 episodes each) | Collision-free success (%) | Approach success (%) | Hits per episode | Median 3-D error (mm) |
|---|---:|---:|---:|---:|
| **WS-PPO** | **98.7 ± 1.0** | 99.5 ± 0.9 | **0.017 ± 0.014** | 0.40 ± 0.06 |
| DivC-PPO | 89.6 ± 5.6 | **99.7 ± 0.5** | 0.113 ± 0.062 | **0.38 ± 0.05** |
| PPO | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.000 ± 0.000 | 295.4 ± 0.5 |
| PPO-Lag | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.010 ± 0.015 | 295.3 ± 2.8 |

All four models observe the same 12-D vector (end-effector step, YOLO11n detection, detection error, last action)
plus the 2 x 2 RNM. Values are the mean over seeds 42, 44, 46 with the sample standard deviation across seeds.

## Requirements

- Isaac Sim 5.1.0 and Isaac Lab 2.3.2.
- The Python packages in `requirements.txt`, installed into the Isaac Lab Python environment:
  ```bash
  isaaclab.sh -p -m pip install -r requirements.txt
  ```

The paper runs used Python 3.11, PyTorch 2.7.0+cu128 (bundled with Isaac Sim), Stable-Baselines3 2.7.1,
Gymnasium 1.2.3 and NumPy 1.26.0. The scene, the target cylinder, the five obstacle enclosures, the fine-tuned YOLO11n
detector and the gripper mask are in `assets/`.

## Training and evaluation

Run from the repository root. `isaaclab.sh` is the Isaac Lab launcher; for containerized Isaac Sim, use
`ISAACLAB_SH=./tools/docker_isaaclab.sh` ([docs/REPRODUCE.md](docs/REPRODUCE.md)). `GPU=<index>` selects the GPU.

```bash
export $(python3 -m config.experiment --method ws-ppo)     # or divc-ppo, ppo, ppo-lag, ablation-...
SEED=42 isaaclab.sh -p train_ur10e.py --headless
isaaclab.sh -p validate_inference.py --checkpoint logs/sb3/Isaac-UR10e-WS-PPO-v0/<run>/model.zip --headless --enable_cameras
isaaclab.sh -p play.py --checkpoint logs/sb3/Isaac-UR10e-WS-PPO-v0/<run>/model.zip --headless --enable_cameras
```

A training run requests 5M environment steps over 128 parallel environments. Training sees obstacle enclosures 1 to 3;
the validator runs 256 deterministic episodes on the unseen enclosures 4 and 5 and writes
`inference_metrics.json`. `experiments/train.sh` chains training and validation under a run name:

```bash
NAME=Q1_ws-ppo_2x2 METHOD=ws-ppo experiments/train.sh 42 44 46
```

## Reproducing the paper

`tools/reproduce.sh` runs every training (45 runs of 5M steps) and the Q3 robustness sweep, then prints the tables
(`tools/tables.py`) and draws the figures (`tools/figures/`). `--dry-run` prints the schedule, and a list of parts
(`nominal ablation multiplier limit grid q3 cells`) runs a subset. Details in [docs/REPRODUCE.md](docs/REPRODUCE.md).

| Paper part | Models or conditions |
|---|---|
| Nominal results | WS-PPO, DivC-PPO, PPO, PPO-Lag |
| Ablation | without RNM, without per-axis cost (`Q2=scalar`), without RNM and safety, three multipliers |
| Multiplier update rule | clipped SGD (WS-PPO) and Adam as in SafePO (`Q2=adam`) |
| Cost limit | d = 0.01, 0.1, 1.0 (`Q2=lagd0p01`, `Q2=lagd1`) |
| RNM grid resolution | 1x1, 2x2, 2x4, 3x4, 6x8 (`GRID=...`) |
| Robustness | side and rear posts, front-post shift, depth noise, blinded RNM points (`experiments/q3_robustness/`) |

The RNM grid is `REGION_GRID` in `config/perception.py` (default `2x2`). Evaluation restores the grid of each
checkpoint from its `params/agent.yaml`. The validator is deterministic in the policy, but GPU physics makes contact
outcomes differ by a few episodes between repeated runs of the same checkpoint, so compare models over seeds.

## Tests

`tests/run_cpu.sh` runs every check that needs no GPU: presets, checkpoint contract, PPO-Lag and per-axis cost math, RNM
grid, and the self-checks of the experiment wrappers. Three checks need Isaac Sim and a GPU:
`tests/check_episode_boundaries.py`, `tests/check_pointcloud_obs.py` and `tests/check_random_posts.py`
(`isaaclab.sh -p <check> --headless --enable_cameras`).

## Layout

| Path | Contents |
|---|---|
| `config/` | every tunable: training, PPO, reward weights, perception and RNM, task, model presets |
| `rl_env/` | Isaac Lab environment, rewards and responsible axis, RNM, YOLO perception, Cartesian IK, DivC-PPO and PPO-Lag |
| `training/`, `train_ur10e.py` | model setup, callbacks, run artifacts |
| `evaluation/`, `validate_inference.py`, `play.py` | checkpoint replay, deterministic validator, videos |
| `experiments/` | launchers and the wrappers of the mechanism controls and Q3, which change no main code |
| `tools/` | reproduction schedule, tables, paper figures, Docker launcher, gripper mask builder |
| `tests/` | CPU and Isaac checks |

## License

MIT, see [LICENSE](LICENSE).
