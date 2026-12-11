# Reproducing the paper

This guide reproduces the tables and the data figures of the WS-PPO paper with `tools/reproduce.sh`,
`tools/tables.py` and `tools/figures/`.

## 1. Environment setup

### Option A: local Isaac Lab installation

Install the Python dependencies into the Isaac Lab Python environment and put `isaaclab.sh` on `PATH`, or export
`ISAACLAB_SH=/path/to/IsaacLab/isaaclab.sh`:

```bash
isaaclab.sh -p -m pip install -r requirements.txt
```

### Option B: containerized Isaac Sim (`tools/docker_isaaclab.sh`)

If Isaac Sim 5.1.0 runs in Docker with an external Isaac Lab checkout and Python venv, point `ISAAC_HOST_ROOT` to the
directory that contains `storage/IsaacLab` and `storage/venv/lib/python3.11/site-packages`:

```bash
export ISAAC_HOST_ROOT=/path/to/isaac-deps
export ISAACLAB_SH=./tools/docker_isaaclab.sh
export GPU=0
```

The launcher starts a persistent container (`ws-ppo-runtime`) that mounts this repository at `/ws_ppo`, holds one lock
per GPU, and refuses to start when the GPU has less than 30 GB free (`ISAAC_GPU_NEED_MIB`). `ISAAC_HOST_ROOT` can also
be saved in a gitignored `.env.local` at the repository root.

## 2. Quick verification

CPU checks (no GPU, no simulation):

```bash
tests/run_cpu.sh
```

The full schedule without launching Isaac Sim:

```bash
tools/reproduce.sh --dry-run
```

A short end-to-end run (20k steps, 128 validator episodes) checks training, checkpoint metadata, the RNM grid restore
and the validator. It does not produce paper numbers:

```bash
MAX_STEPS=20000 EVAL_MIN_EPISODES=128 NAME=Smoke_ws-ppo_2x2 METHOD=ws-ppo experiments/train.sh 42
```

The Isaac checks need a GPU: `tests/check_episode_boundaries.py`, `tests/check_pointcloud_obs.py` and
`tests/check_random_posts.py` (`isaaclab.sh -p <check> --headless --enable_cameras`).

## 3. Full reproduction

```bash
tools/reproduce.sh                       # every part, one run after another on one GPU
tools/reproduce.sh nominal ablation      # or a subset: nominal ablation multiplier limit grid q3 cells
```

Each training run requests 5M environment steps over 128 environments, then the validator runs 256 deterministic
episodes on the unseen obstacle enclosures 4 and 5. The parts and their run names:

| Part | Run names (`<NAME>_seed42/44/46`) |
|---|---|
| `nominal` | `Q1_ws-ppo_2x2`, `Q1_divc-rnm_2x2`, `Q1_ppo-rnm_2x2`, `Q1_ppo-lag-rnm_2x2` |
| `ablation` | `Q1_divc-lag` (without RNM), `Q2d_ws-ppo_scalar_2x2` (without per-axis cost), `Q1_divc-ppo` (without RNM and safety), `Abl_three-multipliers_2x2` |
| `multiplier` | `Q2a_ws-ppo_adam_2x2` (Adam multiplier update as in SafePO) |
| `limit` | `Q2c_ws-ppo_limit1.0_2x2`, `Q2c_ws-ppo_limit0.01_2x2` |
| `grid` | `Grid_ws-ppo_1x1`, `Grid_ws-ppo_2x4`, `Grid_ws-ppo_3x4`, `Grid_ws-ppo_6x8` |
| `q3` | the three `Q1_ws-ppo_2x2` checkpoints under 17 conditions, results in `play_outputs/Q3_ws-ppo_robustness_2x2/` |
| `cells` | per-point nearness of one camera frame for the grid figure, in `play_outputs/rnm_cells/` (needs `grid`) |

Every training writes `logs/<NAME>_seed<seed>.log` and its run directory under `logs/sb3/Isaac-UR10e-WS-PPO-v0/`, and
the validator writes `play_outputs/<NAME>_seed<seed>/inference/inference_metrics.json`. A run whose log already exists
stops the script, so finished runs are never overwritten.

## 4. Tables and figures

```bash
python3 tools/tables.py                  # every paper table, mean +- sample standard deviation over the seeds
python3 tools/figures/make_fig_training.py
python3 tools/figures/make_fig_ablation.py
python3 tools/figures/make_fig_lambda.py
python3 tools/figures/make_fig_rnm_grids.py
```

The figure scripts read the training logs (`logs/<NAME>_seed<seed>.log`) and write PDF and PNG files to
`play_outputs/paper_figures/`.

## 5. Expected variation

The policy is evaluated deterministically, but GPU physics makes contact outcomes differ by a few episodes between
repeated validations of the same checkpoint (for WS-PPO seed 42, 1 to 3 obstacle hits in 256 episodes). Training
itself is not bit-reproducible across hardware. Compare models with the mean and the sample standard deviation over
the three seeds.
