from __future__ import annotations

"""Tunable reward weights and shaping scales.

`rl_env/env/rewards_cfg.py` wires each RewardsCfg term to these names; the shaping
math lives in `rl_env/rewards/`. Sign convention: positive = bonus, negative = penalty.
IsaacLab's RewardManager multiplies every term by weight * step_dt.
See docs/REWARD_DESIGN.md for why each shaping term exists.
"""

from .env_flags import env_bool, env_float, env_str
from .policy import CREDIT_DEFAULTS

# ── Per-axis distance shaping (terms penalty_*, abs_*, exp_*_coarse, exp_*) ──────
W_PROGRESS_X = 5.0
W_PROGRESS_Y = 5.0
W_PROGRESS_Z = 5.0  # Stage 2: equal to X/Y (was 20: the policy descended first and stalled at the obstacle sill)
W_ABS_X = -10.0
W_ABS_Y = -10.0
W_ABS_Z = -10.0
W_EXP_COARSE_X = 15.0
W_EXP_COARSE_Y = 15.0
W_EXP_COARSE_Z = 15.0  # Stage 2: equal to X/Y (was 60)
W_EXP_FINE_X = 40.0
W_EXP_FINE_Y = 40.0
W_EXP_FINE_Z = 40.0  # Stage 2: equal to X/Y (was 80)

# Per-axis scales (m). Stage 2 start errors: x <= ~9 cm, y 0.46-0.54 m, z ~0.34 m descent.
# Y uses the Z scales (start pose moved so the Y approach matches the Z descent); fine Y stays XY's 0.008.
# Progress: best-so-far |e| / scale, linear, so the scale only sets the pull per cm (0.33 at 0.15).
PROGRESS_X_SCALE_M = 0.15
PROGRESS_Y_SCALE_M = 0.15  # a wider scale would only weaken the strongest far-field pull
PROGRESS_Z_SCALE_M = 0.15
# Abs: |e| / scale clamped at 1, so the scale must cover the start error to keep a gradient.
ABS_X_SCALE_M = 0.15
ABS_Y_SCALE_M = 0.6
ABS_Z_SCALE_M = 0.6  # 0.15 pinned abs_z at its floor over the descent

# Exponential exp(-|e| / scale). Coarse pulls from the far field; fine owns the last ~3 cm.
EXP_COARSE_X_SCALE_M = 0.15
EXP_COARSE_Y_SCALE_M = 0.70
EXP_COARSE_Z_SCALE_M = 0.70  # reaches the full reset→target descent
# 0.008 is the proven sub-mm value (run 2026-07-02_18-50-28: E_xy 0.494 mm, SR 1.0).
# DO-NOT-REPEAT: 0.005 (2026-07-03) regressed to E_xy 5.30 mm, SR 0.645 (mid-range starved).
# Env var keeps its historical name for the ablation-8 sweep (which sets 0.05); it sets X and Y.
EXP_FINE_X_SCALE_M = env_float("GT_FINE_EXP_XY_SCALE_M", 0.008)
EXP_FINE_Y_SCALE_M = EXP_FINE_X_SCALE_M  # same 1 mm success band on both axes
EXP_FINE_Z_SCALE_M = 0.10
# Fine Z pays only within this XY error norm: ungated it paid up to 1.33/step for reaching target height 30-40 cm
# early, so the policy descended first and hit the sill (sill trap, _arsip/tools/probe_sill_rewards.py, 2026-11-03).
EXP_FINE_Z_XY_GATE_M = 0.05

# ── Target band, idle and safety ──────────────────────────────────────────────
# DivC-PPO/WS-PPO copy the shared terms into all three axis streams, so scalar-advantage methods
# (PPO, PPO-Lag) weight them 3x to optimize the same total shared-term weight.
SHARED_TERM_SCALE = 1.0 if CREDIT_DEFAULTS["decomposed_advantage"] else 3.0
W_SUCCESS_ONCE = 40.0 * SHARED_TERM_SCALE
W_STAY = 30.0 * SHARED_TERM_SCALE
W_ALIVE = -0.3 * SHARED_TERM_SCALE  # light time pressure
W_IDLE = -5.0
IDLE_ACTION_THRESHOLD = 0.001  # |action| below this counts as idle
W_NO_DET = -5.0 * SHARED_TERM_SCALE  # -10 was too aggressive during early exploration
W_ACTION_RATE = -1.5
W_JOINT_CLAMP = -20.0 * SHARED_TERM_SCALE
# Stage 2: every control step with any robot link pushing on the obstacle (> 1 N, the counter's test).
# RewardManager multiplies by dt=1/30, so -30 is -1 per contact step; same weight in every arm.
# Arms 5-8 (LAGRANGIAN=1): contact is the PPO-Lag cost, so it must not also be a reward penalty.
W_OBSTACLE_CONTACT = 0.0 if env_bool("LAGRANGIAN", False) else -30.0  # was -15 (-0.5/step; max ~18% of episode reward)
# Who pays W_OBSTACLE_CONTACT (docs/REWARD_DESIGN.md "per-axis blame"):
#   axis   - terms obstacle_contact_x/y/z: each guilty axis gets the full weight (default since 2026-10-18)
#   shared - term obstacle_contact_penalty copied to every axis stream (the 2026-10-16 rule, kept for ablation)
OBSTACLE_PENALTY_ATTRIBUTION = env_str("OBSTACLE_PENALTY_ATTRIBUTION", "axis").lower()
if OBSTACLE_PENALTY_ATTRIBUTION not in ("axis", "shared"):
    raise ValueError(f"OBSTACLE_PENALTY_ATTRIBUTION={OBSTACLE_PENALTY_ATTRIBUTION!r} (axis|shared)")
JOINT_MAX_DEVIATION_RAD = 1.8
