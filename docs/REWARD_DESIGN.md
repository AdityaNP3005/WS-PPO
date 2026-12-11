# Reward and collision cost

Weights live in `config/rewards_weights.py`, the term functions in `rl_env/rewards/`, and the wiring in
`rl_env/env/rewards_cfg.py`. Isaac Lab multiplies every term by weight x step_dt (1/30 s), so a weight of -30 is -1 per
control step. Rewards use the simulator error e = p_tool - p_target. No ground truth enters the observation.

## Terms

| Term | Stream | Weight | Notes |
|---|---|---|---|
| Progress | X / Y / Z | 5 | best-so-far \|e\| / scale, scale 15 cm |
| Absolute error | X / Y / Z | -10 | \|e\| / scale clamped at 1, scale 15 cm (X), 60 cm (Y, Z) |
| Exponential (coarse) | X / Y / Z | 15 | exp(-\|e\| / l), l = 15 cm (X), 70 cm (Y, Z) |
| Exponential (fine) | X / Y / Z | 40 | l = 0.8 cm (X, Y), 10 cm (Z). Fine Z pays only when the XY error norm is at most 5 cm |
| Idle | X / Y / Z | -5 | normalized action below 0.001 on that axis while the axis error is above 1 mm |
| Action rate | X / Y / Z | -1.5 | squared step change of the action |
| Obstacle contact | X / Y / Z | -30 | models without the collision cost only, paid by the responsible axes (below) |
| Success (once) | shared | 40 | first step inside the 1 mm box |
| Stay at target | shared | 30 | every step inside the box |
| Time penalty | shared | -0.3 | every step outside the box |
| Missing detection | shared | -5 | no YOLO detection or confidence below 0.4 |
| Joint deviation | shared | -20 | per joint commanded more than 1.8 rad from the start pose |

DivC-PPO and WS-PPO (per-axis advantage) build three reward streams, each the sum of its axis terms plus all shared
terms. PPO and PPO-Lag optimize the summed reward and weight the five shared terms 3x (`SHARED_TERM_SCALE`), so both
families optimize the same total shared-term weight.

## Obstacle contact and the collision cost

A contact step is a control step in which any robot link pushes on an obstacle with more than 1 N
(`rl_env/obstacle_contacts.py`). Contact never ends the episode.

- Models without the collision cost (PPO, DivC-PPO) pay -30 per contact step on the responsible axes.
- Models with the collision cost (`LAGRANGIAN=1`: PPO-Lag, WS-PPO) get no contact penalty. The contact steps form a
  cost with its own critic, and a Lagrange multiplier keeps the episode cost below the limit d = 0.1
  (`config/training.py` `LAG_DEFAULTS`, `rl_env/policy/ppo_lag.py`).
  - WS-PPO adds the cost to the axis streams of the responsible axes and updates one multiplier with a clipped step
    (SGD, step size 0.035, excess clipped to +-1, initial value 0.2).
  - PPO-Lag uses one scalar cost and the SafePO update (Adam on the unclipped excess of the 50-episode average cost,
    initial value 0.001).

## Responsible axis

`rl_env/rewards/obstacle_blame.py` decides which action axes caused a contact. The gripper box is the end-effector
point plus the measured collider box of fingers, gripper base and wrist (fingertips 0.213 m below the end-effector
point). In the obstacle frame:

| Gripper position | Responsible axis |
|---|---|
| At the front lip, not fully inside | Z if below the sill top or above the top lip, X if beyond the opening |
| Fully inside | Y if past the back wall, X if past a side wall, Z if below the floor or above the ceiling |
| No axis outside its corridor | every axis whose contact force component is at least 0.5 of the largest component |

Position decides the axis, not the contact normal. At the sill the force points along Y because the fingers hit its
front face, but the fault lies with Z, which descended before the gripper passed the lip.
