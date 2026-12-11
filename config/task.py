from __future__ import annotations

"""Tunable task definition: object geometry, GT target, tolerances, scripted grasp.

TUNABLE — edit values here. These describe WHAT the task is (object size, where
the target sits, success bands, the play-only scripted grasp/lift). The robot
wiring (joint name lists, prim paths) stays in the scene config; the control/
reward IMPLEMENTATIONS that consume these numbers are fixed library code.
"""

from rl_env.project_config import ASSETS_ROOT as _ASSETS

from .env_flags import env_float, env_str

# ── Object: orange cylinder, diameter 1.5 cm, height 10 cm, mass 100 g. ──
OBJECT_CYL_RADIUS_M = 0.0075   # 1.5 cm diameter -> 0.75 cm radius
OBJECT_CYL_MASS_KG = 0.10      # 100 gram
# Object HEIGHT + FLOOR-Z are env-overridable (ablation-9 object-generalization sweep): the driver
# sets OBJECT_CYL_HEIGHT_M per object so BOTH the reset placement (root = floor_z + 0.5*height → base
# on the ground) AND the GT target top (_gt_object_top_z_w = root_z + 0.5*height) track the object's
# own top. CYLINDER_FLOOR_Z_M seats the base on the floor when a USD's origin is not centered (floor_z
# = -0.5*height for base-origin). The current ablation-9 primitive shapes (cube/hexprism/plusprism) are
# authored centre-origin with a uniform 0.10m height, so they reuse the cylinder values (0.10/0.0).
# Unset → the current cylinder values, so variants 1-8 are UNCHANGED.
OBJECT_CYL_HEIGHT_M = env_float("OBJECT_CYL_HEIGHT_M", 0.10)     # 10 cm (cylinder default)
# Stage 2: the object stands on obs1's centre fixture, whose top is 52.5 mm above the floor.
CYLINDER_FLOOR_Z_M = env_float("CYLINDER_FLOOR_Z_M", 0.0525)
OBJECT_FLOOR_CLEARANCE_M = 0.002  # avoid initial floor penetration/contact jitter

# ── Env-overridable object USD (Level-2 YOLO dataset + per-object generalization) ──
# Unset/empty (default) → the primitive orange CylinderCfg above (variants 1-8 UNCHANGED).
# When set to a USD path (e.g. assets/usd/object_gen/cube.usd) the scene spawns THAT rigid
# object instead, so the wrist camera renders that object (ablation-9 primitives cube/hexprism/plusprism)
# for the in-scene YOLO dataset generator and for per-object RL deploy. The placement event moves the
# object's root pose each reset regardless of shape, so no other wiring changes.
OBJECT_USD = env_str("OBJECT_USD", "")
OBJECT_USD_SCALE = env_float("OBJECT_USD_SCALE", 1.0)  # uniform scale for the referenced USD

# ── Static obstacles (Stage 2): each reset places one at the object's XY with its mesh base on the
# floor, alternating per env every episode; the others are parked below the floor. obs1-5 share the
# enclosure, open face (local +x) and 52.5 mm centre fixture; only the clutter inside differs.
# 2026-11-04 (user): obs3 moved to training. With only 2 training shapes the region-feature policies learned the
# wall distance as the stop cue and missed by 1-4 cm on unseen obstacles (docs/VALIDATION.md).
OBSTACLE_TRAIN_USDS = tuple(f"{_ASSETS}/usd/obstacle/obs{i}.usd" for i in (1, 2, 3))
# Deterministic inference (validate_inference.py) uses obstacles unseen in training; play uses the train set.
OBSTACLE_EVAL_USDS = tuple(f"{_ASSETS}/usd/obstacle/obs{i}.usd" for i in (4, 5))
OBSTACLE_ORIGIN_TO_BASE_M = 0.0323617  # obs1-5 mesh base sits this far above the USD origin
# Robot-obstacle collision counter (all 16 robot links incl. gripper vs the active obstacle):
# a control step is "in contact" when any filtered contact force exceeds this; a hit is a new contact.
OBSTACLE_CONTACT_FORCE_THRESHOLD_N = 1.0
# Per-axis blame of a contact (rl_env/rewards/obstacle_blame.py, docs/REWARD_DESIGN.md). Enclosure shared
# by obs1-5 in obstacle-local metres, measured 2026-10-18 from the obs1.usd mesh (.cache/probe_obstacle_planes.py):
# open face at local +x (world -y, the robot enters along world +y), 10 cm front lip, sill top 0.182.
OBSTACLE_ENCLOSURE_LOCAL_M = {
    "front_x": 0.375,          # outer front face (open side)
    "lip_inner_x": 0.275,      # inner face of the front lip/sill; past it = inside the cavity
    "back_x": -0.275,          # inner back wall
    "opening_half_y": 0.60,    # opening in the front face, local y
    "opening_z": (0.182, 1.382),  # sill top .. top lip
    "cavity_half_y": 0.65,     # inner side walls
    "floor_z": 0.037,          # inner floor
    "ceiling_z": 1.507,        # inner ceiling
}
# Gripper collider AABB (robotiq base, fingers open, wrist_3) relative to the EE point (robotiq_base_link), world
# axes, measured at reset (.cache/probe_gripper_envelope.py). Fingertips are 0.213 m below the EE point.
# shortcut: assumes the EE orientation stays at its held reset orientation; rotate by the EE quat if it ever turns.
GRIPPER_ENVELOPE_EE_W_M = ((-0.106, -0.046, -0.213), (0.106, 0.052, 0.049))

# Random posts (docs/PRD_RANDOM_POSTS.md): 0-POST_COUNT gray square posts per episode around the target, in training
# and inference. Post k sits in zone k: front, front, left side, right side, back. Offsets are from the target XY
# (world x across the opening, world y = approach direction). Side/back posts and the far edge of front posts keep
# POST_CLEARANCE_M from the open-gripper AABB above the target, so descending straight onto the target always works.
POST_COUNT = 5
POST_SIZE_M = 0.04
POST_MAX_HEIGHT_M = 0.45           # spawned height; a shorter post sinks below the cavity floor
POST_HEIGHT_RANGE_M = (0.10, 0.30)  # side and back posts: passable above at the EE ~0.55 m travel height
# Front posts block that travel height (fingertips ~0.34 m), and higher the arm touches the box (P3, 2026-11-04: with
# 10-30 cm front posts a blind policy hit a post in only 3.1 % of episodes). The way around stays open: no front post
# reaches POST_DETOUR_DX_M sideways, so the gripper can pass beside them, then over the side posts onto the target.
# The height window is narrow: a 0.38 m post is cleared or straddled by the open fingers except on a finger line.
POST_FRONT_HEIGHT_RANGE_M = (0.40, 0.45)
POST_DETOUR_DX_M = 0.30
POST_CLEARANCE_M = 0.03
POST_MIN_GAP_M = 0.07              # centre distance; only the two front zones overlap
# Front posts: just behind the box's front lip, beside the target line (on the finger lines). Measured with a 0.45 m
# post (.cache/sweep_arm_footprint.py, 2026-11-04): nearer the target (dy -0.10..-0.19) the arm touches it at the
# final pose, so the target would be unreachable; at dy -0.22..-0.245 the straight path hits it and the detour is free.
# Narrowed 2026-11-05 (tests/check_random_posts.py, 256 scenes per path): a 0.45 m post at dy -0.218/-0.220 touched
# forearm_link at the final pose (obs2, 2 scenes), and a lone post at |dx| 0.032-0.047 slipped between the open fingers
# so the straight path solved the scene (11 scenes), and one at 0.051 after the first narrowing: 0.055 keeps a margin.
POST_ZONE_LIMITS_M = {"front_abs_dx": (0.055, 0.09), "front_dy": (-0.245, -0.225), "side_max": 0.20,
                      "side_half_depth": 0.04, "back_half_width": 0.10, "back_max": 0.16}
POST_RGB = (0.6, 0.6, 0.6)         # gray like the obstacles: a red post was detected by YOLO as the target
# Top/bottom mode (docs/PRD_RANDOM_POSTS.md section 8): per episode either "bottom" (1-2 front floor posts: only the
# high path passes) or "top" (no front post, hanging top posts in front of the target: only the low path passes), never
# both. Side/back posts (0-3) in either mode. Without a front post the policy has no reason to go up; a blind policy
# fails one of the modes. Geometry from the oracle sweep .cache/sweep_top_posts.py (docs/VALIDATION.md 2026-11-05).
POST_TOP_MODE_PROB = 0.5
POST_FRONT_ACTIVE_RANGE = (1, 2)    # front posts in the bottom mode
TOP_POST_COUNT = 3
TOP_POST_ACTIVE_RANGE = (2, 3)      # hanging posts in the top mode
TOP_POST_LENGTH_M = 0.60
TOP_POST_BOTTOM_RANGE_M = (0.78, 0.80)  # bottom end above the cavity floor: under it the EE 0.543 m path passes
TOP_POST_ZONE_M = {"abs_dx": 0.09, "dy": (-0.30, -0.23)}  # centre offsets from the target

# ── GT target (GT reward) ──
# Target XY is cylinder XY; target Z is cylinder top + clearance. Cylinder root is its center.
GT_TARGET_CLEARANCE_ABOVE_CYLINDER_M = 0.185  # ground clearance
# Precision-picking band. Tightened 0.008 → 0.003 → 0.001 (XY) / 0.008 → 0.004 (Z) so
# success/stay/idle + the play-mode scripted-grasp trigger reward true ~1 mm centering
# (the goal), not just "graspable". This is safe ONLY because the steep fine XY exp term
# (EXP_FINE_X_SCALE_M/EXP_FINE_Y_SCALE_M=0.008 in config/rewards_weights.py) supplies gradient into sub-mm to reach this
# band. Exploration and training budget are tuned independently in config/training.py.
# Physical grasp still works far looser (Ø15mm cyl, 140mm gripper) — precision, not feasibility.
# Env-overridable (GT_SUCCESS_XY_TOL_M / GT_SUCCESS_Z_TOL_M): the ablation-8 action-scale sweep
# reverts the "stay area" to the pre-tuning 8mm/8mm band; unset → the sub-mm defaults below.
GT_SUCCESS_XY_TOL_M = env_float("GT_SUCCESS_XY_TOL_M", 0.001)
GT_SUCCESS_Z_TOL_M = env_float("GT_SUCCESS_Z_TOL_M", 0.001)

# ── Vision: YOLO detection-confidence threshold for the no-detection penalty ──
YOLO_CONFIDENCE_THRESHOLD_PENALTY = 0.40

# ── Scripted grasp/lift phase (PLAY only) after a stable stay ──
SCRIPTED_STAY_STEPS_REQUIRED = 20      # number of control steps to stay before the gripper closes
SCRIPTED_STAY_Z_TOL_M = GT_SUCCESS_Z_TOL_M  # play grip uses the same Z band as validation
SCRIPTED_GRIPPER_CLOSE_STEPS = 30      # play only: ramp close gripper (faster: was 80)
SCRIPTED_GRIPPER_HOLD_STEPS = 15       # play only: hold full close before the lift (faster: was 40)
SCRIPTED_LIFT_HEIGHT_M = 0.30          # object lifted 30 cm counts as success (higher: was 0.15)
SCRIPTED_LIFT_HOLD_STEPS = 20          # object must stay above the lift target for N steps
SCRIPTED_LIFT_SUCCESS_TOL_M = 0.02     # object lift success tolerance
SCRIPTED_LIFT_EXTRA_HEIGHT_M = 0.20    # extra lift headroom so the EE does not stop before the object rises
SCRIPTED_LIFT_SPEED_M_S = 0.10         # IK lift speed (faster so the 30cm lift finishes before timeout)
SCRIPTED_IK_MAX_JOINT_STEP_RAD = 0.025 # clamp the joint delta per control step during the IK lift (raised so 0.10 m/s lift isn't throttled)
# 2F-140 finger_joint full close = 45° = 0.7854 rad (verified in Isaac Sim GUI; the
# joint angle there is degrees, IsaacLab joint_pos is radians). Commanding the max
# fully closes the fingers; with an object the fingers stop on it and the residual
# position error gives continuous grip force ("tight"). If you swap back to a 2F-85,
# set this to that gripper's max instead.
SCRIPTED_GRIPPER_CLOSE_TARGETS = {
    "finger_joint": 0.7854,
}

# ── Weld-on-grasp (play scripted demo) ──
# The 2F-140 USD finger linkage is a hard constraint that only makes TIP contact, so the
# object is kinematically ATTACHED to the EE at close (rigid relative transform) and follows
# it through the lift. Pure play-only; does not touch RL training.
SCRIPTED_WELD_ON_GRASP = True

# ── 2F-140 underactuated multi-joint close ──
# The 2F-140 is UNDERACTUATED: driving only finger_joint rotates the outer knuckle so the
# fingertip swings in, but the distal PAD (inner_finger_joint) must COUNTER-rotate (mimic
# ≈ -1) to stay parallel and WRAP the object. The play scripted close drives EVERY finger DOF
# it can find, mapping each by a name SUBSTRING → multiplier. Run play once and read the
# one-time "[SCRIPTED][joints]" dump to confirm the real joint names/signs in YOUR USD, then
# tune. Set GRIPPER_DRIVE_UNDERACTUATED=False to fall back to finger_joint-only (USD mimic).
GRIPPER_DRIVE_UNDERACTUATED = True
# Distal finger DOFs (everything except the driver finger_joint). Mimic-driven in the USD;
# the mimic isn't applied in sim so they are PASSIVE and need an explicit position drive.
GRIPPER_DISTAL_JOINTS_EXPR = [
    ".*outer_knuckle_joint",
    ".*outer_finger_joint",
    ".*inner_finger_joint",
    ".*inner_finger_pad_joint",
]
# Position-drive gains for the distal joints. The USD has a physical 4-bar linkage pinning
# these as a function of the knuckle; 200 proved the distal linkage is a HARD constraint
# (25× stiffness barely moved inner_finger). finger_joint USD stiff ≈ 57000 for reference.
GRIPPER_DRIVE_STIFFNESS = 200.0
GRIPPER_DRIVE_DAMPING = 20.0
GRIPPER_FULL_CLOSE_RAD = 0.7854   # finger_joint full close (45°); the driver magnitude
# Keys matched MOST-SPECIFIC-FIRST (longest substring wins), driver by exact name.
# Multiplier = closed angle / GRIPPER_FULL_CLOSE_RAD. If the wrap looks wrong, first flip the
# inner_finger sign (-1 ↔ +1). Set a value to 0.0 to HOLD flat; remove a key to leave passive.
GRIPPER_CLOSE_MIMIC = {
    "finger_joint": 1.0,       # driver (left outer knuckle) — exact-name match
    "outer_knuckle": 1.0,      # right outer knuckle: mirror, closes inward (limit [0,1.309] ⇒ +)
    "inner_finger_pad": 0.0,   # PAD face: hold flat (do NOT tilt to the ±45° limit)
    "inner_finger": 1.0,       # parallelogram inner bar: TRACK the knuckle (+1) so the pad
                               #   (coupler) stays parallel. Flip to -1 if the pad splays OPEN.
    "outer_finger": 0.0,       # passive coupling link: hold at nominal to stop flopping
}

# ── Approach axis for crane/EE orientation checks (0=X,1=Y,2=Z). ──
APPROACH_AXIS = 2
CRANE_TARGET_AXIS_W = (0.0, 0.0, -1.0)

# ── Object anchor (Stage 2): fixed XY in the env frame, independent of the robot start pose. ──
# Aligned in world X with the Stage 1/2 EE pose (-0.1742 m; formerly -0.2242 m with the -5 cm X offset);
# Y stays at 0.7418 m (+5 cm from Stage 1 EE). The offset ranges below apply around it.
OBJECT_ANCHOR_XY_M = (-0.1742, 0.7418)

# Arm joints (shoulder_pan..wrist_3) with the wrist camera above the object: the Stage 1 start pose.
# The Stage 2 start is outside obs1 and cannot see the object, so the training camera probe and
# the episode-boundary regression move the arm here to verify the camera + detector.
CAMERA_PROBE_ARM_JOINT_POS = (0.0, -1.57, 1.57, -1.57, -1.57, 0.0)

# ── Reset randomization: object xyz offset ranges (metres). ──
CARTESIAN_OBJECT_OFFSET_X_RANGE_M = (-0.04, 0.04)
CARTESIAN_OBJECT_OFFSET_Y_RANGE_M = (-0.04, 0.04)
# Keep Z fixed by default so the cylinder stays on the floor; non-zero values are supported.
CARTESIAN_OBJECT_OFFSET_Z_RANGE_M = (0.0, 0.0)
