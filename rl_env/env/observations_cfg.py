"""Action + observation wiring. Perception functions: rl_env/perception/obs_functions.py."""

import isaaclab.envs.mdp as mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from config import BBOX_TARGET_CENTER_PX, BBOX_TARGET_DEPTH_M, CARTESIAN_ACTION_DEFAULTS
from config.task import (
    APPROACH_AXIS,
    CRANE_TARGET_AXIS_W,
    CYLINDER_FLOOR_Z_M,
    GT_TARGET_CLEARANCE_ABOVE_CYLINDER_M,
    OBJECT_CYL_HEIGHT_M,
    OBJECT_FLOOR_CLEARANCE_M,
)
from rl_env.control import CartesianDeltaActionCfg
from rl_env.env.runtime import EE_LINK_NAME, JOINT_NAMES_EXPR
from rl_env.perception import obs_functions as perception_obs


@configclass
class CommandsCfg:
    """Target the robot must reach.

    The setpoint is now based on the GT target xyz from the camera.
    The 3D pose command is not used.
    """

    # The old (x,y,z) setpoint is no longer used. The command is left empty/idle.
    # Reward & obs now focus on the GT target xyz from the camera.


@configclass
class ActionsCfg:
    """Cartesian XYZ deltas converted to six-joint orientation-hold IK."""

    arm_action = CartesianDeltaActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES_EXPR,   # full 6-DOF IK: holds reset orientation while policy commands XYZ
        body_name=EE_LINK_NAME,
        position_scale_m=tuple(CARTESIAN_ACTION_DEFAULTS["position_scale_m"]),
        max_joint_speed_deg_s=float(CARTESIAN_ACTION_DEFAULTS["max_joint_speed_deg_s"]),
        ik_damping=float(CARTESIAN_ACTION_DEFAULTS["ik_damping"]),
        approach_axis=APPROACH_AXIS,
        target_axis_w=CRANE_TARGET_AXIS_W,
        orientation_weight=2.0,   # vestigial (full 6-DOF IK ignores it)
        orientation_gain=float(CARTESIAN_ACTION_DEFAULTS["orientation_gain"]),
        preserve_order=True,
        z_target_w=(
            CYLINDER_FLOOR_Z_M
            + OBJECT_CYL_HEIGHT_M
            + OBJECT_FLOOR_CLEARANCE_M
            + GT_TARGET_CLEARANCE_ABOVE_CYLINDER_M
        ),
    )


@configclass
class ObservationsCfg:
    """Deployable 12D visual/proprioceptive observation, shared by actor and critic."""

    @configclass
    class PolicyCfg(ObsGroup):
        # Current EE xyz in raw meters relative to the configured initial FK pose.
        ee_delta_pos_obs = ObsTerm(
            func=perception_obs.ee_delta_pos_obs,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=[EE_LINK_NAME])},
        )
        # YOLO detection obs: center_x, center_y, depth (normalized [0,1]).
        yolo_detection_obs = ObsTerm(
            func=perception_obs.yolo_detection_obs,
            params={"sensor_cfg": SceneEntityCfg("wrist_camera"), "include_depth": True},
        )
        # Signed YOLO error: detection - visual target.
        yolo_detection_error_obs = ObsTerm(
            func=perception_obs.yolo_detection_error_obs,
            params={
                "sensor_cfg": SceneEntityCfg("wrist_camera"),
                "target_center_px": BBOX_TARGET_CENTER_PX,
                "target_depth_m": BBOX_TARGET_DEPTH_M,
                "include_depth": True,
            },
        )
        actions = ObsTerm(func=mdp.last_action)
        # Arms 3/4 only (POINT_CLOUD=1, set by UR10eEnvCfg): 3 x 4 wrist-image region closeness (image rows above the gripper) after the 12D vector.
        # No type annotation: configclass puts annotated fields before the others, which would make this term first.
        region_features = None

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


REGION_FEATURES_TERM = ObsTerm(
    func="rl_env.perception.pointcloud:region_features_obs",  # string: imported only when the flag adds the term
    params={"sensor_cfg": SceneEntityCfg("wrist_camera"),
            "asset_cfg": SceneEntityCfg("robot", body_names=[EE_LINK_NAME])},
)
