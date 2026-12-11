"""Scene: per-env robot (patched USD), dome light, target object and wrist camera."""

import isaaclab.sim as sim_utils
from isaaclab.sim import schemas
from isaaclab.sim.utils import clone
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg
from isaaclab.utils import configclass

from config import CAMERA_HEIGHT, CAMERA_PRIM_PATH, CAMERA_WIDTH
from config.task import (
    GRIPPER_DISTAL_JOINTS_EXPR,
    GRIPPER_DRIVE_DAMPING,
    GRIPPER_DRIVE_STIFFNESS,
    OBJECT_CYL_HEIGHT_M,
    OBJECT_CYL_MASS_KG,
    OBJECT_CYL_RADIUS_M,
    OBJECT_USD,
    OBJECT_USD_SCALE,
)
from rl_env.env.runtime import GRIPPER_JOINT_NAMES_EXPR, JOINT_NAMES_EXPR, ROBOT_PRIM_PATH
from rl_env.project_config import CUSTOM_SCENE_USD


def _make_object_spawn():
    """Object spawn for the per-env target.

    Default (OBJECT_USD unset) → the primitive orange cylinder.
    OBJECT_USD set → reference that USD (ablation-9 graspable primitive shapes cube/hexprism/plusprism,
    authored by tools/make_primitive_object.py) so the wrist camera renders that object for the
    in-scene YOLO dataset / per-object RL. Same kinematic+no-gravity props so the placement event
    fully controls its pose (no falling), identical to the cylinder.
    """
    if OBJECT_USD:
        return sim_utils.UsdFileCfg(
            usd_path=OBJECT_USD,
            scale=(OBJECT_USD_SCALE, OBJECT_USD_SCALE, OBJECT_USD_SCALE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                kinematic_enabled=True,
                max_depenetration_velocity=1.0,
            ),
            # Defensive: if a referenced USD ever ships an ArticulationRootAPI (Isaac factory/YCB
            # props did), it conflicts with spawning as a single RigidObject — disable it so the
            # object is a plain rigid body the placement event can pose. Our primitive USDs have none.
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=False),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=OBJECT_CYL_MASS_KG),
        )
    return sim_utils.CylinderCfg(
        radius=OBJECT_CYL_RADIUS_M,
        height=OBJECT_CYL_HEIGHT_M,
        axis="Z",
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(1.0, 0.11583012342453003, 0.0),  # orange
            roughness=0.35,
            metallic=0.0,
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,          # training: Z stays stable, no falling
            kinematic_enabled=True,        # training: position locked
            max_depenetration_velocity=1.0,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=OBJECT_CYL_MASS_KG),
    )


@clone
def _spawn_kinematic_usd(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn a USD without physics APIs (obs1) as a kinematic body with a triangle-mesh collider.

    obs1's mesh is instanced; instancing is switched off on this copy so CollisionAPI can be
    applied. Triangle meshes are valid colliders for kinematic (not dynamic) bodies.
    """
    from pxr import Usd, UsdPhysics

    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    schemas.define_rigid_body_properties(prim_path, cfg.rigid_props)
    for child in Usd.PrimRange(prim):
        if child.IsInstance():
            child.SetInstanceable(False)
    for child in Usd.PrimRange(prim):
        if child.GetTypeName() == "Mesh":
            UsdPhysics.CollisionAPI.Apply(child)
            UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr("none")
    # After the rigid body exists (cfg.activate_contact_sensors would run before it): feeds <name>_contact.
    schemas.activate_contact_sensors(prim_path)
    return prim


def _make_obstacle_cfg(usd_path: str, name: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.UsdFileCfg(
            func=_spawn_kinematic_usd,
            usd_path=usd_path,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
        ),
        # The open face is local +x; yaw -90 deg turns it to world -y, toward the robot base.
        # The reset event keeps this default orientation.
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0), rot=(0.70710678, 0.0, 0.0, -0.70710678)),
    )


# Every rigid body of the robot (UR10e arm + Robotiq 2F-140), relative to the robot prim.
_ROBOT_LINKS = [f"ur10e/{link}" for link in (
    "base_link", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
)] + [f"ur10e/ee_link/{side}_{part}" for part in ("outer_knuckle", "outer_finger", "inner_finger", "inner_knuckle")
      for side in ("left", "right")] + ["ur10e/ee_link/robotiq_base_link"]


def _make_obstacle_contact_cfg(name: str) -> ContactSensorCfg:
    # Isaac Lab filters contacts one-to-many only (one sensor body per env), so the sensor sits on
    # the single-body obstacle; PhysX needs one filter path per robot body. The target object is
    # not filtered, so touching it never counts.
    return ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        filter_prim_paths_expr=[f"{ROBOT_PRIM_PATH}/{link}" for link in _ROBOT_LINKS],
    )


def set_obstacles(env_cfg, usd_paths) -> None:
    """Make the scene's obstacle_<stem> entities (+ <name>_contact sensors) exactly usd_paths and hand
    them to the reset placement."""
    from pathlib import Path

    from isaaclab.managers import SceneEntityCfg

    for name in [key for key in vars(env_cfg.scene) if key.startswith("obstacle_")]:
        setattr(env_cfg.scene, name, None)
    names = [f"obstacle_{Path(usd).stem}" for usd in usd_paths]
    for usd, name in zip(usd_paths, names):
        setattr(env_cfg.scene, name, _make_obstacle_cfg(usd, name))
        setattr(env_cfg.scene, f"{name}_contact", _make_obstacle_contact_cfg(name))
    env_cfg.events.place_cylinder_under_gripper.params["obstacle_cfgs"] = [SceneEntityCfg(n) for n in names]


@configclass
class UR10eSceneCfg(InteractiveSceneCfg):
    """Scene config for the UR10e.

    The robot is spawned PER ENV by IsaacLab via UsdFileCfg (instanceable=True).
    train_ur10e.py builds a temp robot USD (ArticulationRoot fix + ee_link mass fix),
    then overrides robot.spawn.usd_path before gym.make().
    The environment (Cube, GroundPlane, etc.) is loaded separately as a sublayer.
    The original USD is NOT modified at all.
    """

    # Robot is spawned per env (instanceable=True → many parallel envs possible).
    # usd_path = placeholder CUSTOM_SCENE_USD; overridden by train_ur10e.py to the temp robot USD.
    robot: ArticulationCfg = ArticulationCfg(
        prim_path=ROBOT_PRIM_PATH,  # "/World/envs/env_.*/ur10e"
        spawn=sim_utils.UsdFileCfg(
            usd_path=CUSTOM_SCENE_USD,  # ← PLACEHOLDER; overridden by train_ur10e.py
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            # Stage 2 start: EE at env (-0.174, 0.242, 0.677) = object anchor y - 0.5 m, 0.125 m in
            # front of obs1's open face, same gripper-down orientation as the Stage 1 pose
            # (0, -1.57, 1.57, -1.57, -1.57, 0). Solved by the Cartesian IK; object XY is OBJECT_ANCHOR_XY_M.
            joint_pos={
                "shoulder_pan_joint": 0.0001,
                "shoulder_lift_joint": -2.3342,
                "elbow_joint": 2.0321,
                "wrist_1_joint": -1.2679,
                "wrist_2_joint": -1.57,
                "wrist_3_joint": 0.0001,
                "finger_joint": 0.0,
            },
        ),
        actuators={
            # IsaacLab needs an ActuatorCfg to know how to send commands.
            # stiffness=None, damping=None → use the values from the USD DriveAPI (not overridden)
            # effort_limit_sim=None  → use the effort limit from the USD
            # This guarantees the USD values do not change during training.
            # IMPORTANT: even though the policy only controls 4 joints, the actuator must cover
            # all 6 arm joints so wrist_2/wrist_3 can still be held (setpoint-only).
            "arm": ImplicitActuatorCfg(
                joint_names_expr=JOINT_NAMES_EXPR,
                effort_limit_sim=None,
                stiffness=None,
                damping=None,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=GRIPPER_JOINT_NAMES_EXPR,
                effort_limit_sim=None,
                stiffness=None,
                damping=None,
            ),
            # 2F-140 distal finger DOFs (outer_knuckle / outer_finger / inner_finger /
            # inner_finger_pad). In the USD these are driven by a MIMIC constraint that is
            # NOT applied in sim → they are passive (no drive), so set_joint_position_target
            # was ignored and the pad never wrapped (pads met at the tip). Giving them an
            # explicit position drive makes the scripted close actually move them so the pad
            # faces stay parallel and grip the object. Held at open (0) during training.
            "gripper_distal": ImplicitActuatorCfg(
                joint_names_expr=GRIPPER_DISTAL_JOINTS_EXPR,
                effort_limit_sim=None,
                stiffness=GRIPPER_DRIVE_STIFFNESS,
                damping=GRIPPER_DRIVE_DAMPING,
            ),
        },
    )

    # Key light replacing Stage 1's side-angled DistantLight (removed in usd_utils.make_env_usd).
    # A DistantLight shines along its local -Z; +30 deg about X makes it travel +y and 60 deg
    # downward: from behind the robot straight into obs1's open face (world -y), not from the side.
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(intensity=3000.0, angle=1.0),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.96592583, 0.25881905, 0.0, 0.0)),
    )

    # Extra light (remove if your USD already has enough lighting)
    light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=2500.0),
    )

    # Object (per-env). Moved at reset by EventCfg.place_cylinder_under_gripper.
    # spawn = primitive orange cylinder by default, or the OBJECT_USD ref (cube/hexprism/plusprism).
    # Scene entity key stays "cylinder" so all obs/reward/placement code is unchanged.
    cylinder: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/object",
        spawn=_make_object_spawn(),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)),
    )

    # Wrist camera (RGB + depth). TiledCamera uses one tiled render product for all env cameras,
    # which is much lighter on RTX descriptor/ParameterBlock resources than one render product per env.
    wrist_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path=CAMERA_PRIM_PATH,
        spawn=None,
        data_types=["rgb", "distance_to_image_plane"],
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
    )




POST_NAMES = tuple(f"post{k}" for k in range(5))
TOP_POST_NAMES = tuple(f"post_top{k}" for k in range(3))  # hanging posts of the top mode; "post" prefix = post contacts


def add_posts(env_cfg) -> None:
    """post<k> floor and post_top<k> hanging kinematic gray boxes (+ <name>_contact) for the reset placement
    (docs/PRD_RANDOM_POSTS.md). post_cfgs = the 5 floor posts, then the top posts."""
    from isaaclab.managers import SceneEntityCfg

    from config.task import POST_COUNT, POST_MAX_HEIGHT_M, POST_RGB, POST_SIZE_M, TOP_POST_COUNT, TOP_POST_LENGTH_M

    assert len(POST_NAMES) == POST_COUNT and len(TOP_POST_NAMES) == TOP_POST_COUNT
    for name, length in [(n, POST_MAX_HEIGHT_M) for n in POST_NAMES] + [(n, TOP_POST_LENGTH_M) for n in TOP_POST_NAMES]:
        setattr(env_cfg.scene, name, RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/" + name,
            spawn=sim_utils.CuboidCfg(
                size=(POST_SIZE_M, POST_SIZE_M, length),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=POST_RGB),
                activate_contact_sensors=True,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)),
        ))
        setattr(env_cfg.scene, f"{name}_contact", _make_obstacle_contact_cfg(name))
    env_cfg.events.place_cylinder_under_gripper.params["post_cfgs"] = [
        SceneEntityCfg(n) for n in POST_NAMES + TOP_POST_NAMES]
