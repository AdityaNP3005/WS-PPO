"""Scene debug cameras (wide + close) on env 0: training-start probe images, play videos and
tools/scene_snapshot. Views come from config.perception.SCENE_CAMERA_VIEWS.

Debug output only: the policy observes the wrist camera, never these cameras.
"""

import time

import numpy as np
import torch

from config.perception import SCENE_CAMERA_RESOLUTION, SCENE_CAMERA_VIEWS


def create_scene_cameras(scene_env) -> dict:
    """Create one Isaac camera per configured view; call after reset so the object is placed."""
    import omni.kit.app
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.camera", True)
    import isaaclab.sim as sim_utils
    from isaacsim.sensors.camera import Camera
    from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix

    anchors = {
        "env": scene_env.scene.env_origins[0],
        "object": scene_env.scene["cylinder"].data.root_pos_w[0],
    }
    cameras = {}
    for name, (anchor, eye, look) in SCENE_CAMERA_VIEWS.items():
        base = anchors[anchor].detach().cpu().float()
        eye_w = (base + torch.tensor(eye)).unsqueeze(0)
        look_w = (base + torch.tensor(look)).unsqueeze(0)
        quat = quat_from_matrix(create_rotation_matrix_from_view(eye_w, look_w, up_axis="Z"))[0]
        prim_path = f"/World/scene_camera_{name}"
        sim_utils.create_prim(prim_path, "Camera", translation=tuple(eye_w[0].tolist()), orientation=tuple(quat.tolist()))
        camera = Camera(prim_path=prim_path, resolution=SCENE_CAMERA_RESOLUTION)
        camera.initialize()
        camera.add_rgb_to_frame()
        cameras[name] = camera
    return cameras


def _frame(camera):
    rgb = camera.get_rgba()
    if rgb is None or np.size(rgb) == 0 or rgb.ndim != 3 or rgb.max() <= 0:
        return None
    return np.ascontiguousarray(rgb[..., :3]).astype(np.uint8)


def read_scene_cameras(cameras: dict, simulation_app=None, timeout_sec: float = 0.0) -> dict:
    """name -> uint8 RGB frame or None; with simulation_app, render until frames arrive or timeout."""
    deadline = time.time() + timeout_sec
    frames = {name: _frame(camera) for name, camera in cameras.items()}
    while simulation_app is not None and any(f is None for f in frames.values()) and time.time() < deadline:
        simulation_app.update()
        frames = {name: frames[name] if frames[name] is not None else _frame(cameras[name]) for name in cameras}
        time.sleep(0.05)
    return frames


def destroy_scene_cameras(cameras: dict) -> None:
    for name, camera in cameras.items():
        try:
            camera.destroy()
        except Exception as e:
            print(f"[CAMERA] ⚠ scene camera {name} could not be released: {e}")
