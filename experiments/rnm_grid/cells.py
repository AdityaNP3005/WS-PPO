"""Save env 0's RNM closeness per point (60 x 80 stride grid, before the region max) with its RGB frame.

For grid figures: any region split (3 x 4, 2 x 4, ...) is then the max over its block of these cells, the same rule
as rl_env/perception/pointcloud.py region_features_obs. Images only; the policy input is not changed.
"""
from pathlib import Path

import numpy as np

CALLS = range(10, 201, 10)  # keep_mask calls (about one per env step) inside env 0's first episode (210 steps)


def install(pointcloud, out_dir):
    import torch

    from config.perception import POINT_CLOUD_STRIDE, REGION_CLOSENESS_M, REGION_GRIPPER_REACH_M, REGION_IMAGE_ROWS_PX

    clean, state = pointcloud.keep_mask, {"calls": 0}

    def keep_mask(env, sensor_cfg, asset_cfg):
        out = clean(env, sensor_cfg, asset_cfg)
        state["calls"] += 1
        if state["calls"] in CALLS:
            _, pts_ee, keep = out
            side, rows = int(keep.shape[1] ** 0.5), REGION_IMAGE_ROWS_PX // POINT_CLOUD_STRIDE
            d = (pts_ee[0].norm(dim=-1).nan_to_num(nan=1e3, posinf=1e3) - REGION_GRIPPER_REACH_M).clamp(min=0)
            cells = (torch.exp(-d / REGION_CLOSENESS_M) * keep[0]).view(side, side)[:rows]  # as region_features_obs
            rgb = env.scene.sensors[sensor_cfg.name].data.output["rgb"][0, ..., :3]
            mode = getattr(env, "_post_mode", None)
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(out_dir) / f"call{state['calls']:03d}.npz", cells=cells.cpu().numpy(),
                                rgb=rgb.cpu().numpy(), post_mode=-1 if mode is None else int(mode[0]))
        return out

    pointcloud.keep_mask = keep_mask
