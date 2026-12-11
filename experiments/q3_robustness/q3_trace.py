"""Q3 trajectory recorder (validate_q3.py --trace DIR): per control step and env, the EE point, the target and the two
front posts, so the path over the front posts can be compared between conditions. Diagnostic only, nothing is changed.

One file per evaluation, <DIR>/<condition>/<run dir name>.npz, arrays [steps, envs, ...]:
  ee, target, front (2 posts, centre xyz; parked posts have z < -5), mode (0 bottom, 1 top), episode_step.
"""
from pathlib import Path

import numpy as np

state = {"rows": None, "ee_id": None}


def install():
    """Patch UR10eEpisodeEnv.step once per process; recording only while state["rows"] is a list."""
    import torch

    from rl_env.env.episode_env import UR10eEpisodeEnv
    from rl_env.env.runtime import EE_LINK_NAME

    original = UR10eEpisodeEnv.step

    def step(self, action):
        out = original(self, action)
        if state["rows"] is not None:
            scene = self.scene
            if state["ee_id"] is None:
                state["ee_id"] = scene["robot"].find_bodies(EE_LINK_NAME)[0][0]
            # After the step; an env that just reset shows its new episode here (episode_step 0).
            state["rows"].append(torch.cat([
                scene["robot"].data.body_pos_w[:, state["ee_id"]],
                scene["cylinder"].data.root_pos_w[:, :3],
                scene["post0"].data.root_pos_w, scene["post1"].data.root_pos_w,
                self._post_mode[:, None].float(), self.episode_length_buf[:, None].float()], 1).cpu())
        return out

    UR10eEpisodeEnv.step = step


def start():
    state["rows"] = []


def save(path):
    import torch

    rows, state["rows"] = torch.stack(state["rows"]).numpy(), None  # [steps, envs, 14]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ee=rows[..., 0:3], target=rows[..., 3:6], front=rows[..., 6:12].reshape(*rows.shape[:2], 2, 3),
                        mode=rows[..., 12].astype(np.int8), episode_step=rows[..., 13].astype(np.int32))
    print(f"[Q3] trace {rows.shape[0]} steps x {rows.shape[1]} envs -> {path}", flush=True)
