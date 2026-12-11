"""CPU checks: per-axis obstacle blame (rl_env/rewards/obstacle_blame.py) and its routing to the XYZ streams.

Run: isaaclab.sh -p tests/check_obstacle_blame.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from config.task import GRIPPER_ENVELOPE_EE_W_M
from rl_env.policy.axis_rewards import REQUIRED_REWARD_TERMS, decompose_step_reward
from rl_env.rewards.obstacle_blame import blame_with_fallback, local_blame, local_to_world_blame

# Obstacle root rotation measured at runtime (.cache/probe_gripper_envelope.py): local x -> world -y, local y -> world +x.
AXES_W = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # column i = local axis i in world
X, Y, Z = 0, 1, 2


def gripper_local_box(ee_local):
    """Gripper AABB in obstacle-local axes from the world-axis envelope (same rotation as AXES_W)."""
    lo_w, hi_w = (torch.tensor(v) for v in GRIPPER_ENVELOPE_EE_W_M)
    local = lambda v: AXES_W.T @ v
    a, b = local(lo_w), local(hi_w)
    ee = torch.tensor(ee_local)
    return (ee + torch.minimum(a, b))[None], (ee + torch.maximum(a, b))[None]


def world_blame(ee_local, contact=True, force_w=(0.0, 0.0, 0.0)):
    lo, hi = gripper_local_box(ee_local)
    blame_w = local_to_world_blame(local_blame(lo, hi), AXES_W[None])
    return blame_with_fallback(blame_w, torch.tensor([contact]), torch.tensor([force_w]))[0].tolist()


def expect(name, got, guilty):
    want = [axis in guilty for axis in (X, Y, Z)]
    assert got == want, f"{name}: got {got}, want {want}"
    print(f"[OK] {name:58s} guilty world axes {[a for a, g in zip('xyz', got) if g]}")


def main():
    # EE-local positions; the gripper reaches 0.213 m below the EE point, sill top 0.182, lip x in [0.275, 0.375].
    expect("Z too low, Y moves into the sill front -> Z only", world_blame((0.40, 0.0, 0.30), force_w=(0, 9, 0)), {Z})
    expect("lands on the sill top (z low, over the lip) -> Z", world_blame((0.32, 0.0, 0.35), force_w=(0, 0, 9)), {Z})
    expect("Y overshoots into the back wall -> Y", world_blame((-0.24, 0.0, 0.40), force_w=(0, 9, 0)), {Y})
    expect("X into the inner side wall -> X", world_blame((0.0, 0.56, 0.40), force_w=(9, 0, 0)), {X})
    expect("X beside the opening at the lip -> X", world_blame((0.40, 0.55, 0.45), force_w=(9, 0, 0)), {X})
    expect("Z low and beside the opening at the lip -> X and Z", world_blame((0.40, 0.55, 0.30)), {X, Z})
    expect("inside, gripper into the floor -> Z", world_blame((0.0, 0.3, 0.20), force_w=(0, 0, 9)), {Z})
    expect("clean corridor, contact by an arm link -> force axis", world_blame((0.40, 0.0, 0.45), force_w=(1, 7, 2)), {Y})
    expect("inside clutter (no wall violated) -> force axis", world_blame((0.0, 0.0, 0.80), force_w=(-6, 1, 2)), {X})
    expect("far in front, Z low, contact elsewhere -> force axis", world_blame((0.65, 0.0, 0.30), force_w=(0, 0, -5)), {Z})
    expect("oblique arm-link push (x 224 N, z 219 N) -> X and Z",
           world_blame((0.20, 0.454, 0.48), force_w=(224, -67, 219)), {X, Z})
    expect("no contact -> nobody", world_blame((0.40, 0.0, 0.30), contact=False), set())
    expect("at the GT target (0,0,0.370): no wall violated", world_blame((0.0, 0.0, 0.370), force_w=(0, 0, 1)), {Z})

    # Routing: axis attribution feeds only the guilty stream; shared copies to all (the ablation rule).
    base = sorted(REQUIRED_REWARD_TERMS | {"success_once"})
    for mode, terms, value, want in (
        ("axis", base + ["obstacle_contact_x", "obstacle_contact_y", "obstacle_contact_z"],
         {"obstacle_contact_y": -1.0}, [0.0, -1.0, 0.0]),
        ("axis", base + ["obstacle_contact_x", "obstacle_contact_y", "obstacle_contact_z"],
         {"obstacle_contact_x": -1.0, "obstacle_contact_z": -1.0}, [-1.0, 0.0, -1.0]),
        ("shared", base + ["obstacle_contact_penalty"], {"obstacle_contact_penalty": -1.0}, [-1.0, -1.0, -1.0]),
    ):
        step = torch.zeros(1, len(terms))
        for name, v in value.items():
            step[0, terms.index(name)] = v
        streams = decompose_step_reward(terms, step)[0].tolist()
        assert streams == want, (mode, value, streams)
        print(f"[OK] {mode:6s} {str(value):48s} streams xyz={streams} scalar={float(step.sum()):+.0f}")
    print("[RESULT] obstacle blame + routing checks passed")


if __name__ == "__main__":
    main()
