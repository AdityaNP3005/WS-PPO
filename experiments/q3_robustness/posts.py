"""Q3a: post layouts outside the training range (docs/PRD_Q3_ROBUSTNESS.md).

Q3a-1 "posts_t1..t4": more side/back posts, each exactly `clearance` from the open-gripper box above the target.
Q3a-2 "front_dx10/11/12": the front posts moved sideways to |dx| = 10 / 11 / 12 cm (training 5.5-9 cm).
Q3a-3 "front_n2/3/4": bottom mode always has 2 front posts (one per side, training positions), plus 0 / 1 / 2 more
on the same row, 7-8 cm further out than the post on their side. The posts already drawn are not moved.
Q3a-2 and Q3a-3 above are kept as records only (16 Nov: the policy passes over the front posts, so neither moved
them across its path). Their replacement "front_in1..3" / "front_out1..3": the drawn front posts moved 1 / 2 / 3 cm
along y, towards the target (in) or towards the robot and the box lip (out); training dy is -24.5..-22.5 cm.
Q3a-2 and Q3a-3 (and their reference "bottom_only") make all 256 episodes bottom mode (user, 15 Nov): the mode draw
keeps its random number, only its threshold POST_TOP_MODE_PROB is 0, so the scenes that were bottom stay the same and
the scenes that were top get the front posts the main code drew for them.

The main placement runs first, unchanged, so the global random stream (object, obstacle, mode, front and top
posts) is the one of the nominal run. Then only the posts of the condition are written again, with a generator of
their own. Levels above three side/back posts need the extra prims of add_extra_prims() in the scene.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # config/ for the self-check run directly

EXTRA = tuple(f"post_extra{k}" for k in range(4))  # side/back posts 4-7; "post" prefix = counted as post contacts
FLOOR_POSTS = 8  # the main code's list: 5 floor posts (front, front, left, right, back) + 3 top posts

# name -> side/back posts (left, right, back), clearance to the gripper box, minimum centre distance between posts.
T_LEVELS = {
    "posts_t1": dict(posts=(1, 1, 1), clearance=0.03, gap=0.07),
    "posts_t2": dict(posts=(2, 2, 1), clearance=0.02, gap=0.07),
    "posts_t3": dict(posts=(2, 2, 2), clearance=0.015, gap=0.07),  # added 15 Nov between the old T2 and T3
    "posts_t4": dict(posts=(2, 2, 3), clearance=0.01, gap=0.07),  # the old T3; the old T4 (9 posts, 0.5 cm) dropped
}
BOTTOM_LEVELS = {"bottom_only": dict(bottom_only=True)}  # reference for Q3a-2 and Q3a-3: nominal posts, all bottom mode
FRONT_LEVELS = {f"front_dx{cm}": dict(front_dx=cm / 100, bottom_only=True) for cm in (10, 11, 12)}  # still under a finger; 15 cm left the straight path open (15 Nov)
FRONT_N_LEVELS = {f"front_n{k}": dict(front_n=k, bottom_only=True) for k in (2, 3, 4)}
FRONT_DY_LEVELS = {f"front_{way}{cm}": dict(front_dy=sign * cm / 100, bottom_only=True)
                   for way, sign in (("in", 1), ("out", -1)) for cm in (1, 2, 3)}
state = {"level": None, "generator": None}


def more_front(dx, dy, height, active, count, generator):
    """[m, 2] front posts of bottom-mode scenes -> [m, 4] (slots: the two drawn posts, then up to two extras).

    A scene with one front post gets the second one on the other side at a training position; the drawn posts are
    kept as they are. Extras (count - 2 of them) sit on the same row, 7-8 cm further out than the post on their
    side: count 3 picks the side at random, count 4 takes both.
    """
    import torch

    from config.task import POST_FRONT_HEIGHT_RANGE_M, POST_ZONE_LIMITS_M

    m, device = dx.shape[0], dx.device
    u = lambda lo, hi: torch.rand(m, generator=generator, device=device) * (hi - lo) + lo
    assert bool(active.any(1).all()), "a bottom-mode scene without a front post"
    assert bool((~active.all(1) | (torch.sign(dx[:, 0]) != torch.sign(dx[:, 1]))).all()), "two drawn front posts on one side"
    dx, dy, height = dx.clone(), dy.clone(), height.clone()
    for k in (0, 1):  # fill the empty slot on the other side
        empty = ~active[:, k]
        side = -torch.sign(dx[:, 1 - k])
        dx[:, k] = torch.where(empty, side * u(*POST_ZONE_LIMITS_M["front_abs_dx"]), dx[:, k])
        dy[:, k] = torch.where(empty, u(*POST_ZONE_LIMITS_M["front_dy"]), dy[:, k])
        height[:, k] = torch.where(empty, u(*POST_FRONT_HEIGHT_RANGE_M), height[:, k])
    extend = torch.zeros(m, 2, dtype=torch.bool, device=device)  # extend[:, k]: an extra beside drawn slot k
    if count == 3:
        extend[torch.arange(m, device=device), (torch.rand(m, generator=generator, device=device) < 0.5).long()] = True
    elif count == 4:
        extend[:] = True
    ex_dx = dx + torch.sign(dx) * torch.stack([u(0.07, 0.08), u(0.07, 0.08)], 1)
    ex_dy = torch.stack([u(*POST_ZONE_LIMITS_M["front_dy"]) for _ in range(2)], 1)
    ex_h = torch.stack([u(*POST_FRONT_HEIGHT_RANGE_M) for _ in range(2)], 1)
    ones = torch.ones(m, 2, dtype=torch.bool, device=device)
    return torch.cat([dx, ex_dx], 1), torch.cat([dy, ex_dy], 1), torch.cat([height, ex_h], 1), torch.cat([ones, extend], 1)


def layout(posts, clearance, n, generator, device="cpu"):
    """(dx, dy, height) [n, m] offsets from the target of m = sum(posts) side/back posts, order left, right, back.

    Side posts: x at `clearance` beside the gripper box, y inside the training zone. Back posts: y at `clearance`
    behind the box, x inside the training zone. Heights as in training.
    """
    import torch

    from config.task import GRIPPER_ENVELOPE_EE_W_M, POST_HEIGHT_RANGE_M, POST_SIZE_M, POST_ZONE_LIMITS_M

    (gx_lo, _, _), (gx_hi, gy_hi, _) = GRIPPER_ENVELOPE_EE_W_M
    half, zone = 0.5 * POST_SIZE_M, POST_ZONE_LIMITS_M
    u = lambda lo, hi, m=1: torch.rand(n, m, generator=generator, device=device) * (hi - lo) + lo
    left, right, back = posts
    dx, dy = [], []
    for count, x in ((left, gx_lo - half - clearance), (right, gx_hi + half + clearance)):
        dx.append(torch.full((n, count), x, device=device))
        dy.append(u(-zone["side_half_depth"], zone["side_half_depth"]) if count == 1
                  else torch.tensor([-0.035, 0.035], device=device).expand(n, 2))
    width = zone["back_half_width"]
    dx.append({1: lambda: u(-width, width),
               2: lambda: torch.tensor([-0.05, 0.05], device=device) + u(-0.01, 0.01),  # one shift for the row
               3: lambda: torch.tensor([-0.07, 0.0, 0.07], device=device) + u(-0.01, 0.01)}[back]())
    dy.append(torch.full((n, back), gy_hi + half + clearance, device=device))
    dx, dy = torch.cat(dx, 1), torch.cat(dy, 1)
    return dx, dy, u(*POST_HEIGHT_RANGE_M, dx.shape[1])


def install_placement(cylinder_placement):
    """Wrap cylinder_placement._place_posts once per process; conditions then only set state["level"]."""
    import torch

    from config.task import OBSTACLE_ENCLOSURE_LOCAL_M, POST_MAX_HEIGHT_M

    original, parked = cylinder_placement._place_posts, cylinder_placement._PARKED_Z_M

    def write(env, env_ids, cfg, pos):
        post = env.scene[cfg.name]
        quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).expand(len(env_ids), 4)
        post.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
        post.write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=env.device), env_ids=env_ids)

    def _place_posts(env, env_ids, post_cfgs, target_xy, obstacle_root_z):
        original(env, env_ids, post_cfgs[:FLOOR_POSTS], target_xy, obstacle_root_z)
        level, n = state["level"] or {}, len(env_ids)
        if "front_dx" in level or "front_dy" in level:  # height and activity as drawn; only |dx| or dy changes
            for cfg in post_cfgs[:2]:
                pos = env.scene[cfg.name].data.root_pos_w[env_ids].clone()
                if "front_dx" in level:
                    side = torch.where(pos[:, 0] < target_xy[:, 0], -1.0, 1.0)
                    pos[:, 0] = target_xy[:, 0] + side * level["front_dx"]
                pos[:, 1] += level.get("front_dy", 0.0)
                write(env, env_ids, cfg, pos)
        side_back = list(post_cfgs[2:5]) + list(post_cfgs[FLOOR_POSTS:])
        if "posts" in level:
            if state["generator"] is None:
                state["generator"] = torch.Generator(device=env.device).manual_seed(0)
            dx, dy, height = layout(level["posts"], level["clearance"], n, state["generator"], env.device)
            assert dx.shape[1] <= len(side_back), "this level needs the extra post prims (add_extra_prims)"
            floor = obstacle_root_z + OBSTACLE_ENCLOSURE_LOCAL_M["floor_z"]
            for j, cfg in enumerate(side_back):
                used = j < dx.shape[1]
                z = floor + height[:, j] - 0.5 * POST_MAX_HEIGHT_M if used else torch.full((n,), parked, device=env.device)
                k = j if used else 0
                write(env, env_ids, cfg, torch.stack([target_xy[:, 0] + dx[:, k], target_xy[:, 1] + dy[:, k], z], 1))
        else:  # extra prims stay below the floor outside the Q3a-1 levels
            for cfg in post_cfgs[FLOOR_POSTS:]:
                write(env, env_ids, cfg, torch.cat([target_xy, torch.full((n, 1), parked, device=env.device)], 1))
        if "front_n" in level:
            bottom = env._post_mode[env_ids] == 0
            ids = env_ids[bottom]
            if len(ids):
                if state["generator"] is None:
                    state["generator"] = torch.Generator(device=env.device).manual_seed(0)
                floor = obstacle_root_z + OBSTACLE_ENCLOSURE_LOCAL_M["floor_z"]
                front = torch.stack([env.scene[c.name].data.root_pos_w[ids] for c in post_cfgs[:2]], 1)  # [m, 2, 3]
                xy = target_xy[bottom]
                dx, dy, height, active = more_front(front[..., 0] - xy[:, None, 0], front[..., 1] - xy[:, None, 1],
                                                    front[..., 2] - floor + 0.5 * POST_MAX_HEIGHT_M, front[..., 2] > -5.0,
                                                    level["front_n"], state["generator"])
                for j, cfg in enumerate(list(post_cfgs[:2]) + list(post_cfgs[FLOOR_POSTS:FLOOR_POSTS + 2])):
                    z = torch.where(active[:, j], floor + height[:, j] - 0.5 * POST_MAX_HEIGHT_M, torch.full_like(dx[:, j], parked))
                    write(env, ids, cfg, torch.stack([xy[:, 0] + dx[:, j], xy[:, 1] + dy[:, j], z], 1))

    cylinder_placement._place_posts = _place_posts


def add_extra_prims(assembly, scene_cfg):
    """Wrap assembly.add_posts: four more floor-post prims with contact sensors, appended to post_cfgs."""
    import copy

    original = assembly.add_posts

    def add_posts(env_cfg):
        from isaaclab.managers import SceneEntityCfg

        original(env_cfg)
        for name in EXTRA:
            prim = copy.deepcopy(env_cfg.scene.post4)
            prim.prim_path = "{ENV_REGEX_NS}/" + name
            setattr(env_cfg.scene, name, prim)
            setattr(env_cfg.scene, f"{name}_contact", scene_cfg._make_obstacle_contact_cfg(name))
        env_cfg.events.place_cylinder_under_gripper.params["post_cfgs"] += [SceneEntityCfg(n) for n in EXTRA]

    assembly.add_posts = add_posts


def prepare(extra_prims):
    """Call once after Isaac starts and before the env is built."""
    import rl_env.control.cylinder_placement as cylinder_placement

    if extra_prims:
        import rl_env.env.assembly as assembly
        import rl_env.env.scene_cfg as scene_cfg
        add_extra_prims(assembly, scene_cfg)
    install_placement(cylinder_placement)


def conditions():
    """{name: apply() -> undo} for validate_q3.CONDITIONS; prepare() must have run in this process."""
    def make(level):
        def apply():
            # Imported here, not at load: importing config freezes the run defaults from sys.argv (validate_q3 sets it later).
            import config.task as task  # _place_posts imports POST_TOP_MODE_PROB from it at every call

            state.update(level=level, generator=None)
            prob = task.POST_TOP_MODE_PROB
            if level.get("bottom_only"):
                task.POST_TOP_MODE_PROB = 0.0
            return lambda: (state.update(level=None, generator=None), setattr(task, "POST_TOP_MODE_PROB", prob))
        return apply
    return {name: make(level) for name, level in {**BOTTOM_LEVELS, **T_LEVELS, **FRONT_LEVELS, **FRONT_N_LEVELS, **FRONT_DY_LEVELS}.items()}


def self_check():
    import torch

    from config.task import GRIPPER_ENVELOPE_EE_W_M, POST_HEIGHT_RANGE_M, POST_SIZE_M, POST_ZONE_LIMITS_M

    (gx_lo, gy_lo, _), (gx_hi, gy_hi, _) = GRIPPER_ENVELOPE_EE_W_M
    half, zone, n, eps = 0.5 * POST_SIZE_M, POST_ZONE_LIMITS_M, 2000, 1e-6
    torch.manual_seed(3)
    expected_next = torch.rand(2)
    torch.manual_seed(3)
    for name, level in T_LEVELS.items():
        left, right, back = level["posts"]
        c = level["clearance"]
        dx, dy, height = layout(level["posts"], c, n, torch.Generator().manual_seed(0))
        assert dx.shape == dy.shape == height.shape == (n, left + right + back), name
        sides, backs = slice(0, left + right), slice(left + right, None)
        # Distance from the post edge to the gripper box is exactly the level's clearance.
        assert (((dx[:, :left] + half) - gx_lo).abs() - c).abs().max() < 1e-4, name
        assert (((dx[:, left:left + right] - half) - gx_hi) - c).abs().max() < 1e-4, name
        assert (((dy[:, backs] - half) - gy_hi) - c).abs().max() < 1e-4, name
        # Inside the training zones along the free axis; heights as in training.
        assert dy[:, sides].abs().max() <= zone["side_half_depth"] + eps and dx[:, backs].abs().max() <= zone["back_half_width"] + eps
        assert height.min() >= POST_HEIGHT_RANGE_M[0] and height.max() <= POST_HEIGHT_RANGE_M[1]
        # No post enters the gripper box, no two posts overlap, centres at least `gap` apart.
        in_box = (dx + half > gx_lo + eps) & (dx - half < gx_hi - eps) & (dy + half > gy_lo + eps) & (dy - half < gy_hi - eps)
        assert not in_box.any(), name
        ddx, ddy = (dx[:, :, None] - dx[:, None]).abs(), (dy[:, :, None] - dy[:, None]).abs()
        other = ~torch.eye(dx.shape[1], dtype=torch.bool)
        assert not ((ddx < 2 * half - eps) & (ddy < 2 * half - eps) & other).any(), f"{name}: posts overlap"
        gap = torch.hypot(ddx, ddy)[:, other].min()
        assert gap >= level["gap"] - 1e-4, f"{name}: centre gap {gap:.4f} < {level['gap']}"
        print(f"  {name}: {left + right + back} posts, clearance {c * 100:g} cm, smallest centre gap {gap * 100:.1f} cm")
    assert torch.equal(torch.rand(2), expected_next), "the layout must not consume the global RNG"
    assert sorted(conditions()) == sorted([*BOTTOM_LEVELS, *T_LEVELS, *FRONT_LEVELS, *FRONT_N_LEVELS, *FRONT_DY_LEVELS])
    # Q3a-3: drawn front posts kept, both sides filled, extras 7-8 cm further out on the same row, gaps >= 7 cm.
    from config.task import POST_DETOUR_DX_M, POST_FRONT_HEIGHT_RANGE_M
    g = torch.Generator().manual_seed(1)
    m = 4000
    dx0 = torch.sign(torch.rand(m, generator=g) - 0.5)[:, None] * torch.tensor([1.0, -1.0]) * (torch.rand(m, 2, generator=g) * 0.035 + 0.055)
    dy0 = -0.245 + torch.rand(m, 2, generator=g) * 0.02
    h0 = 0.40 + torch.rand(m, 2, generator=g) * 0.05
    act0 = torch.stack([torch.ones(m, dtype=torch.bool), torch.rand(m, generator=g) < 0.5], 1)
    act0 = torch.where((torch.rand(m, generator=g) < 0.3)[:, None], act0.flip(1), act0)  # either slot may be the empty one
    (gx_lo, _, _), (gx_hi, _, _) = GRIPPER_ENVELOPE_EE_W_M
    for count in (2, 3, 4):
        dx, dy, h, act = more_front(dx0, dy0, h0, act0, count, torch.Generator().manual_seed(0))
        assert (act.sum(1) == count).all(), count
        assert torch.equal(dx[:, :2][act0], dx0[act0]) and torch.equal(dy[:, :2][act0], dy0[act0]) and torch.equal(h[:, :2][act0], h0[act0])
        assert (torch.sign(dx[:, 0]) != torch.sign(dx[:, 1])).all() and (dx[:, :2].abs() >= 0.055 - eps).all() and (dx[:, :2].abs() <= 0.09 + eps).all()
        sel = act[:, 2:]
        out = dx[:, 2:].abs() - dx[:, :2].abs()
        assert ((out[sel] >= 0.07 - eps) & (out[sel] <= 0.08 + eps)).all() and (torch.sign(dx[:, 2:]) == torch.sign(dx[:, :2]))[sel].all()
        assert ((dy[act] >= -0.245 - eps) & (dy[act] <= -0.225 + eps)).all()
        assert ((h[act] >= POST_FRONT_HEIGHT_RANGE_M[0]) & (h[act] <= POST_FRONT_HEIGHT_RANGE_M[1])).all()
        gap = torch.hypot(dx[:, :, None] - dx[:, None], dy[:, :, None] - dy[:, None]) + torch.eye(4) * 9
        assert not (act[:, :, None] & act[:, None] & (gap < 0.07 - 1e-4)).any(), count
        lane_lo = POST_DETOUR_DX_M - max(-gx_lo, gx_hi)  # gripper in the detour lane starts here (either side)
        edge = dx[act].abs().max() + half
        assert edge < lane_lo, f"front_n{count}: post edge {edge:.3f} reaches the detour lane at {lane_lo:.3f}"
        if count == 3:
            share = float(sel[:, 0].float().mean())
            assert 0.45 < share < 0.55, share
        print(f"  front_n{count}: {count} front posts, outermost post edge {edge * 100:.1f} cm, detour lane from {lane_lo * 100:.1f} cm")
    import config.task as task
    prob = task.POST_TOP_MODE_PROB
    assert prob > 0
    undo = conditions()["front_out3"]()
    assert state["level"]["front_dy"] == -0.03 and task.POST_TOP_MODE_PROB == 0.0
    undo()
    assert state["level"] is None and task.POST_TOP_MODE_PROB == prob
    for name, bottom in (("front_dx12", True), ("front_n3", True), ("bottom_only", True), ("posts_t2", False)):
        undo = conditions()[name]()
        assert state["level"]["bottom_only" if bottom else "posts"] and (task.POST_TOP_MODE_PROB == 0.0) == bottom, name
        undo()
        assert state["level"] is None and task.POST_TOP_MODE_PROB == prob, name
    undo = conditions()["front_dx12"]()
    assert state["level"]["front_dx"] == 0.12
    undo()
    print("self-check OK: post counts, exact clearance, zones, no overlap, centre gaps, own RNG, level switch, bottom-only switch")


if __name__ == "__main__":
    self_check()
