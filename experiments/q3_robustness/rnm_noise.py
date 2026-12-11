"""Q3b: perturb the depth that reaches the RNM (region features) only (docs/PRD_Q3_ROBUSTNESS.md).

Range noise: every pixel gets depth + uniform(-a, +a). Region holes: 1-3 of the RNM regions (REGION_ROWS x
REGION_COLS, rl_env/perception/pointcloud.py) have all their pixels invalid (inf, which pointcloud.py drops), so those
region features read 0 ("nothing there"). The regions are drawn per episode per env and kept for the whole episode
(user, 15 Nov): a fixed blind spot. Random pixel holes were dropped: a region keeps only its closest point (max), so
even 40 % random pixel holes changed nothing (docs/VALIDATION.md, 15 Nov).
The target observation (YOLO XY and target depth) keeps the clean frame: the YOLO cache of the step is filled before
the depth is swapped, and the clean depth is put back afterwards.
The perturbation has its own generator, so the scene randomisation (global RNG) stays identical to the nominal run.
"""
from pathlib import Path

DEPTH = "distance_to_image_plane"
SNAPSHOT_CALLS = (40, 90, 140)  # RNM calls after the condition starts (about one per env step)
snapshot_dir = None  # set by validate_q3.py --snapshots: env 0 frames for checking and figures
installs = 0  # rnm_record files are numbered by install, i.e. by checkpoint in validate_q3's job order


def perturb(depth, noise_mm, generator, blind=None):
    """depth [N, H, W, 1] -> perturbed copy; blind: [N, H, W, 1] bool pixels made invalid."""
    import torch

    out = depth.clone()
    if noise_mm:
        out += (torch.rand(depth.shape, generator=generator, device=depth.device) * 2 - 1) * (noise_mm / 1000)
    if blind is not None:
        out[blind] = float("inf")
    return out


def draw_regions(m, k, generator, device):
    """[m, REGION_ROWS * REGION_COLS] bool, k distinct regions True per row."""
    import torch

    from config.perception import REGION_COLS, REGION_ROWS

    rank = torch.rand(m, REGION_ROWS * REGION_COLS, generator=generator, device=device).argsort(1).argsort(1)
    return rank < k


def region_pixels(regions, height, width):
    """[N, REGION_ROWS * REGION_COLS] bool -> [N, height, width, 1] pixel mask, the same split as region_features_obs."""
    import torch

    from config.perception import REGION_COLS, REGION_IMAGE_ROWS_PX, REGION_ROWS

    n = regions.shape[0]
    grid = regions.view(n, REGION_ROWS, REGION_COLS)
    mask = grid.repeat_interleave(REGION_IMAGE_ROWS_PX // REGION_ROWS, 1).repeat_interleave(width // REGION_COLS, 2)
    below = torch.zeros(n, height - REGION_IMAGE_ROWS_PX, width, dtype=torch.bool, device=regions.device)  # the gripper rows
    return torch.cat([mask, below], 1)[..., None]


# Box holes (user, 19 Nov): blind boxes of map points, anywhere (not aligned to the region grid), so every grid loses
# the same share of its 60 x 80 point map. percent -> (boxes, rows, cols) in stride-grid points, exact shares of 4800.
BOXES = {5: (1, 15, 16), 15: (2, 18, 20), 25: (3, 20, 20)}


def draw_boxes(m, percent, generator, device):
    """[m, 60, 80] bool: BOXES[percent] non-overlapping boxes per row, uniform top-left, redrawn on overlap."""
    import torch

    from config.perception import POINT_CLOUD_STRIDE, REGION_IMAGE_ROWS_PX

    n, h, w = BOXES[percent]
    rows, cols = REGION_IMAGE_ROWS_PX // POINT_CLOUD_STRIDE, 640 // POINT_CLOUD_STRIDE
    out = torch.zeros(m, rows, cols, dtype=torch.bool)
    for i in range(m):
        placed = 0
        while placed < n:
            r = int(torch.randint(rows - h + 1, (1,), generator=generator, device=generator.device))
            c = int(torch.randint(cols - w + 1, (1,), generator=generator, device=generator.device))
            if not out[i, r:r + h, c:c + w].any():
                out[i, r:r + h, c:c + w] = True
                placed += 1
    return out.to(device)


def box_pixels(points, height, width):
    """[N, 60, 80] bool map points -> [N, height, width, 1] pixel mask (each point = its stride x stride block)."""
    import torch

    from config.perception import POINT_CLOUD_STRIDE, REGION_IMAGE_ROWS_PX

    n, s = points.shape[0], POINT_CLOUD_STRIDE
    mask = points.repeat_interleave(s, 1).repeat_interleave(s, 2)
    below = torch.zeros(n, height - REGION_IMAGE_ROWS_PX, width, dtype=torch.bool, device=points.device)
    return torch.cat([mask, below], 1)[..., None]


def install(pointcloud, yolo_cache, name, noise_mm=0.0, regions=0, record=False, boxes=0):
    """Wrap pointcloud.keep_mask; returns the undo. pointcloud / yolo_cache: the rl_env.perception modules.

    record: perturb nothing, only count the clean region features the policy gets (diagnostic "rnm_record", needs
    --snapshots): per region how often 0 / below 0.05, a 20-bin histogram, and the share of steps with any 0.
    """
    import torch

    global installs
    installs += 1
    clean_keep_mask = pointcloud.keep_mask
    state = {"calls": 0, "generator": None, "forced": None, "blind": None, "serial": None, "inside": False, "stats": None}
    record_file = Path(snapshot_dir or ".") / f"{name}_{installs}.npz"

    def count(features):
        if state["stats"] is None:
            state["stats"] = {k: torch.zeros(features.shape[1], dtype=torch.long, device=features.device) for k in ("zero", "low")}
            state["stats"].update(hist=torch.zeros(20, device=features.device), any_zero=0, rows=0, minimum=1.0)
        st = state["stats"]
        st["zero"] += (features == 0).sum(0)
        st["low"] += (features < 0.05).sum(0)
        st["hist"] += torch.histc(features.float(), 20, 0, 1)
        st["any_zero"] += int((features == 0).any(1).sum())
        st["rows"] += features.shape[0]
        st["minimum"] = min(st["minimum"], float(features.min()))
        if state["calls"] % 50 == 0:
            import numpy as np
            Path(record_file).parent.mkdir(parents=True, exist_ok=True)
            np.savez(record_file, **{k: (v.cpu().numpy() if torch.is_tensor(v) else v) for k, v in st.items()})

    def with_depth(env, sensor_cfg, asset_cfg, depth):
        output = env.scene.sensors[sensor_cfg.name].data.output
        clean = output[DEPTH]
        output[DEPTH] = depth
        try:
            return clean_keep_mask(env, sensor_cfg, asset_cfg)
        finally:
            output[DEPTH] = clean

    draw = (lambda m, g, d: draw_boxes(m, boxes, g, d)) if boxes else (lambda m, g, d: draw_regions(m, regions, g, d))

    def blind_regions(env, device):
        """Per env: the regions drawn at the start of its current episode (env._obstacle_episode_serial counts resets)."""
        serial = getattr(env, "_obstacle_episode_serial", None)
        serial = torch.zeros(env.num_envs, dtype=torch.long, device=device) if serial is None else serial.clone()
        new = torch.ones_like(serial, dtype=torch.bool) if state["blind"] is None else serial != state["serial"]
        if state["blind"] is None:
            state["blind"] = draw(env.num_envs, state["generator"], device)
        elif new.any():
            state["blind"][new] = draw(int(new.sum()), state["generator"], device)
        state["serial"] = serial
        return state["blind"]

    def keep_mask(env, sensor_cfg, asset_cfg):
        if state["inside"]:  # the region_features_obs call of the recorder below
            return clean_keep_mask(env, sensor_cfg, asset_cfg)
        if record:
            state["calls"] += 1
            state["inside"] = True
            try:
                count(pointcloud.region_features_obs(env, sensor_cfg, asset_cfg))
            finally:
                state["inside"] = False
            return clean_keep_mask(env, sensor_cfg, asset_cfg)
        clean = env.scene.sensors[sensor_cfg.name].data.output[DEPTH]
        if state["forced"] is not None:  # snapshot: region features of one given frame
            return with_depth(env, sensor_cfg, asset_cfg, state["forced"])
        yolo_cache._get_yolo_detection_cache(env, sensor_cfg)  # target depth: read from the clean frame first
        if state["generator"] is None:
            state["generator"] = torch.Generator(device=clean.device).manual_seed(0)
        blind = (box_pixels if boxes else region_pixels)(blind_regions(env, clean.device), *clean.shape[1:3]) if regions or boxes else None
        noisy = perturb(clean, noise_mm, state["generator"], blind)
        state["calls"] += 1
        if snapshot_dir and state["calls"] in SNAPSHOT_CALLS:
            import numpy as np

            features = {}
            for key, frame in (("clean", clean), ("noisy", noisy)):
                state["forced"] = frame
                features[key] = pointcloud.region_features_obs(env, sensor_cfg, asset_cfg)[0].cpu().numpy()
            state["forced"] = None
            output = env.scene.sensors[sensor_cfg.name].data.output
            Path(snapshot_dir).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(snapshot_dir) / f"{name}_call{state['calls']:03d}.npz",
                                rgb=output["rgb"][0, ..., :3].cpu().numpy(), depth_clean=clean[0, ..., 0].cpu().numpy(),
                                depth_noisy=noisy[0, ..., 0].cpu().numpy(), regions_clean=features["clean"],
                                regions_noisy=features["noisy"], noise_mm=noise_mm, blind_regions=regions)
        return with_depth(env, sensor_cfg, asset_cfg, noisy)

    pointcloud.keep_mask = keep_mask
    return lambda: setattr(pointcloud, "keep_mask", clean_keep_mask)


def conditions():
    """{name: apply() -> undo} for validate_q3.CONDITIONS; apply needs Isaac running."""
    def make(name, **level):
        def apply():
            import rl_env.perception.pointcloud as pointcloud
            import rl_env.perception.yolo_cache as yolo_cache
            return install(pointcloud, yolo_cache, name, **level)
        return apply
    table = {f"rnm_noise{a}": {"noise_mm": a} for a in (1, 2, 5, 10)}
    table.update({f"rnm_region{k}": {"regions": k} for k in (1, 2, 3)})
    table.update({f"rnm_box{p}": {"boxes": p} for p in BOXES})  # grid-independent holes, % of map points
    table["rnm_record"] = {"record": True}  # diagnostic, not in the Q3 run list
    return {name: make(name, **level) for name, level in table.items()}


def self_check():
    from types import SimpleNamespace
    import numpy as np
    import torch

    from config.perception import POINT_CLOUD_STRIDE, REGION_COLS, REGION_IMAGE_ROWS_PX, REGION_ROWS

    depth = torch.rand(4, 640, 640, 1) + 0.3
    before = depth.clone()
    g = lambda: torch.Generator().manual_seed(0)
    torch.manual_seed(7)
    expected_next = torch.rand(3)
    torch.manual_seed(7)
    noisy = perturb(depth, 20, g())
    regions = draw_regions(4, 2, g(), "cpu")
    assert torch.equal(torch.rand(3), expected_next), "the perturbation must not consume the global RNG"
    assert torch.equal(depth, before) and torch.equal(perturb(depth, 0, g()), depth)
    delta = (noisy - depth) * 1000
    assert delta.abs().max() <= 20 and delta.abs().max() > 19 and abs(float(delta.mean())) < 0.5
    # Region holes: k regions per env, and the pixel mask hits exactly those regions under region_features_obs' split.
    for k in (1, 2, 3):
        regions = draw_regions(2000, k, g(), "cpu")
        assert (regions.sum(1) == k).all() and (regions.float().mean(0) - k / (REGION_ROWS * REGION_COLS)).abs().max() < 0.05, k
    regions = draw_regions(4, 3, g(), "cpu")
    blind = region_pixels(regions, 640, 640)
    holed = perturb(depth, 0, g(), blind)
    assert torch.isinf(holed).sum() == 4 * 3 * (REGION_IMAGE_ROWS_PX // REGION_ROWS) * (640 // REGION_COLS)
    assert not torch.isinf(holed[:, REGION_IMAGE_ROWS_PX:]).any() and torch.equal(holed[~blind], depth[~blind])
    s, rows = POINT_CLOUD_STRIDE, REGION_IMAGE_ROWS_PX // POINT_CLOUD_STRIDE
    grid = torch.isinf(holed[..., 0][:, ::s, ::s])[:, :rows]  # as region_features_obs reads the stride grid
    side = grid.shape[-1]
    per_region_all = grid.reshape(4, REGION_ROWS, rows // REGION_ROWS, REGION_COLS, side // REGION_COLS).all(dim=4).all(dim=2)
    per_region_any = grid.reshape(4, REGION_ROWS, rows // REGION_ROWS, REGION_COLS, side // REGION_COLS).any(dim=4).any(dim=2)
    assert torch.equal(per_region_all.reshape(4, -1), regions) and torch.equal(per_region_any.reshape(4, -1), regions)
    # Wrapper: YOLO cache sees the clean frame, keep_mask the perturbed one; regions fixed within an episode, new per env reset.
    output, seen = {DEPTH: depth}, {}
    env = SimpleNamespace(scene=SimpleNamespace(sensors={"cam": SimpleNamespace(data=SimpleNamespace(output=output))}),
                          num_envs=4, _obstacle_episode_serial=torch.zeros(4, dtype=torch.long))
    cfg = SimpleNamespace(name="cam")
    pointcloud = SimpleNamespace(keep_mask=lambda e, s, a: seen.__setitem__("rnm", output[DEPTH].clone()) or "result")
    cache = SimpleNamespace(_get_yolo_detection_cache=lambda e, s: seen.__setitem__("target", output[DEPTH]))
    original = pointcloud.keep_mask
    undo = install(pointcloud, cache, "check", regions=2)
    hole = lambda: torch.isinf(seen["rnm"]).flatten(1).any(1)
    assert pointcloud.keep_mask(env, cfg, None) == "result" and hole().all()
    assert seen["target"] is depth and output[DEPTH] is depth and torch.equal(depth, before)
    first = torch.isinf(seen["rnm"])
    for _ in range(5):  # same episode: same blind pixels
        pointcloud.keep_mask(env, cfg, None)
        assert torch.equal(torch.isinf(seen["rnm"]), first)
    env._obstacle_episode_serial[2] += 1  # env 2 starts a new episode
    changed = set()
    for _ in range(20):
        pointcloud.keep_mask(env, cfg, None)
        now = torch.isinf(seen["rnm"])
        assert torch.equal(now[[0, 1, 3]], first[[0, 1, 3]]), "an env without a reset got new regions"
        changed.add(not torch.equal(now[2], first[2]))
        env._obstacle_episode_serial[2] += 1
    assert True in changed, "env 2 never got new regions after its resets"
    undo()
    assert pointcloud.keep_mask is original
    assert sorted(conditions()) == sorted([*(f"rnm_noise{a}" for a in (1, 2, 5, 10)), *(f"rnm_region{k}" for k in (1, 2, 3)),
                                           *(f"rnm_box{p}" for p in BOXES), "rnm_record"])
    # Box holes: exact share of the 4800 map points, the right box count, no overlap, only map rows, stride grid reads them.
    for p, (n_box, h, w) in BOXES.items():
        pts = draw_boxes(300, p, g(), "cpu")
        assert (pts.flatten(1).sum(1) == n_box * h * w).all() and n_box * h * w == p * 48, p
        pix = box_pixels(pts[:4], 640, 640)
        assert torch.equal(pix[..., 0][:, ::POINT_CLOUD_STRIDE, ::POINT_CLOUD_STRIDE][:, :60], pts[:4])
        assert not pix[:, REGION_IMAGE_ROWS_PX:].any() and int(pix.sum()) == 4 * n_box * h * w * POINT_CLOUD_STRIDE ** 2
        import scipy.ndimage as nd
        assert all(nd.label(x.numpy())[1] <= n_box for x in pts[:50])  # boxes may touch, never overlap (count is exact)
    centre = draw_boxes(2000, 5, g(), "cpu").float().mean(0)
    assert centre.max() > 0 and centre[:, 0].mean() > 0  # edges reachable: a box can sit anywhere, half a region etc.
    env._obstacle_episode_serial = torch.zeros(4, dtype=torch.long)
    pointcloud = SimpleNamespace(keep_mask=lambda e, s, a: seen.__setitem__("rnm", output[DEPTH].clone()) or "result")
    undo = install(pointcloud, cache, "box", boxes=15)
    pointcloud.keep_mask(env, cfg, None)
    first = torch.isinf(seen["rnm"])
    assert int(first[..., 0][:, ::8, ::8].sum()) == 4 * 720
    pointcloud.keep_mask(env, cfg, None)
    assert torch.equal(torch.isinf(seen["rnm"]), first)  # fixed within the episode
    undo()
    # Recorder: the policy's keep_mask result is the clean one, the counts come from region_features_obs.
    import tempfile
    global snapshot_dir
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_dir = tmp
        seen.clear()
        feats = torch.tensor([[0.0, 0.5, 0.02, 1.0]] * 3)
        pointcloud = SimpleNamespace(keep_mask=lambda e, s, a: seen.__setitem__("rnm", output[DEPTH]) or "result")
        pointcloud.region_features_obs = lambda e, s, a: pointcloud.keep_mask(e, s, a) and feats
        undo = install(pointcloud, cache, "rec", record=True)
        for _ in range(50):
            assert pointcloud.keep_mask(env, cfg, None) == "result" and seen["rnm"] is depth
        undo()
        z = np.load(Path(tmp) / f"rec_{installs}.npz")
        assert list(z["zero"]) == [150, 0, 0, 0] and list(z["low"]) == [150, 0, 150, 0] and int(z["any_zero"]) == 150 and int(z["rows"]) == 150
        snapshot_dir = None
    print("self-check OK: noise range, k regions blind, pixel mask = RNM regions, per-episode regions, own RNG, target frame clean, undo, recorder")


if __name__ == "__main__":
    self_check()
