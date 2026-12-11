"""The batched YOLO postprocess must equal the per-image one it replaced (docs/VALIDATION.md 2026-11-10).

Random raw predictions and depth maps, no Isaac: _top_boxes against Ultralytics non_max_suppression + clip_boxes, and
_best_unmasked_detections against the per-image rule (best unmasked box, torch.quantile of the valid box depth, centre
pixel as fallback). Usage: isaaclab.sh -p tests/check_yolo_batch.py [cpu|cuda:0]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402,F401
from rl_env.perception import yolo_runtime as yr  # noqa: E402

yr._import_yolo_class_without_sam()
from ultralytics.utils import nms, ops  # noqa: E402

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
H = W = 640
CONF, IOU, MAX_DET, Q = 0.25, 0.45, 5, float(config.YOLO_DEPTH_PERCENTILE)
mask = torch.as_tensor(yr._gripper_exclusion_mask(H, W), device=dev)
g = torch.Generator(device="cpu").manual_seed(0)
rand = lambda *shape: torch.rand(*shape, generator=g).to(dev)


def raw_predictions(batch: int, n: int, nc: int) -> torch.Tensor:
    """[B, 4 + nc, N] like the detect head: clusters of overlapping xywh boxes, most below the threshold."""
    centres = rand(batch, 6, 2) * 700 - 30  # some boxes leave the frame
    pick = torch.randint(0, 6, (batch, n), generator=g).to(dev)
    xy = centres.gather(1, pick.unsqueeze(-1).expand(-1, -1, 2)) + (rand(batch, n, 2) - 0.5) * 40
    wh = rand(batch, n, 2) * 200 + 2
    cls = rand(batch, n, nc) * (rand(batch, n, 1) < 0.15)  # ~15 % candidates, some images get none
    cls[batch - 1] = 0.0  # one image without any candidate
    return torch.cat([xy, wh, cls], -1).transpose(1, 2).contiguous()


def reference_row(boxes: torch.Tensor, depth: torch.Tensor) -> list[float]:
    """The replaced per-image rule: x1, y1, x2, y2, conf, has_det, depth_area, depth."""
    best = None
    for box in boxes:  # sorted by confidence; first strictly-highest unmasked centre wins
        cx, cy = float(box[0] + box[2]) * 0.5, float(box[1] + box[3]) * 0.5
        if not mask[min(max(int(cy), 0), H - 1), min(max(int(cx), 0), W - 1)] and (best is None or box[4] > best[4]):
            best = box
    if best is None:
        return [0.0] * 8
    x1, y1, x2, y2 = (max(0, min(top - 1, int(v))) for v, top in zip(best[:4].tolist(), (W, H, W, H)))
    area = 0.0
    if x1 < x2 and y1 < y2:
        region = depth[y1:y2 + 1, x1:x2 + 1]
        valid = region[torch.isfinite(region) & ~mask[y1:y2 + 1, x1:x2 + 1]]
        valid = valid[valid > 0.0]
        if valid.numel():
            area = float(torch.quantile(valid.float(), Q))
    cx, cy = (best[0] + best[2]).item() * 0.5, (best[1] + best[3]).item() * 0.5
    px, py = max(0, min(W - 1, int(round(cx)))), max(0, min(H - 1, int(round(cy))))
    point = float(depth[py, px])
    point = 0.0 if bool(mask[py, px]) or point != point or abs(point) == float("inf") else point
    return [*best[:4].tolist(), float(best[4]), 1.0, area, area if area > 0.0 else point]


worst, images, dets, nms_boxes = torch.zeros(8), 0, 0, 0
for trial in range(12):
    nc = 1 if trial % 3 else 3
    pred = raw_predictions(24, 400 if trial % 2 else 2000, nc)
    stock = nms.non_max_suppression(pred.clone(), CONF, IOU, max_det=MAX_DET, nc=nc)
    for boxes in stock:
        ops.clip_boxes(boxes[:, :4], (H, W))
    boxes, kept = yr._top_boxes(pred.clone(), CONF, IOU, MAX_DET, (H, W))
    for b, ref in enumerate(stock):
        assert int(kept[b].sum()) == len(ref) and bool(kept[b, :len(ref)].all()), (trial, b, kept[b], len(ref))
        assert torch.equal(boxes[b, :len(ref)], ref), (trial, b, (boxes[b, :len(ref)] - ref).abs().max())
        nms_boxes += len(ref)
    depth = rand(24, H, W) * 0.8
    depth[rand(24, H, W) < 0.2] = float("inf")
    depth[rand(24, H, W) < 0.05] = float("nan")
    depth[rand(24, H, W) < 0.05] = 0.0
    depth[0] = float("inf")  # no valid depth at all
    det = yr._best_unmasked_detections(boxes, kept, depth)
    new = torch.cat([det["xyxy"], det["conf"][:, None], det["has_det"][:, None],
                     det["depth_area"][:, None], det["depth"][:, None]], 1).cpu()
    old = torch.tensor([reference_row(ref, depth[b]) for b, ref in enumerate(stock)])
    worst = torch.maximum(worst, (old - new).abs().amax(0))
    images += len(stock)
    dets += int(old[:, 5].sum())
names = ["x1", "y1", "x2", "y2", "conf", "has_det", "depth_area", "depth"]
print(f"[YOLO-BATCH] {dev}: NMS {nms_boxes} kept boxes bit-identical over {images} images")
print(f"[YOLO-BATCH] {dets} detections, max |old - new|: " + ", ".join(f"{n} {float(v):.3g}" for n, v in zip(names, worst)))
ok = bool(worst[:6].max() == 0) and bool(worst[6:].max() < 1e-6) and 0 < dets < images
print("[RESULT]", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
