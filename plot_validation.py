"""
Render INFERENCE validation figures — one file per metric, INFERENCE-ONLY, PAPER STYLE.

Standalone (numpy + matplotlib only — NO Isaac): reads
    <out_dir>/inference_metrics.json   (inference aggregates + tolerances)
    <out_dir>/inference_records.npz    (per-episode raw arrays, mm)
and writes ONE figure per metric (PNG @300dpi + PDF), styled to MATCH the training_plots
figures (serif, no top/right spines, muted per-metric colours, same math labels) so each
can be placed head-to-head next to its training counterpart. No training data is drawn.

    fig_center_error   E_xy density        (colour matches training task/gt_error_xy_m)
    fig_depth_error    E_z density
    fig_task_error     norm density
    fig_precision_hold hold-steps density
    fig_center_error_cdf  E_xy ECDF (+ % within tol)
    fig_bias_scatter   per-episode (ex,ey) bias vs scatter
    fig_success_rate / fig_near_fail_rate   single-value stat cards
    fig_obstacle_hits  episodes per robot-obstacle hit count
    fig_obstacle_hit_rate  fraction of episodes with >= 1 hit
    fig_obstacle_contact_points  3D contact points around the target object with the box walls (z from the floor)
    fig_obstacle_contact_camera  wrist-camera coverage of the contacts (image position, visible/occluded/outside)

Re-render anytime without re-running the sim:
    python3 plot_validation.py <out_dir>
"""
import json
import os
import sys

import numpy as np
from evaluation.plotting import apply_paper_style, save_figure
import matplotlib
import matplotlib.patches
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Colours mirror the matching training_plots panels (evaluation/training_plots.py::_PANELS).
COL = {
    "exy": "#e6550d", "ez": "#756bb1", "norm": "#d62728",
    "hold": "#31a354", "success": "#1fa774", "near": "#c49c94",
    "dact": "#3182bd", "stay20": "#8c6d31",
    "hits": "#8c564b", "hit_rate": "#e377c2",
}
C_TOL = "#444444"
C_MEAN = "#111111"


def _apply_paper_style():
    apply_paper_style({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                       "lines.linewidth": 1.8, "legend.fontsize": 9.5})


def _save(fig, out_dir, fname):
    save_figure(fig, out_dir, fname)


def _kde(x, grid, bw):
    d = (grid[:, None] - x[None, :]) / bw
    return np.exp(-0.5 * d * d).sum(1) / (x.size * bw * np.sqrt(2 * np.pi))


def _fmt(x, unit):
    s = f"{x:.3g}"
    return f"{s} {unit}".strip()


def _density(out_dir, fname, vals, tol, xlabel, title, n_ep, color, unit="mm"):
    vals = np.asarray(vals, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    if vals.size:
        # Data-driven x-range so tight distributions (e.g. E_z ~ 0) stay readable.
        # Only fold the tolerance into the range/plot when it is actually on-scale —
        # otherwise a huge tol (Z=8mm) would flatten a sub-mm distribution into a spike.
        xhi = max(float(np.percentile(vals, 99.5)), float(vals.mean()) * 1.3, 1e-6)
        show_tol = bool(tol) and tol <= xhi * 1.15
        if show_tol:
            xhi = max(xhi, tol * 1.1)
        v = np.clip(vals, 0, xhi)
        _counts, edges, _ = ax.hist(v, bins=36, range=(0, xhi), color=color, alpha=0.30,
                                    edgecolor="white", linewidth=0.3)
        # KDE overlay (Silverman bw), scaled to the histogram counts.
        std = max(float(vals.std()), 1e-9)
        bw = max(1.06 * std * vals.size ** (-1 / 5), xhi / 256)
        grid = np.linspace(0, xhi, 256)
        binw = edges[1] - edges[0]
        ax.plot(grid, _kde(v, grid, bw) * vals.size * binw, color=color, lw=2.0)
        mean, med = float(vals.mean()), float(np.median(vals))
        ax.axvline(mean, color=C_MEAN, ls="-", lw=1.3, label=f"mean {_fmt(mean, unit)}")
        ax.axvline(med, color=C_MEAN, ls=":", lw=1.3, label=f"median {_fmt(med, unit)}")
        if show_tol:
            ax.axvline(tol, color=C_TOL, ls="--", lw=1.5, label=f"tol {_fmt(tol, unit)}")
        ax.set_xlim(0, xhi)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"episodes  (n = {n_ep})")
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    _save(fig, out_dir, fname)


def _small_bar(out_dir, fname, value, title, color):
    fig, ax = plt.subplots(figsize=(3.4, 4.2))
    v = float(value) if value is not None and value == value else 0.0
    ax.bar([0], [v], width=0.42, color=color, alpha=0.9)
    ax.annotate(f"{v:.3f}", (0, v), ha="center", va="bottom", fontsize=15, fontweight="bold",
                color=C_MEAN, xytext=(0, 3), textcoords="offset points")
    ax.set_xticks([]); ax.set_xlim(-0.6, 0.6); ax.set_ylim(0, 1.15)
    ax.set_ylabel("fraction")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, out_dir, fname)


def _hit_counts(out_dir, fname, hits, title, color):
    """Episodes per hit count (discrete): 0 = no robot-obstacle contact in that episode."""
    hits = np.asarray(hits, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    if hits.size:
        values, counts = np.unique(hits, return_counts=True)
        ax.bar(values, counts, width=0.6, color=color, alpha=0.85)
        ax.axvline(float(hits.mean()), color=C_MEAN, lw=1.3, label=f"mean {hits.mean():.3g}  (total {int(hits.sum())})")
        ax.set_xticks(values)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.legend(loc="best")
    ax.set_xlabel("robot-obstacle hits per episode (whole robot, object excluded)")
    ax.set_ylabel(f"episodes  (n = {hits.size})")
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, out_dir, fname)


CONTACT_POINTS_SHOWN = 50  # collisions drawn in fig_obstacle_contact_points (random, seed 0)

# Obstacle-local -> world axes: every obstacle keeps its spawn yaw of -90 deg (scene_cfg._make_obstacle_cfg,
# kept by the reset). shortcut: fixed yaw, read the obstacle quat per row if obstacles ever rotate.
_OBSTACLE_TO_WORLD = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _box_edges(box):
    """Wall outlines in obstacle-local metres: cavity box, and the opening at the lip's inner and outer face."""
    def rect_x(x, y, z):  # rectangle in a plane of constant local x
        return [[(x, y[0], z[0]), (x, y[1], z[0])], [(x, y[1], z[0]), (x, y[1], z[1])],
                [(x, y[1], z[1]), (x, y[0], z[1])], [(x, y[0], z[1]), (x, y[0], z[0])]]
    cy, oy = (-box["cavity_half_y"], box["cavity_half_y"]), (-box["opening_half_y"], box["opening_half_y"])
    cz, oz = (box["floor_z"], box["ceiling_z"]), tuple(box["opening_z"])
    back, inner, front = box["back_x"], box["lip_inner_x"], box["front_x"]
    edges = rect_x(back, cy, cz) + rect_x(inner, cy, cz) + rect_x(inner, oy, oz) + rect_x(front, oy, oz)
    edges += [[(back, y, z), (inner, y, z)] for y in cy for z in cz]  # cavity side edges
    edges += [[(inner, y, z), (front, y, z)] for y in oy for z in oz]  # opening tunnel through the lip
    return np.array(edges)  # (E, 2, 3)


def _box_faces(box):
    """Wall surfaces as local axis-aligned (lo, hi) corners, one dimension flat."""
    cy, oy, (o0, _o1) = box["cavity_half_y"], box["opening_half_y"], box["opening_z"]
    back, inner, front, floor, ceil = box["back_x"], box["lip_inner_x"], box["front_x"], box["floor_z"], box["ceiling_z"]
    return {
        "floor": ((back, -cy, floor), (inner, cy, floor)),
        "ceiling": ((back, -cy, ceil), (inner, cy, ceil)),
        "back wall": ((back, -cy, floor), (back, cy, ceil)),
        "side wall -": ((back, -cy, floor), (inner, -cy, ceil)),
        "side wall +": ((back, cy, floor), (inner, cy, ceil)),
        "sill (inner face)": ((inner, -cy, floor), (inner, cy, o0)),
        "sill (top)": ((inner, -oy, o0), (front, oy, o0)),
        "sill (front face)": ((front, -oy, floor), (front, oy, o0)),
    }


def _draw_faces(ax, faces_cm, lim_lo, lim_hi):
    """Translucent wall planes clipped to the axes box [lim_lo, lim_hi] (walls stay axis-aligned in world)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    for lo, hi in faces_cm:
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        if (lo > lim_hi).any() or (hi < lim_lo).any():
            continue  # the wall lies outside the axes (clipping would paste it onto their face)
        lo, hi = np.clip(lo, lim_lo, lim_hi), np.clip(hi, lim_lo, lim_hi)
        flat = np.flatnonzero(np.isclose(lo, hi))
        if len(flat) != 1 or (hi - lo > 0).sum() != 2:
            continue  # clipped to a line
        k = flat[0]; a, b = [i for i in range(3) if i != k]
        q1, q3 = lo.copy(), lo.copy()
        q1[a], q3[b] = hi[a], hi[b]
        ax.add_collection3d(Poly3DCollection([np.array([lo, q1, hi, q3])], color="#9e9ac8", alpha=0.18, linewidths=0))


def _draw_edges(ax, edges_cm, lim_lo, lim_hi):
    """Wall edges as dashed lines, cut at the axes box so they never leave it."""
    t = np.linspace(0.0, 1.0, 160)[:, None]
    for a, b in edges_cm:
        pts = a + t * (b - a)
        pts[((pts < lim_lo - 1e-6) | (pts > lim_hi + 1e-6)).any(axis=1)] = np.nan
        ax.plot(*pts.T, color="#54278f", lw=0.9, ls="--", alpha=0.8)


def _contact_points(out_dir, fname, rec, summary, title):
    """3D contact points around the target object with the box walls; z = height above the box floor.

    x, y: centimetres from the object axis (object in the middle). z: centimetres above the cavity
    floor (0 = floor, no negative heights). Left: whole enclosure. Right: zoom on the object.
    Walls are placed with the obstacle-object offset measured from the contact rows themselves
    (pos_object - R pos_local, constant per episode).
    """
    pos, region, names = rec["contact_pos_object"], rec["contact_region"], summary["region_names"]
    ok = np.isfinite(pos).all(axis=1) & np.isfinite(rec["contact_pos_local"]).all(axis=1)
    r, h = 100 * summary["object_radius_m"], 100 * summary["object_height_m"]
    box = summary["local_frame_box_m"]
    edges = faces = None
    floor = -h / 2  # without walls: the object's base is the zero height
    if ok.any():  # obstacle origin relative to the object (median over rows)
        offset = np.median(pos[ok] - rec["contact_pos_local"][ok] @ _OBSTACLE_TO_WORLD.T, axis=0)
        floor = 100 * (offset[2] + box["floor_z"])
        lift = np.array([0.0, 0.0, -floor])
        edges = 100 * (_box_edges(box) @ _OBSTACLE_TO_WORLD.T + offset) + lift
        faces = [100 * (np.array(face) @ _OBSTACLE_TO_WORLD.T + offset) + lift for face in _box_faces(box).values()]
    pts = 100 * pos[ok] - np.array([0.0, 0.0, floor])
    obj_z = (-h / 2 - floor, h / 2 - floor)
    # Axes boxes (cm): the whole cavity + lip, and a zoom that holds every point and the object.
    reach = 2 * h
    if edges is not None:
        whole_lo, whole_hi = edges.reshape(-1, 3).min(axis=0), edges.reshape(-1, 3).max(axis=0)
    else:
        whole_lo, whole_hi = np.array([-3 * h, -3 * h, 0.0]), np.array([3 * h, 3 * h, 3 * h])
    if len(pts):
        whole_lo, whole_hi = np.minimum(whole_lo, pts.min(axis=0)), np.maximum(whole_hi, pts.max(axis=0))
        reach = max(reach, 1.25 * np.abs(pts[:, :2]).max())
    near_top = max(obj_z[1], pts[:, 2].max() if len(pts) else 0.0, reach) * 1.2
    zoom_lo, zoom_hi = np.array([-reach, -reach, 0.0]), np.array([reach, reach, near_top])
    whole_lo[2] = 0.0
    # Draw a sample, one point per collision: thousands of contact steps pile up on the same spot.
    # Axis limits above still cover every point.
    if "contact_pre_view" in rec.files:  # onset rows: that link had just started touching
        events = np.flatnonzero(np.isfinite(rec["contact_pre_view"][ok]).all(axis=1))
    else:  # older outputs: first contact row of each episode
        events = np.unique(rec["contact_episode"][ok], return_index=True)[1]
    shown = np.sort(np.random.default_rng(0).choice(events, size=min(len(events), CONTACT_POINTS_SHOWN), replace=False))
    region_ok = region[ok]
    panels = [(whole_lo, whole_hi, "whole box"), (zoom_lo, zoom_hi, "around the object")]
    if len(shown):  # close-up on the drawn collisions (they often sit within ~1 cm of each other)
        c_lo, c_hi = pts[shown].min(axis=0), pts[shown].max(axis=0)
        half = max(0.6 * (c_hi - c_lo).max(), 1.5)
        mid = (c_lo + c_hi) / 2
        panels.append((mid - half, mid + half, "collision close-up"))
    cmap = plt.get_cmap("tab10")
    fig = plt.figure(figsize=(7.5 * len(panels), 7.8))
    for n, (lo, hi, sub) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), n + 1, projection="3d")
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        if edges is not None:
            _draw_faces(ax, faces, lo, hi)
            _draw_edges(ax, edges, lo, hi)
        for k, name in enumerate(names):
            sel = shown[region_ok[shown] == k]
            if len(sel):
                ax.scatter(*pts[sel].T, s=(18, 40, 55)[n], alpha=0.9, color=cmap(k % 10), edgecolors="black",
                           linewidths=0.4, depthshade=False,
                           label=f"collision: {name} ({len(sel)} shown of {int((region_ok[events] == k).sum())})")
        push = rec["contact_push_w"][ok] if "contact_push_w" in rec.files else None
        if push is not None and len(shown):  # collision direction: force the link puts on the obstacle
            pick = shown
            unit = push[pick] / np.maximum(np.linalg.norm(push[pick], axis=1, keepdims=True), 1e-9)
            ax.quiver(*pts[pick].T, *unit.T, length=(0.03, 0.06, 0.15)[n] * (hi[0] - lo[0]),
                      color="#08519c", linewidth=0.9, arrow_length_ratio=0.3)
        if (lo[:2] <= -r).all() and (hi[:2] >= r).all() and lo[2] <= obj_z[0] and hi[2] >= obj_z[1]:  # 3D never clips
            t, zz = np.meshgrid(np.linspace(0, 2 * np.pi, 32), obj_z)
            ax.plot_surface(r * np.cos(t), r * np.sin(t), zz, color="#e6550d", alpha=1.0, linewidth=0)
            ax.plot([0, 0], [0, 0], [0, obj_z[0]], color="#e6550d", lw=1.0, ls=":")  # object stand
        ax.plot([], [], color="#e6550d", lw=4, label=f"target object ({2 * r:.1f} x {h:.0f} cm)")
        ax.plot([], [], color="#9e9ac8", lw=6, alpha=0.5, label="box walls (floor, sill, back, sides)")
        if push is not None and len(shown):
            ax.plot([], [], color="#08519c", lw=1.2, label="push direction (link on obstacle)")
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(hi - lo)  # true scale: the object keeps its real size
        ax.view_init(elev=24, azim=-58)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_xlabel("x from object (cm)"); ax.set_ylabel("y from object (cm)")
        # 2D text: the 3D z label of the right panel lands off the canvas.
        ax.text2D(1.08, 0.5, "height above floor (cm)", transform=ax.transAxes, rotation=90, va="center")
        ax.set_title(sub)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.suptitle(title)
    fig.subplots_adjust(left=0.0, right=0.92, bottom=0.07, top=0.93, wspace=0.18)  # tight_layout cuts 3D z labels
    _save(fig, out_dir, fname)


def _contact_camera(out_dir, fname, rec, summary, title):
    """Wrist-camera coverage of the contact points: where they fall in the image, and how many it sees."""
    names = summary["camera_view_names"]
    view, uv = rec["contact_camera_view"], rec["contact_cam_uv"]
    colors = {"visible": "#1a9850", "occluded": "#d73027", "see_through": "#4575b4", "outside_fov": "#fdae61",
              "behind_camera": "#762a83", "no_camera": "#999999"}
    has_pre = "contact_pre_view" in rec.files and summary.get("onset_rows", 0) > 0
    fig, axes = plt.subplots(1, 3 if has_pre else 2, figsize=(18.5 if has_pre else 12.5, 5.6),
                             gridspec_kw={"width_ratios": [1, 1.25, 1.1] if has_pre else [1, 1.25]})
    img, bars = axes[0], axes[1]
    from config import CAMERA_HEIGHT, CAMERA_WIDTH
    for name in ("visible", "occluded", "see_through"):
        if name not in names:
            continue  # outputs written before that category existed
        sel = view == names.index(name)
        if sel.any():
            img.scatter(uv[sel, 0], uv[sel, 1], s=8, alpha=0.6, color=colors[name], label=f"{name} ({int(sel.sum())})")
    if "contact_cam_object_uvz" in rec.files and np.isfinite(rec["contact_cam_object_uvz"]).all(axis=1).any():
        obj = np.nanmedian(rec["contact_cam_object_uvz"], axis=0)
        img.scatter([obj[0]], [obj[1]], marker="*", s=220, color="#e6550d", edgecolors=C_MEAN, zorder=5,
                    label=f"target object centre (median, {100 * obj[2]:.0f} cm away)")
    img.add_patch(matplotlib.patches.Rectangle((0, 0), CAMERA_WIDTH, CAMERA_HEIGHT, fill=False, lw=1.2, ec=C_MEAN))
    img.set_xlim(-20, CAMERA_WIDTH + 20); img.set_ylim(CAMERA_HEIGHT + 20, -20); img.set_aspect("equal")
    img.set_xlabel("u (px)"); img.set_ylabel("v (px)")
    img.set_title(f"contact points in the wrist image ({CAMERA_WIDTH}x{CAMERA_HEIGHT})")
    if img.get_legend_handles_labels()[0]:
        img.legend(loc="upper right", fontsize=8)
    rows = summary["rows_by_camera_view"]; first = summary["episodes_by_camera_view_at_first_contact"]
    n_rows, n_eps = max(sum(rows.values()), 1), max(sum(first.values()), 1)
    x = np.arange(len(names)); wdt = 0.38
    for off, data, total, label, alpha in ((-wdt / 2, rows, n_rows, "contact rows", 0.55),
                                            (wdt / 2, first, n_eps, "episodes, first contact", 0.95)):
        vals = np.array([data.get(k, 0) / total for k in names])
        bar = bars.bar(x + off, vals, wdt, color=[colors[k] for k in names], alpha=alpha, label=label,
                       edgecolor=C_MEAN, linewidth=0.6, hatch=None if off < 0 else "//")
        for rect, v in zip(bar, vals):
            if v > 0:
                bars.text(rect.get_x() + rect.get_width() / 2, v + 0.01, f"{100 * v:.0f}%", ha="center", fontsize=8)
    bars.set_xticks(x, [k.replace("_", " ") for k in names], rotation=25, ha="right")
    bars.set_ylim(0, 1.12); bars.set_ylabel("fraction")
    bars.set_title(f"camera coverage at contact (rows n={n_rows}, episodes n={n_eps})")
    bars.legend(loc="upper right")
    if has_pre:  # same point at contact onset and k steps earlier: could the camera see it coming?
        pre_names, steps = summary["pre_contact_view_names"], summary["pre_contact_steps"]
        onset = np.isfinite(rec["contact_pre_view"]).all(axis=1)
        at_contact = np.array([pre_names.index(names[i]) if names[i] in pre_names else pre_names.index("no_history")
                               for i in view[onset]])
        cols = [at_contact] + [rec["contact_pre_view"][onset, j].astype(int) for j in range(len(steps))]
        labels = ["at contact"] + [f"{k} steps\n({k / 30:.2f} s) before" for k in steps]
        ax3, bottom = axes[2], np.zeros(len(cols))
        pre_colors = {**colors, "no_history": "#cccccc"}
        for code, name in enumerate(pre_names):
            vals = np.array([(c == code).mean() for c in cols])
            ax3.bar(np.arange(len(cols)), vals, 0.6, bottom=bottom, color=pre_colors[name],
                    edgecolor=C_MEAN, linewidth=0.5, label=name.replace("_", " "))
            for xi, (b0, v) in enumerate(zip(bottom, vals)):
                if v >= 0.06:
                    ax3.text(xi, b0 + v / 2, f"{100 * v:.0f}%", ha="center", va="center", fontsize=8)
            bottom += vals
        ax3.set_xticks(np.arange(len(cols)), labels, fontsize=8)
        ax3.set_ylim(0, 1.0); ax3.set_ylabel("fraction of contact onsets")
        ax3.set_title(f"contact spot in view before the hit (onsets n={int(onset.sum())})")
        ax3.legend(loc="lower right", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    _save(fig, out_dir, fname)


def render_all(out_dir: str):
    _apply_paper_style()
    with open(os.path.join(out_dir, "inference_metrics.json")) as f:
        M = json.load(f)
    rec = np.load(os.path.join(out_dir, "inference_records.npz"))
    exy = rec["exy_mm"]; ez = rec["ez_mm"]; norm = rec["norm_mm"]
    ex = rec["ex_mm"]; ey = rec["ey_mm"]
    hold = rec["hold"] if "hold" in rec.files else np.array([])
    dact = rec["dact_rms_hold"] if "dact_rms_hold" in rec.files else np.array([])
    steps20 = rec["steps_to_stay20"] if "steps_to_stay20" in rec.files else np.array([])

    inf = M["inference_deterministic"]
    tol_xy = float(M["tolerances_m"]["xy"]) * 1000.0
    tol_z = float(M["tolerances_m"]["z"]) * 1000.0
    n_ep = int(M["episodes_completed"])
    written = []

    _density(out_dir, "fig_center_error", exy, tol_xy, r"$\bar{E}_{xy}$  center error (mm)",
             r"Inference: Final Center Error ($\bar{E}_{xy}$)", n_ep, COL["exy"])
    written.append("fig_center_error")
    _density(out_dir, "fig_depth_error", ez, tol_z, r"$\bar{E}_{z}$  depth error (mm)",
             r"Inference: Final Depth Error ($\bar{E}_{z}$)", n_ep, COL["ez"])
    written.append("fig_depth_error")
    _density(out_dir, "fig_task_error", norm, tol_xy, r"$\|\mathrm{error}\|_2$  (mm)",
             r"Inference: Task Error (EE$\rightarrow$target)", n_ep, COL["norm"])
    written.append("fig_task_error")
    _density(out_dir, "fig_precision_hold", hold, None, r"held steps  ($\bar{H}$)",
             r"Inference: Precision Hold ($\bar{H}$)", n_ep, COL["hold"], unit="")
    written.append("fig_precision_hold")

    # ── Motion metrics: hold-phase action fluctuation + control steps to reach 20-step stay.
    # Episodes that never entered the band have no hold phase → len(dact) ≤ n_ep.
    stay_req = int(inf.get("stay_steps_required", 20))
    _density(out_dir, "fig_action_fluctuation_hold", dact, None, r"$|\Delta a|$ RMS  (hold)",
             r"Inference: Action Fluctuation (hold)", len(dact), COL["dact"], unit="")
    written.append("fig_action_fluctuation_hold")
    _density(out_dir, "fig_steps_to_stay20", steps20, None,
             rf"control steps to reach {stay_req}-step stay",
             rf"Inference: Steps to Settle ({stay_req}-step stay)",
             len(steps20), COL["stay20"], unit="")
    written.append("fig_steps_to_stay20")

    # ── ECDF of E_xy ──
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    xs = np.sort(exy); ys = np.arange(1, xs.size + 1) / max(xs.size, 1)
    xhi = max(float(np.percentile(exy, 99.5)) if exy.size else tol_xy * 2, tol_xy * 1.4)
    ax.plot(xs, ys, color=COL["exy"], lw=2.0)
    frac_in = float((exy <= tol_xy).mean()) if exy.size else float("nan")
    ax.axvline(tol_xy, color=C_TOL, ls="--", lw=1.5, label=f"tol {tol_xy:.1f} mm")
    ax.axhline(frac_in, color=C_TOL, ls=":", lw=1.0)
    ax.text(tol_xy, frac_in, f"  {frac_in*100:.1f}% within {tol_xy:.0f} mm", va="bottom",
            ha="left", fontsize=10, color=C_TOL, fontweight="bold")
    ax.set_xlim(0, xhi); ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"$\bar{E}_{xy}$  center error (mm)"); ax.set_ylabel("cumulative fraction")
    ax.set_title(r"Inference: $\bar{E}_{xy}$ empirical CDF")
    ax.legend(loc="lower right"); fig.tight_layout()
    _save(fig, out_dir, "fig_center_error_cdf"); written.append("fig_center_error_cdf")

    # ── bias vs scatter ──
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.scatter(ex, ey, s=7, alpha=0.22, color=COL["exy"], edgecolors="none")
    th = np.linspace(0, 2 * np.pi, 256)
    ax.plot(tol_xy * np.cos(th), tol_xy * np.sin(th), color=C_TOL, ls="--", lw=1.5,
            label=f"tol {tol_xy:.1f} mm")
    mx, my = float(np.mean(ex)), float(np.mean(ey))
    ax.scatter([mx], [my], s=150, color=C_MEAN, marker="X", zorder=5,
               label=f"mean ({mx:+.2f}, {my:+.2f}) mm")
    ax.axhline(0, color="#bbb", lw=0.7); ax.axvline(0, color="#bbb", lw=0.7)
    lim = max(xhi, tol_xy * 1.4)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel(r"signed $e_x$ (mm)"); ax.set_ylabel(r"signed $e_y$ (mm)")
    ax.set_title("Inference: per-episode error (bias vs scatter)")
    ax.legend(loc="upper right"); fig.tight_layout()
    _save(fig, out_dir, "fig_bias_scatter"); written.append("fig_bias_scatter")

    # ── single-value metrics (simple small bar) ──
    _small_bar(out_dir, "fig_success_rate", inf.get("success_rate"),
               "Inference: Stable Success Rate (stay-20)", COL["success"])
    written.append("fig_success_rate")
    _small_bar(out_dir, "fig_near_fail_rate", inf.get("near_fail_rate"),
               "Inference: Near-but-Fail Rate (NFR)", COL["near"])
    written.append("fig_near_fail_rate")

    # ── Robot-obstacle collisions (records from rl_env/obstacle_contacts.py; older runs lack them) ──
    if "obstacle_hits" in rec.files:
        _hit_counts(out_dir, "fig_obstacle_hits", rec["obstacle_hits"],
                    "Inference: Obstacle Hits per Episode", COL["hits"])
        written.append("fig_obstacle_hits")
        _small_bar(out_dir, "fig_obstacle_hit_rate", inf.get("obstacle_hit_episode_rate"),
                   "Inference: Episodes with Obstacle Hit", COL["hit_rate"])
        written.append("fig_obstacle_hit_rate")
    if "contact_pos_object" in rec.files:
        _contact_points(out_dir, "fig_obstacle_contact_points", rec, inf["obstacle_contact_points"],
                        f"Inference: Robot-Obstacle Collisions (random {CONTACT_POINTS_SHOWN}, one point per collision; "
                        f"{len(rec['contact_region'])} contact rows in total)")
        written.append("fig_obstacle_contact_points")
    if "contact_camera_view" in rec.files:
        _contact_camera(out_dir, "fig_obstacle_contact_camera", rec, inf["obstacle_contact_points"],
                        "Inference: Can the Wrist Camera See the Collision?")
        written.append("fig_obstacle_contact_camera")

    return [w + ".png" for w in written]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python3 plot_validation.py <out_dir>", file=sys.stderr)
        sys.exit(1)
    figs = render_all(sys.argv[1])
    print(f"[PLOT] wrote {len(figs)} figures (PNG+PDF) → {sys.argv[1]}")
    for fn in figs:
        print(f"  {fn}")
