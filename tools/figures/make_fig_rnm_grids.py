"""Visualization of the five RNM grid resolutions (1x1, 2x2, 2x4, 3x4, 6x8) on a real eye-in-hand camera frame.

Single-column IEEE layout (3 panels on top, 2 centered on bottom).
Reads a captured eye-in-hand RGB frame and its exact 60 x 80 per-point nearness array (from rl_env/perception/pointcloud.py)
and writes fig_rnm_grids.pdf/png to play_outputs/paper_figures/ (or the given out dir).
  python3 tools/figures/make_fig_rnm_grids.py [out dir]
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "play_outputs" / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)
CELLS_NPZ = ROOT / "play_outputs" / "rnm_cells" / "call040.npz"  # tools/reproduce.sh cells

GRIDS = [
    (1, 1, "(a) 1$\\times$1", False),
    (2, 2, "(b) 2$\\times$2 (WS-PPO)", True),
    (2, 4, "(c) 2$\\times$4", False),
    (3, 4, "(d) 3$\\times$4", False),
    (6, 8, "(e) 6$\\times$8", False),
]

PX = 8  # stride: one cell = 8 x 8 pixels; 60 x 80 cells cover image rows 0..479
INK, MUTED, WSPPO_GREEN = "#0b0b0b", "#52514e", "#1b7837"

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "pdf.fonttype": 42,
})

z = np.load(CELLS_NPZ)
cells = z["cells"]  # shape (60, 80)
rgb = z["rgb"]      # shape (640, 640, 3)
assert cells.shape == (60, 80) and rgb.shape == (640, 640, 3), (cells.shape, rgb.shape)

overlay_cmap = LinearSegmentedColormap.from_list("nearness_overlay", ["#ffffff00", "#d9480f"])
nearness_img = np.kron(cells, np.ones((PX, PX)))

# Exact geometry in inches for single-column IEEE width (3.5 in)
FIG_W = 3.50
MARGIN_X = 0.03
GAP_X = 0.08
PANEL_S = (FIG_W - 2 * MARGIN_X - 2 * GAP_X) / 3.0  # ~1.09 in square panels

TITLE_H = 0.23
ROW_GAP = 0.27
BOTTOM_PAD = 0.04
FIG_H = TITLE_H + PANEL_S + ROW_GAP + PANEL_S + BOTTOM_PAD

fig = plt.figure(figsize=(FIG_W, FIG_H))

# Compute exact normalized [left, bottom, width, height] for 3 top + 2 centered bottom panels
pw = PANEL_S / FIG_W
ph = PANEL_S / FIG_H
y_bot_row = BOTTOM_PAD / FIG_H
y_top_row = y_bot_row + ph + ROW_GAP / FIG_H

top_xs = [(MARGIN_X + i * (PANEL_S + GAP_X)) / FIG_W for i in range(3)]
bot_span = 2 * PANEL_S + GAP_X
bot_x0 = (FIG_W - bot_span) / 2.0
bot_xs = [(bot_x0 + i * (PANEL_S + GAP_X)) / FIG_W for i in range(2)]

positions = [
    [top_xs[0], y_top_row, pw, ph],
    [top_xs[1], y_top_row, pw, ph],
    [top_xs[2], y_top_row, pw, ph],
    [bot_xs[0], y_bot_row, pw, ph],
    [bot_xs[1], y_bot_row, pw, ph],
]

for idx, ((r, k, title, is_ref), rect) in enumerate(zip(GRIDS, positions)):
    ax = fig.add_axes(rect)
    ax.imshow(rgb, interpolation="none")
    ax.imshow(
        nearness_img, cmap=overlay_cmap, vmin=0.0, vmax=1.0, alpha=0.55,
        extent=(0, 640, 480, 0), interpolation="none",
    )
    # Excluded gripper band (rows 480..639)
    ax.axhspan(480, 640, color="#334155", alpha=0.52, lw=0)
    ax.axhline(480, color="white", lw=0.9)

    h, w = 480.0 / r, 640.0 / k
    values = cells.reshape(r, 60 // r, k, 80 // k).max(axis=(1, 3))
    assert values.shape == (r, k)

    lw = 0.65 if (r, k) == (6, 8) else 0.95
    for i in range(1, r):
        ax.plot([0, 640], [i * h, i * h], color="white", lw=lw)
    for j in range(1, k):
        ax.plot([j * w, j * w], [0, 480], color="white", lw=lw)

    # Uniform 8.0 pt region values (matching IEEE 8 pt table/caption text)
    if (r, k) != (6, 8):
        pad = 0.14 if k <= 2 else 0.04
        for i in range(r):
            for j in range(k):
                ax.text(
                    (j + 0.5) * w, (i + 0.5) * h, f"{values[i, j]:.2f}",
                    ha="center", va="center", fontsize=8.0, color="#0f172a",
                    bbox=dict(boxstyle=f"round,pad={pad}", fc="white", ec="none", alpha=0.86),
                )

    if idx == 0:
        ax.text(
            320, 560, "Gripper rows",
            ha="center", va="center", fontsize=7.5, color="white", fontweight="bold",
        )

    ax.set_xlim(0, 640)
    ax.set_ylim(640, 0)
    ax.set_xticks([])
    ax.set_yticks([])

    if is_ref:
        ax.set_title(title, fontsize=8.8, fontweight="bold", color=WSPPO_GREEN, pad=4.0)
        for sp in ax.spines.values():
            sp.set_edgecolor(WSPPO_GREEN)
            sp.set_linewidth(1.4)
    else:
        ax.set_title(title, fontsize=8.8, color=INK, pad=4.0)
        for sp in ax.spines.values():
            sp.set_edgecolor(MUTED)
            sp.set_linewidth(0.65)

for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_rnm_grids.{ext}", dpi=300)

print(f"Wrote 1-col (3+2, no colorbar) fig_rnm_grids.pdf/png ({FIG_W:.2f} x {FIG_H:.2f} in, panel={PANEL_S:.2f} in)")
