"""Training curves for Section IV-C: episodes reaching the 1 mm box for the ablation variants.
Reads the SB3 text logs (read only) and writes fig_ablation.pdf/png to play_outputs/paper_figures/ (or the given out dir).
  python3 tools/figures/make_fig_ablation.py [out dir]
"""
import re
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "play_outputs" / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)
LOGS = ROOT / "logs"  # training logs written by experiments/train.sh (tools/reproduce.sh names)
SEEDS = (42, 44, 46)
MODELS = {  # name: (log file pattern with {s}, color, line style)
    "WS-PPO": ("Q1_ws-ppo_2x2_seed{s}.log", "#1b7837", "-"),
    "$-$ 2$\\times$2 RNM": ("Q1_divc-lag_seed{s}.log", "#762a83", "-"),
    "$-$ Per-axis cost": ("Q2d_ws-ppo_scalar_2x2_seed{s}.log", "#8c510a", "-"),
    "$-$ RNM and safety": ("Q1_divc-ppo_seed{s}.log", "#666666", "-"),
    "Three multipliers": ("Abl_three-multipliers_2x2_seed{s}.log", "#01665e", (0, (3, 2))),
}
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9.5, "axes.labelsize": 9.5,
                     "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.0, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 1.3, "pdf.fonttype": 42})


def parse(path):
    """One value per update: collision/obstacle_hits_per_episode and task/gt_reach_rate, indexed by total_timesteps."""
    steps, hits, reach, group, cur = [], [], [], None, {}
    for line in open(path):
        m = re.match(r"\|\s+([A-Za-z_0-9]+/)\s+\|\s+\|", line)
        if m:
            group = m.group(1)
            continue
        m = re.match(r"\|\s+([a-z_0-9]+)\s+\|\s+([-\d.e+]+)\s*\|", line)
        if not m:
            continue
        key, val = m.group(1), float(m.group(2))
        if group == "collision/" and key == "obstacle_hits_per_episode":
            cur["hits"] = val
        elif group == "task/" and key == "gt_reach_rate":
            cur["reach"] = val
        elif group == "time/" and key == "total_timesteps":
            if {"hits", "reach"} <= cur.keys():
                steps.append(val)
                hits.append(cur["hits"])
                reach.append(cur["reach"])
            cur = {}
    return np.array(steps) / 1e6, np.array(hits), 100 * np.array(reach)


def smooth(y, k=5):
    """Centered moving average (zero phase lag) with edge padding."""
    left = k // 2
    right = k - 1 - left
    return np.convolve(np.pad(y, (left, right), mode="edge"), np.ones(k) / k, mode="valid")


fig, b = plt.subplots(1, 1, figsize=(3.5, 1.9))
for name, (pattern, color, style) in MODELS.items():
    runs = [parse(LOGS / pattern.format(s=s)) for s in SEEDS]
    n = min(len(r[0]) for r in runs)
    assert n == 153, (name, n)
    x = runs[0][0][:n]
    Y = np.stack([smooth(r[2][:n]) for r in runs])
    mean, sd = Y.mean(0), Y.std(0, ddof=1)
    b.plot(x, mean, color=color, linestyle=style, label=name)
    b.fill_between(x, np.maximum(mean - sd, 0), mean + sd, color=color, alpha=0.15, linewidth=0)
    R_raw = np.stack([r[2][:n] for r in runs])
    Sm = np.stack([smooth(r[2][:n]) for r in runs]).mean(0)
    claim = {  # numbers quoted in Section IV-C
        "WS-PPO": lambda: R_raw.mean(0)[x >= 2.5].min() >= 98,
        "Three multipliers": lambda: R_raw.mean(0)[x >= 2.5].min() >= 98,
        "$-$ Per-axis cost": lambda: R_raw.mean(0).max() < 1,
        "$-$ 2$\\times$2 RNM": lambda: Sm.max() < 20,
        "$-$ RNM and safety": lambda: 60 < R_raw[:, -20:].mean() < 70,
    }
    assert claim[name](), name
    print(f"{name:22s} last20 reach={R_raw[:, -20:].mean():.1f}% | min mean reach after 2.5M={R_raw.mean(0)[x >= 2.5].min():.2f}%")
b.set_ylabel("Reaching 1 mm (%)")
b.set_xlabel("Environment steps (M)")
b.set_ylim(-3, 103)
b.set_yticks([0, 50, 100])
b.set_xlim(0, x[-1])
fig.legend(*b.get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, handlelength=1.5,
           columnspacing=0.65, handletextpad=0.35, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.74))
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_ablation.{ext}", dpi=300)
