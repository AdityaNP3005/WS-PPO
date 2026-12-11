"""Training curves for Section IV-B: contacts per episode and episodes reaching the 1 mm box, four models, three seeds.
Reads the SB3 text logs of the final Q1 runs (read only) and writes fig_training.pdf/png to play_outputs/paper_figures/ (or the given out dir).
  python3 tools/figures/make_fig_training.py [out dir]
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
MODELS = {  # name: (log prefix, color, line style). PPO and DivC-PPO colors follow the DivC-PPO paper.
    "PPO": ("Q1_ppo-rnm_2x2", "#c62828", "-"),
    "PPO-Lag": ("Q1_ppo-lag-rnm_2x2", "#e08214", (0, (3, 2))),  # dashed so it stays visible over PPO at 0 % reach
    "DivC-PPO": ("Q1_divc-rnm_2x2", "#2166ac", "-"),
    "WS-PPO": ("Q1_ws-ppo_2x2", "#1b7837", "-"),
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


fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 3.60), sharex=True)
final = {}
for name, (prefix, color, style) in MODELS.items():
    runs = [parse(LOGS / f"{prefix}_seed{s}.log") for s in SEEDS]
    n = min(len(r[0]) for r in runs)
    assert n == 153, (name, n)
    x = runs[0][0][:n]
    for ax, idx, floor in ((a, 1, 1e-2), (b, 2, 0)):
        Y = np.stack([smooth(r[idx][:n]) for r in runs])
        mean, sd = Y.mean(0), Y.std(0, ddof=1)
        lo, hi = np.maximum(mean - sd, floor), mean + sd
        ax.plot(x, np.maximum(mean, floor), color=color, linestyle=style, label=name)
        ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
    H_raw = np.stack([r[1][:n] for r in runs])
    R_raw = np.stack([r[2][:n] for r in runs])
    R_sm = np.stack([smooth(r[2][:n]) for r in runs]).mean(0)
    r50_raw = float(x[np.argmax(R_raw.mean(0) >= 50)]) if (R_raw.mean(0) >= 50).any() else None
    r50_sm = float(x[np.argmax(R_sm >= 50)]) if (R_sm >= 50).any() else None
    final[name] = (
        float(H_raw[:, -20:].mean()),
        float(np.stack([smooth(r[1][:n]) for r in runs]).mean(0)[-1]),
        r50_raw,
        r50_sm,
        float(R_raw.mean(0)[x >= 3.0].min()),
    )
a.set_yscale("log")
a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
a.set_ylabel("Hits per episode")
a.set_title("(a)", fontsize=9.5, pad=3)
b.set_ylabel("Episodes reaching 1 mm (%)")
b.set_title("(b)", fontsize=9.5, pad=3)
b.set_xlabel("Environment steps (M)")
b.set_ylim(-3, 103)
b.set_xlim(0, x[-1])
fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, handlelength=1.5,
           columnspacing=0.65, handletextpad=0.35, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.91))
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_training.{ext}", dpi=300)
for name, (h20, hsm, r50r, r50s, min3) in final.items():
    print(f"{name:10s} | last20_hits={h20:.3f} | end_sm5_hits={hsm:.3f} | r50_raw={r50r} | r50_sm5={r50s} | min_reach>=3M={min3:.2f}%")
