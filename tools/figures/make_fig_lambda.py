"""Training curves for Section IV-D: the Lagrange multiplier of the mechanism controls.
Reads the SB3 text logs (read only) and writes fig_lambda_update.pdf/png and fig_lambda_limit.pdf/png to play_outputs/paper_figures/ (or the given out dir).
  python3 tools/figures/make_fig_lambda.py [out dir]
"""
import re
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "play_outputs" / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)
LOGS = ROOT / "logs"  # training logs written by experiments/train.sh (tools/reproduce.sh names)
SEEDS = (42, 44, 46)
FINAL = {"Clipped SGD (WS-PPO)": 3.91, "Adam (SafePO)": 1.41, "$d=0.01$": 4.23, "$d=0.1$ (WS-PPO)": 3.91, "$d=1.0$": 1.37}
FIGS = {  # output name: [(label, log file pattern with {s}, color, line style)]
    "fig_lambda_update": [
        ("Clipped SGD (WS-PPO)", "Q1_ws-ppo_2x2_seed{s}.log", "#1b7837", "-"),
        ("Adam (SafePO)", "Q2a_ws-ppo_adam_2x2_seed{s}.log", "#c51b7d", "-"),
    ],
    "fig_lambda_limit": [
        ("$d=0.01$", "Q2c_ws-ppo_limit0.01_2x2_seed{s}.log", "#762a83", (0, (3, 2))),
        ("$d=0.1$ (WS-PPO)", "Q1_ws-ppo_2x2_seed{s}.log", "#1b7837", "-"),
        ("$d=1.0$", "Q2c_ws-ppo_limit1.0_2x2_seed{s}.log", "#8c510a", (0, (1, 1.5))),
    ],
}
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9.5, "axes.labelsize": 9.5,
                     "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.0, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 1.3, "pdf.fonttype": 42})


def parse_lambda(path):
    """One value per update: train/lagrangian paired with time/total_timesteps of the same update."""
    steps, lam, group, step = [], [], None, None
    for line in open(path):
        m = re.match(r"\|\s+([A-Za-z_0-9]+/)\s+\|\s+\|", line)
        if m:
            group = m.group(1)
            continue
        m = re.match(r"\|\s+([a-z_0-9]+)\s+\|\s+([-\d.e+]+)\s*\|", line)
        if not m:
            continue
        key, val = m.group(1), float(m.group(2))
        if group == "time/" and key == "total_timesteps":
            step = val
        elif group == "train/" and key == "lagrangian" and step is not None:
            steps.append(step)
            lam.append(val)
            step = None
    return np.array(steps) / 1e6, np.array(lam)


for out, models in FIGS.items():
    fig, b = plt.subplots(1, 1, figsize=(3.5, 1.6))
    for name, pattern, color, style in models:
        runs = [parse_lambda(LOGS / pattern.format(s=sd)) for sd in SEEDS]
        n = min(len(r[0]) for r in runs)
        assert n == 152 and all(np.allclose(r[0][:n], runs[0][0][:n]) for r in runs), (name, n)  # update 1 logs no multiplier
        x = runs[0][0][:n]
        Y = np.stack([r[1][:n] for r in runs])
        mean, sd = Y.mean(0), Y.std(0, ddof=1)
        b.plot(x, mean, color=color, linestyle=style, label=name)
        b.fill_between(x, np.maximum(mean - sd, 0), mean + sd, color=color, alpha=0.15, linewidth=0)
        assert abs(Y[:, -1].mean() - FINAL[name]) < 0.005, (name, Y[:, -1].mean())  # Final lambda of Tables VII and VIII
        print(f"{out:18s} {name:22s} final lambda={Y[:, -1].mean():.2f}+-{Y[:, -1].std(ddof=1):.2f} | at 2M steps={np.interp(2.0, x, mean):.2f}")
    b.set_ylabel("Multiplier $\\lambda$")
    b.set_xlabel("Environment steps (M)")
    b.set_xlim(0, x[-1])
    b.set_ylim(0, 4.5)
    b.set_yticks([0, 2, 4])
    fig.legend(*b.get_legend_handles_labels(), loc="upper center", ncol=len(models), frameon=False, handlelength=1.5,
               columnspacing=0.8, handletextpad=0.35, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{out}.{ext}", dpi=300)
    plt.close(fig)
