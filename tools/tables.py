"""Tables of the WS-PPO paper from validator outputs (no Isaac, no GPU).

    python3 tools/tables.py [ROOT]          ROOT default: play_outputs

Every cell is the mean over seeds 42, 44, 46 with the sample standard deviation across seeds. Run names follow
tools/reproduce.sh: <ROOT>/<NAME>_seed<seed>/inference/inference_metrics.json, and the Q3 results
<ROOT>/Q3_ws-ppo_robustness_2x2/<condition>/<run dir>_seed<seed>_policy/inference_metrics.json.
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "play_outputs")
SEEDS = (42, 44, 46)
COLUMNS = ("Collision-free success (%)", "Approach success (%)", "Hits per episode", "Mean 3-D error (mm)",
           "Median 3-D error (mm)")
NOMINAL = {"WS-PPO": "Q1_ws-ppo_2x2", "DivC-PPO": "Q1_divc-rnm_2x2", "PPO": "Q1_ppo-rnm_2x2",
           "PPO-Lag": "Q1_ppo-lag-rnm_2x2"}
ABLATION = {"WS-PPO": "Q1_ws-ppo_2x2", "- 2x2 RNM": "Q1_divc-lag", "- Per-axis cost": "Q2d_ws-ppo_scalar_2x2",
            "- RNM and safety": "Q1_divc-ppo", "Three multipliers": "Abl_three-multipliers_2x2"}
MULTIPLIER = {"Clipped SGD (WS-PPO)": "Q1_ws-ppo_2x2", "Adam (SafePO)": "Q2a_ws-ppo_adam_2x2"}
COST_LIMIT = {f"d = {d}": f"Q2c_ws-ppo_limit{d}_2x2" for d in ("0.01", "1.0")}
COST_LIMIT["d = 0.1 (WS-PPO)"] = "Q1_ws-ppo_2x2"
GRID = {g: f"Grid_ws-ppo_{g}" for g in ("1x1", "2x4", "3x4", "6x8")}
GRID["2x2 (WS-PPO)"] = "Q1_ws-ppo_2x2"
Q3 = {"Side and rear posts": ("posts_t1", "posts_t2", "posts_t3", "posts_t4"),
      "Front-post shift": ("front_out3", "front_out2", "front_out1", "front_in1", "front_in2", "front_in3"),
      "Depth noise (mm)": ("rnm_noise1", "rnm_noise2", "rnm_noise5", "rnm_noise10"),
      "Blinded RNM points (%)": ("rnm_box5", "rnm_box15", "rnm_box25")}


def row(metrics):
    """Five paper columns of one validator run."""
    m = metrics["inference_deterministic"]
    return (100 * m["success_collision_free_rate"], 100 * m["success_rate"], m["obstacle_hits_per_episode"]["mean"],
            m["norm_mm"]["mean"], m["norm_mm"]["median"])


def seed_rows(paths):
    rows = {}
    for path in paths:
        d = json.loads(Path(path).read_text())
        rows[d["model_seed"]] = row(d)
    missing = [s for s in SEEDS if s not in rows]
    return None if missing else np.array([rows[s] for s in SEEDS])


def fmt(values):
    digits = (1, 1, 3, 1, 2)
    return [f"{v.mean():.{n}f} ± {v.std(ddof=1):.{n}f}" for v, n in zip(values.T, digits)]


def table(title, models):
    print(f"\n### {title}\n\n| Model | " + " | ".join(COLUMNS) + " |\n|---|" + "---|" * len(COLUMNS))
    for label, name in models.items():
        values = seed_rows([ROOT / f"{name}_seed{s}/inference/inference_metrics.json" for s in SEEDS
                            if (ROOT / f"{name}_seed{s}/inference/inference_metrics.json").is_file()])
        print(f"| {label} | " + (" | ".join(fmt(values)) if values is not None else "missing seeds") + " |")


def q3_tables():
    q3 = ROOT / "Q3_ws-ppo_robustness_2x2"
    for title, conditions in Q3.items():
        print(f"\n### Q3: {title} (WS-PPO)\n\n| Condition | " + " | ".join(COLUMNS) + " |\n|---|" + "---|" * len(COLUMNS))
        for c in conditions:
            paths = [p for p in glob.glob(str(q3 / c / "*/inference_metrics.json"))
                     if re.search(r"_seed(42|44|46)_policy/", p) or json.loads(Path(p).read_text())["model_seed"] in SEEDS]
            values = seed_rows(paths)
            print(f"| {c} | " + (" | ".join(fmt(values)) if values is not None else "missing seeds") + " |")


if __name__ == "__main__":
    table("Nominal results", NOMINAL)
    table("Ablation", ABLATION)
    table("Multiplier update rule", MULTIPLIER)
    table("Cost limit", COST_LIMIT)
    table("RNM grid resolution", GRID)
    q3_tables()
