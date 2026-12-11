"""CPU check: the TensorBoard reader refuses an empty run dir (an empty path would glob every run below the cwd)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.training_plots import load_run_scalars  # noqa: E402

try:
    load_run_scalars("")
except FileNotFoundError:
    print("[RESULT] empty run dir refused")
else:
    raise SystemExit("empty run dir accepted")
