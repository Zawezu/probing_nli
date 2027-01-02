"""Export Experiment 1 pickle results to per-layer CSVs and print range checks.

Reads .pkl files from data/experiment_results/experiment_1 (leaving existing CSVs
in data/csvs/ and ../probing_plotting/ untouched), writes one CSV per requested
metric to data/csvs/probe_performance/ via save_to_csv, and prints a summary of
columns, layer range, and min/max values so plot y-limits can be verified.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Ensure the repository root is on sys.path even when this script lives in a subdirectory.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment_common_code import save_to_csv
from utils import EXPERIMENT_RESULTS_FOLDER, PROBE_PERFORMANCE_CSVS_FOLDER

DEFAULT_RESULTS_DIR = REPO_ROOT / EXPERIMENT_RESULTS_FOLDER / "experiment_1"
DEFAULT_OUTPUT_DIR = REPO_ROOT / PROBE_PERFORMANCE_CSVS_FOLDER
DEFAULT_METRICS = ["f1", "marginal_f1"]

# Current hardcoded y-axis limits in ../probing_plotting/plot_probes.py
PLOT_YLIMS: dict[str, tuple[float, float]] = {
    "f1": (0.45, 0.95),
    "marginal_f1": (-0.25, 0.4),
}


def summarize_csv(csv_path: Path, metric: str) -> None:
    """Print shape, layer range, min/max values, and y-limit clipping check."""
    df = pd.read_csv(csv_path)
    value_cols = [c for c in df.columns if c != "layer"]
    values = df[value_cols]

    global_min = float(values.min().min())
    global_max = float(values.max().max())
    layer_min = int(df["layer"].min())
    layer_max = int(df["layer"].max())

    print(f"Wrote {csv_path}")
    print(f"  layers : {layer_min}-{layer_max} ({len(df)} rows)")
    print(f"  columns: {len(value_cols)}")
    print(f"  range  : [{global_min:.4f}, {global_max:.4f}]")

    if metric in PLOT_YLIMS:
        lo, hi = PLOT_YLIMS[metric]
        below = [c for c in value_cols if values[c].min() < lo]
        above = [c for c in value_cols if values[c].max() > hi]
        if below or above:
            print(f"  ylim {PLOT_YLIMS[metric]} CLIPPED:")
            if below:
                print(f"    below {lo}: {', '.join(below)}")
            if above:
                print(f"    above {hi}: {', '.join(above)}")
        else:
            print(f"  ylim {PLOT_YLIMS[metric]} OK (no clipping)")

    # Show per-model min/max grouped by the third comma-separated field (model name).
    by_model: dict[str, list[str]] = {}
    for col in value_cols:
        parts = col.split(",")
        model = parts[2] if len(parts) >= 3 else col
        by_model.setdefault(model, []).append(col)

    print("  by model:")
    for model in sorted(by_model):
        cols = by_model[model]
        m_min = float(values[cols].min().min())
        m_max = float(values[cols].max().max())
        print(f"    {model}: {len(cols)} cols, [{m_min:.4f}, {m_max:.4f}]")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Experiment 1 .pkl results to per-layer CSVs."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Folder containing Experiment 1 .pkl files (default: {DEFAULT_RESULTS_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination folder for CSVs (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Split to export (default: test).",
    )
    parser.add_argument(
        "--probe-type",
        default="lr",
        help="Probe type filter passed to save_to_csv (default: lr).",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=DEFAULT_METRICS,
        help="Metric keys to export (default: f1 marginal_f1).",
    )
    args = parser.parse_args()

    for metric in args.metrics:
        csv_path = Path(
            save_to_csv(
                split=args.split,
                metric=metric,
                folder=str(args.results_dir),
                probe_type=args.probe_type,
                output_folder=str(args.output_dir),
            )
        )
        summarize_csv(csv_path, metric)


if __name__ == "__main__":
    main()
