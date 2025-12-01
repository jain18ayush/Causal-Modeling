# aggregate_metrics_plot.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import math

import matplotlib.pyplot as plt
import pandas as pd


def safe_read_json(path: Path) -> Optional[dict]:
    try:
        with path.open("r") as f:
            return json.load(f)
    except Exception:
        return None


def summarize_config(cfg: dict) -> Tuple[int, int, int]:
    """
    Returns:
      num_active_vars: number of variables with count > 0
      per_var_count_mode: mode (most common value) of counts among active vars (0 if none)
      total_pairs: sum of counts (across vars)
    """
    pvc = cfg.get("per_var_counts", {})
    if not isinstance(pvc, dict) or len(pvc) == 0:
        return (0, 0, 0)

    counts = list(pvc.values())
    total_pairs = sum(counts)

    active_counts = [c for c in counts if c > 0]
    num_active = len(active_counts)

    if num_active == 0:
        return (0, 0, total_pairs)

    # mode of active counts
    freq: Dict[int, int] = {}
    for c in active_counts:
        freq[c] = freq.get(c, 0) + 1
    per_var_mode = max(freq.items(), key=lambda kv: (kv[1], kv[0]))[0]

    return (num_active, per_var_mode, total_pairs)


def infer_x_axis(rows: List[dict], prefer: str = "auto") -> Tuple[str, List[float]]:
    """
    Decide what to use as x-axis from the aggregated rows.
    prefer ∈ {"auto","per_var_count","num_active_vars","total_pairs"}.
    Strategy:
      - auto: if num_active_vars varies and per_var_count_mode is (almost) constant → x = num_active_vars
              elif per_var_count_mode varies and num_active_vars is (almost) constant → x = per_var_count
              else → x = total_pairs
    """
    num_active_vars = [r["num_active_vars"] for r in rows]
    per_var_count = [r["per_var_count_mode"] for r in rows]
    total_pairs = [r["total_pairs"] for r in rows]

    def varies(xs):  # more than one unique value
        return len({x for x in xs}) > 1

    if prefer == "per_var_count":
        return "per_var_count", per_var_count
    if prefer == "num_active_vars":
        return "num_active_vars", num_active_vars
    if prefer == "total_pairs":
        return "total_pairs", total_pairs

    # auto
    if varies(num_active_vars) and not varies(per_var_count):
        return "num_active_vars", num_active_vars
    if varies(per_var_count) and not varies(num_active_vars):
        return "per_var_count", per_var_count
    # fall back
    return "total_pairs", total_pairs


def collect_runs(root_dir: Path) -> pd.DataFrame:
    """
    Walk one level under root_dir; for each subdir with graph_recovery_metrics.json,
    read metrics + config and return a tidy dataframe.
    """
    rows = []
    for p in sorted(root_dir.iterdir()):
        if not p.is_dir():
            continue
        met_path = p / "graph_recovery_metrics.json"
        cfg_path = p / "config.json"
        if not met_path.exists():
            continue

        metrics = safe_read_json(met_path) or {}
        cfg = safe_read_json(cfg_path) or {}

        num_active, per_var_mode, total_pairs = summarize_config(cfg)

        row = {
            "exp_dir": str(p),
            "exp_name": p.name,
            # x-axis helpers
            "num_active_vars": num_active,
            "per_var_count_mode": per_var_mode,
            "total_pairs": total_pairs,
            # metrics
            "average_precision": metrics.get("average_precision", float("nan")),
            "best_f1": metrics.get("best", {}).get("f1", float("nan")),
            "best_precision": metrics.get("best", {}).get("precision", float("nan")),
            "best_recall": metrics.get("best", {}).get("recall", float("nan")),
            "best_tau": metrics.get("best", {}).get("tau", float("nan")),
            "accuracy_at_best_tau": metrics.get("accuracy_at_best_tau", float("nan")),
            "shd": metrics.get("shd", float("nan")),
            "tp": metrics.get("tp", 0),
            "fp": metrics.get("fp", 0),
            "fn": metrics.get("fn", 0),
            "tn": metrics.get("tn", 0),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # infer x-axis
    x_name, x_vals = infer_x_axis(rows, prefer="auto")
    df["x"] = x_vals
    df["x_axis"] = x_name

    # sort by x (stable)
    df = df.sort_values(by=["x", "exp_name"]).reset_index(drop=True)
    return df


def plot_series(df: pd.DataFrame, out_dir: Path, title_suffix: str = ""):
    """
    Plots key metrics vs inferred x-axis and writes PNGs (and a CSV).
    """
    if df.empty:
        print("[warn] No runs found to plot.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    x_name = df["x_axis"].iloc[0]
    x_label = {
        "per_var_count": "Interventions per active variable",
        "num_active_vars": "Number of intervened variables",
        "total_pairs": "Total interventional pairs (sum)"
    }.get(x_name, x_name)

    # aggregate by x: mean + std (in case you run multiple seeds per x)
    agg = df.groupby("x").agg({
        "average_precision": ["mean", "std"],
        "best_f1": ["mean", "std"],
        "accuracy_at_best_tau": ["mean", "std"],
        "shd": ["mean", "std"],
        "best_precision": ["mean", "std"],
        "best_recall": ["mean", "std"]
    }).reset_index()

    # flatten columns
    agg.columns = ["x"] + ["_".join(c).strip("_") for c in agg.columns[1:]]

    # save CSV
    csv_path = out_dir / "aggregated_metrics.csv"
    agg.to_csv(csv_path, index=False)
    print(f"[write] {csv_path}")

    def line_with_error(y_mean, y_std, ylabel, filename):
        plt.figure(figsize=(6, 4))
        plt.plot(agg["x"], agg[y_mean], marker="o")
        if y_std in agg.columns and not agg[y_std].isna().all():
            plt.fill_between(
                agg["x"],
                agg[y_mean] - agg[y_std],
                agg[y_mean] + agg[y_std],
                alpha=0.2
            )
        plt.xlabel(x_label)
        plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3)
        title = f"{ylabel} vs {x_label}"
        if title_suffix:
            title += f" — {title_suffix}"
        plt.title(title)
        plt.tight_layout()
        out_path = out_dir / filename
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[plot] {out_path}")

    # Core plots
    line_with_error("best_f1_mean", "best_f1_std", "Best F1", "best_f1.png")
    line_with_error("average_precision_mean", "average_precision_std", "Average Precision (AP)", "average_precision.png")
    line_with_error("accuracy_at_best_tau_mean", "accuracy_at_best_tau_std", "Accuracy @ best τ", "accuracy_at_best_tau.png")
    line_with_error("shd_mean", "shd_std", "Structural Hamming Distance (lower is better)", "shd.png")
    line_with_error("best_precision_mean", "best_precision_std", "Precision @ best F1", "best_precision.png")
    line_with_error("best_recall_mean", "best_recall_std", "Recall @ best F1", "best_recall.png")

    # Also write the raw table of runs for traceability
    runs_csv = out_dir / "runs_raw.csv"
    df.to_csv(runs_csv, index=False)
    print(f"[write] {runs_csv}")

    # Quick console summary
    print("\n[summary]")
    print(agg.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments-dir", type=str, required=True,
                    help="Directory containing experiment subfolders with graph_recovery_metrics.json and config.json")
    ap.add_argument("--out-dir", type=str, default="plots",
                    help="Where to save plots/CSVs")
    ap.add_argument("--title", type=str, default="",
                    help="Optional title suffix for the plots")
    args = ap.parse_args()

    root = Path(args.experiments_dir).resolve()
    out = Path(args.out_dir).resolve()

    df = collect_runs(root)
    if df.empty:
        print(f"[error] No experiments found in: {root}")
        return

    # Print x-axis guess
    print(f"[info] Inferred x-axis: {df['x_axis'].iloc[0]}")
    plot_series(df, out, title_suffix=args.title)


if __name__ == "__main__":
    main()
