# analyze_graph_recovery.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

# Adjust these imports to match your package layout
from scm.WideSCM import WideSCM
from scm.SimpleSCM import SimpleSCM


SCM_MAP = {
    "wide": WideSCM,
    "simple": SimpleSCM,
}


# ---------- Core utilities ----------

def get_scm_and_ground_truth(scm_type: str):
    scm_cls = SCM_MAP[scm_type]
    scm = scm_cls()
    info = scm.get_causal_info()
    A_true = info["adjacency_matrix"]          # (d,d) binary
    var_names = info["variable_names"]         # list of length d
    return scm, A_true.astype(int), var_names


def load_experiment(exp_dir: Path):
    W_pred = np.load(exp_dir / "W.npy")  # shape (d,d)
    cfg_path = exp_dir / "config.json"
    cfg = None
    if cfg_path.exists():
        with open(cfg_path, "r") as f:
            cfg = json.load(f)
    return W_pred, cfg


def vectorize_edges(A_true: np.ndarray, W_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Flatten adjacency matrices into y_true (0/1) and scores for all non-diagonal edges.
    """
    assert A_true.shape == W_pred.shape
    d = A_true.shape[0]

    # Ignore self-edges
    mask = ~np.eye(d, dtype=bool)

    A_bin = (A_true > 0).astype(int)
    y_true = A_bin[mask].ravel()
    scores = np.abs(W_pred)[mask].ravel()

    return y_true, scores


def compute_confusion(A_true: np.ndarray, W_pred: np.ndarray, tau: float):
    """
    Compute TP, FP, FN, TN given a threshold tau on |W_pred|.
    """
    d = A_true.shape[0]
    A_bin = (A_true > 0).astype(int)
    P = (np.abs(W_pred) >= tau).astype(int)

    # No self-edges
    np.fill_diagonal(P, 0)
    np.fill_diagonal(A_bin, 0)

    tp = np.logical_and(P == 1, A_bin == 1).sum()
    fp = np.logical_and(P == 1, A_bin == 0).sum()
    fn = np.logical_and(P == 0, A_bin == 1).sum()
    tn = np.logical_and(P == 0, A_bin == 0).sum()

    return tp, fp, fn, tn


def compute_pr_curve(A_true: np.ndarray, W_pred: np.ndarray):
    """
    Compute precision-recall curve, thresholds, F1, and best-F1 threshold.
    """
    y_true, scores = vectorize_edges(A_true, W_pred)
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)

    # thresholds shape = (len(precisions)-1,)
    # align F1 with thresholds by dropping the last point
    f1 = 2 * precisions * recalls / (precisions + recalls + 1e-8)
    best_idx = np.nanargmax(f1)
    best_f1 = float(f1[best_idx])
    best_prec = float(precisions[best_idx])
    best_rec = float(recalls[best_idx])

    if best_idx == 0:
        best_tau = float(thresholds[0]) if len(thresholds) > 0 else 0.0
    else:
        best_tau = float(thresholds[best_idx - 1])

    return {
        "precisions": precisions,
        "recalls": recalls,
        "thresholds": thresholds,
        "f1": f1,
        "average_precision": float(ap),
        "best": {
            "f1": best_f1,
            "precision": best_prec,
            "recall": best_rec,
            "tau": best_tau,
        },
    }


def structural_hamming_distance(A_true: np.ndarray, P_bin: np.ndarray) -> int:
    """
    Directed SHD: number of differing entries (including both missing and extra edges).
    """
    assert A_true.shape == P_bin.shape
    return int((A_true.astype(int) != P_bin.astype(int)).sum())


# ---------- Plotting ----------

def plot_pr(analysis, out_path: Path, label: str):
    precisions = analysis["precisions"]
    recalls = analysis["recalls"]
    ap = analysis["average_precision"]
    best = analysis["best"]

    plt.figure(figsize=(5, 4))
    plt.plot(recalls, precisions, lw=2, label=f"{label} (AP={ap:.3f})")
    plt.scatter(
        [best["recall"]], [best["precision"]],
        marker="o", s=40, label=f"Best F1={best['f1']:.3f}"
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[plot] Saved PR curve to {out_path}")


def plot_f1_vs_threshold(analysis, out_path: Path):
    f1 = analysis["f1"]
    thresholds = analysis["thresholds"]

    if len(thresholds) == 0:
        print("[plot] No thresholds to plot (degenerate scores).")
        return

    # Align F1 with thresholds (drop last F1 point)
    f1_for_tau = f1[:-1]

    plt.figure(figsize=(5, 4))
    plt.plot(thresholds, f1_for_tau, lw=2)
    plt.xlabel("Threshold (|W_ij|)")
    plt.ylabel("F1 score")
    plt.title("F1 vs Threshold")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[plot] Saved F1-vs-threshold plot to {out_path}")


def plot_adj_matrices(A_true, W_pred, tau, var_names, out_path: Path):
    P_bin = (np.abs(W_pred) >= tau).astype(int)
    np.fill_diagonal(P_bin, 0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    im0 = axes[0].imshow(A_true, vmin=0, vmax=1)
    axes[0].set_title("Ground Truth")
    axes[0].set_xticks(range(len(var_names)))
    axes[0].set_yticks(range(len(var_names)))
    axes[0].set_xticklabels(var_names, rotation=90)
    axes[0].set_yticklabels(var_names)

    im1 = axes[1].imshow(np.abs(W_pred))
    axes[1].set_title("|W_pred| (weights)")
    axes[1].set_xticks(range(len(var_names)))
    axes[1].set_yticks(range(len(var_names)))
    axes[1].set_xticklabels(var_names, rotation=90)
    axes[1].set_yticklabels(var_names)

    im2 = axes[2].imshow(P_bin, vmin=0, vmax=1)
    axes[2].set_title(f"Predicted (τ={tau:.4f})")
    axes[2].set_xticks(range(len(var_names)))
    axes[2].set_yticks(range(len(var_names)))
    axes[2].set_xticklabels(var_names, rotation=90)
    axes[2].set_yticklabels(var_names)

    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[plot] Saved adjacency heatmaps to {out_path}")


def plot_edge_score_hist(A_true, W_pred, out_path: Path):
    y_true, scores = vectorize_edges(A_true, W_pred)

    scores_pos = scores[y_true == 1]
    scores_neg = scores[y_true == 0]

    plt.figure(figsize=(5, 4))
    plt.hist(scores_neg, bins=30, alpha=0.6, label="Non-edges (0)")
    plt.hist(scores_pos, bins=30, alpha=0.6, label="True edges (1)")
    plt.xlabel("|W_ij| score")
    plt.ylabel("Count")
    plt.title("Edge scores: true edges vs non-edges")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[plot] Saved edge-score histogram to {out_path}")


# ---------- Main analysis ----------

def analyze_experiment(exp_dir: Path, scm_type: str = "wide") -> None:
    exp_dir = exp_dir.resolve()
    print(f"[setup] Analyzing experiment directory: {exp_dir}")

    W_pred, cfg = load_experiment(exp_dir)
    _, A_true, var_names = get_scm_and_ground_truth(scm_type)

    assert A_true.shape == W_pred.shape, \
        f"Shape mismatch: A_true {A_true.shape}, W_pred {W_pred.shape}"

    # 1. PR curve + best F1
    analysis = compute_pr_curve(A_true, W_pred)
    best = analysis["best"]
    print(f"[metrics] Average precision (AP): {analysis['average_precision']:.4f}")
    print(
        f"[metrics] Best F1={best['f1']:.4f} at τ={best['tau']:.5f} "
        f"(P={best['precision']:.4f}, R={best['recall']:.4f})"
    )

    # 2. Accuracy, SHD at best threshold
    tp, fp, fn, tn = compute_confusion(A_true, W_pred, best["tau"])
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total > 0 else float("nan")
    A_bin = (A_true > 0).astype(int)
    P_bin = (np.abs(W_pred) >= best["tau"]).astype(int)
    np.fill_diagonal(P_bin, 0)
    shd = structural_hamming_distance(A_bin, P_bin)

    print(f"[metrics] Accuracy at best τ: {accuracy:.4f}")
    print(f"[metrics] Structural Hamming Distance (SHD): {shd}")

    # 3. Save metrics JSON
    metrics = {
        "average_precision": analysis["average_precision"],
        "best": best,
        "accuracy_at_best_tau": float(accuracy),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "shd": int(shd),
    }
    metrics_path = exp_dir / "graph_recovery_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[io] Saved metrics to {metrics_path}")

    # 4. Plots
    plot_pr(analysis, exp_dir / "pr_curve.png", label=exp_dir.name)
    plot_f1_vs_threshold(analysis, exp_dir / "f1_vs_threshold.png")
    plot_adj_matrices(A_true, W_pred, best["tau"], var_names, exp_dir / "adjacency_matrices.png")
    plot_edge_score_hist(A_true, W_pred, exp_dir / "edge_score_hist.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exp-dir",
        type=str,
        required=True,
        help="Path to a single experiment directory (containing W.npy, config.json, etc.)",
    )
    parser.add_argument(
        "--scm-type",
        type=str,
        default="wide",
        choices=list(SCM_MAP.keys()),
        help="Which SCM ground-truth to use (e.g., 'wide' or 'simple').",
    )
    args = parser.parse_args()

    analyze_experiment(Path(args.exp_dir), scm_type=args.scm_type)
