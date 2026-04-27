"""
Evaluation utilities: metrics, confusion matrix, ROC curve,
precision-recall curve, and threshold selection.
All functions operate on predicted probabilities, not hard predictions,
so threshold analysis can be performed post-hoc without retraining.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_at_threshold(y_true, y_proba, threshold: float) -> dict:
    """
    Convert probabilities to hard predictions at the given threshold
    and compute all classification metrics.
    Returns a dict of metric name → value.
    """
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "threshold": threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "auc_roc":   roc_auc_score(y_true, y_proba),
    }


def print_metrics(name: str, metrics: dict) -> None:
    """Print a formatted metrics summary for one model at one threshold."""
    print(f"\n{'='*52}")
    print(f"  {name}")
    print(f"  Threshold : {metrics['threshold']:.2f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1        : {metrics['f1']:.4f}")
    print(f"  AUC-ROC   : {metrics['auc_roc']:.4f}")
    print(f"{'='*52}")


def plot_confusion_matrix(
    y_true, y_proba, threshold: float, name: str, ax
) -> None:
    """
    Plot a labelled confusion matrix on the provided axes object.
    Uses predicted probabilities converted at the given threshold.
    """
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(f"{name}\n(threshold={threshold:.2f})", fontsize=11)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No churn", "Churn"])
    ax.set_yticklabels(["No churn", "Churn"])

    # Annotate each cell with its count
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            count = cm[i, j]
            pct   = count / total * 100
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{count}\n({pct:.1f}%)",
                    ha="center", va="center", color=color, fontsize=10)


def plot_roc_curves(results: list, output_path: str) -> None:
    """
    Plot ROC curves for all models on one chart.
    The diagonal dashed line represents random guessing (AUC=0.5).
    A model closer to the top-left corner is better.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    for i, r in enumerate(results):
        fpr, tpr, _ = roc_curve(r["y_true"], r["y_proba"])
        ax.plot(fpr, tpr, color=colors[i], linewidth=2,
                label=f"{r['name']}  (AUC={r['metrics']['auc_roc']:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC=0.500)")
    ax.set_title("ROC curves — all models")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] ROC curve saved → {output_path}")


def plot_precision_recall_curve(
    y_true, y_proba, name: str, output_path: str
) -> float:
    """
    Plot the precision-recall curve for the best model and identify
    the optimal threshold — the point that maximises F1 score.

    This curve is more informative than ROC for imbalanced datasets
    because it focuses entirely on the minority (churn) class.
    Returns the optimal threshold value.
    """
    precision_vals, recall_vals, thresholds = precision_recall_curve(y_true, y_proba)

    # F1 at each threshold point
    f1_vals = (
        2 * precision_vals[:-1] * recall_vals[:-1]
        / (precision_vals[:-1] + recall_vals[:-1] + 1e-8)
    )
    optimal_idx       = np.argmax(f1_vals)
    optimal_threshold = thresholds[optimal_idx]
    optimal_f1        = f1_vals[optimal_idx]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Precision-recall curve
    axes[0].plot(recall_vals, precision_vals, color="#4C72B0", linewidth=2)
    axes[0].scatter(
        recall_vals[optimal_idx], precision_vals[optimal_idx],
        color="#C44E52", zorder=5, s=100,
        label=f"Optimal threshold={optimal_threshold:.2f}\nF1={optimal_f1:.3f}"
    )
    axes[0].axhline(y_true.mean(), color="gray", linestyle="--",
                    linewidth=1, label=f"Baseline precision={y_true.mean():.2f}")
    axes[0].set_title(f"Precision-recall curve — {name}")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # F1 score across thresholds
    axes[1].plot(thresholds, f1_vals, color="#55A868", linewidth=2)
    axes[1].axvline(optimal_threshold, color="#C44E52", linestyle="--",
                    linewidth=1.5, label=f"Optimal={optimal_threshold:.2f}")
    axes[1].set_title(f"F1 score vs threshold — {name}")
    axes[1].set_xlabel("Threshold")
    axes[1].set_ylabel("F1 score")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] PR curve saved → {output_path}")
    print(f"[evaluate] Optimal threshold: {optimal_threshold:.4f}  (F1={optimal_f1:.4f})")

    return float(optimal_threshold)