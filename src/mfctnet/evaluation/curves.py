from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


@dataclass
class PRCurve:
    precision: np.ndarray
    recall: np.ndarray
    thresholds: np.ndarray
    average_precision: float


def compute_pr_curve(y_true, y_scores) -> PRCurve:
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    return PRCurve(
        precision=precision,
        recall=recall,
        thresholds=thresholds,
        average_precision=float(average_precision_score(y_true, y_scores)),
    )


def _f1_from_pr(precision: np.ndarray, recall: np.ndarray) -> np.ndarray:
    return np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )


def plot_pr_curve(y_true, y_scores, ax: plt.Axes | None = None):
    curve = compute_pr_curve(y_true, y_scores)
    ax = ax or plt.gca()
    ax.plot(curve.recall, curve.precision, lw=2, label=f"AP = {curve.average_precision:.3f}")
    positive_ratio = float(np.mean(y_true))
    ax.axhline(positive_ratio, linestyle="--", color="gray", label=f"Baseline P={positive_ratio:.2f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True)
    ax.legend(loc="lower left")
    return ax


def plot_pr_and_f1_curves(y_true, y_scores, figsize=(14, 6)):
    curve = compute_pr_curve(y_true, y_scores)
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    axes[0].plot(curve.recall, curve.precision, lw=2, color="#007BFF",
                 label=f"PR (AP={curve.average_precision:.3f})")
    positive_ratio = float(np.mean(y_true))
    axes[0].axhline(positive_ratio, linestyle="--", color="gray",
                    label=f"Baseline P={positive_ratio:.2f}")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].grid(True)
    axes[0].legend(loc="lower left")

    thresholds = np.append(0.0, curve.thresholds)
    f1_scores = _f1_from_pr(curve.precision, curve.recall)
    axes[1].plot(thresholds, f1_scores, lw=2, color="#FF9800", label="F1")
    optimal_idx = int(np.argmax(f1_scores))
    axes[1].axvline(thresholds[optimal_idx], color="red", linestyle=":",
                    label=f"opt thr={thresholds[optimal_idx]:.3f}")
    axes[1].plot(thresholds[optimal_idx], f1_scores[optimal_idx], "ro",
                 label=f"max F1={f1_scores[optimal_idx]:.3f}")
    axes[1].set_xlabel("Threshold")
    axes[1].set_ylabel("F1-Score")
    axes[1].grid(True)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    return fig, axes
