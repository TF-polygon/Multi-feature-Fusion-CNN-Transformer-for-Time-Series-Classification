from __future__ import annotations

from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix


def plot_learning_curves(
    train_logs: Sequence[dict] | pd.DataFrame,
    valid_logs: Sequence[dict] | pd.DataFrame,
    figsize=(13, 6),
):
    train_df = pd.DataFrame(train_logs)
    valid_df = pd.DataFrame(valid_logs)
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    axes[0].plot(train_df["Train Loss"], label="Train", linewidth=2)
    axes[0].plot(valid_df["Val Loss"], label="Validation", linewidth=2)
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Loss")
    axes[0].legend(loc="best")
    axes[1].plot(train_df["Train Accuracy"], label="Train", linewidth=2)
    axes[1].plot(valid_df["Val Accuracy"], label="Validation", linewidth=2)
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(loc="best")
    fig.tight_layout()
    return fig, axes


def plot_confusion_matrix(y_true, y_pred, labels: Sequence[str] | None = None, figsize=(8, 7)):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels or "auto",
        yticklabels=labels or "auto",
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    return fig, ax


def plot_cluster_distribution(
    raw_scaled: np.ndarray,
    labels: np.ndarray,
    cluster_centers: np.ndarray | None = None,
    palette: Sequence[str] = ("#4169E1", "#1EB432", "#FF6F61", "#F4B400"),
    figsize=(25, 10),
):
    raw = np.squeeze(raw_scaled, -1) if raw_scaled.ndim == 3 else raw_scaled
    unique = sorted(np.unique(labels).tolist())
    fig, axes = plt.subplots(1, len(unique), figsize=figsize, squeeze=False)
    for i, label in enumerate(unique):
        ax = axes[0, i]
        members = raw[labels == label]
        ax.plot(members.T, c=palette[i % len(palette)], alpha=0.002, linewidth=1)
        if cluster_centers is not None:
            center = np.squeeze(cluster_centers[label])
            ax.plot(center, c="orange", linewidth=5)
        ax.set_title(f"Cluster {label}", fontsize=20)
    fig.tight_layout()
    return fig, axes


def plot_tsne(
    raw_scaled: np.ndarray,
    labels: np.ndarray,
    perplexity: int = 30,
    random_state: int = 123,
    palette: str = "binary",
    figsize=(17, 12),
):
    flat = raw_scaled.reshape(raw_scaled.shape[0], -1)
    embedded = TSNE(n_components=2, perplexity=perplexity, random_state=random_state).fit_transform(flat)
    df = pd.DataFrame(embedded, columns=["TSNE 1", "TSNE 2"])
    df["Cluster"] = pd.Categorical(labels)
    fig, ax = plt.subplots(figsize=figsize)
    sns.scatterplot(
        x="TSNE 1",
        y="TSNE 2",
        hue="Cluster",
        palette=palette,
        data=df,
        legend=False,
        alpha=0.5,
        s=75,
        ax=ax,
    )
    ax.grid(False)
    fig.tight_layout()
    return fig, ax


def plot_score_distribution(
    scores_by_window: dict[int, np.ndarray],
    k_values: Iterable[int],
    ylabel: str,
    figsize=(8, 5),
):
    fig, ax = plt.subplots(figsize=figsize)
    k_values = list(k_values)
    for window, scores in scores_by_window.items():
        ax.plot(k_values, scores, marker="o", label=f"W={window}")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    return fig, ax


def plot_elbow(k_values: Sequence[int], wcss: Sequence[float], elbow_k: int | None = None, figsize=(8, 6)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(k_values, wcss, marker="o", linestyle="-", color="black")
    if elbow_k is not None:
        idx = list(k_values).index(elbow_k)
        ax.plot(elbow_k, wcss[idx], marker="X", markersize=12, color="red",
                label=f"Elbow K={elbow_k}")
        ax.axvline(elbow_k, color="red", linestyle="--", linewidth=1, alpha=0.7)
        ax.legend(fontsize=12)
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Inertia (WCSS)")
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    return fig, ax


def plot_learning_rate_schedule(
    schedule_fn,
    total_epochs: int,
    cycle_length: int,
    eta_min: float,
    eta_max: float,
    figsize=(10, 4),
):
    epochs = np.arange(total_epochs + 1)
    lrs = [schedule_fn(t % cycle_length, cycle_length, eta_min, eta_max) for t in epochs]
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(epochs, lrs, color="black", linewidth=1)
    for epoch in range(0, total_epochs, cycle_length):
        ax.axvline(epoch, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        if epoch != 0:
            ax.scatter(epoch, eta_max, color="r", s=25, zorder=5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    fig.tight_layout()
    return fig, ax
