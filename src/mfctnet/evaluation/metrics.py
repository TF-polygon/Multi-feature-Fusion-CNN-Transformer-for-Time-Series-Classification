from __future__ import annotations

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def macro_accuracy(y_true, y_pred) -> float:
    return float(accuracy_score(y_true, y_pred))


def macro_precision(y_true, y_pred) -> float:
    return float(precision_score(y_true, y_pred, average="macro", zero_division=0))


def macro_recall(y_true, y_pred) -> float:
    return float(recall_score(y_true, y_pred, average="macro", zero_division=0))


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def classification_summary(y_true, y_pred) -> dict:
    return {
        "accuracy": macro_accuracy(y_true, y_pred),
        "precision": macro_precision(y_true, y_pred),
        "recall": macro_recall(y_true, y_pred),
        "f1": macro_f1(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "report": classification_report(y_true, y_pred, zero_division=0),
    }
