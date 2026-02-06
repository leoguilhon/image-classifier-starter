"""Metrics utilities for evaluation."""
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def compute_metrics(y_true: List[int], y_pred: List[int], class_names: List[str]) -> Dict[str, Any]:
    """Compute accuracy, confusion matrix, and per-class metrics."""
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(acc),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def format_metrics_for_console(metrics: Dict[str, Any]) -> str:
    """Create a compact string for console output."""
    acc = metrics.get("accuracy", 0.0)
    return f"accuracy={acc:.4f}"
