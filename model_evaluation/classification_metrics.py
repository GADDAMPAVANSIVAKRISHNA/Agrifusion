"""Classification metrics module with honest unavailable-task handling.

Provides genuine scikit-learn classification evaluation utilities (accuracy,
precision/recall/F1 macro/micro/weighted, per-class metrics, confusion matrix,
sensitivity/specificity, ROC-AUC, PR curves) when labeled test classification data
and trained models exist, while clearly reporting 'Not Evaluated' otherwise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def evaluate_classification(
    y_true: np.ndarray | list[int] | list[str],
    y_pred: np.ndarray | list[int] | list[str],
    *,
    y_prob: np.ndarray | None = None,
    labels: list[Any] | None = None,
) -> dict[str, Any]:
    """Compute complete classification evaluation metrics without fabricating missing values."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError(f"Invalid classification inputs: y_true={yt.shape}, y_pred={yp.shape}")

    class_labels = list(labels) if labels is not None else sorted(np.unique(np.concatenate([yt, yp])).tolist())
    cm = confusion_matrix(yt, yp, labels=class_labels)

    acc = float(accuracy_score(yt, yp))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        yt, yp, labels=class_labels, average="macro", zero_division=0
    )
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
        yt, yp, labels=class_labels, average="micro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        yt, yp, labels=class_labels, average="weighted", zero_division=0
    )
    report_dict = classification_report(
        yt, yp, labels=class_labels, output_dict=True, zero_division=0
    )

    per_class: list[dict[str, Any]] = []
    total = float(cm.sum())
    for i, lbl in enumerate(class_labels):
        tp = float(cm[i, i])
        fn = float(cm[i, :].sum() - tp)
        fp = float(cm[:, i].sum() - tp)
        tn = float(total - tp - fn - fp)
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        cls_key = str(lbl)
        cls_stats = report_dict.get(cls_key, {})
        per_class.append({
            "class_label": cls_key,
            "support": int(cm[i, :].sum()),
            "precision": float(cls_stats.get("precision", 0.0)),
            "recall_sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "f1_score": float(cls_stats.get("f1-score", 0.0)),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        })

    roc_auc: float | None = None
    roc_data: dict[str, Any] | None = None
    pr_data: dict[str, Any] | None = None
    if y_prob is not None and len(np.unique(yt)) >= 2:
        prob = np.asarray(y_prob, dtype=np.float64)
        if len(class_labels) == 2 and (prob.ndim == 1 or prob.shape[1] == 2):
            pos_scores = prob if prob.ndim == 1 else prob[:, 1]
            pos_label = class_labels[1]
            y_bin = (yt == pos_label).astype(int)
            roc_auc = float(roc_auc_score(y_bin, pos_scores))
            fpr, tpr, _ = roc_curve(y_bin, pos_scores)
            prec, rec, _ = precision_recall_curve(y_bin, pos_scores)
            roc_data = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
            pr_data = {"precision": prec.tolist(), "recall": rec.tolist()}
        elif prob.ndim == 2 and prob.shape[1] == len(class_labels):
            roc_auc = float(roc_auc_score(yt, prob, multi_class="ovr", average="macro", labels=class_labels))

    return {
        "status": "Evaluated",
        "n_samples": int(len(yt)),
        "labels": [str(l) for l in class_labels],
        "accuracy": acc,
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_micro": float(p_micro),
        "recall_micro": float(r_micro),
        "f1_micro": float(f1_micro),
        "precision_weighted": float(p_weighted),
        "recall_weighted": float(r_weighted),
        "f1_weighted": float(f1_weighted),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "classification_report": report_dict,
        "roc_curve": roc_data,
        "pr_curve": pr_data,
    }


def unavailable_classification_result(
    *,
    task_name: str,
    reason: str,
    dataset_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return explicit honest 'Not Evaluated' metadata for missing classification models/labels."""
    return {
        "task_name": task_name,
        "status": "Not Evaluated",
        "accuracy": None,
        "precision_macro": None,
        "recall_macro": None,
        "f1_macro": None,
        "precision_weighted": None,
        "recall_weighted": None,
        "f1_weighted": None,
        "roc_auc": None,
        "confusion_matrix": None,
        "per_class": [],
        "reason": reason,
        "dataset_summary": dataset_summary or {},
    }
