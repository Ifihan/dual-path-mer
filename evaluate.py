"""Metrics matching CausalNet: pooled ACC, WAR, UAR, WF1, UF1, confusion matrix, per-class."""
import numpy as np
from sklearn.metrics import (accuracy_score, recall_score, f1_score,
                             confusion_matrix, precision_recall_fscore_support)

from config import CLASS_NAMES


def compute_metrics(y_true, y_pred):
    # Pooled predictions -> the five CausalNet metrics (UF1/UAR headline) + per-class.
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(CLASS_NAMES)))
    pc_p, pc_r, pc_f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return dict(
        acc=accuracy_score(y_true, y_pred),
        war=recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        uar=recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        wf1=f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        uf1=f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        per_class_recall={CLASS_NAMES[i]: float(pc_r[i]) for i in labels},
        per_class_f1={CLASS_NAMES[i]: float(pc_f[i]) for i in labels},
        confusion=confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    )


def format_metrics(m):
    return (f"UF1={m['uf1']:.4f} UAR={m['uar']:.4f} ACC={m['acc']:.4f} "
            f"WF1={m['wf1']:.4f} WAR={m['war']:.4f}")
