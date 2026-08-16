"""
Evaluation Measures
=====================
Implements the metrics from Supplementary Section S4:
  Primary:   F1-Score, Intersection over Union (IoU)
  Secondary: Overall Accuracy, Balanced Accuracy, Precision, Recall, Cohen's Kappa
"""

from __future__ import annotations

import torch


def _confusion_counts(y_pred: torch.Tensor, y_true: torch.Tensor, threshold: float = 0.5):
    y_pred_bin = (y_pred >= threshold).float()
    y_true_bin = (y_true >= 0.5).float()

    tp = (y_pred_bin * y_true_bin).sum().item()
    tn = ((1 - y_pred_bin) * (1 - y_true_bin)).sum().item()
    fp = (y_pred_bin * (1 - y_true_bin)).sum().item()
    fn = ((1 - y_pred_bin) * y_true_bin).sum().item()
    return tp, tn, fp, fn


def compute_all_metrics(y_pred: torch.Tensor, y_true: torch.Tensor,
                         threshold: float = 0.5, eps: float = 1e-8) -> dict:
    """
    Args:
        y_pred: predicted probability mask, any shape, values in [0, 1]
        y_true: ground-truth binary mask, same shape, values in {0, 1}
    Returns:
        dict with keys: f1, iou, overall_accuracy, balanced_accuracy,
        precision, recall, kappa
    """
    tp, tn, fp, fn = _confusion_counts(y_pred, y_true, threshold)
    n = tp + tn + fp + fn

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    overall_accuracy = (tp + tn) / (n + eps)
    balanced_accuracy = 0.5 * (tp / (tp + fn + eps) + tn / (tn + fp + eps))

    po = overall_accuracy
    p_flood = (tp + fn) / (n + eps)
    p_pred_flood = (tp + fp) / (n + eps)
    p_nonflood = (tn + fp) / (n + eps)
    p_pred_nonflood = (tn + fn) / (n + eps)
    pe = p_flood * p_pred_flood + p_nonflood * p_pred_nonflood
    kappa = (po - pe) / (1 - pe + eps)

    return {
        "f1": f1,
        "iou": iou,
        "overall_accuracy": overall_accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "kappa": kappa,
    }


class RunningMetrics:
    """Accumulates confusion-matrix counts across batches for epoch-level metrics."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.tp = self.tn = self.fp = self.fn = 0.0

    def update(self, y_pred: torch.Tensor, y_true: torch.Tensor):
        tp, tn, fp, fn = _confusion_counts(y_pred, y_true, self.threshold)
        self.tp += tp
        self.tn += tn
        self.fp += fp
        self.fn += fn

    def compute(self, eps: float = 1e-8) -> dict:
        tp, tn, fp, fn = self.tp, self.tn, self.fp, self.fn
        n = tp + tn + fp + fn

        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * tp / (2 * tp + fp + fn + eps)
        iou = tp / (tp + fp + fn + eps)
        overall_accuracy = (tp + tn) / (n + eps)
        balanced_accuracy = 0.5 * (tp / (tp + fn + eps) + tn / (tn + fp + eps))

        po = overall_accuracy
        p_flood = (tp + fn) / (n + eps)
        p_pred_flood = (tp + fp) / (n + eps)
        p_nonflood = (tn + fp) / (n + eps)
        p_pred_nonflood = (tn + fn) / (n + eps)
        pe = p_flood * p_pred_flood + p_nonflood * p_pred_nonflood
        kappa = (po - pe) / (1 - pe + eps)

        return {
            "f1": f1, "iou": iou, "overall_accuracy": overall_accuracy,
            "balanced_accuracy": balanced_accuracy, "precision": precision,
            "recall": recall, "kappa": kappa,
        }
