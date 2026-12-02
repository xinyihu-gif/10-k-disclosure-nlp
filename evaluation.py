"""
Evaluation helpers shared by the scripts.

The historical experiments selected hyperparameters with binary F1 for label 1
(scikit-learn's default pos_label=1) and reported test accuracy and that F1.
Those values are kept unchanged. The functions below add class-specific and
class-balanced metrics that make the meaning of each class explicit:

    label 0 = positive return
    label 1 = zero or negative return

All metrics are computed from the 2 x 2 confusion matrix
[[TN, FP], [FN, TP]] with rows = true label (0, 1) and columns = predicted
label (0, 1). When a class receives no predictions its precision is undefined
and is reported as None; its F1 is then 0, following scikit-learn's default
zero_division convention, and macro-F1 averages that 0.
"""
from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix

from config import LABEL_NAMES, LABEL_POSITIVE_RETURN, LABEL_NONPOSITIVE_RETURN


def _safe_div(num: float, den: float) -> Optional[float]:
    return float(num) / float(den) if den else None


def _f1(precision: Optional[float], recall: Optional[float]) -> float:
    if not precision or not recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def metrics_from_confusion(cm: Sequence[Sequence[int]]) -> Dict[str, object]:
    """Compute accuracy, class-specific and class-balanced metrics from a 2x2 confusion matrix."""
    cm = np.asarray(cm, dtype=np.int64)
    if cm.shape != (2, 2):
        raise ValueError(f"Expected a 2x2 confusion matrix, got shape {cm.shape}")
    (tn, fp), (fn, tp) = cm.tolist()
    n = tn + fp + fn + tp

    # Class 1: zero or negative return (scikit-learn's default positive class)
    precision_1 = _safe_div(tp, tp + fp)
    recall_1 = _safe_div(tp, tp + fn)
    # Class 0: positive return
    precision_0 = _safe_div(tn, tn + fn)
    recall_0 = _safe_div(tn, tn + fp)

    f1_1 = _f1(precision_1, recall_1)
    f1_0 = _f1(precision_0, recall_0)

    return {
        "n": n,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "accuracy": (tn + tp) / n,
        "f1_label1_historical": f1_1,
        "precision_label0_positive_return": precision_0,
        "recall_label0_positive_return": recall_0,
        "f1_label0_positive_return": f1_0,
        "precision_label1_nonpositive_return": precision_1,
        "recall_label1_nonpositive_return": recall_1,
        "f1_label1_nonpositive_return": f1_1,
        "macro_f1": (f1_0 + f1_1) / 2,
        "balanced_accuracy": ((recall_0 or 0.0) + (recall_1 or 0.0)) / 2,
        "n_true_label0": tn + fp,
        "n_true_label1": fn + tp,
        "n_pred_label0": tn + fn,
        "n_pred_label1": fp + tp,
        "share_pred_label0": (tn + fn) / n,
        "share_pred_label1": (fp + tp) / n,
    }


def classification_metrics(y_true, y_pred) -> Dict[str, object]:
    """Supplementary metrics for predicted labels (labels fixed to [0, 1])."""
    cm = confusion_matrix(y_true, y_pred, labels=[LABEL_POSITIVE_RETURN, LABEL_NONPOSITIVE_RETURN])
    return metrics_from_confusion(cm)


def format_metrics(m: Dict[str, object]) -> str:
    """Readable multi-line summary with explicit class meanings."""
    def fmt(x):
        return "undefined" if x is None else f"{x:.4f}"

    name0 = LABEL_NAMES[LABEL_POSITIVE_RETURN]
    name1 = LABEL_NAMES[LABEL_NONPOSITIVE_RETURN]
    lines = [
        f"Accuracy:                         {fmt(m['accuracy'])}",
        f"F1, label 1 (historical metric):  {fmt(m['f1_label1_historical'])}",
        f"Macro-F1:                         {fmt(m['macro_f1'])}",
        f"Balanced accuracy:                {fmt(m['balanced_accuracy'])}",
        f"Label 0 ({name0}): precision {fmt(m['precision_label0_positive_return'])}, "
        f"recall {fmt(m['recall_label0_positive_return'])}, F1 {fmt(m['f1_label0_positive_return'])}",
        f"Label 1 ({name1}): precision {fmt(m['precision_label1_nonpositive_return'])}, "
        f"recall {fmt(m['recall_label1_nonpositive_return'])}, F1 {fmt(m['f1_label1_nonpositive_return'])}",
        f"Predictions: label 0 = {m['n_pred_label0']} ({m['share_pred_label0']:.1%}), "
        f"label 1 = {m['n_pred_label1']} ({m['share_pred_label1']:.1%})",
        "Confusion matrix (rows = true 0/1, columns = predicted 0/1): "
        f"{m['confusion_matrix']}",
    ]
    return "\n".join(lines)
