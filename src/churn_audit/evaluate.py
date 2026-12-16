"""Threshold, confusion-matrix and subgroup evaluation."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def confusion_at(y_true, y_score, threshold=0.5):
    """Confusion matrix (layout [[TP, FN], [FP, TN]]) and summary rates."""
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = tn + fp + fn + tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return {
        "matrix": np.array([[tp, fn], [fp, tn]]),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "accuracy": (tp + tn) / total,
        "precision": precision, "recall": recall,
        "specificity": specificity,
        "false_positive_rate": 1 - specificity,
        "false_negative_rate": 1 - recall,
        "f1": f1,
    }


def sweep_thresholds(y_true, y_score, cost_fp=1, cost_fn=5):
    """Precision, recall, F1 and cost = FP*cost_fp + FN*cost_fn per threshold."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    rows = []
    for t in np.arange(0.01, 1.00, 0.01):
        y_pred = y_score >= t
        tp = int((y_pred & (y_true == 1)).sum())
        fp = int((y_pred & (y_true == 0)).sum())
        fn = int((~y_pred & (y_true == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        rows.append({"threshold": round(t, 2), "fp": fp, "fn": fn,
                     "precision": precision, "recall": recall, "f1": f1,
                     "cost": fp * cost_fp + fn * cost_fn})
    return pd.DataFrame(rows)


def subgroup_table(y_true, y_score, groups, threshold):
    """Size, base rate, flag rate, precision, recall and FPR per subgroup."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    groups = np.asarray(groups)
    rows = []
    for g in sorted(pd.unique(groups)):
        m = groups == g
        yt, yp = y_true[m], y_pred[m]
        tp = int(((yp == 1) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        tn = int(((yp == 0) & (yt == 0)).sum())
        rows.append({
            "group": g, "n": int(m.sum()), "churners": int(yt.sum()),
            "base_rate": yt.mean(), "flagged_rate": yp.mean(),
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        })
    return pd.DataFrame(rows).set_index("group")
