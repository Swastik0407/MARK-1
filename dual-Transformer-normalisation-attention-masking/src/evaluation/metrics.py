
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def calculate_metrics(y_true, anomaly_scores, y_pred):
    """
    Evaluate anomaly detection performance.

    Args:
        y_true:
            Ground-truth labels (1 = anomaly, 0 = normal).

        anomaly_scores:
            Continuous anomaly scores.
            Higher score = more anomalous.

        y_pred:
            Predicted labels (1 = anomaly, 0 = normal).

    Returns:
        Dictionary containing evaluation metrics.
    """

    # -----------------------------------------
    # 1. Convert inputs into NumPy arrays
    # -----------------------------------------
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    anomaly_scores = np.asarray(
        anomaly_scores,
        dtype=float
    )

    # -----------------------------------------
    # 2. Input validation
    # -----------------------------------------
    if not (
        len(y_true) == len(y_pred) == len(anomaly_scores)
    ):
        raise ValueError(
            "All input arrays must have equal lengths."
        )

    if len(y_true) == 0:
        raise ValueError(
            "Evaluation arrays cannot be empty."
        )

    if not np.isfinite(anomaly_scores).all():
        raise ValueError(
            "Anomaly scores contain NaN or Inf."
        )

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "ROC-AUC requires both normal and anomalous classes."
        )

    # -----------------------------------------
    # 3. Confusion matrix
    # -----------------------------------------
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[False, True]
    ).ravel()

    # -----------------------------------------
    # 4. Calculate evaluation metrics
    # -----------------------------------------
    metrics = {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true,
            anomaly_scores
        ),

        # Average Precision (AP), not trapezoidal PR-AUC
        "average_precision": average_precision_score(
            y_true,
            anomaly_scores
        ),

        # Confusion matrix values
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn)
    }

    return metrics
