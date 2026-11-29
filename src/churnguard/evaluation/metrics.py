"""Probability and decision metrics shared by validation and evaluation."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def classification_metrics(target, probabilities, threshold: float) -> dict:
    predictions = np.asarray(probabilities) >= threshold
    return {
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(target, predictions, labels=[0, 1]).tolist(),
    }


def select_threshold(target, probabilities) -> float:
    """Search distinct decision cutoffs plus 0.50 using validation predictions."""
    # sklearn's precision-recall curve includes each distinct cutoff, with >= semantics.
    from sklearn.metrics import precision_recall_curve

    precision, recall, cutoffs = precision_recall_curve(target, probabilities)
    denominator = precision[:-1] + recall[:-1]
    scores = np.divide(
        2 * precision[:-1] * recall[:-1], denominator,
        out=np.zeros_like(denominator), where=denominator != 0,
    )
    candidates = list(zip(cutoffs.tolist(), scores.tolist()))
    candidates.append((0.5, f1_score(target, np.asarray(probabilities) >= 0.5, zero_division=0)))
    threshold, _ = max(
        candidates, key=lambda candidate: (
            round(candidate[1], 12), -round(abs(candidate[0] - 0.5), 12), candidate[0]
        )
    )
    return threshold
