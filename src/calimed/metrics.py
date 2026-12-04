"""Patient-macro recommendation metrics and fixed-domain calibration metrics."""

import numpy as np
from sklearn.metrics import average_precision_score


def medication_set_metrics(labels, chosen, ddi):
    """Patient-macro statistics for an already fixed medication set."""
    labels = np.asarray(labels, dtype=bool)
    n, gold = chosen.sum(1), labels.sum(1)
    tp = (chosen & labels).sum(1)
    relation = (np.asarray(ddi) > 0) | (np.asarray(ddi).T > 0)
    a, b = np.where(np.triu(relation, 1))
    conflicts = (chosen[:, a] & chosen[:, b]).sum(1)
    pairs = n * (n - 1) // 2
    return {
        "jaccard": float(np.mean(tp / np.maximum(n + gold - tp, 1))),
        "f1": float(np.mean(2 * tp / np.maximum(n + gold, 1))),
        "precision": float(np.mean(tp / np.maximum(n, 1))),
        "recall": float(np.mean(tp / np.maximum(gold, 1))),
        "ddi_rate_patient_macro": float(np.mean(conflicts / np.maximum(pairs, 1))),
        "mean_medications": float(n.mean()),
    }


def recommendation_metrics(probabilities, labels, valid_mask, ddi):
    probabilities, labels = np.asarray(probabilities), np.asarray(labels, dtype=bool)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if probabilities.shape != labels.shape or valid_mask.shape != labels.shape:
        raise ValueError("Prediction and label shapes differ")
    if (
        not np.array_equal(np.isfinite(probabilities), valid_mask)
        or not np.isnan(probabilities[~valid_mask]).all()
    ):
        raise ValueError("Unscored drugs must be NaN with valid_mask=false")
    if ((probabilities[valid_mask] < 0) | (probabilities[valid_mask] > 1)).any():
        raise ValueError("Scored probabilities must lie in [0, 1]")
    if not len(labels):
        raise ValueError("Cannot evaluate an empty cohort")
    chosen = valid_mask & (probabilities > 0.5)
    # Unscored medications tie strictly below all scored medications for AP only.
    ranks = np.where(valid_mask, probabilities, -1.0)
    ap = [average_precision_score(y, p) if y.any() else 0.0 for y, p in zip(labels, ranks)]
    return dict(medication_set_metrics(labels, chosen, ddi), prauc=float(np.mean(ap)))


def calibration_metrics(probabilities, labels, recommendation_mask, n_bins=15):
    probabilities, labels = np.asarray(probabilities), np.asarray(labels)
    recommendation_mask = np.asarray(recommendation_mask, dtype=bool)
    if probabilities.shape != labels.shape or recommendation_mask.shape != labels.shape:
        raise ValueError("Calibration arrays and masks must have the same shape")
    p = probabilities[recommendation_mask].astype(np.float64)
    y = labels[recommendation_mask].astype(np.float64)
    if not len(p):
        raise ValueError("The frozen recommendation set is empty")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probabilities within the recommendation set")
    index = np.minimum((p * n_bins).astype(int), n_bins - 1)
    residual = np.bincount(index, weights=p - y, minlength=n_bins)
    clipped = np.clip(p, 1e-8, 1 - 1e-8)
    return {
        "ece": float(np.abs(residual).sum() / len(p)),
        "brier": float(np.mean((p - y) ** 2)),
        "nll": float(np.mean(-y * np.log(clipped) - (1 - y) * np.log1p(-clipped))),
        "acc_plus": float(np.mean((p >= 0.5) == y.astype(bool))),
        "instances": len(p),
    }
