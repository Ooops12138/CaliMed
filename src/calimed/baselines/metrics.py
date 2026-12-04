"""Evaluate native baseline decisions separately from probability calibration."""

import numpy as np
from sklearn.metrics import average_precision_score

from ..io import load_npz, require_equal
from ..metrics import calibration_metrics, medication_set_metrics
from .data import FrozenDataset


def evaluate(dataset_path, predictions, split, config_path=None):
    dataset = FrozenDataset(dataset_path, config_path)
    _, ids, labels = dataset.cohort(split)
    a = load_npz(predictions)
    require_equal(a["patient_ids"], ids, "Prediction patient IDs")
    require_equal(a["drug_ids"], dataset.drug_ids, "Prediction drug IDs")
    if str(a["dataset_pin"].item()) != dataset.pin:
        raise ValueError("Prediction dataset pin mismatch")
    scores = a["scores"] if "scores" in a else a["raw_probabilities"]
    valid, decision = a["valid_mask"], a["recommendation_mask"]
    if (
        scores.shape != labels.shape
        or valid.shape != labels.shape
        or decision.shape != labels.shape
    ):
        raise ValueError("Prediction array shape mismatch")
    if valid.dtype != np.bool_ or decision.dtype != np.bool_ or (decision & ~valid).any():
        raise ValueError("Invalid prediction masks")
    if not np.isfinite(scores[valid]).all() or not np.isnan(scores[~valid]).all():
        raise ValueError("Invalid scoring domain")
    ap = [
        average_precision_score(row[mask], s[mask]) if row[mask].any() else 0.0
        for row, s, mask in zip(labels, scores, valid)
    ]
    result = medication_set_metrics(labels, decision, dataset.ddi)
    result["macro_ap"] = float(np.mean(ap))
    result["macro_ddi"] = result.pop("ddi_rate_patient_macro")
    result["mean_drugs"] = result.pop("mean_medications")
    if "raw_probabilities" in a:
        expected = valid & (a["raw_probabilities"] > 0.5)
        mask = a.get("calibration_mask", expected)
        if not np.array_equal(mask, expected):
            raise ValueError("Calibration mask must remain frozen at raw p>0.5")
        if mask.any():
            result["raw_calibration"] = calibration_metrics(a["raw_probabilities"], labels, mask)
            if "calibrated_probabilities" in a:
                q = a["calibrated_probabilities"]
                if (
                    q.shape != labels.shape
                    or not np.array_equal(np.isfinite(q), valid)
                    or not np.isnan(q[~valid]).all()
                ):
                    raise ValueError("Calibrated scoring domain changed")
                result["calibration"] = calibration_metrics(q, labels, mask)
    return result
