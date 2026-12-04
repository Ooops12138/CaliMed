"""Export raw and calibrated scores while preserving the original decision set."""

import numpy as np
import torch

from .data import PreparedData
from .graph import GraphInputs
from .io import load_npz, require_equal, sha256, write_npz
from .metrics import calibration_metrics, recommendation_metrics
from .runtime import (
    build_calibrator,
    build_recommender,
    expand_candidates,
    forward_calibrator,
    forward_recommender,
    load_checkpoint,
)


@torch.no_grad()
def predict(data_path, checkpoint, split, output, device="cpu", batch_size=32):
    data = PreparedData(data_path, split)
    saved = load_checkpoint(checkpoint, data)
    if saved["kind"] not in {"backbone", "recommender", "calibrator"}:
        raise ValueError("Unknown checkpoint kind")
    backbone, addon = build_recommender(saved, device)
    calibrator = build_calibrator(saved, device) if saved["kind"] == "calibrator" else None
    graph = GraphInputs.from_data(data, device, saved["rec_cohort"])
    raw, calibrated, temperatures, shifts = [], [], [], []
    for begin in range(0, len(data), batch_size):
        rows = np.arange(begin, min(begin + batch_size, len(data)))
        kwargs, ids, _, history, logits, embeddings = forward_recommender(
            backbone, addon, graph, rows
        )
        raw.append(logits.sigmoid().cpu().numpy())
        if calibrator is not None:
            z, t, b = forward_calibrator(calibrator, kwargs, logits, embeddings, history)
            calibrated.append(z.sigmoid().reshape(ids.shape).cpu().numpy())
            temperatures.append(t.reshape(ids.shape).cpu().numpy())
            shifts.append(b.reshape(ids.shape).cpu().numpy())
    top = data.arrays["top_indices"]
    scores = expand_candidates(np.concatenate(raw), top, data.num_drugs)
    valid = np.isfinite(scores)
    mask = valid & (scores > 0.5)
    arrays = {
        "rec_variant": np.asarray(saved["rec_variant"]),
        "rec_protocol": np.asarray(saved["rec_protocol"]),
        "raw_probabilities": scores,
        "valid_mask": valid,
        "recommendation_mask": mask,
        "patient_ids": data.patient_ids,
        "drug_ids": data.drug_ids,
        "top_indices": top,
        "data_pin": np.asarray(data.pin),
        "dataset_pin": np.asarray(data.config["dataset"]["manifest_sha256"]),
        "model_pin": np.asarray(sha256(checkpoint)),
    }
    if calibrator is not None:
        arrays.update(
            cal_variant=np.asarray(saved["cal_variant"]),
            cal_protocol=np.asarray(saved["cal_protocol"]),
            calibrated_probabilities=expand_candidates(
                np.concatenate(calibrated), top, data.num_drugs
            ),
            temperatures=np.concatenate(temperatures),
            logit_shifts=np.concatenate(shifts),
        )
    write_npz(output, **arrays)


def evaluate(data_path, predictions, split):
    data = PreparedData(data_path, split)
    arrays = load_npz(predictions)
    require_equal(arrays["patient_ids"], data.patient_ids, "Prediction patient IDs")
    require_equal(arrays["drug_ids"], data.drug_ids, "Prediction drug IDs")
    if str(arrays["data_pin"].item()) != data.pin:
        raise ValueError("Prediction input provenance mismatch")
    raw, valid, mask = (
        arrays[name] for name in ("raw_probabilities", "valid_mask", "recommendation_mask")
    )
    if valid.dtype != np.bool_ or mask.dtype != np.bool_:
        raise ValueError("Prediction masks must be boolean arrays")
    expected_valid = np.zeros(data.arrays["labels"].shape, dtype=bool)
    np.put_along_axis(expected_valid, data.arrays["top_indices"], True, axis=1)
    if not np.array_equal(valid, expected_valid) or not np.array_equal(mask, valid & (raw > 0.5)):
        raise ValueError("Prediction candidate domain or frozen recommendation set mismatch")
    result = {
        "recommendation": recommendation_metrics(
            raw, data.arrays["labels"], valid, data.shared["ddi"]
        )
    }
    if mask.any():
        result["raw_calibration"] = calibration_metrics(raw, data.arrays["labels"], mask)
    if "calibrated_probabilities" in arrays:
        calibrated = arrays["calibrated_probabilities"]
        if (
            calibrated.shape != raw.shape
            or not np.array_equal(np.isfinite(calibrated), valid)
            or not np.isnan(calibrated[~valid]).all()
        ):
            raise ValueError("Calibrated probabilities must preserve the scoring domain")
        result["calibration"] = calibration_metrics(calibrated, data.arrays["labels"], mask)
    return result
