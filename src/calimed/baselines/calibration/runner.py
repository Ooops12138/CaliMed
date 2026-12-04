"""Calibration baseline fitting with explicit missing-node masks and source pins."""

import pickle
from pathlib import Path

import numpy as np
from scipy import sparse

from ...io import load_npz, new_directory, require_equal, sha256, write_json, write_npz
from .. import CALIBRATORS
from ..data import FrozenDataset
from .methods import build_calibrator


class MaskedCalibrator:
    """Keep unscored nodes outside every fit loss and restore NaN on export.

    The native baseline fitting threshold is >=0.5; the paper evaluation mask
    remains the strict original >0.5 set. ARC retains its full-label FNR target.
    Zero placeholders only support rectangular graph/array computations and are
    never supplied as observed negative examples to a fitting loss.
    """

    def __init__(self, method, seed=13):
        if method not in CALIBRATORS:
            raise ValueError("Unknown calibration method")
        self.method = method
        self.model = build_calibrator(method, seed)

    @staticmethod
    def inputs(probabilities, valid):
        p = np.asarray(probabilities, dtype=float)
        valid = np.asarray(valid)
        if p.ndim != 2 or valid.shape != p.shape or valid.dtype != np.bool_:
            raise ValueError(
                "Expected aligned [patients, drugs] probabilities and boolean valid mask"
            )
        if not np.isfinite(p[valid]).all() or ((p[valid] < 0) | (p[valid] > 1)).any():
            raise ValueError("Calibration requires probabilities in [0,1], not ranking scores")
        if not np.isnan(p[~valid]).all():
            raise ValueError("Unscored nodes must be NaN")
        return np.where(valid, p, 0.0)

    @staticmethod
    def graphs(p, valid, occurrence):
        base = sparse.csr_matrix(occurrence)
        result = []
        for row, mask in zip(p, valid):
            selected = sparse.diags((mask & (row >= 0.5)).astype(float), format="csr")
            result.append((selected @ base @ selected).tocsr())
        return tuple(result)

    def fit(self, probabilities, labels, valid, occurrence=None, validation=None):
        p = self.inputs(probabilities, valid)
        y = np.asarray(labels)
        if y.shape != p.shape or not np.isin(y, [0, 1]).all():
            raise ValueError("Calibration labels must be aligned binary arrays")
        kwargs = {}
        if self.method == "cagcn":
            if occurrence is None:
                raise ValueError("CaGCN requires an aligned cooccurrence graph")
            kwargs.update(adjacency=self.graphs(p, valid, occurrence), node_mask=valid)
            if validation is not None:
                vp, vy, vm = validation
                vp = self.inputs(vp, vm)
                kwargs.update(
                    val_probs=vp,
                    val_labels=vy,
                    val_node_mask=vm,
                    val_adjacency=self.graphs(vp, vm, occurrence),
                )
        self.model.fit(p, y, **kwargs)
        return self

    def predict(self, probabilities, valid, occurrence=None):
        p = self.inputs(probabilities, valid)
        kwargs = {}
        if self.method == "cagcn":
            kwargs.update(adjacency=self.graphs(p, valid, occurrence), node_mask=valid)
        calibrated = self.model.predict(p, **kwargs)
        if (
            not np.isfinite(calibrated[valid]).all()
            or ((calibrated[valid] < 0) | (calibrated[valid] > 1)).any()
        ):
            raise FloatingPointError("Nonfinite or out-of-range calibrated probabilities")
        return np.where(valid, calibrated, np.nan)


def read_predictions(path, dataset, split):
    arrays = load_npz(path)
    _, ids, labels = dataset.cohort(split)
    require_equal(arrays["patient_ids"], ids, "Prediction patient IDs")
    require_equal(arrays["drug_ids"], dataset.drug_ids, "Prediction drug IDs")
    if str(arrays["dataset_pin"].item()) != dataset.pin:
        raise ValueError("Prediction dataset provenance mismatch")
    if "model_pin" not in arrays or "raw_probabilities" not in arrays:
        raise ValueError("Expected pinned sigmoid probabilities, not native ranking scores")
    p, valid = arrays["raw_probabilities"], arrays["valid_mask"]
    MaskedCalibrator.inputs(p, valid)
    if p.shape != labels.shape:
        raise ValueError("Prediction shape mismatch")
    # Native recommendation decisions may use >=0.5 or decoding; preserve them.
    if (
        arrays["recommendation_mask"].shape != p.shape
        or arrays["recommendation_mask"].dtype != np.bool_
    ):
        raise ValueError("Invalid recommendation mask")
    if (arrays["recommendation_mask"] & ~valid).any():
        raise ValueError("Recommendations include unscored drugs")
    expected = valid & (p > 0.5)
    if "calibration_mask" in arrays and not np.array_equal(arrays["calibration_mask"], expected):
        raise ValueError("Frozen calibration evaluation mask mismatch")
    arrays["calibration_mask"] = expected
    return arrays, labels


def role_indices(dataset, protocol):
    if protocol == "positional":
        return np.arange(5400), np.arange(5400, 6000)
    roles = dataset.json("calibration_split_manifest.json")["splits"]["13"]
    fit = np.asarray(
        roles["boundary_train"]["indices"] + roles["bin_statistics"]["indices"], dtype=int
    )
    select = np.asarray(roles["validation"]["indices"], dtype=int)
    if (
        len(fit) != 4800
        or len(select) != 600
        or len(set(fit)) != 4800
        or len(set(select)) != 600
        or set(fit) & set(select)
    ):
        raise ValueError("Invalid frozen native calibration roles")
    if min(fit.min(), select.min()) < 0 or max(fit.max(), select.max()) >= 6000:
        raise ValueError("Calibration roles outside dev6000")
    return fit, select


def fit(method, dataset_path, predictions, output, protocol="native", config_path=None):
    dataset = FrozenDataset(dataset_path, config_path)
    arrays, labels = read_predictions(predictions, dataset, "dev")
    fi, vi = role_indices(dataset, protocol)
    p, valid = arrays["raw_probabilities"], arrays["valid_mask"]
    occurrence = None
    if method == "cagcn":
        # Original CaGCN uses the frozen train6000 graph; no dev/test statistics.
        occurrence = dataset.arrays("graphs.npz")["ehr_train6000"].astype(float)
        np.fill_diagonal(occurrence, 0)
    calibrator = MaskedCalibrator(method).fit(
        p[fi], labels[fi], valid[fi], occurrence, (p[vi], labels[vi], valid[vi])
    )
    folder = new_directory(output)
    saved = {
        "calibrator": calibrator,
        "occurrence": occurrence,
        "dataset_pin": dataset.pin,
        "drug_ids": dataset.drug_ids,
        "model_pin": str(arrays["model_pin"].item()),
        "fit_prediction_sha256": sha256(predictions),
        "protocol": protocol,
    }
    with (folder / "model.pkl").open("xb") as stream:
        pickle.dump(saved, stream, protocol=pickle.HIGHEST_PROTOCOL)
    write_json(
        folder / "run.json",
        {
            "method": method,
            "protocol": protocol,
            "dataset_pin": dataset.pin,
            "fit_patient_ids": arrays["patient_ids"][fi].tolist(),
            "select_patient_ids": arrays["patient_ids"][vi].tolist(),
            "model_pin": saved["model_pin"],
            "fit_prediction_sha256": saved["fit_prediction_sha256"],
            "fitting_threshold": ">=0.5",
            "evaluation_threshold": ">0.5",
            "reselection": False,
        },
    )
    return folder / "model.pkl"


def predict(dataset_path, checkpoint, predictions, split, output, config_path=None):
    dataset = FrozenDataset(dataset_path, config_path)
    arrays, _ = read_predictions(predictions, dataset, split)
    with Path(checkpoint).open("rb") as stream:
        saved = pickle.load(stream)
    if saved["dataset_pin"] != dataset.pin or saved["model_pin"] != str(arrays["model_pin"].item()):
        raise ValueError("Calibrator upstream provenance mismatch")
    require_equal(saved["drug_ids"], dataset.drug_ids, "Calibrator drug IDs")
    arrays["calibrated_probabilities"] = saved["calibrator"].predict(
        arrays["raw_probabilities"], arrays["valid_mask"], saved["occurrence"]
    )
    write_npz(output, **arrays)
