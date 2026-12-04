"""Native baseline fitting, checkpoint selection and score export."""

import random

import numpy as np
import torch

from ...io import new_directory, sha256, write_json, write_npz
from ..data import FrozenDataset
from .training import (
    NativeClinical,
    NativeSMR,
    capture_rng,
    native_selection,
    restore_rng,
)


def factory(name, dataset, device="cpu", encoder=None):
    patients, _, _ = dataset.cohort("train")
    fit, ehr = patients[:5400], dataset.fit_graph()
    if name in {"safedrug", "drugdoctor", "molerec", "vita"}:
        for filename in ["molecules.json", "substructures.npz", "fragments.json"]:
            dataset.verify(filename)
    if name == "vita":
        from .vita import VITA

        return VITA(device, fit, ehr, dataset.ddi, dataset)
    if name == "molerec":
        from .molerec import MoleRec

        return MoleRec(device, dataset.ddi, dataset)
    if name == "tracedr":
        from .tracedr import NativeTraceDR

        dataset.verify("drugbank.pkl")
        return NativeTraceDR(device, dataset, encoder)
    if name == "smr":
        return NativeSMR(device, fit, ehr, dataset)
    return NativeClinical(name, device, ehr, dataset)


def train(name, dataset_path, output, device="cpu", encoder=None, epochs=None, config_path=None):
    random.seed(13)
    np.random.seed(13)
    torch.manual_seed(13)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(13)
    dataset = FrozenDataset(dataset_path, config_path)
    patients, ids, _ = dataset.cohort("train")
    fit, select = patients[:5400], patients[5400:]
    adapter = factory(name, dataset, device, encoder)
    budget = adapter.config["max_epochs"] if epochs is None else epochs
    if budget < 1:
        raise ValueError("Epoch budget must be positive")
    folder = new_directory(output)
    best, best_epoch = -np.inf, 0
    for epoch in range(1, budget + 1):
        adapter.epoch(fit, epoch)
        # VITA selects with greedy decoding and exports with beam decoding.
        scores, valid, recommended = (
            adapter.predict(select, selection=True) if name == "vita" else adapter.predict(select)
        )
        metric, value = native_selection(name, select, scores, valid, recommended)
        # MoleRec's released loop excludes its initial epoch from model selection.
        eligible = name != "molerec" or epoch > 1
        if eligible and value > best:
            best, best_epoch = value, epoch
            torch.save(
                {
                    "kind": "recommendation_baseline",
                    "method": name,
                    "state": adapter.model.state_dict(),
                    "config": adapter.config,
                    "dataset_pin": dataset.pin,
                    "drug_ids": dataset.drug_ids.tolist(),
                    "epoch": epoch,
                    "selection_metric": metric,
                    "selection_value": value,
                    "rng": capture_rng(),
                    "score_kind": adapter.kind,
                    "encoder": encoder,
                },
                folder / "model.pt",
            )
        print(f"epoch={epoch} {metric}={value:.6f}", flush=True)
        patience = adapter.config.get("patience")
        if patience is not None and best_epoch and epoch - best_epoch > patience:
            break
    if not best_epoch:
        raise ValueError("No eligible checkpoint; MoleRec needs at least two epochs")
    write_json(
        folder / "run.json",
        {
            "method": name,
            "dataset_pin": dataset.pin,
            "seed": 13,
            "fit_patient_ids": ids[:5400].tolist(),
            "select_patient_ids": ids[5400:].tolist(),
            "selected_epoch": best_epoch,
            "selection_metric": metric,
            "selection_value": best,
            "epoch_budget": budget,
            "native_epoch_budget": adapter.config["max_epochs"],
            "score_kind": adapter.kind,
            "refit": False,
        },
    )
    return folder / "model.pt"


def predict(dataset_path, checkpoint, split, output, device="cpu", encoder=None, config_path=None):
    dataset = FrozenDataset(dataset_path, config_path)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["kind"] != "recommendation_baseline" or saved["dataset_pin"] != dataset.pin:
        raise ValueError("Baseline checkpoint input provenance mismatch")
    if saved["drug_ids"] != dataset.drug_ids.tolist():
        raise ValueError("Checkpoint drug order mismatch")
    adapter = factory(saved["method"], dataset, device, encoder or saved.get("encoder"))
    adapter.model.load_state_dict(saved["state"], strict=True)
    restore_rng(saved["rng"])
    patients, ids, _ = dataset.cohort(split)
    scores, valid, recommended = adapter.predict(patients)
    if scores.shape != (len(ids), 888) or valid.dtype != np.bool_ or recommended.dtype != np.bool_:
        raise ValueError("Invalid native prediction arrays")
    if not np.isfinite(scores[valid]).all() or (recommended & ~valid).any():
        raise ValueError("Native prediction mask mismatch")
    arrays = {
        "scores": scores,
        "valid_mask": valid,
        "recommendation_mask": recommended,
        "patient_ids": ids,
        "drug_ids": dataset.drug_ids,
        "dataset_pin": np.asarray(dataset.pin),
        "model_pin": np.asarray(sha256(checkpoint)),
        "score_kind": np.asarray(adapter.kind),
    }
    if adapter.kind == "independent_sigmoid_probability":
        arrays["raw_probabilities"] = scores
        # Preserve native decisions separately from the calibration evaluation set.
        arrays["calibration_mask"] = valid & (scores > 0.5)
    write_npz(output, **arrays)
