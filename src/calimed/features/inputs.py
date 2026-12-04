"""Hash-checked frozen patient/drug text and portable feature bundles."""

import pickle
from pathlib import Path

import numpy as np

from ..io import load_npz, read_json, require_equal, sha256, write_json
from .text import diagnosis_text, drug_text, patient_text

SPLITS = ("train", "dev", "test")


def checked_file(root, name, outputs):
    path = Path(root) / name
    if sha256(path) != outputs[name]:
        raise ValueError(f"Input hash mismatch: {name}")
    return path


def load_dataset(root, config_path):
    root = Path(root)
    config = read_json(config_path)
    protocol = config["dataset"]
    if sha256(root / "manifest.json") != protocol["manifest_sha256"]:
        raise ValueError("Dataset manifest hash mismatch")
    manifest = read_json(root / "manifest.json")
    if manifest["version"] != protocol["version"]:
        raise ValueError("Dataset version mismatch")
    outputs = manifest["outputs"]
    drugs = read_json(checked_file(root, "vocabulary.json", outputs))["drug_ids"]
    if len(drugs) != protocol["num_drugs"] or len(set(drugs)) != len(drugs):
        raise ValueError("Invalid frozen drug axis")
    with checked_file(root, "drugbank.pkl", outputs).open("rb") as stream:
        objects = pickle.load(stream)
    bank = {item["drugbank_id"]: item for item in objects}
    if len(bank) != len(objects) or set(bank) != set(drugs):
        raise ValueError("DrugBank resource does not match the frozen axis")
    cohorts, seen = {}, set()
    for split in SPLITS:
        arrays = load_npz(checked_file(root, f"{split}.npz", outputs))
        with checked_file(root, f"patients_{split}.pkl", outputs).open("rb") as stream:
            patients = pickle.load(stream)
        ids = [str(p["id"]) for p in patients]
        expected = (
            protocol["test_count"]
            if split == "test"
            else protocol["fit_count"] + protocol["select_count"]
        )
        require_equal(arrays["patient_ids"], ids, "Text patient IDs")
        require_equal(arrays["drug_ids"], drugs, "Text drug IDs")
        if len(ids) != expected or len(set(ids)) != expected or seen.intersection(ids):
            raise ValueError("Frozen cohort membership disagrees")
        labels = arrays["labels"]
        if labels.shape != (expected, len(drugs)) or not np.isin(labels, [0, 1]).all():
            raise ValueError("Invalid supervised labels")
        seen.update(ids)
        cohorts[split] = {
            "patient_ids": np.asarray(ids),
            "labels": labels,
            "queries": [diagnosis_text(p) for p in patients],
            "contexts": [patient_text(p) for p in patients],
        }
    return config, np.asarray(drugs), [drug_text(bank[d]) for d in drugs], cohorts


def finish_bundle(out, config, provenance):
    write_json(out / "config.json", config)
    write_json(
        out / "manifest.json",
        {
            "dataset_version": config["dataset"]["version"],
            "manifest_sha256": config["dataset"]["manifest_sha256"],
            "provenance": provenance,
            "outputs": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
        },
    )


def load_bundle(root, config=None):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    for name in manifest["outputs"]:
        checked_file(root, name, manifest["outputs"])
    stored = read_json(root / "config.json")
    if config is not None and config != stored:
        raise ValueError("Feature bundle configuration differs from the requested configuration")
    if (
        manifest["manifest_sha256"] != stored["dataset"]["manifest_sha256"]
        or manifest["dataset_version"] != stored["dataset"]["version"]
    ):
        raise ValueError("Feature provenance and dataset pin disagree")
    return stored


def model_fingerprint(model_path):
    root = Path(model_path)
    if not root.is_dir():
        return {"identifier": str(model_path)}
    return {
        "identifier": str(model_path),
        "files": {
            p.name: sha256(p)
            for p in sorted(root.iterdir())
            if p.is_file() and p.suffix in {".bin", ".safetensors", ".json", ".model", ".txt"}
        },
    }
