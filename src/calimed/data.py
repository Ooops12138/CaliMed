"""Validate frozen inputs and prepare portable, label-separated model arrays."""

import pickle
from pathlib import Path

import numpy as np

from .history import history_features
from .io import load_npz, new_directory, read_json, require_equal, sha256, write_json


def validate_features(features, patient_ids, drug_ids, top_k):
    require_equal(features["patient_ids"], patient_ids, "Feature patient IDs")
    require_equal(features["drug_ids"], drug_ids, "Feature drug IDs")
    n, d = len(patient_ids), len(drug_ids)
    top, scores = features["top_indices"], features["top_scores"]
    if top.dtype.kind not in "iu" or top.shape != (n, top_k):
        raise ValueError("Candidate indices must be an integer [patients, top_k] array")
    if ((top < 0) | (top >= d)).any() or any(len(set(row)) != top_k for row in top):
        raise ValueError("Candidates must be unique and within the frozen drug axis")
    if scores.shape != top.shape or not np.isfinite(scores).all():
        raise ValueError("Candidate scores must be finite and match candidate indices")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Candidate scores must be sigmoid probabilities")
    emb = features["patient_embeddings"]
    if emb.ndim != 2 or len(emb) != n or emb.shape[1] == 0 or not np.isfinite(emb).all():
        raise ValueError("Invalid patient embeddings")


def occurrence_graph(records, num_drugs):
    counts = np.zeros((num_drugs, num_drugs), dtype=np.float32)
    for visits in records:
        for visit in visits:
            drugs = np.unique(np.asarray(visit[2], dtype=np.int64))
            if ((drugs < 0) | (drugs >= num_drugs)).any():
                raise ValueError("Medication index outside the drug axis")
            counts[np.ix_(drugs, drugs)] += 1
    np.fill_diagonal(counts, 0)
    return (counts - counts.min()) / max(float(counts.max() - counts.min()), 1e-8)


def prepare(dataset, features, output, config_path):
    dataset, features = Path(dataset), Path(features)
    config = read_json(config_path)
    protocol = config["dataset"]
    if sha256(dataset / "manifest.json") != protocol["manifest_sha256"]:
        raise ValueError("Dataset manifest hash mismatch")
    manifest = read_json(dataset / "manifest.json")
    vocabulary = read_json(dataset / "vocabulary.json")
    drug_ids = np.asarray(vocabulary["drug_ids"], dtype=str)
    d, fit = protocol["num_drugs"], protocol["fit_count"]
    if len(drug_ids) != d or len(set(drug_ids)) != d:
        raise ValueError("Invalid frozen drug axis")
    names = ["vocabulary.json", "graphs.npz"]
    names += [f"{split}.npz" for split in ("train", "dev", "test")]
    names += [f"records_{split}.pkl" for split in ("train", "dev", "test")]
    for name in names:
        if sha256(dataset / name) != manifest["outputs"][name]:
            raise ValueError(f"Frozen dataset file hash mismatch: {name}")
    shared = load_npz(features / "shared.npz")
    require_equal(shared["drug_ids"], drug_ids, "Embedding drug IDs")
    embeddings = shared["drug_embeddings"].astype(np.float32)
    if embeddings.ndim != 2 or len(embeddings) != d or not np.isfinite(embeddings).all():
        raise ValueError("Invalid drug embeddings")
    graph = load_npz(dataset / "graphs.npz")
    require_equal(graph["drug_ids"], drug_ids, "Graph drug IDs")
    if graph["ddi"].shape != (d, d) or not np.isfinite(graph["ddi"]).all():
        raise ValueError("Invalid DDI matrix")
    ddi = (np.maximum(graph["ddi"], graph["ddi"].T) > 0).astype(np.float32)
    np.fill_diagonal(ddi, 0)
    prepared, occurrences, patient_sets = {}, {}, []
    for split in ("train", "dev", "test"):
        truth = load_npz(dataset / f"{split}.npz")
        require_equal(truth["drug_ids"], drug_ids, "Label drug IDs")
        ids, labels = truth["patient_ids"].astype(str), truth["labels"]
        if labels.shape != (len(ids), d) or not np.isin(labels, [0, 1]).all():
            raise ValueError("Invalid binary labels")
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated patient IDs")
        if split in ("train", "dev") and len(ids) != fit + protocol["select_count"]:
            raise ValueError("The frozen fit/select partition has the wrong patient count")
        if split == "test" and len(ids) != protocol["test_count"]:
            raise ValueError("Expected the configured frozen test cohort")
        patient_sets.append(set(ids))
        f = load_npz(features / f"{split}.npz")
        validate_features(f, ids, drug_ids, protocol["top_k"])
        # Pickle input is restricted to the hash-verified frozen dataset.
        with (dataset / f"records_{split}.pkl").open("rb") as handle:
            payload = pickle.load(handle)
        require_equal(payload["patient_ids"], ids, "Record patient IDs")
        require_equal(payload["drug_ids"], drug_ids, "Record drug IDs")
        records = payload["records"]
        if len(records) != len(ids):
            raise ValueError("Record patient count mismatch")
        for row, visits in enumerate(records):
            if not visits:
                raise ValueError("Patient has no target visit")
            target = np.zeros(d, dtype=bool)
            drugs = np.asarray(visits[-1][2], dtype=np.int64)
            if ((drugs < 0) | (drugs >= d)).any():
                raise ValueError("Target medication index outside the frozen axis")
            target[drugs] = True
            if not np.array_equal(target, labels[row]):
                raise ValueError("Target medications disagree with frozen labels")
        evidence, similarity = history_features(records, d)
        if split in ("train", "dev"):
            occurrences[split] = occurrence_graph(records[:fit], d)
        prepared[split] = {
            "patient_ids": ids,
            "drug_ids": drug_ids,
            "labels": labels.astype(np.float32),
            "patient_embeddings": f["patient_embeddings"].astype(np.float32),
            "top_indices": f["top_indices"].astype(np.int64),
            "top_scores": f["top_scores"].astype(np.float32),
            "history_evidence": evidence,
            "history_similarity": similarity,
        }
    if any(patient_sets[i] & patient_sets[j] for i in range(3) for j in range(i)):
        raise ValueError("Train, dev, and test patients overlap")
    widths = {value["patient_embeddings"].shape[1] for value in prepared.values()}
    if len(widths) != 1:
        raise ValueError("Patient embedding dimensions differ between splits")
    out = new_directory(output)
    np.savez_compressed(
        out / "shared.npz",
        drug_ids=drug_ids,
        drug_embeddings=embeddings,
        ddi=ddi,
        occurrence=occurrences["train"],
        occurrence_dev=occurrences["dev"],
    )
    for split, value in prepared.items():
        np.savez_compressed(out / f"{split}.npz", **value)
    write_json(out / "config.json", config)
    source_names = ["shared.npz", "train.npz", "dev.npz", "test.npz"]
    write_json(
        out / "metadata.json",
        {
            "dataset_version": protocol["version"],
            "manifest_sha256": protocol["manifest_sha256"],
            "source_features": {name: sha256(features / name) for name in source_names},
            "files": {name: sha256(out / name) for name in source_names + ["config.json"]},
        },
    )


class PreparedData:
    def __init__(self, root, split):
        self.root = Path(root)
        if split not in {"train", "dev", "test"}:
            raise ValueError("Unknown dataset split")
        self.metadata = read_json(self.root / "metadata.json")
        self.pin = sha256(self.root / "metadata.json")
        for name in ("config.json", "shared.npz", f"{split}.npz"):
            if sha256(self.root / name) != self.metadata["files"][name]:
                raise ValueError(f"Prepared input hash mismatch: {name}")
        self.config = read_json(self.root / "config.json")
        protocol = self.config["dataset"]
        if (
            self.metadata["dataset_version"] != protocol["version"]
            or self.metadata["manifest_sha256"] != protocol["manifest_sha256"]
        ):
            raise ValueError("Prepared dataset provenance mismatch")
        self.shared = load_npz(self.root / "shared.npz")
        self.arrays = load_npz(self.root / f"{split}.npz")
        self.drug_ids = self.shared["drug_ids"].astype(str)
        self.patient_ids = self.arrays["patient_ids"].astype(str)
        require_equal(self.arrays["drug_ids"], self.drug_ids, "Prepared drug IDs")
        validate_features(self.arrays, self.patient_ids, self.drug_ids, protocol["top_k"])
        self.num_drugs, self.top_k = len(self.drug_ids), self.arrays["top_indices"].shape[1]
        self.node_feat_dim = self.shared["drug_embeddings"].shape[1] + 2
        self.patient_dim = self.arrays["patient_embeddings"].shape[1]
        self.split = split

    def __len__(self):
        return len(self.patient_ids)
