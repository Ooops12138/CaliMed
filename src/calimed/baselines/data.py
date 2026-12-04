"""Verified access to the frozen dataset, independent of text feature preparation."""

import pickle
from pathlib import Path

import numpy as np

from ..io import load_npz, read_json, require_equal, sha256

MANIFEST_SHA256 = "72ba0fa0b3d1a8050bbe42e237c46f79b26ae9bb83c7f72133ff754162fddc2b"


class FrozenDataset:
    def __init__(self, root, config_path=None):
        self.root = Path(root)
        self.pin = sha256(self.root / "manifest.json")
        protocol = read_json(config_path)["dataset"] if config_path is not None else None
        expected = protocol["manifest_sha256"] if protocol is not None else MANIFEST_SHA256
        if self.pin != expected:
            raise ValueError("Expected the pinned chrono888 frozen manifest")
        self.manifest = read_json(self.root / "manifest.json")
        if protocol is not None and (
            protocol["version"] != self.manifest["version"] or protocol["num_drugs"] != 888
        ):
            raise ValueError("Dataset version or drug space disagrees with the explicit config")
        self.verified = set()
        self.patient_info = {}
        self.loaded = {}
        self.vocabulary = self.json("vocabulary.json")
        self.drug_ids = np.asarray(self.vocabulary["drug_ids"], dtype=str)
        if len(self.drug_ids) != 888 or len(set(self.drug_ids)) != 888:
            raise ValueError("Expected 888 unique frozen drugs")
        graph = self.arrays("graphs.npz")
        require_equal(graph["drug_ids"], self.drug_ids, "Graph drug IDs")
        self.ddi = graph["ddi"].astype(np.float32)
        if self.ddi.shape != (888, 888) or not np.isfinite(self.ddi).all():
            raise ValueError("Invalid DDI graph")
        self.ddi = (np.maximum(self.ddi, self.ddi.T) > 0).astype(np.float32)
        np.fill_diagonal(self.ddi, 0)

    def verify(self, name):
        if name not in self.verified:
            if sha256(self.root / name) != self.manifest["outputs"][name]:
                raise ValueError(f"Frozen file hash mismatch: {name}")
            self.verified.add(name)
        return self.root / name

    def json(self, name):
        return read_json(self.verify(name))

    def arrays(self, name):
        return load_npz(self.verify(name))

    def cohort(self, split):
        if split in self.loaded:
            return self.loaded[split]
        if split not in {"train", "dev", "test"}:
            raise ValueError("Unknown patient split")
        arrays = self.arrays(f"{split}.npz")
        require_equal(arrays["drug_ids"], self.drug_ids, "Label drug IDs")
        ids, labels = arrays["patient_ids"].astype(str), arrays["labels"]
        with self.verify(f"records_{split}.pkl").open("rb") as stream:
            payload = pickle.load(stream)
        require_equal(payload["patient_ids"], ids, "Record patient IDs")
        require_equal(payload["drug_ids"], self.drug_ids, "Record drug IDs")
        records = payload["records"]
        expected = 2000 if split == "test" else 6000
        if len(records) != expected or len(ids) != expected or len(set(ids)) != expected:
            raise ValueError("Frozen cohort size or patient IDs disagree")
        if labels.shape != (expected, 888) or not np.isin(labels, [0, 1]).all():
            raise ValueError("Invalid frozen labels")
        for record, pid, label in zip(records, ids, labels):
            if not record:
                raise ValueError("Missing target visit")
            for visit in record:
                if len(visit) != 3:
                    raise ValueError("Expected separate diagnosis/procedure/medication channels")
                for indices, size in zip(
                    visit,
                    [len(self.vocabulary["diagnosis"]), len(self.vocabulary["procedure"]), 888],
                ):
                    if any(
                        not isinstance(i, (int, np.integer)) or not 0 <= i < size for i in indices
                    ):
                        raise ValueError("Record index outside the frozen vocabulary")
            target = np.zeros(888, dtype=bool)
            target[record[-1][2]] = True
            if not np.array_equal(target, label):
                raise ValueError("Target medications disagree with frozen labels")
            self.patient_info[id(record)] = (split, str(pid))
        for previous, (_, old_ids, _) in self.loaded.items():
            if previous != split and set(old_ids) & set(ids):
                raise ValueError("Patient cohorts overlap")
        self.loaded[split] = records, ids, labels
        return self.loaded[split]

    def fit_graph(self):
        records, _, _ = self.cohort("train")
        graph = np.zeros((888, 888), dtype=np.float32)
        for patient in records[:5400]:
            for visit in patient:
                drugs = sorted(set(visit[2]))
                graph[np.ix_(drugs, drugs)] = 1
        np.fill_diagonal(graph, 0)
        return graph
