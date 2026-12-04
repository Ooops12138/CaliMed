import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from calimed.data import prepare
from calimed.io import sha256, write_json

torch.set_num_threads(1)


@pytest.fixture
def prepared(tmp_path):
    config = json.loads((Path(__file__).parents[1] / "configs/main.json").read_text())
    config["dataset"].update(num_drugs=5, fit_count=2, select_count=2, top_k=3)
    config["recommender"].update(hidden_dim=8, out_dim=8, heads=2, dropout=0.0)
    config["calibrator"].update(hidden_dim=8, heads=2, dropout=0.0)
    for key in ("backbone_training", "history_training", "calibration_training"):
        config[key].update(max_epochs=2, patience=2, batch_size=1)
    config["calibration_training"].update(minimum_epochs=1, optimizer_window=2)
    dataset, features = tmp_path / "frozen", tmp_path / "features"
    dataset.mkdir()
    features.mkdir()
    drugs = np.asarray([f"DB{i}" for i in range(5)])
    write_json(dataset / "vocabulary.json", {"drug_ids": drugs.tolist()})
    ddi = np.zeros((5, 5), dtype=np.float32)
    ddi[0, 1] = ddi[1, 0] = 1
    np.savez(dataset / "graphs.npz", drug_ids=drugs, ddi=ddi)
    np.savez(
        features / "shared.npz",
        drug_ids=drugs,
        drug_embeddings=np.arange(20, dtype=np.float32).reshape(5, 4) / 20,
    )
    for split, n in (("train", 4), ("dev", 4), ("test", 2000)):
        ids = np.asarray([f"{split}{i}" for i in range(n)])
        labels = np.zeros((n, 5), dtype=np.float32)
        labels[:, [1, 2]] = 1
        np.savez(dataset / f"{split}.npz", patient_ids=ids, drug_ids=drugs, labels=labels)
        records = [[[[2, 3], [1], [0, 1]], [[2, 4], [1], [1, 2]]] for _ in range(n)]
        payload = {"patient_ids": ids.tolist(), "drug_ids": drugs.tolist(), "records": records}
        with (dataset / f"records_{split}.pkl").open("wb") as handle:
            pickle.dump(payload, handle)
        np.savez(
            features / f"{split}.npz",
            patient_ids=ids,
            drug_ids=drugs,
            patient_embeddings=np.ones((n, 3), dtype=np.float32),
            top_indices=np.tile([0, 1, 2], (n, 1)),
            top_scores=np.tile(np.asarray([0.7, 0.6, 0.4], dtype=np.float32), (n, 1)),
        )
    write_json(
        dataset / "manifest.json", {"outputs": {p.name: sha256(p) for p in dataset.iterdir()}}
    )
    config["dataset"]["manifest_sha256"] = sha256(dataset / "manifest.json")
    config_path = tmp_path / "config.json"
    write_json(config_path, config)
    output = tmp_path / "prepared"
    prepare(dataset, features, output, config_path)
    return output
