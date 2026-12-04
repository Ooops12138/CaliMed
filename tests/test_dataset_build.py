import csv
import gzip
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from calimed.baselines.data import FrozenDataset
from calimed.data import PreparedData, prepare
from calimed.dataset.build import build_dataset
from calimed.dataset.clinical import select_timeline
from calimed.dataset.mapping import normalize_name, normalize_ndc11
from calimed.io import load_npz, read_json, sha256, write_json


def write_csv(path, columns, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def test_raw_to_features_ce_training_and_prepare(construction, tmp_path):
    transformers = pytest.importorskip("transformers")
    from calimed.features.cross_encoder import train_ce
    from calimed.features.pipeline import build_ce_data, encode, rank

    raw, cohort, mapping, resources, output, config = construction
    pin = build_dataset(raw, cohort, mapping, resources, output, config)
    c = read_json(pin)
    c["cross_encoder"].update(
        epochs=1,
        group_size=2,
        negative_pool=2,
        batch_size=1,
        gradient_accumulation=3,
        workers=0,
        query_max_len=8,
        passage_max_len=16,
        max_length=32,
        inference_batch_size=2,
    )
    write_json(pin, c)
    vocabulary = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "age",
        "sex",
        "diagnoses",
        "a",
        "b",
        "c",
        "f",
        "60",
    ]
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(vocabulary), encoding="utf-8")
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))
    model_config = transformers.BertConfig(
        vocab_size=len(vocabulary),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=512,
        num_labels=1,
    )
    encoder, foundation = tmp_path / "encoder", tmp_path / "ce-foundation"
    transformers.BertModel(model_config).save_pretrained(encoder)
    tokenizer.save_pretrained(encoder)
    transformers.BertForSequenceClassification(model_config).save_pretrained(foundation)
    tokenizer.save_pretrained(foundation)
    embeddings = encode(output, encoder, tmp_path / "embeddings", pin, batch_size=2)
    ce_data = build_ce_data(output, embeddings, tmp_path / "ce-data", pin)
    texts = read_json(ce_data / "texts.json")
    assert texts["patient_ids"] == ["1", "2"]
    assert [r["patient"] for r in read_json(ce_data / "queries_train.json")] == [0]
    assert [r["patient"] for r in read_json(ce_data / "queries_select.json")] == [1]
    best = train_ce(ce_data, foundation, tmp_path / "trained-ce")
    features = rank(output, embeddings, best, tmp_path / "ranked", pin)
    for split in ("train", "dev", "test"):
        arrays = load_npz(features / f"{split}.npz")
        assert arrays["top_indices"].shape == (2, 2)
        assert arrays["ce_scores"].shape == (2, 3)
        np.testing.assert_allclose(
            np.linalg.norm(arrays["patient_embeddings"], axis=1), 1, atol=1e-6
        )
    prepared = tmp_path / "with_features"
    prepare(output, features, prepared, pin)
    assert PreparedData(prepared, "test").arrays["top_indices"].shape == (2, 2)
    with pytest.raises(FileExistsError):
        encode(output, encoder, embeddings, pin)


@pytest.fixture
def construction(tmp_path):
    raw, cohort, resources = (tmp_path / key for key in ("raw", "selection", "resources"))
    for path in (raw, cohort, resources):
        path.mkdir()
    config = read_json(Path(__file__).parents[1] / "configs/main.json")
    config["dataset"].update(
        version="synthetic_only",
        num_drugs=3,
        fit_count=1,
        select_count=1,
        test_count=2,
        top_k=2,
    )
    config_path = tmp_path / "config.json"
    write_json(config_path, config)
    splits = {"train": ["1", "2"], "dev": ["3", "4"], "test": ["5", "6"]}
    write_json(cohort / "patient_splits.json", {"splits": splits})
    write_json(
        cohort / "recommender_splits.json",
        {"13": {"rec_fit": ["1"], "rec_select": ["2"]}},
    )
    write_json(
        cohort / "calibration_split_manifest.json",
        {
            "splits": {
                "13": {
                    "fit": {"indices": [0], "patient_ids": ["3"]},
                    "validation": {"indices": [1], "patient_ids": ["4"]},
                }
            }
        },
    )
    write_json(
        cohort / "replacement_audit.json",
        {
            "split": "dev",
            "zero_based_position": 0,
            "replacement_patient_id": "3",
            "replacement_target_hadm_id": "310",
        },
    )
    write_csv(
        raw / "patients.csv",
        ["subject_id", "gender", "anchor_age"],
        [[str(i), "F", "60"] for i in range(1, 7)],
    )
    admissions, rx, codes = [], [], []
    for i in range(1, 7):
        pid, target = str(i), str(i * 100 + 10)
        # The original anomalous target is retained, with no valid-time fallback.
        discharge = "2020-01-31" if i == 3 else "2020-02-02"
        admissions.append([pid, target, "2020-02-01", discharge])
        name = "A" if i < 3 else "B" if i < 5 else "C"
        rx.append(
            [
                pid,
                target,
                name,
                {"A": "00000000001", "B": "00000000002", "C": "00000000003"}[name],
            ]
        )
        if i != 6:
            codes.append([pid, target, "X" if i < 3 else "Z", "10"])
    rx.append(["2", "210", "C", "00000000003"])
    # Target rows appear before the earlier prescriptions in the raw file.
    admissions += [
        ["1", "101", "2020-01-01", "2020-01-02"],
        ["1", "102", "2020-01-03", "2020-01-04"],
        ["1", "103", "2020-01-05", "2020-02-05"],
        ["1", "104", "2020-01-06", "2020-01-05"],
        ["1", "120", "2020-03-01", "2020-03-02"],
    ]
    rx += [
        ["1", "101", "B", "00000000002"],
        ["1", "103", "C", "00000000003"],
        ["1", "104", "B", "00000000002"],
        ["1", "120", "C", "0"],
        ["1", "110", "unresolved", "00000000004"],
        ["1", "110", "A", "00000000001"],
    ]
    write_csv(
        raw / "admissions.csv",
        ["subject_id", "hadm_id", "admittime", "dischtime"],
        admissions,
    )
    write_csv(raw / "prescriptions.csv", ["subject_id", "hadm_id", "drug", "ndc"], rx)
    write_csv(
        raw / "diagnoses_icd.csv",
        ["subject_id", "hadm_id", "icd_code", "icd_version"],
        codes,
    )
    write_csv(
        raw / "procedures_icd.csv",
        ["subject_id", "hadm_id", "icd_code", "icd_version"],
        [["1", "110", "P", "9"]],
    )
    for name, rows in (
        ("diagnoses", [["X", "10", "Dx X"], ["Z", "10", "Dx Z"]]),
        ("procedures", [["P", "9", "Proc P"]]),
    ):
        write_csv(
            raw / f"d_icd_{name}.csv.gz",
            ["icd_code", "icd_version", "long_title"],
            rows,
        )
    mapping = tmp_path / "mapping.csv"
    write_csv(
        mapping,
        ["ndc11", "normalized_name", "resolution_status", "selected_drugbank_ids"],
        [
            [f"0000000000{i}", name.lower(), "resolved_single", f"DB{name}"]
            for i, name in enumerate("ABC", 1)
        ]
        + [["00000000004", "unresolved", "ambiguous", "DBC"]],
    )
    drugs = np.asarray(["unused", "DBB", "DBA", "DBC"])
    ddi = np.eye(4, k=1, dtype=np.float32)
    np.savez(resources / "graphs.npz", drug_ids=drugs, ddi=ddi)
    with (resources / "drugbank.pkl").open("wb") as stream:
        pickle.dump([{"drugbank_id": d} for d in drugs], stream)
    write_json(
        resources / "molecules.json",
        {"unused": ["N"], "DBB": [], "DBA": ["C"], "DBC": ["O"]},
    )
    write_json(resources / "fragments.json", ["N", "C", "O"])
    np.savez(
        resources / "substructures.npz",
        drug_ids=drugs,
        mask=np.asarray([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32),
    )
    write_json(resources / "molecular_audit.json", {})
    write_json(
        cohort / "manifest.json",
        {
            "version": "synthetic_only",
            "outputs": {p.name: sha256(p) for p in cohort.iterdir()},
        },
    )
    config["dataset"]["manifest_sha256"] = sha256(cohort / "manifest.json")
    write_json(config_path, config)
    return raw, cohort, mapping, resources, tmp_path / "built", config_path


def test_raw_build_axis_temporal_rules_and_prepare(construction, tmp_path):
    emitted = build_dataset(*construction)
    output = emitted.parent
    cfg, manifest = read_json(emitted), read_json(output / "manifest.json")
    assert cfg["dataset"]["manifest_sha256"] == sha256(output / "manifest.json")
    assert manifest["status"] == "REBUILT" and manifest["version"] == "synthetic_only"
    for name, expected in manifest["outputs"].items():
        assert sha256(output / name) == expected
    vocab = read_json(output / "vocabulary.json")
    assert vocab["drug_ids"] == ["DBB", "DBA", "DBC"]
    with (output / "patients_train.pkl").open("rb") as stream:
        patients = pickle.load(stream)
    patient = patients[0]
    assert patient["target_hadm_id"] == "110"
    assert patient["history_hadm_ids"] == ["101", "102"]
    assert patient["visits"][1]["drugbank_ids"] == []
    assert patient["target_drugbank_ids"] == ["DBA"]
    assert patient["procedures"] == ["Proc P"] and patient["diagnoses"] == ["Dx X"]
    assert patient["visits"][-1]["prescription_pairs"][0]["occurrences"] == 2
    with (output / "patients_dev.pkl").open("rb") as stream:
        assert pickle.load(stream)[0]["visits"][-1]["invalid_duration"]
    with (output / "records_dev.pkl").open("rb") as stream:
        assert pickle.load(stream)["records"][0][-1][0] == [0]
    with (output / "records_test.pkl").open("rb") as stream:
        assert pickle.load(stream)["records"][1][-1][0] == [1]
    graphs = load_npz(output / "graphs.npz")
    assert graphs["ehr_train6000"][1, 2] == 1
    assert graphs["ehr_rec_fit_seed13"][1, 2] == 0
    structures = load_npz(output / "substructures.npz")
    np.testing.assert_array_equal(structures["mask"], [[0, 0], [1, 0], [0, 1]])
    # The ordinary feature preparation path consumes the newly pinned output.
    features = tmp_path / "features"
    features.mkdir()
    drugs = np.asarray(vocab["drug_ids"])
    np.savez(
        features / "shared.npz",
        drug_ids=drugs,
        drug_embeddings=np.ones((3, 4), np.float32),
    )
    for split in ("train", "dev", "test"):
        arrays = load_npz(output / f"{split}.npz")
        np.savez(
            features / f"{split}.npz",
            patient_ids=arrays["patient_ids"],
            drug_ids=drugs,
            patient_embeddings=np.ones((2, 4), np.float32),
            top_indices=np.tile([0, 1], (2, 1)),
            top_scores=np.tile([0.8, 0.6], (2, 1)),
        )
    prepare(output, features, tmp_path / "prepared", emitted)
    assert PreparedData(tmp_path / "prepared", "test").num_drugs == 3
    with pytest.raises(ValueError, match="pinned chrono888"):
        FrozenDataset(output)
    with pytest.raises(FileExistsError):
        build_dataset(*construction)


def test_no_backtracking_when_latest_target_mapping_is_empty(construction):
    raw = construction[0]
    with (raw / "prescriptions.csv").open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(["1", "120", "unresolved", "00000000004"])
    with pytest.raises(ValueError, match="never backtrack"):
        build_dataset(*construction)


def test_rejects_selection_file_tampering(construction):
    raw, cohort, mapping, resources, output, config = construction
    path = cohort / "calibration_split_manifest.json"
    roles = read_json(path)
    roles["splits"]["13"]["fit"]["patient_ids"] = ["4"]
    write_json(path, roles)
    with pytest.raises(ValueError, match="Selection file hash mismatch"):
        build_dataset(*construction)
    assert not output.exists()


def test_numeric_tie_break_and_strict_mapping_normalization():
    day = datetime(2020, 1, 1)
    assert select_timeline({"2": (day, day), "10": (day, day)}, {"2", "10"}) == ["10"]
    assert normalize_ndc11("1234-5678-90")[0] == "01234567890"
    assert normalize_ndc11("1234567890")[0] is None
    assert normalize_ndc11("00000000000")[0] is None
    assert normalize_name("  Ａ Drug (oral) ") == "a drug oral"


def test_rejects_unknown_visit_drugs_instead_of_clipping(construction):
    resources = construction[3]
    graphs = load_npz(resources / "graphs.npz")
    graphs["drug_ids"][-1] = "other"
    np.savez(resources / "graphs.npz", **graphs)
    with pytest.raises(ValueError, match="refusing clipping"):
        build_dataset(*construction)


def test_cohort_pin_cannot_silently_change(construction):
    config = read_json(construction[-1])
    config["dataset"]["manifest_sha256"] = "0" * 64
    write_json(construction[-1], config)
    with pytest.raises(ValueError, match="Cohort manifest"):
        build_dataset(*construction)
    assert not construction[-2].exists()
