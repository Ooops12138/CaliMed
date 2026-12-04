import random

import numpy as np
import pytest
import torch

from calimed.dataset.drug_resources import build_ddi
from calimed.features.cross_encoder import QueryDataset
from calimed.features.encoding import mean_pool
from calimed.features.pipeline import query_rows, stable_top
from calimed.features.text import diagnosis_text, drug_text, patient_text


def test_text_templates_ignore_target_medication_and_procedures():
    patient = {
        "age": 65,
        "gender": "F",
        "diagnoses": ["  HEART Failure  ", "", "Diabetes"],
    }
    expected = "age: 65, sex: F, diagnoses: heart failure, diabetes"
    assert patient_text(patient) == expected
    patient.update(medicine=["SECRET"], target_drugbank_ids=["SECRET"], procedures=["SECRET"])
    assert patient_text(patient) == expected
    assert diagnosis_text({"diagnoses": []}) == "unknown diagnosis"
    assert (
        drug_text({"drugbank_id": "DB1", "name": "A", "indication_text": ["x", "y"]}) == "DB1 A x y"
    )


def test_mean_pool_excludes_padding_and_normalizes():
    hidden = torch.tensor([[[3.0, 0.0], [0.0, 4.0], [100.0, 100.0]]])
    torch.testing.assert_close(
        mean_pool(hidden, torch.tensor([[1, 1, 0]])), torch.tensor([[0.6, 0.8]])
    )


def test_hard_negative_pool_excludes_every_positive_and_breaks_ties_by_axis():
    vectors = np.ones((2, 3), dtype=np.float32)
    drugs = np.ones((5, 3), dtype=np.float32)
    labels = np.asarray([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0]])
    rows = query_rows(vectors, drugs, labels, np.asarray([0, 1]), 3, 3)
    assert rows == [
        {"patient": 0, "pos": [0, 2], "neg": [1, 3, 4]},
        {"patient": 1, "pos": [1, 3], "neg": [0, 2, 4]},
    ]
    with pytest.raises(ValueError, match="enough distinct"):
        query_rows(vectors, drugs, np.ones((2, 5)), np.asarray([0]), 3, 3)


def test_ce_sampling_matches_native_patient_groups_and_fixes_selection():
    rows = [{"patient": 0, "pos": [0, 3], "neg": [1, 2, 4, 5, 6, 7]}]
    train = QueryDataset(rows)
    random.seed(13)
    actual = [train[0] for _ in range(12)]
    rng = random.Random(13)
    for group in actual:
        np.testing.assert_array_equal(
            group[:, 1], [rng.choice(rows[0]["pos"]), *rng.sample(rows[0]["neg"], 5)]
        )
        assert (group[:, 0] == 0).all()
    assert len({g[0, 1] for g in actual}) == 2
    select = QueryDataset(rows, stochastic=False)
    fixed = select[0].copy()
    random.seed(100)
    np.testing.assert_array_equal(select[0], fixed)


def test_top_candidates_have_stable_ties_and_reject_nonfinite_scores():
    scores = np.asarray([[0.5, 0.8, 0.8, 0.2]], dtype=np.float32)
    top, p = stable_top(scores, 3)
    np.testing.assert_array_equal(top, [[1, 2, 0]])
    np.testing.assert_array_equal(p, np.asarray([[0.8, 0.8, 0.5]], dtype=np.float32))
    with pytest.raises(ValueError):
        stable_top(np.asarray([[np.nan, 0.2]]), 1)


def test_ddi_least_frequency_cutoff_mapping_and_symmetry(tmp_path):
    ddi = tmp_path / "ddi.csv"
    ddi.write_text(
        "STITCH 1,STITCH 2,Polypharmacy Side Effect,Side Effect Name\n"
        + "".join(f"C1,C2,E{i:02},n{i:02}\n" for i in range(41))
        + "C2,C3,E40,n40\n",
        encoding="utf-8",
    )
    atc, mapping = tmp_path / "atc.csv", tmp_path / "mapping.csv"
    atc.write_text("C1,A\nC2,B\nC3,C\n", encoding="utf-8")
    mapping.write_text("atc5,drugbank_id\nA,DB0\nB,DB1\nB,DB2\nC,DB3\n", encoding="utf-8")
    graph, effects = build_ddi(ddi, atc, mapping, ["DB3", "DB2", "DB1", "DB0"])
    assert len(effects) == 40 and {r["effect_id"] for r in effects} == {
        f"E{i:02}" for i in range(40)
    }
    assert graph.sum() == 4 and graph[3, 1] == graph[3, 2] == 1
    assert not graph[0].any() and not graph.diagonal().any()
    np.testing.assert_array_equal(graph, graph.T)
