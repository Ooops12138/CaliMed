"""Native baseline contracts and masked calibration behavior."""

import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from calimed.baselines import CALIBRATORS, RECOMMENDERS
from calimed.baselines import metrics as baseline_metrics
from calimed.baselines.calibration.runner import MaskedCalibrator
from calimed.baselines.recommendation.adapters import SMR, Clinical
from calimed.baselines.recommendation.support import mask_target
from calimed.baselines.recommendation.training import NativeClinical, NativeSMR
from calimed.io import write_npz


@pytest.fixture
def native_dataset(tmp_path):
    vocabulary = {
        "diagnosis": ["UNK", "EMPTY", "DX::10::A00", "DX::10::A001", "DX::10::B00"],
        "procedure": ["UNK", "EMPTY", "P2", "P3", "P4"],
        "drug_ids": [f"D{i}" for i in range(888)],
    }
    (tmp_path / "vocabulary.json").write_text(json.dumps(vocabulary), encoding="utf-8")
    ddi = np.zeros((888, 888), dtype=np.float32)
    ddi[0, 1] = ddi[1, 0] = 1
    np.savez(tmp_path / "graphs.npz", ddi=ddi)
    return SimpleNamespace(root=tmp_path, ddi=ddi, vocabulary=vocabulary)


@pytest.fixture
def patients():
    return [[[[2], [2], [0, 2]], [[3], [3], [1, 3]]], [[[4], [4], [4]]]]


@pytest.mark.parametrize("name", ["retain", "leap", "gamenet", "smr"])
def test_native_inference_never_uses_target_medications(name, native_dataset, patients):
    ehr = np.zeros((888, 888), dtype=np.float32)
    adapter = (
        SMR("cpu", patients, ehr, native_dataset)
        if name == "smr"
        else Clinical(name, "cpu", ehr, native_dataset)
    )
    changed = [mask_target(p) for p in patients]
    for p in changed:
        p[-1][2] = [777, 778]
    torch.manual_seed(13)
    expected = adapter.predict(patients)
    torch.manual_seed(13)
    actual = adapter.predict(changed)
    for left, right in zip(expected, actual):
        np.testing.assert_array_equal(left, right)
    assert expected[0].shape == (2, 888)
    assert expected[1].all()
    if name == "smr":
        assert np.all(expected[2].sum(1) == 5)


def test_native_training_updates_parameters(native_dataset, patients):
    adapter = NativeClinical(
        "gamenet", "cpu", np.zeros((888, 888), dtype=np.float32), native_dataset
    )
    initial = {k: v.detach().clone() for k, v in adapter.model.state_dict().items()}
    result = adapter.epoch(patients, 1)
    assert result["optimizer_steps"] == 3
    assert any(
        not torch.equal(value, adapter.model.state_dict()[key]) for key, value in initial.items()
    )


@pytest.mark.parametrize("method", CALIBRATORS)
def test_calibration_methods_handle_missing_nodes_and_keep_axis(method):
    rng = np.random.default_rng(31)
    p = rng.uniform(0.1, 0.95, (20, 4))
    p[0, 0] = 0.5
    y = (rng.random(p.shape) < 0.55).astype(int)
    valid = np.ones_like(p, dtype=bool)
    valid[::2, 1] = False
    valid[:, 3] = False
    p[~valid] = np.nan
    graph = np.ones((4, 4)) - np.eye(4)
    calibrator = MaskedCalibrator(method)
    if method == "cagcn":
        calibrator.model.epochs = 3
        calibrator.model.batch_size = 4
    calibrator.fit(p[:16], y[:16], valid[:16], graph, (p[16:], y[16:], valid[16:]))
    q = calibrator.predict(p, valid, graph)
    assert np.isfinite(q[valid]).all()
    assert np.isnan(q[~valid]).all()
    assert np.all((q[valid] >= 0) & (q[valid] <= 1))
    # A missing drug channel must not affect any fitted recommended-node loss.
    other_y = y.copy()
    other_y[~valid] = 1 - y[~valid]
    if method not in {"arc", "cagcn"}:
        second = MaskedCalibrator(method).fit(p[:16], other_y[:16], valid[:16])
        np.testing.assert_allclose(q[valid], second.predict(p, valid, graph)[valid])


def test_ranking_scores_are_rejected_as_calibration_probabilities():
    with pytest.raises(ValueError, match="probabilities"):
        MaskedCalibrator("ts").fit(np.array([[2.0, 3.0]]), np.ones((1, 2)), np.ones((1, 2), bool))


def test_recommendation_baseline_registry():
    assert len(RECOMMENDERS) == 10
    assert set(RECOMMENDERS) == {
        "retain",
        "leap",
        "dmnc",
        "gamenet",
        "safedrug",
        "drugdoctor",
        "smr",
        "tracedr",
        "vita",
        "molerec",
    }


def test_native_decisions_and_partial_axis_ap_are_preserved(tmp_path, monkeypatch):
    labels = np.asarray([[1, 1, 0, 1], [0, 1, 0, 0], [1, 0, 0, 0]])
    scores = np.asarray([[0.1, 0.2, 0.9, np.nan], [0.8, 0.7, 0.6, np.nan], [0.9, 0.2, 0.1, np.nan]])
    decision = np.asarray([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=bool)
    ids, drugs = np.asarray(["p0", "p1", "p2"]), np.asarray(["D0", "D1", "D2", "D3"])
    ddi = np.zeros((4, 4))
    ddi[0, 1] = ddi[1, 0] = 1
    dataset = SimpleNamespace(
        pin="pin", drug_ids=drugs, ddi=ddi, cohort=lambda split: (None, ids, labels)
    )
    monkeypatch.setattr(baseline_metrics, "FrozenDataset", lambda *args: dataset)
    path = tmp_path / "native.npz"
    write_npz(
        path,
        scores=scores,
        valid_mask=np.isfinite(scores),
        recommendation_mask=decision,
        patient_ids=ids,
        drug_ids=drugs,
        dataset_pin=np.asarray("pin"),
    )
    result = baseline_metrics.evaluate("unused", path, "test")
    assert result["jaccard"] == pytest.approx(5 / 9)
    assert result["macro_ap"] == pytest.approx(25 / 36)
    assert result["macro_ddi"] == pytest.approx(1 / 3)
    assert result["mean_drugs"] == 1


def test_smr_native_optimizer_updates_parameters(native_dataset, patients):
    adapter = NativeSMR("cpu", patients, np.eye(888, k=1, dtype=np.float32), native_dataset)
    initial = adapter.model.ent_emb.weight.detach().clone()
    result = adapter.epoch(patients, 1)
    assert result["optimizer_steps"] > 0
    assert not torch.equal(initial, adapter.model.ent_emb.weight)


@pytest.mark.skipif(importlib.util.find_spec("dnc") is None, reason="optional DMNC dependency")
def test_dmnc_honors_cpu_device(native_dataset, patients):
    adapter = Clinical("dmnc", "cpu", np.zeros((888, 888), dtype=np.float32), native_dataset)
    scores, valid, decisions = adapter.predict(patients)
    assert scores.shape == valid.shape == decisions.shape == (2, 888)
    assert np.isfinite(scores).all()
    assert next(adapter.model.parameters()).device.type == "cpu"
