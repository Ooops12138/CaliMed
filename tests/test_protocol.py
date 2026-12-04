import copy

import numpy as np
import pytest
import torch
from calimed.data import PreparedData, occurrence_graph, validate_features
from calimed.graph import GraphInputs
from calimed.history import history_features
from calimed.losses import recommendation_loss, soft_ece
from calimed.metrics import calibration_metrics, recommendation_metrics
from calimed.models import CalMain, HistoryAdjustment, RecMain


class UnreadableTarget:
    def __iter__(self):
        raise AssertionError("Target medications leaked into inference")


def test_history_never_reads_target_medication_or_procedures():
    records = [[[[2, 3], [0], [0]], [[4], [999], []], [[2, 3], [], UnreadableTarget()]]]
    evidence, similarity = history_features(records, 3)
    expected = np.exp(1) / (np.exp(1) + 1)
    np.testing.assert_allclose(evidence, [[expected, 0, 0]], rtol=1e-7)
    np.testing.assert_array_equal(similarity, [1])
    no_history, s = history_features([[[[2], [], UnreadableTarget()]]], 3)
    assert not no_history.any() and not s.any()


def test_zero_similarity_is_uniform_and_empty_history_visits_count():
    records = [[[[0, 1], [], [0]], [[1], [], []], [[1], [], [2]]]]
    evidence, similarity = history_features(records, 3)
    np.testing.assert_array_equal(evidence, [[0.5, 0, 0]])
    assert not similarity.any()


def test_occurrence_excludes_selection_patients():
    records = [[[[2], [], [0, 1]]], [[[2], [], [1, 2]]]]
    graph = occurrence_graph(records[:1], 3)
    assert graph[0, 1] == 1 and graph[1, 2] == 0
    assert not graph.diagonal().any()


def test_prepared_hash_tampering_is_rejected(prepared):
    with (prepared / "dev.npz").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        PreparedData(prepared, "dev")


def test_candidate_axis_and_duplicates_are_rejected(prepared):
    data = PreparedData(prepared, "train")
    bad = copy.deepcopy(data.arrays)
    bad["drug_ids"] = bad["drug_ids"][::-1]
    with pytest.raises(ValueError, match="drug IDs"):
        validate_features(bad, data.patient_ids, data.drug_ids, data.top_k)
    bad = copy.deepcopy(data.arrays)
    bad["top_indices"][0] = [0, 0, 2]
    with pytest.raises(ValueError, match="unique"):
        validate_features(bad, data.patient_ids, data.drug_ids, data.top_k)


def test_graph_inputs_are_label_free_unique_and_isolate_patients(prepared):
    data = PreparedData(prepared, "train")
    graph = GraphInputs.from_data(data)
    first = graph.batch([0, 1])
    data.arrays["labels"][:] = 1 - data.arrays["labels"]
    second = GraphInputs.from_data(data).batch([0, 1])
    for key in first[0]:
        torch.testing.assert_close(first[0][key], second[0][key], rtol=0, atol=0)
    edges = first[0]["edge_index"]
    assert torch.equal(edges[0] // 3, edges[1] // 3)
    assert not (edges[0] == edges[1]).any()
    assert torch.unique(edges, dim=1).shape == edges.shape
    assert not hasattr(graph, "labels")


@pytest.mark.parametrize("empty", [False, True])
def test_model_bounds_formula_and_gradients(prepared, empty):
    data = PreparedData(prepared, "train")
    kwargs, ids, ddi, history = GraphInputs.from_data(data).batch([0, 1])
    if empty:
        kwargs["edge_index"] = kwargs["edge_index"][:, :0]
        kwargs["edge_attr"] = kwargs["edge_attr"][:0]
    backbone = RecMain(data.node_feat_dim, data.patient_dim, **data.config["recommender"])
    raw, nodes, _ = backbone(**kwargs)
    addon = HistoryAdjustment(data.num_drugs)
    adjusted = addon(raw.reshape(ids.shape), ids, history[:, 0].reshape(ids.shape))
    torch.testing.assert_close(adjusted.reshape(-1), raw, rtol=0, atol=0)
    loss = recommendation_loss(adjusted, torch.ones_like(adjusted), ddi)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in backbone.parameters())
    calibrator = CalMain(
        8,
        data.node_feat_dim,
        {"mean": [0, 5, 9, 0], "scale": [1, 2, 3, 1]},
        **data.config["calibrator"],
    )
    seen = []
    hook = calibrator.context_head[0].register_forward_pre_hook(
        lambda _, args: seen.append(args[0])
    )
    z, temperature, shift = calibrator(
        raw, nodes, kwargs["x"], kwargs["edge_index"], kwargs["edge_attr"], history
    )
    hook.remove()
    torch.testing.assert_close(z, raw / temperature + shift, rtol=0, atol=0)
    assert (temperature >= 0.05).all() and (temperature <= 10).all()
    assert (shift.abs() <= 4).all()
    assert not seen[0][:, 1:3].any()
    (soft_ece(z.sigmoid(), torch.ones_like(z)) + z.square().mean()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in calibrator.parameters())


def test_strict_threshold_macro_ddi_and_full_gold_ap():
    p = np.asarray([[0.9, 0.8, 0.7, np.nan], [0.5, 0.8, 0.1, np.nan]])
    y = np.asarray([[1, 1, 1, 1], [1, 0, 0, 0]])
    ddi = np.zeros((4, 4))
    ddi[0, 1] = 1
    result = recommendation_metrics(p, y, np.isfinite(p), ddi)
    assert result["ddi_rate_patient_macro"] == pytest.approx(1 / 6)
    assert result["mean_medications"] == 2
    assert result["recall"] == pytest.approx(0.375)
    assert result["prauc"] == pytest.approx(0.75)
    mask = np.isfinite(p) & (p > 0.5)
    calibrated = np.where(np.isfinite(p), 0.1, np.nan)
    assert calibration_metrics(calibrated, y, mask)["instances"] == 4
    assert calibration_metrics(calibrated, y, mask)["brier"] == pytest.approx((3 * 0.81 + 0.01) / 4)


def test_empty_soft_ece_keeps_gradient_path():
    p = torch.empty(0, requires_grad=True)
    soft_ece(p, torch.empty(0)).backward()
    assert p.grad is not None
