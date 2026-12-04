import copy

import pytest
import torch
from calimed.data import PreparedData
from calimed.graph import GraphInputs
from calimed.inference import predict
from calimed.io import load_npz
from calimed.models import CalMain, HistoryAdjustment, RecMain
from calimed.runtime import seed_all
from calimed.training import train_calibrator, train_recommender
from calimed.variants import CAL_VARIANTS, REC_VARIANTS


@pytest.mark.parametrize("variant", REC_VARIANTS)
def test_recommendation_component_invariants(prepared, variant):
    data = PreparedData(prepared, "train")
    kwargs, ids, _, history = GraphInputs.from_data(data).batch([0, 1])
    model = RecMain(
        data.node_feat_dim, data.patient_dim, variant=variant, **data.config["recommender"]
    ).eval()
    changed = copy.deepcopy(kwargs)
    if variant == "rec_no_patient":
        changed["patient_embedding"] += 23
    elif variant == "rec_no_candidate":
        changed["x"][:, :2] += 7
    elif variant in {"rec_no_graph", "rec_no_edge_attr"}:
        changed["edge_attr"] *= 0.73
        if variant == "rec_no_graph":
            changed["edge_index"] = changed["edge_index"][:, :0]
            changed["edge_attr"] = changed["edge_attr"][:0]
    raw, nodes, _ = model(**kwargs)
    torch.testing.assert_close(model(**changed)[0], raw, rtol=0, atol=0)
    edges, attrs = model.graph_inputs(kwargs["edge_index"], kwargs["edge_attr"])
    if variant == "rec_no_graph":
        assert edges.numel() == 0
    if variant == "rec_no_edge_attr":
        torch.testing.assert_close(edges, kwargs["edge_index"])
        assert not attrs.any()
    if variant in {"rec_no_ddi_edges", "rec_no_occ_edges"}:
        column = 0 if variant == "rec_no_ddi_edges" else 1
        assert not attrs[:, column].any() and attrs[:, 1 - column].gt(0).all()
    addon = HistoryAdjustment(data.num_drugs, variant)
    addon.drug_bias.data.fill_(0.3)
    if variant != "rec_no_history":
        addon.history_weights.data.fill_(0.7)
    z = addon(raw.reshape(ids.shape), ids, history[:, 0].reshape(ids.shape))
    if variant == "rec_no_history":
        torch.testing.assert_close(z, raw.reshape(ids.shape) + 0.3)
        assert "history_weights" not in addon.state_dict()
    z.square().mean().backward()
    assert model.rec_head[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("variant", CAL_VARIANTS)
def test_calibration_component_invariants(prepared, variant):
    data = PreparedData(prepared, "train")
    kwargs, ids, _, history = GraphInputs.from_data(data).batch([0, 1])
    model = CalMain(
        8,
        data.node_feat_dim,
        {"mean": [0] * 4, "scale": [1] * 4},
        variant=variant,
        **data.config["calibrator"],
    ).eval()
    model.context_head[-1].weight.data.fill_(0.1)
    args = [
        torch.linspace(-1, 1, ids.numel()),
        torch.randn(ids.numel(), 8),
        kwargs["x"],
        kwargs["edge_index"],
        kwargs["edge_attr"],
        history,
    ]
    z, temperature, shift = model(*args)
    if variant == "cal_no_history":
        changed = list(args)
        changed[-1] = history + 19
        torch.testing.assert_close(model(*changed)[0], z, rtol=0, atol=0)
    if variant == "cal_no_graph":
        changed = list(args)
        changed[3], changed[4] = args[3][:, :0], args[4][:0]
        torch.testing.assert_close(model(*changed)[0], z, rtol=0, atol=0)
    edges, attrs = model.graph_inputs(args[3], args[4])
    if variant in {"cal_no_ddi", "cal_no_occ"}:
        column = 0 if variant == "cal_no_ddi" else 1
        assert not attrs[:, column].any() and attrs[:, 1 - column].gt(0).all()
    if variant == "cal_no_graph":
        assert not edges.numel()
    if variant == "cal_no_temperature":
        assert torch.equal(temperature, torch.ones_like(temperature))
    if variant == "cal_no_shift":
        assert not shift.any()
    torch.testing.assert_close(z, args[0] / temperature + shift, rtol=0, atol=0)
    z.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("variant", REC_VARIANTS)
def test_recommendation_variant_training_and_graph_provenance(prepared, tmp_path, variant):
    backbone = train_recommender(prepared, tmp_path / "base", "backbone", variant=variant)
    model = train_recommender(prepared, tmp_path / "rec", "history", backbone)
    saved = torch.load(model, weights_only=True)
    cohort = "train" if variant == "rec_main" else "dev"
    assert saved["rec_variant"] == variant and saved["rec_cohort"] == cohort
    assert all(p.startswith(cohort) for p in saved["rec_partition"]["fit_patient_ids"])
    for path in (backbone, model):
        state = torch.load(path, weights_only=True)
        assert state["rec_training"]["lambda_ddi"] == (0 if variant == "rec_no_ddi_loss" else 0.5)
    # Distinguishable graph inputs prove inference follows the saved graph cohort.
    data = PreparedData(prepared, "dev")
    data.shared["occurrence"].fill(0)
    assert GraphInputs.from_data(data, cohort="train").occurrence.sum() == 0
    assert GraphInputs.from_data(data, cohort="dev").occurrence.sum() > 0
    out = tmp_path / "prediction.npz"
    predict(prepared, model, "dev", out)
    assert load_npz(out)["rec_variant"].item() == variant
    if variant != "rec_main":
        with pytest.raises(ValueError, match="train-fitted rec_main"):
            train_calibrator(prepared, model, tmp_path / "invalid_cal")


def test_only_table_versions_and_identical_shared_initialization():
    assert len(REC_VARIANTS) == len(CAL_VARIANTS) == 9
    for cls, variants, args in (
        (RecMain, REC_VARIANTS, (6, 3)),
        (CalMain, CAL_VARIANTS, (8, 6, {"mean": [0] * 4, "scale": [1] * 4})),
    ):
        seed_all(13)
        reference = cls(*args).state_dict()
        for variant in variants:
            seed_all(13)
            actual = cls(*args, variant=variant).state_dict()
            for key in reference:
                torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
        with pytest.raises(ValueError, match="Unknown model variant"):
            cls(*args, variant="legacy_dynamic_edges")


def test_paper_full_reference_is_explicit_and_history_inherits(prepared, tmp_path):
    backbone = train_recommender(prepared, tmp_path / "base", "backbone", paper_ablation=True)
    model = train_recommender(prepared, tmp_path / "rec", "history", backbone)
    state = torch.load(model, weights_only=True)
    assert state["rec_variant"] == "rec_main"
    assert state["rec_protocol"] == "paper_ablation" and state["rec_cohort"] == "dev"
    with pytest.raises(ValueError, match="variant must match"):
        train_recommender(
            prepared, tmp_path / "wrong", "history", backbone, variant="rec_no_history"
        )
    with pytest.raises(ValueError, match="train-fitted rec_main"):
        train_calibrator(prepared, model, tmp_path / "invalid_cal")
