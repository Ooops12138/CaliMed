import numpy as np
import pytest
import torch
from calimed.data import PreparedData
from calimed.inference import evaluate, predict
from calimed.io import load_npz
from calimed.training import partition, train_calibrator, train_recommender
from calimed.variants import CAL_VARIANTS


def test_baseline_subcommand_routes_native_arguments(monkeypatch, capsys):
    from calimed.baselines.recommendation import runner
    from calimed.cli import main

    called = []

    def train(*args, **kwargs):
        called.append((args, kwargs))
        return "run/model.pt"

    monkeypatch.setattr(runner, "train", train)
    main(
        [
            "baseline",
            "train",
            "gamenet",
            "--dataset",
            "dataset",
            "--output",
            "run",
            "--config",
            "config.json",
        ]
    )
    assert called == [
        (("gamenet", "dataset", "run", "cpu", None, None), {"config_path": "config.json"})
    ]
    assert capsys.readouterr().out.strip() == "run/model.pt"


@pytest.mark.parametrize(
    "variant,paper", [(v, v != "cal_main") for v in CAL_VARIANTS] + [("cal_main", True)]
)
def test_train_predict_evaluate_without_original_project(prepared, tmp_path, variant, paper):
    backbone = train_recommender(prepared, tmp_path / "backbone", "backbone")
    # Ensure a nonempty fixed recommendation domain in this tiny synthetic case.
    state = torch.load(backbone, weights_only=True)
    state["backbone_state"]["rec_head.3.weight"].zero_()
    state["backbone_state"]["rec_head.3.bias"].fill_(1.0)
    torch.save(state, backbone)
    recommender = train_recommender(prepared, tmp_path / "recommender", "history", backbone)
    calibrator = train_calibrator(
        prepared, recommender, tmp_path / "calibrator", variant=variant, paper_ablation=paper
    )
    state = torch.load(calibrator, weights_only=True)
    assert state["cal_variant"] == variant
    data = PreparedData(prepared, "dev")
    fit, select = partition(data, shuffled=paper)
    assert state["cal_partition"]["fit_patient_ids"] == data.patient_ids[fit].tolist()
    assert state["cal_partition"]["select_patient_ids"] == data.patient_ids[select].tolist()
    assert state["cal_training"]["ece_weight"] == (
        0 if variant == "cal_no_soft_ece" else 0.1 if not paper else 0.5
    )
    assert state["cal_training"]["nll_weight"] == (
        0 if variant == "cal_no_nll" else 0.2 if not paper else 1
    )
    raw_path, cal_path = tmp_path / "raw.npz", tmp_path / "cal.npz"
    predict(prepared, recommender, "dev", raw_path, batch_size=2)
    predict(prepared, calibrator, "dev", cal_path, batch_size=2)
    raw, cal = load_npz(raw_path), load_npz(cal_path)
    np.testing.assert_array_equal(raw["raw_probabilities"], cal["raw_probabilities"])
    np.testing.assert_array_equal(raw["recommendation_mask"], cal["recommendation_mask"])
    np.testing.assert_array_equal(np.isfinite(cal["calibrated_probabilities"]), cal["valid_mask"])
    metrics = evaluate(prepared, cal_path, "dev")
    assert set(metrics) == {"recommendation", "raw_calibration", "calibration"}
    assert metrics["calibration"]["instances"] == int(cal["recommendation_mask"].sum())
    with pytest.raises(FileExistsError):
        predict(prepared, calibrator, "dev", cal_path)
    with pytest.raises(FileExistsError):
        train_recommender(prepared, tmp_path / "backbone", "backbone")
