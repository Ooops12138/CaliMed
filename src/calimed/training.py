"""Three training stages with fixed patient partitions and self-contained checkpoints."""

import json

import numpy as np
import torch
from torch.nn import functional as F

from .data import PreparedData
from .graph import GraphInputs
from .io import new_directory, sha256
from .losses import recommendation_loss, soft_ece
from .metrics import calibration_metrics, recommendation_metrics
from .models import CalMain, HistoryAdjustment, RecMain
from .runtime import (
    build_recommender,
    candidate_probabilities,
    checkpoint_metadata,
    cpu_state,
    expand_candidates,
    forward_calibrator,
    forward_recommender,
    load_checkpoint,
    seed_all,
)
from .variants import CAL_VARIANTS, REC_VARIANTS, require_variant


def partition(data, shuffled=False):
    fit_count = data.config["dataset"]["fit_count"]
    select_count = data.config["dataset"]["select_count"]
    if len(data) != fit_count + select_count or min(fit_count, select_count) < 1:
        raise ValueError("Invalid fixed fit/select partition")
    rows = np.arange(len(data))
    if shuffled:
        rows = np.random.default_rng(
            data.config["paper_ablation"]["calibration_split_seed"]
        ).permutation(rows)
    return rows[:fit_count], rows[fit_count:]


def partition_metadata(data, fit, select):
    return {
        "cohort": data.split,
        "fit_patient_ids": data.patient_ids[fit].tolist(),
        "select_patient_ids": data.patient_ids[select].tolist(),
    }


def calibration_settings(config, variant, paper_ablation):
    settings = dict(config["calibration_training"])
    if paper_ablation:
        settings.update(config["paper_ablation"]["calibration_training"])
    if variant == "cal_no_soft_ece":
        settings["ece_weight"] = 0.0
    if variant == "cal_no_nll":
        settings["nll_weight"] = 0.0
    return settings


def log_epoch(output, record):
    with (output / "history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
    print(json.dumps(record, allow_nan=False), flush=True)


@torch.no_grad()
def select_recommender(backbone, addon, graph, data, rows):
    backbone.eval()
    if addon is not None:
        addon.eval()
    p = candidate_probabilities(backbone, addon, graph, rows)
    full = expand_candidates(p, data.arrays["top_indices"][rows], data.num_drugs)
    return recommendation_metrics(
        full, data.arrays["labels"][rows], np.isfinite(full), data.shared["ddi"]
    )


def train_recommender(
    data_path, output, stage, checkpoint=None, device="cpu", variant=None, paper_ablation=False
):
    if stage not in {"backbone", "history"}:
        raise ValueError("Unknown recommendation training stage")
    # A history stage inherits its backbone variant and training cohort exactly.
    data = PreparedData(data_path, "train")
    parent = load_checkpoint(checkpoint, data) if stage == "history" and checkpoint else None
    if stage == "history":
        if parent is None or parent["kind"] != "backbone":
            raise ValueError("History training requires an unadjusted backbone checkpoint")
        if variant is not None and variant != parent["rec_variant"]:
            raise ValueError("History variant must match the backbone")
        if paper_ablation and parent["rec_protocol"] != "paper_ablation":
            raise ValueError("History protocol must match the backbone")
        variant = parent["rec_variant"]
        paper_ablation = parent["rec_protocol"] == "paper_ablation"
    variant = require_variant(variant or "rec_main", REC_VARIANTS)
    paper_ablation = paper_ablation or variant != "rec_main"
    cohort = "dev" if paper_ablation else "train"
    if cohort != "train":
        data = PreparedData(data_path, cohort)
    fit, select = partition(data)
    config = data.config
    settings = dict(config["backbone_training" if stage == "backbone" else "history_training"])
    if variant == "rec_no_ddi_loss":
        settings["lambda_ddi"] = 0.0
    seed_all(config["seed"])
    if stage == "history":
        backbone, _ = build_recommender(parent, device)
        backbone.requires_grad_(False)
        addon = HistoryAdjustment(data.num_drugs, variant).to(device)
        target = addon
    else:
        backbone = RecMain(
            data.node_feat_dim, data.patient_dim, variant=variant, **config["recommender"]
        ).to(device)
        addon, target = None, backbone
    graph = GraphInputs.from_data(data, device, cohort)
    labels = torch.as_tensor(data.arrays["labels"], dtype=torch.float32, device=device)
    output = new_directory(output)
    kind = "backbone" if stage == "backbone" else "recommender"
    metadata = dict(
        checkpoint_metadata(data, kind),
        rec_variant=variant,
        rec_cohort=cohort,
        rec_protocol="paper_ablation" if paper_ablation else "fixed",
        rec_partition=partition_metadata(data, fit, select),
        rec_training=settings,
    )
    if parent is not None:
        metadata["upstream_sha256"] = sha256(checkpoint)
    optimizer = torch.optim.Adam(
        target.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    # Keep dropout and shuffle streams independent of parameter initialization.
    seed_all(config["seed"])
    rng = np.random.default_rng(config["seed"])
    best, wait = -float("inf"), 0

    def save(epoch, score):
        state = dict(metadata, backbone_state=cpu_state(backbone), epoch=epoch, selection=score)
        if addon is not None:
            state["history_state"] = cpu_state(addon)
        torch.save(state, output / "model.pt")

    if addon is not None:
        initial = select_recommender(backbone, addon, graph, data, select)
        best = initial["f1"]
        save(0, initial)
    for epoch in range(1, settings["max_epochs"] + 1):
        backbone.train(stage == "backbone")
        target.train()
        total = 0.0
        order = rng.permutation(fit)
        for start in range(0, len(order), settings["batch_size"]):
            rows = order[start : start + settings["batch_size"]]
            if addon is None:
                _, ids, ddi, _, logits, _ = forward_recommender(backbone, None, graph, rows)
            else:
                with torch.no_grad():
                    _, ids, ddi, history, base, _ = forward_recommender(backbone, None, graph, rows)
                logits = addon(base, ids, history[:, 0].reshape(ids.shape))
            gold = labels[torch.as_tensor(rows, device=device)[:, None], ids]
            loss = recommendation_loss(
                logits, gold, ddi, settings["positive_weight"], settings["lambda_ddi"]
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite recommendation objective")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in target.parameters()):
                raise ValueError("Nonfinite recommendation gradients")
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        scores = select_recommender(backbone, addon, graph, data, select)
        improved = scores["f1"] > best
        if improved:
            best, wait = scores["f1"], 0
            save(epoch, scores)
        else:
            wait += 1
        log_epoch(
            output,
            {"epoch": epoch, "loss": total / len(fit), "selection": scores, "selected": improved},
        )
        if wait >= settings["patience"]:
            break
    return output / "model.pt"


def history_normalizers(data, fit):
    evidence = np.take_along_axis(
        data.arrays["history_evidence"][fit], data.arrays["top_indices"][fit], axis=1
    ).astype(np.float64)
    similarity = data.arrays["history_similarity"][fit].astype(np.float64)
    return {
        "mean": [float(evidence.mean()), 0.0, 0.0, float(similarity.mean())],
        "scale": [max(float(evidence.std()), 1e-6), 1.0, 1.0, max(float(similarity.std()), 1e-6)],
    }


def calibration_batch(backbone, addon, calibrator, graph, labels, rows):
    with torch.no_grad():
        kwargs, ids, _, history, logits, embeddings = forward_recommender(
            backbone, addon, graph, rows
        )
    z = forward_calibrator(calibrator, kwargs, logits, embeddings, history)[0]
    gold = labels[torch.as_tensor(rows, device=labels.device)[:, None], ids].reshape(-1)
    frozen_mask = logits.reshape(-1).sigmoid() > 0.5
    return z[frozen_mask], gold[frozen_mask]


@torch.no_grad()
def select_calibrator(backbone, addon, calibrator, graph, labels, rows, settings):
    calibrator.eval()
    zs, ys = [], []
    for start in range(0, len(rows), settings["batch_size"]):
        z, y = calibration_batch(
            backbone, addon, calibrator, graph, labels, rows[start : start + settings["batch_size"]]
        )
        zs.append(z.cpu())
        ys.append(y.cpu())
    z, y = torch.cat(zs), torch.cat(ys)
    if not len(z):
        raise ValueError("The selection cohort has no frozen recommendation nodes")
    probabilities = z.float().sigmoid()
    scores = calibration_metrics(
        probabilities.numpy(), y.numpy(), np.ones(len(y), dtype=bool), settings["ece_bins"]
    )
    scores["soft_ece"] = float(
        soft_ece(probabilities, y, settings["ece_bins"], settings["ece_bandwidth"])
    )
    scores["objective"] = scores["nll"] + settings["selection_ece_weight"] * scores["soft_ece"]
    return scores


def train_calibrator(
    data_path, checkpoint, output, device="cpu", variant="cal_main", paper_ablation=False
):
    data = PreparedData(data_path, "dev")
    require_variant(variant, CAL_VARIANTS)
    paper_ablation = paper_ablation or variant != "cal_main"
    fit, select = partition(data, shuffled=paper_ablation)
    saved = load_checkpoint(checkpoint, data)
    if (
        saved["kind"] != "recommender"
        or saved["rec_variant"] != "rec_main"
        or saved["rec_protocol"] != "fixed"
        or saved["rec_cohort"] != "train"
    ):
        raise ValueError("Calibration requires the frozen train-fitted rec_main with history")
    settings = calibration_settings(data.config, variant, paper_ablation)
    batch_size, window = settings["batch_size"], settings["optimizer_window"]
    if batch_size < 1 or window < batch_size or window % batch_size:
        raise ValueError("Optimizer window must be a positive multiple of physical batch size")
    seed_all(data.config["seed"])
    backbone, addon = build_recommender(saved, device)
    backbone.requires_grad_(False)
    addon.requires_grad_(False)
    normalizers = history_normalizers(data, fit)
    calibrator = CalMain(
        data.config["recommender"]["out_dim"],
        data.node_feat_dim,
        normalizers,
        variant=variant,
        **data.config["calibrator"],
    ).to(device)
    graph = GraphInputs.from_data(data, device)
    labels = torch.as_tensor(data.arrays["labels"], dtype=torch.float32, device=device)
    output = new_directory(output)
    optimizer = torch.optim.Adam(
        calibrator.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    rng = np.random.default_rng(data.config["seed"])
    best, wait = float("inf"), 0
    for epoch in range(1, settings["max_epochs"] + 1):
        calibrator.train()
        order = rng.permutation(fit)
        total, count = 0.0, 0
        for start in range(0, len(order), window):
            group = order[start : start + window]
            zs, ys, local_ece = [], [], []
            optimizer.zero_grad(set_to_none=True)
            for begin in range(0, len(group), batch_size):
                z, y = calibration_batch(
                    backbone, addon, calibrator, graph, labels, group[begin : begin + batch_size]
                )
                if not len(z):
                    continue
                zs.append(z)
                ys.append(y)
                local_ece.append(
                    soft_ece(z.sigmoid(), y, settings["ece_bins"], settings["ece_bandwidth"])
                    * len(z)
                )
            if not zs:
                continue
            z, y = torch.cat(zs), torch.cat(ys)
            loss = settings["ece_weight"] * sum(local_ece) / len(z) + settings[
                "nll_weight"
            ] * F.binary_cross_entropy_with_logits(z, y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite calibration objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                calibrator.parameters(), settings["clip_grad_norm"], error_if_nonfinite=True
            )
            optimizer.step()
            total += float(loss.detach()) * len(z)
            count += len(z)
        if count == 0:
            raise ValueError("The fitting cohort has no frozen recommendation nodes")
        scores = select_calibrator(backbone, addon, calibrator, graph, labels, select, settings)
        improved = scores["objective"] < best
        if improved:
            best, wait = scores["objective"], 0
            state = dict(
                saved,
                kind="calibrator",
                cal_variant=variant,
                cal_protocol="paper_ablation" if paper_ablation else "fixed",
                cal_partition=partition_metadata(data, fit, select),
                cal_training=settings,
                normalizers=normalizers,
                calibrator_state=cpu_state(calibrator),
                epoch=epoch,
                selection=scores,
                upstream_sha256=sha256(checkpoint),
            )
            torch.save(state, output / "model.pt")
        else:
            wait += 1
        log_epoch(
            output,
            {
                "epoch": epoch,
                "loss": total / count,
                "selection": scores,
                "selected": improved,
            },
        )
        if epoch >= settings["minimum_epochs"] and wait >= settings["patience"]:
            break
    return output / "model.pt"
