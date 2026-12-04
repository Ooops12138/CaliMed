"""Self-contained checkpoint loading and shared model forward paths."""

import random

import numpy as np
import torch

from .io import require_equal
from .models import CalMain, HistoryAdjustment, RecMain


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def checkpoint_metadata(data, kind):
    return {
        "format_version": 2,
        "kind": kind,
        "config": data.config,
        "data_pin": data.pin,
        "drug_ids": data.drug_ids.tolist(),
        "node_feat_dim": data.node_feat_dim,
        "patient_dim": data.patient_dim,
        "num_drugs": data.num_drugs,
    }


def load_checkpoint(path, data):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format_version"] != 2 or saved["data_pin"] != data.pin:
        raise ValueError("Checkpoint was created for different prepared inputs")
    require_equal(saved["drug_ids"], data.drug_ids, "Checkpoint drug IDs")
    if saved["config"] != data.config:
        raise ValueError("Checkpoint configuration mismatch")
    return saved


def build_recommender(saved, device):
    model = RecMain(
        saved["node_feat_dim"],
        saved["patient_dim"],
        variant=saved["rec_variant"],
        **saved["config"]["recommender"],
    ).to(device)
    model.load_state_dict(saved["backbone_state"], strict=True)
    addon = None
    if "history_state" in saved:
        addon = HistoryAdjustment(saved["num_drugs"], saved["rec_variant"]).to(device)
        addon.load_state_dict(saved["history_state"], strict=True)
        addon.eval()
    return model.eval(), addon


def build_calibrator(saved, device):
    model = CalMain(
        saved["config"]["recommender"]["out_dim"],
        saved["node_feat_dim"],
        saved["normalizers"],
        variant=saved["cal_variant"],
        **saved["config"]["calibrator"],
    ).to(device)
    model.load_state_dict(saved["calibrator_state"], strict=True)
    return model.eval()


def forward_recommender(backbone, addon, graph, rows):
    kwargs, ids, ddi, history = graph.batch(rows)
    logits, embeddings, _ = backbone(**kwargs)
    logits = logits.reshape(ids.shape)
    if addon is not None:
        logits = addon(logits, ids, history[:, 0].reshape(ids.shape))
    return kwargs, ids, ddi, history, logits, embeddings


def forward_calibrator(calibrator, kwargs, logits, embeddings, history):
    return calibrator(
        logits.reshape(-1),
        embeddings,
        kwargs["x"],
        kwargs["edge_index"],
        kwargs["edge_attr"],
        history,
    )


def expand_candidates(values, top, num_drugs):
    full = np.full((len(top), num_drugs), np.nan, dtype=np.float32)
    np.put_along_axis(full, top, values, axis=1)
    return full


@torch.no_grad()
def candidate_probabilities(backbone, addon, graph, rows, batch_size=32):
    output = []
    for begin in range(0, len(rows), batch_size):
        part = rows[begin : begin + batch_size]
        logits = forward_recommender(backbone, addon, graph, part)[4]
        output.append(logits.sigmoid().cpu().numpy())
    return np.concatenate(output)
