"""One group per patient: random one positive and five semantic hard negatives."""

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..io import new_directory, read_json, sha256, write_json
from ..runtime import seed_all
from .encoding import load_ce, precision, tokenize_pairs
from .inputs import finish_bundle, load_bundle, model_fingerprint


class QueryDataset(Dataset):
    def __init__(self, rows, group_size=6, seed=13, stochastic=True):
        self.rows, self.group_size = rows, group_size
        if group_size < 2 or len({r["patient"] for r in rows}) != len(rows):
            raise ValueError("CE data must contain one group per distinct patient")
        for row in rows:
            if (
                not row["pos"]
                or len(set(row["neg"])) < group_size - 1
                or len(set(row["neg"])) != len(row["neg"])
                or set(row["pos"]) & set(row["neg"])
            ):
                raise ValueError("CE positive and negative pools must be nonempty and disjoint")
        rng = random.Random(seed + 1)
        self.fixed = None if stochastic else [self.sample(row, rng) for row in rows]

    def sample(self, row, rng):
        return np.asarray(
            [(row["patient"], rng.choice(row["pos"]))]
            + [(row["patient"], d) for d in rng.sample(row["neg"], self.group_size - 1)],
            dtype=np.int64,
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.sample(self.rows[index], random) if self.fixed is None else self.fixed[index]


class PairCollator:
    def __init__(self, tokenizer, texts, recipe):
        self.tokenizer, self.texts, self.recipe = tokenizer, texts, recipe

    def __call__(self, rows):
        pairs = np.concatenate(rows)
        return tokenize_pairs(
            self.tokenizer,
            [self.texts["queries"][int(p)] for p, _ in pairs],
            [self.texts["drugs"][int(d)] for _, d in pairs],
            self.recipe,
        )


def group_loss(model, batch, device, group_size):
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    with precision(device):
        logits = model(**batch).logits
    grouped = logits.float().reshape(-1, group_size)
    return F.cross_entropy(grouped, torch.zeros(len(grouped), device=device, dtype=torch.long))


def train_ce(data, model_path, output, device="cpu"):
    from transformers import get_linear_schedule_with_warmup

    data = Path(data)
    config = load_bundle(data)
    c, fit_count = config["cross_encoder"], config["dataset"]["fit_count"]
    if any(c[k] < 1 for k in ("epochs", "batch_size", "gradient_accumulation")) or c["workers"] < 0:
        raise ValueError("Invalid CE training budget")
    texts = read_json(data / "texts.json")
    rows = {kind: read_json(data / f"queries_{kind}.json") for kind in ("train", "select")}
    total = fit_count + config["dataset"]["select_count"]
    for kind, expected in (
        ("train", list(range(fit_count))),
        ("select", list(range(fit_count, total))),
    ):
        if [r["patient"] for r in rows[kind]] != expected:
            raise ValueError("CE fit/select must use the original ordered train partition")
        for row in rows[kind]:
            if any(
                type(d) is not int or not 0 <= d < len(texts["drugs"])
                for d in row["pos"] + row["neg"]
            ):
                raise ValueError("CE drug index outside the frozen axis")
    if len(texts["queries"]) != total or len(texts["drugs"]) != config["dataset"]["num_drugs"]:
        raise ValueError("CE text axes disagree")
    out = new_directory(output)
    seed_all(config["seed"])
    tokenizer, model = load_ce(model_path, device)
    loaders = {
        kind: DataLoader(
            QueryDataset(rows[kind], c["group_size"], config["seed"], stochastic=kind == "train"),
            batch_size=c["batch_size"],
            shuffle=kind == "train",
            generator=torch.Generator().manual_seed(config["seed"]),
            collate_fn=PairCollator(tokenizer, texts, c),
            num_workers=c["workers"],
            pin_memory=str(device).startswith("cuda"),
        )
        for kind in rows
    }
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"]
    )
    steps, accumulation = len(loaders["train"]), c["gradient_accumulation"]
    total_updates = math.ceil(steps / accumulation) * c["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, math.ceil(total_updates * c["warmup_ratio"]), total_updates
    )
    history, best, best_epoch = [], float("inf"), None
    for epoch in range(1, c["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sums, count = 0.0, 0
        for step, batch in enumerate(loaders["train"]):
            loss = group_loss(model, batch, device, c["group_size"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite CE loss")
            groups = len(batch["input_ids"]) // c["group_size"]
            sums, count = sums + float(loss.detach()) * groups, count + groups
            window = min(accumulation, steps - (step // accumulation) * accumulation)
            (loss / window).backward()
            if (step + 1) % accumulation == 0 or step + 1 == steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        model.eval()
        valid_sum, valid_count = 0.0, 0
        with torch.inference_mode():
            for batch in loaders["select"]:
                groups = len(batch["input_ids"]) // c["group_size"]
                valid_sum += float(group_loss(model, batch, device, c["group_size"])) * groups
                valid_count += groups
        metric = valid_sum / valid_count
        if not math.isfinite(metric):
            raise ValueError("Nonfinite CE selection loss")
        improved = metric < best
        if improved:
            best, best_epoch = metric, epoch
            model.save_pretrained(out / "best", safe_serialization=True)
            tokenizer.save_pretrained(out / "best")
        row = {
            "epoch": epoch,
            "train_group_ce": sums / count,
            "select_group_ce": metric,
            "selected": improved,
        }
        history.append(row)
        write_json(out / "history.json", history)
        print(row, flush=True)
    finish_bundle(
        out,
        config,
        {
            "training_data_manifest_sha256": sha256(data / "manifest.json"),
            "foundation": model_fingerprint(model_path),
            "best": model_fingerprint(out / "best"),
            "best_epoch": best_epoch,
            "optimizer_updates": total_updates,
        },
    )
    return out / "best"
