"""Independent embedding export, CE dataset construction and stable Top300 ranking.

Recipes follow the verified paper_tmr888_top300 patient-sampling pipeline.
"""

from pathlib import Path

import numpy as np
import torch

from ..io import load_npz, new_directory, require_equal, sha256, write_json
from .encoding import encode_texts, load_ce, pair_batch, precision
from .inputs import SPLITS, finish_bundle, load_bundle, load_dataset, model_fingerprint


def encode(dataset, encoder, output, config_path, device="cpu", batch_size=64):
    out = new_directory(output)
    config, drugs, descriptions, cohorts = load_dataset(dataset, config_path)
    vectors = encode_texts(descriptions, encoder, device, batch_size)
    np.savez_compressed(out / "shared.npz", drug_ids=drugs, drug_embeddings=vectors)
    contexts = [text for split in SPLITS for text in cohorts[split]["contexts"]]
    patient_vectors = encode_texts(contexts, encoder, device, batch_size)
    texts = {"drugs": descriptions}
    offset = 0
    for split in SPLITS:
        rows = cohorts[split]
        stop = offset + len(rows["patient_ids"])
        np.savez_compressed(
            out / f"{split}.npz",
            patient_ids=rows["patient_ids"],
            drug_ids=drugs,
            patient_embeddings=patient_vectors[offset:stop],
        )
        texts[split] = {k: rows[k] for k in ("queries", "contexts")}
        offset = stop
    train = cohorts["train"]
    queries = encode_texts(train["queries"], encoder, device, batch_size)
    np.savez_compressed(
        out / "query_embeddings.npz",
        patient_ids=train["patient_ids"],
        drug_ids=drugs,
        query_embeddings=queries,
    )
    write_json(out / "texts.json", texts)
    finish_bundle(out, config, {"encoder": model_fingerprint(encoder)})
    return out


def query_rows(query_vectors, drug_vectors, labels, indices, pool_size, group_size):
    similarities = query_vectors[indices] @ drug_vectors.T
    rows = []
    for local, patient in enumerate(indices):
        positives = np.flatnonzero(labels[patient])
        scores = similarities[local].copy()
        scores[positives] = -np.inf
        order = np.argsort(-scores, kind="stable")
        pool = order[np.isfinite(scores[order])][:pool_size]
        if not len(positives) or len(pool) < group_size - 1:
            raise ValueError("CE groups require a positive and enough distinct true negatives")
        rows.append({"patient": int(patient), "pos": positives.tolist(), "neg": pool.tolist()})
    return rows


def embedding_arrays(root, split, patient_ids, drug_ids):
    arrays = load_npz(Path(root) / f"{split}.npz")
    require_equal(arrays["patient_ids"], patient_ids, "Embedding patient IDs")
    require_equal(arrays["drug_ids"], drug_ids, "Embedding drug IDs")
    vectors = arrays["patient_embeddings"]
    if vectors.ndim != 2 or len(vectors) != len(patient_ids) or not np.isfinite(vectors).all():
        raise ValueError("Invalid patient embeddings")
    return arrays


def build_ce_data(dataset, embeddings, output, config_path):
    config, drugs, descriptions, cohorts = load_dataset(dataset, config_path)
    load_bundle(embeddings, config)
    embeddings = Path(embeddings)
    train = cohorts["train"]
    shared, queries = (
        load_npz(embeddings / "shared.npz"),
        load_npz(embeddings / "query_embeddings.npz"),
    )
    require_equal(shared["drug_ids"], drugs, "CE drug embeddings")
    require_equal(queries["drug_ids"], drugs, "CE query drug axis")
    require_equal(queries["patient_ids"], train["patient_ids"], "CE query patient IDs")
    q, d = queries["query_embeddings"], shared["drug_embeddings"]
    if (
        q.ndim != 2
        or d.ndim != 2
        or q.shape != (len(train["patient_ids"]), d.shape[1])
        or d.shape[0] != len(drugs)
        or not np.isfinite(q).all()
        or not np.isfinite(d).all()
    ):
        raise ValueError("Invalid hard-negative embedding axes")
    out = new_directory(output)
    recipe, fit = config["cross_encoder"], config["dataset"]["fit_count"]
    for kind, indices in (
        ("train", np.arange(fit)),
        ("select", np.arange(fit, len(q))),
    ):
        rows = query_rows(
            q,
            d,
            train["labels"],
            indices,
            recipe["negative_pool"],
            recipe["group_size"],
        )
        write_json(out / f"queries_{kind}.json", rows)
    write_json(
        out / "texts.json",
        {
            "queries": train["queries"],
            "drugs": descriptions,
            "patient_ids": train["patient_ids"].tolist(),
            "drug_ids": drugs.tolist(),
        },
    )
    finish_bundle(
        out,
        config,
        {"embeddings_manifest_sha256": sha256(embeddings / "manifest.json")},
    )
    return out


def stable_top(scores, k):
    if scores.ndim != 2 or not 1 <= k <= scores.shape[1] or not np.isfinite(scores).all():
        raise ValueError("Invalid CE scores or candidate count")
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return top, np.take_along_axis(scores, top, axis=1)


@torch.inference_mode()
def rank(dataset, embeddings, model_path, output, config_path, device="cpu"):
    config, drugs, descriptions, cohorts = load_dataset(dataset, config_path)
    load_bundle(embeddings, config)
    embeddings = Path(embeddings)
    shared = load_npz(embeddings / "shared.npz")
    require_equal(shared["drug_ids"], drugs, "Ranking drug axis")
    tokenizer, model = load_ce(model_path, device)
    model.eval()
    c = config["cross_encoder"]
    drug_tokens = tokenizer(
        descriptions,
        truncation=True,
        max_length=c["passage_max_len"] + c["query_max_len"] // 2,
        add_special_tokens=False,
    )["input_ids"]
    out = new_directory(output)
    np.savez_compressed(out / "shared.npz", **shared)
    for split in SPLITS:
        rows = cohorts[split]
        features = embedding_arrays(embeddings, split, rows["patient_ids"], drugs)
        queries = tokenizer(
            rows["queries"],
            truncation=True,
            max_length=c["query_max_len"] + c["passage_max_len"] // 4,
            add_special_tokens=False,
        )["input_ids"]
        scores = np.empty((len(queries), len(drugs)), dtype=np.float32)
        for i, query in enumerate(queries):
            for start in range(0, len(drugs), c["inference_batch_size"]):
                passages = drug_tokens[start : start + c["inference_batch_size"]]
                batch = pair_batch(tokenizer, [query] * len(passages), passages, c).to(device)
                with precision(device):
                    logits = model(**batch).logits
                scores[i, start : start + len(passages)] = (
                    logits.float().sigmoid().flatten().cpu().numpy()
                )
        top, top_scores = stable_top(scores, config["dataset"]["top_k"])
        np.savez_compressed(
            out / f"{split}.npz",
            **features,
            top_indices=top,
            top_scores=top_scores,
            ce_scores=scores,
        )
    finish_bundle(
        out,
        config,
        {
            "ce": model_fingerprint(model_path),
            "embeddings_manifest_sha256": sha256(embeddings / "manifest.json"),
        },
    )
    return out
