"""Attention-masked mean pooling and the native FlagEmbedding pair tokenization."""

import numpy as np
import torch
import torch.nn.functional as F


def precision(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda"))


def mean_pool(hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
    return F.normalize(pooled, p=2, dim=1)


@torch.inference_mode()
def encode_texts(texts, model_path, device, batch_size=64):
    from transformers import AutoModel, AutoTokenizer

    if not texts or batch_size < 1:
        raise ValueError("Encoding needs text and a positive batch size")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path).to(device).eval()
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[start : start + batch_size],
            max_length=512,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with precision(device):
            hidden = model(**batch).last_hidden_state
        vectors.append(mean_pool(hidden, batch["attention_mask"]).cpu().numpy())
    return np.concatenate(vectors)


def pair_batch(tokenizer, queries, drugs, recipe):
    examples = [
        tokenizer.prepare_for_model(
            q,
            d,
            truncation="only_second",
            max_length=recipe["max_length"],
            padding=False,
        )
        for q, d in zip(queries, drugs)
    ]
    return tokenizer.pad(examples, padding=True, pad_to_multiple_of=8, return_tensors="pt")


def tokenize_pairs(tokenizer, queries, drugs, recipe):
    query_ids = tokenizer(
        queries,
        truncation=True,
        max_length=recipe["query_max_len"] + recipe["passage_max_len"] // 4,
        add_special_tokens=False,
    )["input_ids"]
    drug_ids = tokenizer(
        drugs,
        truncation=True,
        max_length=recipe["passage_max_len"] + recipe["query_max_len"] // 2,
        add_special_tokens=False,
    )["input_ids"]
    return pair_batch(tokenizer, query_ids, drug_ids, recipe)


def load_ce(model_path, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, attn_implementation="sdpa"
    ).to(device)
    if model.config.num_labels != 1:
        raise ValueError("The CE must output one relevance logit per pair")
    return tokenizer, model
