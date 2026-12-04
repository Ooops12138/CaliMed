"""Deterministic BM25 and DrugBank evidence conversion for TraceDR."""

import hashlib
import math
import re
from collections import Counter, defaultdict


class OfflineBM25:
    """Small inverted-index BM25 implementation for the frozen drug catalogue."""

    def __init__(self, corpus: list[list[str]]):
        self.n_docs = len(corpus)
        self.k1 = 1.5
        self.b = 0.75
        self.lengths = [len(doc) for doc in corpus]
        self.avgdl = sum(self.lengths) / max(1, self.n_docs)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for doc_id, doc in enumerate(corpus):
            for term, count in Counter(doc).items():
                self.postings[term].append((doc_id, count))
        self.idf = {
            term: math.log(1.0 + (self.n_docs - len(rows) + 0.5) / (len(rows) + 0.5))
            for term, rows in self.postings.items()
        }

    def get_top_indices(self, query: list[str], top_k: int) -> list[int]:
        scores = defaultdict(float)
        for term in set(query):
            rows = self.postings.get(term)
            if not rows:
                continue
            idf = self.idf[term]
            for doc_id, tf in rows:
                norm = tf + self.k1 * (
                    1.0 - self.b + self.b * self.lengths[doc_id] / max(self.avgdl, 1e-9)
                )
                scores[doc_id] += idf * tf * (self.k1 + 1.0) / norm
        # Stable catalogue order breaks ties exactly like sorted BM25 scores.
        ranked = [i for i, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
        seen = set(ranked)
        ranked.extend(i for i in range(self.n_docs) if i not in seen)
        return ranked[:top_k]


def tokens(text: object) -> list[str]:
    """A dependency-light tokenizer for English drug labels and ICD text."""
    text = str(text or "").lower()
    # Keep words/numbers and individual CJK characters.  This is deterministic
    # and avoids introducing a second retrieval implementation.
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text)


def stable_id(prefix: str, value: object) -> str:
    digest = hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}:{digest}"


def as_list(value: object) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def evidence_from_drug(drug: dict) -> dict:
    """Convert strict DrugBank records to the evidence schema of TraceDR."""
    dbid = str(drug["drugbank_id"])
    name = str(drug.get("name") or dbid)
    # TraceDR itself caps the entity graph at 100 nodes.  Keep a bounded,
    # deterministic prefix of each relation so intermediate files remain
    # tractable while retaining the model's original relation types.
    indications = [str(x).strip() for x in as_list(drug.get("indication_text")) if str(x).strip()][
        :1
    ]
    treatments = [
        {"treat_id": stable_id("treat", f"{dbid}:{i}"), "treat": value}
        for i, value in enumerate(indications)
    ]
    contraindications = [
        str(x).strip() for x in as_list(drug.get("contraindications")) if str(x).strip()
    ][:1]
    cautions = [
        {
            "crowd_id": stable_id("crowd", f"{dbid}:{i}"),
            "crowd": value,
            "caution_levelid": stable_id("caution", f"{dbid}:{i}"),
            "caution_level": "contraindication",
        }
        for i, value in enumerate(contraindications)
    ]
    ingredients = str(drug.get("ingredients") or "").strip()
    ingredient_values = [x.strip() for x in re.split(r"[,;|]", ingredients) if x.strip()][:5]
    ingredient_rows = [
        {"ingredient_id": stable_id("ingredient", f"{dbid}:{i}"), "ingredient": value}
        for i, value in enumerate(ingredient_values)
    ]
    interactions = [str(x).strip() for x in as_list(drug.get("interactions")) if str(x).strip()][:1]
    interaction_rows = [
        {"interaction_id": stable_id("interaction", f"{dbid}:{i}"), "name": value}
        for i, value in enumerate(interactions)
    ]
    return {
        "drugid": dbid,
        "name": name,
        "CMAN": drug.get("CMAN") or "",
        "treat": treatments,
        "caution": cautions,
        "ingredients": ingredient_rows,
        "interaction": interaction_rows,
    }


def clone_evidence(value: dict) -> dict:
    """Copy only mutable levels TraceDR annotates during graph construction."""
    result = {key: value[key] for key in ("drugid", "name", "CMAN")}
    for key in ("treat", "caution", "ingredients", "interaction"):
        result[key] = [dict(row) for row in value[key]]
    return result
