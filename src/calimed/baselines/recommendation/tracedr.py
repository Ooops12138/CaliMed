"""Offline TraceDR graph input from frozen independent clinical fields and DrugBank."""

import pickle
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .adapters import CONFIGS
from .networks.tracedr.data import TraceDRDataset, collate_fn
from .networks.tracedr.model import HeterogeneousGNN
from .networks.tracedr.retrieval import (
    OfflineBM25,
    clone_evidence,
    evidence_from_drug,
    tokens,
)
from .support import heartbeat
from .training import list_collate

DEFAULT_ENCODER = "hfl/chinese-roberta-wwm-ext"


class TraceDR:
    def __init__(self, device, dataset, encoder=None):
        name = "tracedr"
        self.dataset = dataset
        self.name, self.device, self.config = name, device, CONFIGS[name].copy()
        self.encoder_path = str(encoder or DEFAULT_ENCODER)
        self.model = HeterogeneousGNN(
            emb_dimension=768,
            num_layers=3,
            dropout=0.0,
            max_entities=100,
            max_evidences=50,
            encoder_lm="BERT",
            encoder_model_path=self.encoder_path,
        ).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-5, weight_decay=0.01)
        with (self.dataset.root / "drugbank.pkl").open("rb") as stream:
            drugs = pickle.load(stream)
        self.drug_ids = dataset.vocabulary["drug_ids"]
        assert [str(d["drugbank_id"]) for d in drugs] == self.drug_ids
        self.drug_index = {d: i for i, d in enumerate(self.drug_ids)}
        self.evidence = {str(d["drugbank_id"]): evidence_from_drug(d) for d in drugs}
        corpus = [
            tokens(
                " ".join(
                    [str(d.get("name") or ""), str(d.get("CMAN") or "")]
                    + [str(x) for x in d.get("indication_text", [])]
                )
            )
            for d in drugs
        ]
        self.retriever = OfflineBM25(corpus)
        self.builder = TraceDRDataset.__new__(TraceDRDataset)
        self.builder.max_entities, self.builder.max_evidences = 100, 50
        self.builder.max_pos_evidences, self.builder.tsf_delimiter = 10, " || "
        self.loaded_splits, self.people, self.instances = set(), {}, {}
        self.kind = "partial_tracedr_drug_node_logits"

    def instance(self, record):
        split, pid = self.dataset.patient_info[id(record)]
        if split not in self.loaded_splits:
            with (self.dataset.root / f"patients_{split}.pkl").open("rb") as stream:
                rows = pickle.load(stream)
            self.people.update({str(p["id"]): p for p in rows})
            self.loaded_splits.add(split)
        if pid not in self.instances:
            p = self.people[pid]
            diagnosis = list(p.get("diagnoses", [])) + list(p.get("procedures", []))
            antecedents = list(p.get("antecedent_diagnoses", [])) + list(
                p.get("antecedent_procedures", [])
            )
            # Frozen split-specific fields are mapped separately; no removed mixed field read.
            query = tokens(
                " ".join(str(x) for x in diagnosis + list(p.get("symptom", [])) + antecedents)
            )
            order = self.retriever.get_top_indices(query, 50)
            history = []
            seen = set()
            for visit in record[:-1]:
                for index in visit[2]:
                    drug = self.drug_ids[index]
                    if drug not in seen:
                        history.append(clone_evidence(self.evidence[drug]))
                        seen.add(drug)
            person = {
                "age": p.get("age", ""),
                "gender": p.get("gender", ""),
                "group": p.get("group", []),
                "symptom": p.get("symptom", []),
                "allergen": p.get("allergen", []),
                "diagnosis": [str(v) for v in diagnosis],
                "antecedents": [str(v) for v in antecedents],
                "on_medicine": history,
                "medicine": [],
            }
            turn = {
                "people": person,
                "top_k_drugs": {
                    self.drug_ids[i]: clone_evidence(self.evidence[self.drug_ids[i]]) for i in order
                },
            }
            # Build graph entirely with empty target labels; supervision is attached below.
            item = self.builder.prepare_turn(pid, turn, train=False)
            for entity in item["entities"]:
                entity.pop("is_answer", None)
            for evidence in item["evidences"]:
                evidence.pop("is_answering_evidence", None)
                for entity in evidence.get("contain_entities", []):
                    entity.pop("is_answer", None)
            self.instances[pid] = item
        return self.instances[pid]

    def batch(self, record, training=False):
        item = self.instance(record).copy()
        for key in [
            "entity_labels",
            "evidence_labels",
            "gold_answers",
            "on_medicine",
            "id_to_entity",
            "id_to_evidence",
        ]:
            item.pop(key, None)
        if training:
            gold = {self.drug_ids[i] for i in record[-1][2]}
            item["entity_labels"] = torch.tensor(
                [int(e.get("type") == "药品" and e.get("id") in gold) for e in item["entities"]],
                dtype=torch.long,
            )
            item["evidence_labels"] = torch.tensor(
                [int(e.get("drugid") in gold) for e in item["evidences"]], dtype=torch.long
            )
        batch = collate_fn([item])
        return {
            key: value.to(self.device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }

    @torch.no_grad()
    def predict(self, patients):
        self.model.eval()
        scores = np.full((len(patients), 888), np.nan, np.float32)
        valid = np.zeros_like(scores, bool)
        recommended = np.zeros_like(valid)
        for row, record in enumerate(patients):
            output = self.model(self.batch(record, training=False), train=False)
            ranked = output["answer_predictions"][0]
            for i, item in enumerate(ranked):
                index = self.drug_index[str(item["answer"]["id"])]
                scores[row, index] = float(item["score"])
                valid[row, index] = True
                if i < 14:
                    recommended[row, index] = True
        return scores, valid, recommended


class NativeTraceDR(TraceDR):
    def epoch(self, patients, epoch):
        self.model.train()
        started = time.monotonic()
        if not hasattr(self, "native_admission") or self.native_admission[0] != tuple(
            map(id, patients)
        ):
            admitted = []
            for patient in patients:
                gold = {self.drug_ids[i] for i in patient[-1][2]}
                if any(
                    e.get("type") == "药品" and e.get("id") in gold
                    for e in self.instance(patient)["entities"]
                ):
                    admitted.append(patient)
            self.native_admission = (tuple(map(id, patients)), admitted)
        admitted = self.native_admission[1]
        if not admitted:
            raise ValueError("No native TraceDR training graph has an answer")
        loader = DataLoader(admitted, batch_size=1, shuffle=True, collate_fn=list_collate)
        losses = []
        for offset, rows in enumerate(loader):
            output = self.model(self.batch(rows[0], training=True), train=True)
            loss = output["loss"]
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("TraceDR nonfinite native loss")
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            losses.append(float(loss.detach()))
            if offset == 0 or (offset + 1) % 100 == 0 or offset + 1 == len(loader):
                heartbeat(
                    epoch=epoch,
                    patients_done=offset + 1,
                    patients_total=len(admitted),
                    last_loss=losses[-1],
                    skipped_training_no_graph_answer=len(patients) - len(admitted),
                    seconds=time.monotonic() - started,
                )
        return {
            "mean_loss": float(np.mean(losses)),
            "optimizer_steps": len(losses),
            "skipped_training_no_graph_answer": len(patients) - len(admitted),
            "seconds": time.monotonic() - started,
            "sample_order": "native torch DataLoader shuffle",
        }
