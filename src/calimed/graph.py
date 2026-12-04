"""Candidate graph construction with no target-label inputs."""

import numpy as np
import torch


class GraphInputs:
    def __init__(
        self,
        drug_embeddings,
        patient_embeddings,
        ddi,
        occurrence,
        top_indices,
        top_scores,
        history_evidence,
        history_similarity,
        graph_config,
        device="cpu",
    ):
        self.device = torch.device(device)
        self.config = graph_config
        for name, value in {
            "drugs": drug_embeddings,
            "patients": patient_embeddings,
            "ddi": ddi,
            "occurrence": occurrence,
            "scores": top_scores,
            "evidence": history_evidence,
            "similarity": history_similarity,
        }.items():
            setattr(self, name, torch.as_tensor(value, dtype=torch.float32, device=device))
        self.top = torch.as_tensor(top_indices, dtype=torch.long, device=device)

    @classmethod
    def from_data(cls, data, device="cpu", cohort="train"):
        if cohort not in {"train", "dev"}:
            raise ValueError("Graph fitting cohort must be train or dev")
        shared, arrays = data.shared, data.arrays
        return cls(
            shared["drug_embeddings"],
            arrays["patient_embeddings"],
            shared["ddi"],
            shared["occurrence" if cohort == "train" else "occurrence_dev"],
            arrays["top_indices"],
            arrays["top_scores"],
            arrays["history_evidence"],
            arrays["history_similarity"],
            data.config["graph"],
            device,
        )

    def batch(self, rows):
        rows = torch.as_tensor(np.asarray(rows), dtype=torch.long, device=self.device)
        ids = self.top[rows]
        b, k = ids.shape
        scores = self.scores[rows].float().clamp(1e-7, 1 - 1e-7)
        entropy = -(scores * scores.log() + (1 - scores) * (1 - scores).log())
        uncertainty = self.config["uncertainty_alpha"] * entropy + self.config[
            "uncertainty_beta"
        ] * (1 - scores)
        x = torch.cat([scores[..., None], uncertainty[..., None], self.drugs[ids]], -1)
        ddi = self.ddi[ids[:, :, None], ids[:, None, :]]
        occurrence = self.occurrence[ids[:, :, None], ids[:, None, :]]
        present_occ = occurrence > self.config["occ_threshold"]
        occurrence = occurrence * present_occ
        graph, src, dst = ((ddi > 0) | present_occ).nonzero(as_tuple=True)
        edges = torch.stack([graph * k + src, graph * k + dst])
        attrs = torch.stack([ddi[graph, src, dst], occurrence[graph, src, dst]], dim=1)
        evidence = self.evidence[rows[:, None], ids]
        similarity = self.similarity[rows, None].expand_as(evidence)
        return (
            {
                "x": x.reshape(b * k, -1),
                "edge_index": edges,
                "edge_attr": attrs,
                "patient_embedding": self.patients[rows],
                "batch": torch.arange(b, device=self.device).repeat_interleave(k),
            },
            ids,
            ddi,
            torch.stack([evidence, similarity], dim=-1).reshape(-1, 2),
        )
