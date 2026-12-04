"""Batch adapter to the independent archived DrugDoctor architecture."""

import torch
from torch import nn

from .drugdoctor_core import AIModel


class DrugDoctor(nn.Module):
    def __init__(self, sizes, ddi, graph, config, device):
        super().__init__()
        self.device = device
        self.drug_count = sizes[2]
        self.batch_size = config["batch_size"]
        self.graph = graph
        self.core = AIModel(
            sizes,
            ddi,
            emb_dim=self.drug_count,
            substruct_para={
                "num_layer": 3,
                "emb_dim": self.drug_count,
                "graph_pooling": "mean",
                "drop_ratio": 0.7,
                "gnn_type": "gin",
                "virtual_node": False,
            },
            kgloss_alpha=config["kgloss_alpha"],
            device=device,
        )

    @property
    def tensor_ddi_adj(self):
        return self.core.tensor_ddi_adj

    def forward_batch(self, patients):
        core, _device = self.core, self.device
        diagnoses = nn.utils.rnn.pad_sequence(
            [p[-1][0] for p in patients], batch_first=True, padding_value=core.DIAG_PAD_TOKEN
        )
        procedures = nn.utils.rnn.pad_sequence(
            [p[-1][1] for p in patients], batch_first=True, padding_value=core.PROC_PAD_TOKEN
        )
        used_med, used_diag, used_proc = [], [], []
        for patient in patients:
            used_med.append(
                [v[2] + [core.MED_PAD_TOKEN] * (self.drug_count - len(v[2])) for v in patient[:-1]]
            )
            used_diag.append([v[0] for v in patient[:-1]])
            used_proc.append([v[1] for v in patient[:-1]])
        # These are key masks in the archived encoder's additive-mask format.
        dmask = torch.zeros_like(diagnoses, dtype=torch.float32).masked_fill(
            diagnoses == core.DIAG_PAD_TOKEN, -1e9
        )
        pmask = torch.zeros_like(procedures, dtype=torch.float32).masked_fill(
            procedures == core.PROC_PAD_TOKEN, -1e9
        )
        logits, penalty = core(
            diagnoses,
            procedures,
            used_med,
            used_diag,
            used_proc,
            {"substruct_data": {"batched_data": self.graph}},
            dmask,
            pmask,
        )
        return (logits, penalty) if self.training else logits

    def forward(self, patient):
        return self.forward_batch([patient])
