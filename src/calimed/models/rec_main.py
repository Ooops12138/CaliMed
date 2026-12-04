"""Single patient-conditioned union GATv2 with diagnosis-weighted medication history."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool

from ..variants import REC_VARIANTS, require_variant


class RecMain(nn.Module):
    def __init__(
        self,
        node_feat_dim,
        patient_dim,
        hidden_dim=64,
        out_dim=192,
        heads=4,
        dropout=0.2,
        variant="rec_main",
    ):
        super().__init__()
        self.variant = require_variant(variant, REC_VARIANTS)
        if out_dim % heads:
            raise ValueError("out_dim must be divisible by heads")
        self.node_encoder = nn.Sequential(
            nn.Linear(node_feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.patient_mlp = nn.Sequential(
            nn.Linear(patient_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )
        self.relation_context = nn.Sequential(
            nn.Linear(out_dim * 3, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
        )
        self.message_dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(out_dim)
        self.set_mlp = nn.Sequential(
            nn.Linear(out_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim)
        )
        self.rec_head = nn.Sequential(
            nn.Linear(out_dim * 3, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 1),
        )
        self.union_conv = GATv2Conv(
            out_dim,
            out_dim // heads,
            heads=heads,
            concat=True,
            edge_dim=2,
            dropout=dropout,
            add_self_loops=False,
            bias=False,
        )
        self.union_proj = nn.Sequential(nn.Linear(out_dim, out_dim), nn.GELU(), nn.Dropout(dropout))
        self.union_norm = nn.LayerNorm(out_dim)

        if variant == "rec_no_patient":
            self.patient_mlp.requires_grad_(False)
        elif variant == "rec_no_edge_attr":
            self.union_conv.lin_edge.requires_grad_(False)
        elif variant == "rec_no_graph":
            for module in (
                self.union_conv,
                self.union_proj,
                self.union_norm,
                self.relation_context,
            ):
                module.requires_grad_(False)

    def graph_inputs(self, edge_index, edge_attr):
        if self.variant == "rec_no_graph":
            return edge_index[:, :0], edge_attr[:0]
        if self.variant in {"rec_no_ddi_edges", "rec_no_occ_edges"}:
            edge_attr = edge_attr.clone()
            edge_attr[:, 0 if self.variant == "rec_no_ddi_edges" else 1] = 0
        present = edge_attr.abs().gt(1e-8).any(dim=1)
        edges, attrs = edge_index[:, present], edge_attr[present]
        if self.variant == "rec_no_edge_attr":
            attrs = torch.zeros_like(attrs)
        return edges, attrs

    def forward(self, x, edge_index, edge_attr, patient_embedding, batch=None):
        if edge_attr.ndim != 2 or edge_attr.shape[1] != 2:
            raise ValueError("Expected edge attributes [DDI, OCC]")
        if self.variant == "rec_no_candidate":
            x = torch.cat([torch.zeros_like(x[:, :2]), x[:, 2:]], dim=1)
        base = self.node_encoder(x)
        patient = self.patient_mlp(patient_embedding.reshape(-1, patient_embedding.shape[-1]))
        if self.variant == "rec_no_patient":
            patient = torch.zeros_like(patient)
        if batch is None:
            if len(patient) != 1:
                raise ValueError("Multiple patients require a batch vector")
            expanded = patient.expand(len(base), -1)
        else:
            expanded = patient[batch]
        context = self.relation_context(torch.cat([base, expanded, base * expanded], dim=-1))
        edges, attrs = self.graph_inputs(edge_index, edge_attr)
        message = torch.zeros_like(base)
        if edges.numel():
            active = torch.zeros(len(base), dtype=torch.bool, device=x.device)
            active[edges[1]] = True
            message = self.union_conv(context, edges, attrs)
            message = self.union_norm(self.union_proj(F.elu(message)))
            message = message * active[:, None]
        nodes = F.normalize(self.output_norm(base + self.message_dropout(message)), p=2, dim=-1)
        pooled = (
            nodes.mean(dim=0, keepdim=True) if batch is None else global_mean_pool(nodes, batch)
        )
        set_vector = self.set_mlp(pooled)
        set_nodes = set_vector.expand(len(nodes), -1) if batch is None else set_vector[batch]
        logits = self.rec_head(torch.cat([nodes, expanded, set_nodes], dim=-1)).squeeze(-1)
        return logits, nodes, set_vector


class HistoryAdjustment(nn.Module):
    def __init__(self, num_drugs, variant="rec_main"):
        super().__init__()
        self.variant = require_variant(variant, REC_VARIANTS)
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.drug_bias = nn.Parameter(torch.zeros(num_drugs))
        if variant != "rec_no_history":
            self.history_weights = nn.Parameter(torch.zeros(1))

    def forward(self, base_logits, candidate_ids, evidence):
        logits = self.log_scale.exp() * base_logits + self.drug_bias[candidate_ids]
        if self.variant != "rec_no_history":
            logits = logits + evidence * self.history_weights[0]
        return logits
