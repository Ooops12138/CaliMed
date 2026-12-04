"""Static union graph calibration with per-drug history E and maximum similarity S."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv

from ..variants import CAL_VARIANTS, require_variant


class CalMain(nn.Module):
    def __init__(
        self,
        node_emb_dim,
        node_feat_dim,
        normalizers,
        hidden_dim=64,
        heads=4,
        dropout=0.2,
        min_temperature=0.05,
        max_temperature=10.0,
        max_logit_shift=4.0,
        edge_threshold=1e-8,
        variant="cal_main",
    ):
        super().__init__()
        self.variant = require_variant(variant, CAL_VARIANTS)
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if not 0 < min_temperature < max_temperature or max_logit_shift <= 0:
            raise ValueError("Invalid calibration bounds")
        self.min_temperature = min_temperature
        self.max_temperature = max_temperature
        self.max_logit_shift = max_logit_shift
        self.edge_threshold = edge_threshold
        self.input_proj = nn.Sequential(
            nn.Linear(node_emb_dim + node_feat_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.temperature_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.logit_shift_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.union_layers = nn.ModuleList(
            [
                GATv2Conv(
                    hidden_dim,
                    hidden_dim // heads,
                    heads=heads,
                    concat=True,
                    edge_dim=2,
                    dropout=dropout,
                    add_self_loops=False,
                    bias=False,
                )
            ]
        )
        self.message_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.message_norm = nn.LayerNorm(hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.message_dropout = nn.Dropout(dropout)
        # Retain the frozen four-channel parameter layout; only E and S are active.
        self.register_buffer("context_mean", torch.tensor(normalizers["mean"], dtype=torch.float32))
        self.register_buffer(
            "context_scale", torch.tensor(normalizers["scale"], dtype=torch.float32)
        )
        if self.context_mean.shape != (4,) or self.context_scale.shape != (4,):
            raise ValueError("Expected four-channel history normalization")
        if not torch.isfinite(self.context_mean).all() or not (
            torch.isfinite(self.context_scale).all() and (self.context_scale > 0).all()
        ):
            raise ValueError("History normalizers must be finite with positive scales")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(13)
            self.context_head = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 2))
            nn.init.zeros_(self.context_head[-1].weight)
            nn.init.zeros_(self.context_head[-1].bias)

        disabled = []
        if variant == "cal_no_graph":
            disabled.extend((self.union_layers, self.message_proj, self.message_norm))
        if variant == "cal_no_history":
            disabled.append(self.context_head)
        if variant == "cal_no_temperature":
            disabled.append(self.temperature_head)
        if variant == "cal_no_shift":
            disabled.append(self.logit_shift_head)
        for module in disabled:
            module.requires_grad_(False)

    def graph_inputs(self, edge_index, edge_attr):
        if self.variant == "cal_no_graph":
            return edge_index[:, :0], edge_attr[:0]
        attrs = torch.stack(
            [edge_attr[:, 0].abs().float(), edge_attr[:, 1].clamp_min(0).float()], dim=1
        )
        if self.variant in {"cal_no_ddi", "cal_no_occ"}:
            attrs[:, 0 if self.variant == "cal_no_ddi" else 1] = 0
        attrs = attrs * (attrs > self.edge_threshold)
        present = attrs.gt(0).any(dim=1)
        return edge_index[:, present], attrs[present]

    def forward(self, logits, node_emb, x, edge_index, edge_attr, history):
        logits = logits.detach()
        h = self.input_proj(
            torch.cat(
                [logits[:, None], logits.float().sigmoid()[:, None], node_emb.detach(), x], dim=1
            )
        )
        edges, attrs = self.graph_inputs(edge_index, edge_attr)
        message = torch.zeros_like(h)
        if edges.numel():
            active = torch.zeros(len(h), dtype=torch.bool, device=h.device)
            active[edges[1]] = True
            message = F.elu(self.union_layers[0](h, edges, attrs))
            message = self.message_norm(self.message_proj(message)) * active[:, None]
        residual = F.normalize(self.output_norm(h + self.message_dropout(message)), p=2, dim=-1)
        # Raw inactive F/N channels equal their means, making standardized inputs exactly zero.
        context = self.context_mean.expand(len(h), -1).clone()
        context[:, 0], context[:, 3] = history[:, 0], history[:, 1]
        delta = (
            torch.zeros((len(h), 2), device=h.device, dtype=h.dtype)
            if self.variant == "cal_no_history"
            else self.context_head((context.detach() - self.context_mean) / self.context_scale)
        )
        temperature = (
            F.softplus(self.temperature_head(residual).squeeze(-1) + delta[:, 0])
            + self.min_temperature
        ).clamp(max=self.max_temperature)
        shift = (
            self.max_logit_shift
            * torch.tanh(self.logit_shift_head(residual).squeeze(-1) + delta[:, 1])
        ).clamp(-self.max_logit_shift, self.max_logit_shift)
        if self.variant == "cal_no_temperature":
            temperature = torch.ones_like(temperature)
        if self.variant == "cal_no_shift":
            shift = torch.zeros_like(shift)
        return logits / temperature + shift, temperature, shift
