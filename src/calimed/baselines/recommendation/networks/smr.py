"""SMR joint embedding: TransR (Gm/Gd) + LINE-style (Gpm/Gpd)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SMRModel(nn.Module):
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        num_patients: int,
        ent_dim: int = 128,
        rel_dim: int = 64,
        margin_bias: float = 1.0,
    ):
        super().__init__()
        self.ent_dim = ent_dim
        self.rel_dim = rel_dim
        self.bias = margin_bias

        self.ent_emb = nn.Embedding(num_entities, ent_dim)
        self.rel_emb = nn.Embedding(num_relations, rel_dim)
        self.proj = nn.Embedding(num_relations, ent_dim * rel_dim)
        self.patient_emb = nn.Embedding(num_patients, ent_dim)

        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.xavier_uniform_(self.patient_emb.weight)

    def project(self, ent_idx: torch.Tensor, rel_idx: torch.Tensor) -> torch.Tensor:
        """Project entities into relation space: e @ M_r  -> [B, rel_dim]."""
        e = self.ent_emb(ent_idx)  # [B, k]
        m = self.proj(rel_idx).view(-1, self.ent_dim, self.rel_dim)  # [B, k, d]
        return torch.bmm(e.unsqueeze(1), m).squeeze(1)

    def energy(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """z(h,r,t) = b - ||hMr + r - tMr||_2  (higher is better)."""
        hp = self.project(h, r)
        tp = self.project(t, r)
        rp = self.rel_emb(r)
        return self.bias - torch.norm(hp + rp - tp, p=2, dim=-1)

    def transr_loss(
        self,
        h: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        h_neg: torch.Tensor,
        t_neg: torch.Tensor,
        r_neg: torch.Tensor,
    ) -> torch.Tensor:
        """Negative-sampling style TransR objective (Eq.13 family)."""
        pos = self.energy(h, r, t)
        # corrupt head / tail / relation
        neg_h = self.energy(h_neg, r, t)
        neg_t = self.energy(h, r, t_neg)
        neg_r = self.energy(h, r_neg, t)
        loss = (
            -F.logsigmoid(pos).mean()
            - F.logsigmoid(-neg_h).mean()
            - F.logsigmoid(-neg_t).mean()
            - F.logsigmoid(-neg_r).mean()
        )
        return loss

    def line_loss(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        neg_dst: torch.Tensor,
        src_is_patient: bool = True,
    ) -> torch.Tensor:
        """LINE-style bipartite loss (Eq.14). src patients or diseases, dst medicines/diseases."""
        if src_is_patient:
            s = self.patient_emb(src)
        else:
            s = self.ent_emb(src)
        d = self.ent_emb(dst)
        nd = self.ent_emb(neg_dst)
        pos = torch.sum(s * d, dim=-1)
        neg = torch.sum(s.unsqueeze(1) * nd, dim=-1)  # [B, C]
        loss = -F.logsigmoid(pos).mean() - F.logsigmoid(-neg).mean()
        return loss

    def regularizer(self) -> torch.Tensor:
        """Soft unit-norm regularizer C(X) (Eq.12)."""

        def soft(x):
            return F.relu(x.norm(p=2, dim=-1) - 1.0).mean()

        return soft(self.ent_emb.weight) + soft(self.rel_emb.weight) + soft(self.patient_emb.weight)
