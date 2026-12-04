"""Training objectives on candidate nodes and frozen recommendation sets."""

import torch
from torch.nn import functional as F


def recommendation_loss(logits, labels, ddi, positive_weight=3.0, lambda_ddi=0.5):
    bce = F.binary_cross_entropy_with_logits(
        logits, labels, pos_weight=logits.new_tensor(positive_weight)
    )
    probability = logits.sigmoid()
    risk = (ddi * probability[:, :, None] * probability[:, None, :]).sum((1, 2))
    risk = risk / ddi.sum((1, 2)).clamp_min(1e-8)
    return bce + lambda_ddi * risk.mean()


def soft_ece(probabilities, labels, n_bins=15, bandwidth=0.05):
    if probabilities.numel() == 0:
        return probabilities.sum() * 0
    centers = (torch.arange(n_bins, device=probabilities.device) + 0.5) / n_bins
    weights = torch.exp(-0.5 * ((probabilities[:, None] - centers) / bandwidth).square())
    weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
    return (weights * (probabilities - labels)[:, None]).sum(0).abs().sum() / len(labels)
