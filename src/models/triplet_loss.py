"""Custom Triplet Loss implementation in PyTorch."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    """Triplet margin loss using Euclidean distance on L2-normalized embeddings.

    L(a, p, n) = max(0, ||f(a) - f(p)||_2 - ||f(a) - f(n)||_2 + margin)
    """

    def __init__(self, margin: float = 0.5):
        super().__init__()
        if margin <= 0:
            raise ValueError("margin must be positive.")
        self.margin = margin

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        d_ap = F.pairwise_distance(anchor, positive, p=2)
        d_an = F.pairwise_distance(anchor, negative, p=2)
        losses = torch.clamp(d_ap - d_an + self.margin, min=0.0)
        return losses.mean()
