"""Custom Siamese Neural Network and CNN Embedding Backbone (trained from scratch)."""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConvBlock(nn.Module):
    """Two-layer convolutional block with BatchNorm and optional projection skip."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual, inplace=True)
        return out


class FaceEmbeddingNet(nn.Module):
    """Custom CNN mapping a (B, 3, H, W) face image to an L2-normalized embedding."""

    def __init__(self, embedding_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.features = nn.Sequential(
            ResidualConvBlock(3, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),      # 96 -> 48
            ResidualConvBlock(32, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),      # 48 -> 24
            ResidualConvBlock(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),      # 24 -> 12
            ResidualConvBlock(128, 256),
            nn.AdaptiveAvgPool2d((1, 1)),               # 12 -> 1
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.head(x)
        return F.normalize(x, p=2, dim=1)


class SiameseNetwork(nn.Module):
    """Siamese wrapper applying shared FaceEmbeddingNet weights to triplets or single inputs."""

    def __init__(self, embedding_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.embedding_net = FaceEmbeddingNet(embedding_dim=embedding_dim, dropout=dropout)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Compute L2-normalized embedding for a batch of face images."""
        return self.embedding_net(x)

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for a triplet using shared weights."""
        emb_a = self.embedding_net(anchor)
        emb_p = self.embedding_net(positive)
        emb_n = self.embedding_net(negative)
        return emb_a, emb_p, emb_n
