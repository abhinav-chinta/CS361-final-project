from __future__ import annotations

import torch
from torch import nn


class FashionMNISTMLP(nn.Module):
    """A tiny 1-hidden-layer MLP for Fashion-MNIST.

    Sized to keep parameter count small enough for dense BFGS (d ~ 10k).
    """

    def __init__(self, hidden_dim: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def mlp_parameter_count(hidden_dim: int) -> int:
    # (784*H + H) + (H*10 + 10) = H*(784+1+10) + 10
    return hidden_dim * 795 + 10
