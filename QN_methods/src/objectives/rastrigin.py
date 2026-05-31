from __future__ import annotations

import math

import torch


def rastrigin_loss(theta: torch.Tensor, *, a: float = 10.0) -> torch.Tensor:
    if theta.ndim != 1:
        raise ValueError(f"Rastrigin expects a 1D vector, got shape {tuple(theta.shape)}")

    n = theta.numel()
    return a * n + torch.sum(theta**2 - a * torch.cos(2.0 * math.pi * theta))


def rastrigin_loss_and_grad(
    theta: torch.Tensor, *, a: float = 10.0
) -> tuple[torch.Tensor, torch.Tensor]:
    if theta.ndim != 1:
        raise ValueError(f"Rastrigin expects a 1D vector, got shape {tuple(theta.shape)}")

    t = theta.detach().clone().requires_grad_(True)
    loss = rastrigin_loss(t, a=a)
    (grad,) = torch.autograd.grad(loss, t)
    return loss.detach(), grad.detach()
