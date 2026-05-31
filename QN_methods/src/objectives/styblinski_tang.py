from __future__ import annotations

import torch


def styblinski_tang_loss(theta: torch.Tensor) -> torch.Tensor:
    if theta.ndim != 1:
        raise ValueError(
            f"Styblinski-Tang expects a 1D vector, got shape {tuple(theta.shape)}"
        )

    return 0.5 * torch.sum(theta**4 - 16.0 * theta**2 + 5.0 * theta)


def styblinski_tang_loss_and_grad(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if theta.ndim != 1:
        raise ValueError(
            f"Styblinski-Tang expects a 1D vector, got shape {tuple(theta.shape)}"
        )

    t = theta.detach().clone().requires_grad_(True)
    loss = styblinski_tang_loss(t)
    (grad,) = torch.autograd.grad(loss, t)
    return loss.detach(), grad.detach()
