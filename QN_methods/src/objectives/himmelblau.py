from __future__ import annotations

import torch


def himmelblau_loss(theta: torch.Tensor) -> torch.Tensor:
    if theta.numel() != 2:
        raise ValueError(
            f"Himmelblau is 2D; expected theta shape (2,), got {tuple(theta.shape)}"
        )

    x = theta[0]
    y = theta[1]
    return (x**2 + y - 11.0) ** 2 + (x + y**2 - 7.0) ** 2


def himmelblau_loss_and_grad(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if theta.numel() != 2:
        raise ValueError(
            f"Himmelblau is 2D; expected theta shape (2,), got {tuple(theta.shape)}"
        )

    t = theta.detach().clone().requires_grad_(True)
    loss = himmelblau_loss(t)
    (grad,) = torch.autograd.grad(loss, t)
    return loss.detach(), grad.detach()
