from __future__ import annotations

import torch


def powell_loss(theta: torch.Tensor) -> torch.Tensor:
    if theta.numel() != 4:
        raise ValueError(f"Powell expects a 4D vector, got shape {tuple(theta.shape)}")

    x1, x2, x3, x4 = theta.unbind()
    term1 = (x1 + 10.0 * x2) ** 2
    term2 = 5.0 * (x3 - x4) ** 2
    term3 = (x2 - 2.0 * x3) ** 4
    term4 = 10.0 * (x1 - x4) ** 4
    return term1 + term2 + term3 + term4


def powell_loss_and_grad(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if theta.numel() != 4:
        raise ValueError(f"Powell expects a 4D vector, got shape {tuple(theta.shape)}")

    t = theta.detach().clone().requires_grad_(True)
    loss = powell_loss(t)
    (grad,) = torch.autograd.grad(loss, t)
    return loss.detach(), grad.detach()
