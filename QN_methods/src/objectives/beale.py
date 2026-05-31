from __future__ import annotations

import torch


def beale_loss(theta: torch.Tensor) -> torch.Tensor:
    if theta.numel() != 2:
        raise ValueError(f"Beale is 2D; expected theta shape (2,), got {tuple(theta.shape)}")

    x = theta[0]
    y = theta[1]
    term1 = 1.5 - x + x * y
    term2 = 2.25 - x + x * y**2
    term3 = 2.625 - x + x * y**3
    return term1**2 + term2**2 + term3**2


def beale_loss_and_grad(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if theta.numel() != 2:
        raise ValueError(f"Beale is 2D; expected theta shape (2,), got {tuple(theta.shape)}")

    t = theta.detach().clone().requires_grad_(True)
    loss = beale_loss(t)
    (grad,) = torch.autograd.grad(loss, t)
    return loss.detach(), grad.detach()
