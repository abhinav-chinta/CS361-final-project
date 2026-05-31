from __future__ import annotations

import torch


def rosenbrock_loss(theta: torch.Tensor, *, a: float = 1.0, b: float = 100.0) -> torch.Tensor:
    """Rosenbrock function f(x,y) = (a-x)^2 + b (y-x^2)^2."""

    if theta.numel() != 2:
        raise ValueError(f"Rosenbrock is 2D; expected theta shape (2,), got {tuple(theta.shape)}")

    x = theta[0]
    y = theta[1]
    return (a - x) ** 2 + b * (y - x**2) ** 2


def rosenbrock_loss_and_grad(
    theta: torch.Tensor, *, a: float = 1.0, b: float = 100.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (loss, grad) for the 2D Rosenbrock function."""

    if theta.numel() != 2:
        raise ValueError(f"Rosenbrock is 2D; expected theta shape (2,), got {tuple(theta.shape)}")

    x = theta[0]
    y = theta[1]

    loss = (a - x) ** 2 + b * (y - x**2) ** 2

    # Analytical gradient
    dfdx = -2.0 * (a - x) - 4.0 * b * x * (y - x**2)
    dfdy = 2.0 * b * (y - x**2)

    grad = torch.stack([dfdx, dfdy])
    return loss, grad
