from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import time
import torch
from tqdm import tqdm

LossFn = Callable[[torch.Tensor], torch.Tensor]
LossGradFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
IterStartFn = Callable[[int, torch.Tensor], None]
IterStepFn = Callable[
    [int, torch.Tensor, torch.Tensor, torch.Tensor, float | None], None
]


@dataclass
class SGDOptions:
    max_iter: int = 200
    grad_tol: float = 1e-6
    lr: float = 1e-2


@dataclass
class SGDResult:
    theta: torch.Tensor
    loss: float
    grad_norm: float
    n_iter: int

    n_loss_eval: int
    n_grad_eval: int

    wall_time_s: float
    history: Dict[str, List[float]]


def _assert_vector(x: torch.Tensor, name: str) -> None:
    if x.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {tuple(x.shape)}")


def sgd(
    theta0: torch.Tensor,
    *,
    loss_grad_fn: LossGradFn,
    loss_fn: Optional[LossFn] = None,
    options: Optional[SGDOptions] = None,
    on_iter_start: Optional[IterStartFn] = None,
    on_step: Optional[IterStepFn] = None,
    profile_flops: bool = False,
) -> SGDResult:
    """Mini-batch SGD on a parameter vector with a fixed learning rate.

    Notes:
    - `loss_grad_fn(theta)` must return `(loss_scalar, grad_vector)`.
    - In this codebase, mini-batch behavior is typically driven by
      `on_iter_start`, which refreshes the current batch before `loss_grad_fn`
      is evaluated.
    - If `on_iter_start` is `None` and `loss_grad_fn` uses the full dataset,
      this reduces to ordinary gradient descent with the SGD update rule.
    - `loss_fn` is accepted to keep parity with the other optimizers, but SGD
      only needs `loss_grad_fn` for its update.
    """

    del loss_fn

    if options is None:
        options = SGDOptions()

    theta = theta0.detach().clone().contiguous()
    _assert_vector(theta, "theta0")

    d = theta.numel()

    n_loss_eval = 0
    n_grad_eval = 0

    def eval_loss_grad(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal n_loss_eval, n_grad_eval
        n_loss_eval += 1
        n_grad_eval += 1
        loss, grad = loss_grad_fn(t)
        if loss.ndim != 0:
            raise ValueError(
                f"loss_grad_fn must return scalar loss, got shape {tuple(loss.shape)}"
            )
        _assert_vector(grad, "grad")
        if grad.numel() != d:
            raise ValueError(f"grad has wrong length: expected {d}, got {grad.numel()}")
        return loss, grad

    t0 = time.perf_counter()

    history: Dict[str, List[float]] = {
        "loss": [],
        "grad_norm": [],
        "alpha": [],
        "step_norm": [],
    }

    loss, grad = eval_loss_grad(theta)

    prof_profile = None
    prof_activities = None
    if profile_flops:
        try:
            from torch.profiler import ProfilerActivity, profile as prof_profile

            prof_activities = [ProfilerActivity.CPU]
            if theta.device.type == "cuda":
                prof_activities.append(ProfilerActivity.CUDA)
        except Exception:
            profile_flops = False

    for k in tqdm(range(options.max_iter), desc="SGD Training", unit="iter"):
        if on_iter_start is not None:
            on_iter_start(k, theta)
            loss, grad = eval_loss_grad(theta)

        grad_norm = float(torch.linalg.vector_norm(grad).item())
        history["loss"].append(float(loss.item()))
        history["grad_norm"].append(grad_norm)

        if grad_norm <= options.grad_tol:
            break

        step_flops: float | None = None
        if profile_flops and prof_profile is not None and prof_activities is not None:
            with prof_profile(activities=prof_activities, with_flops=True) as prof:
                step = -options.lr * grad
                theta_next = theta + step
                loss_next, grad_next = eval_loss_grad(theta_next)

            step_flops = 0.0
            for event in prof.key_averages():
                flops = getattr(event, "flops", None)
                if flops:
                    step_flops += float(flops)
        else:
            step = -options.lr * grad
            theta_next = theta + step
            loss_next, grad_next = eval_loss_grad(theta_next)

        history["alpha"].append(float(options.lr))
        history["step_norm"].append(float(torch.linalg.vector_norm(step).item()))

        theta, loss, grad = theta_next, loss_next, grad_next

        if on_step is not None:
            on_step(k, theta, loss, grad, step_flops)

    wall_time_s = time.perf_counter() - t0

    return SGDResult(
        theta=theta.detach(),
        loss=float(loss.item()),
        grad_norm=float(torch.linalg.vector_norm(grad).item()),
        n_iter=len(history["loss"]),
        n_loss_eval=n_loss_eval,
        n_grad_eval=n_grad_eval,
        wall_time_s=wall_time_s,
        history=history,
    )
