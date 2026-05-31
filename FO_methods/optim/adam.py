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
class AdamOptions:
    max_iter: int = 200
    grad_tol: float = 1e-6
    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8


@dataclass
class AdamResult:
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


def adam(
    theta0: torch.Tensor,
    *,
    loss_grad_fn: LossGradFn,
    loss_fn: Optional[LossFn] = None,
    options: Optional[AdamOptions] = None,
    on_iter_start: Optional[IterStartFn] = None,
    on_step: Optional[IterStepFn] = None,
    profile_flops: bool = False,
) -> AdamResult:
    """Mini-batch Adam on a parameter vector."""

    del loss_fn

    if options is None:
        options = AdamOptions()

    theta = theta0.detach().clone().contiguous()
    _assert_vector(theta, "theta0")

    d = theta.numel()
    first_moment = torch.zeros_like(theta)
    second_moment = torch.zeros_like(theta)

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
        "first_moment_norm": [],
        "second_moment_norm": [],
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

    for k in tqdm(range(options.max_iter), desc="Adam Training", unit="iter"):
        if on_iter_start is not None:
            on_iter_start(k, theta)
            loss, grad = eval_loss_grad(theta)

        grad_norm = float(torch.linalg.vector_norm(grad).item())
        history["loss"].append(float(loss.item()))
        history["grad_norm"].append(grad_norm)

        if grad_norm <= options.grad_tol:
            break

        step_index = k + 1

        step_flops: float | None = None
        if profile_flops and prof_profile is not None and prof_activities is not None:
            with prof_profile(activities=prof_activities, with_flops=True) as prof:
                first_moment = options.beta1 * first_moment + (1.0 - options.beta1) * grad
                second_moment = (
                    options.beta2 * second_moment
                    + (1.0 - options.beta2) * grad.square()
                )
                first_hat = first_moment / (1.0 - options.beta1**step_index)
                second_hat = second_moment / (1.0 - options.beta2**step_index)
                step = -options.lr * first_hat / (torch.sqrt(second_hat) + options.eps)
                theta_next = theta + step
                loss_next, grad_next = eval_loss_grad(theta_next)

            step_flops = 0.0
            for event in prof.key_averages():
                flops = getattr(event, "flops", None)
                if flops:
                    step_flops += float(flops)
        else:
            first_moment = options.beta1 * first_moment + (1.0 - options.beta1) * grad
            second_moment = (
                options.beta2 * second_moment + (1.0 - options.beta2) * grad.square()
            )
            first_hat = first_moment / (1.0 - options.beta1**step_index)
            second_hat = second_moment / (1.0 - options.beta2**step_index)
            step = -options.lr * first_hat / (torch.sqrt(second_hat) + options.eps)
            theta_next = theta + step
            loss_next, grad_next = eval_loss_grad(theta_next)

        history["alpha"].append(float(options.lr))
        history["step_norm"].append(float(torch.linalg.vector_norm(step).item()))
        history["first_moment_norm"].append(
            float(torch.linalg.vector_norm(first_moment).item())
        )
        history["second_moment_norm"].append(
            float(torch.linalg.vector_norm(second_moment).item())
        )

        theta, loss, grad = theta_next, loss_next, grad_next

        if on_step is not None:
            on_step(k, theta, loss, grad, step_flops)

    wall_time_s = time.perf_counter() - t0

    return AdamResult(
        theta=theta.detach(),
        loss=float(loss.item()),
        grad_norm=float(torch.linalg.vector_norm(grad).item()),
        n_iter=len(history["loss"]),
        n_loss_eval=n_loss_eval,
        n_grad_eval=n_grad_eval,
        wall_time_s=wall_time_s,
        history=history,
    )
