from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import time
import torch
from tqdm import tqdm

LossFn = Callable[[torch.Tensor], torch.Tensor]
LossGradFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
IterStartFn = Callable[[int, torch.Tensor], None]
IterStepFn = Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor, float | None], None]


@dataclass
class LBFGSOptions:
    max_iter: int = 200
    grad_tol: float = 1e-6

    # History size
    m: int = 10

    # Backtracking Armijo line search
    c1: float = 1e-4
    tau: float = 0.5
    alpha0: float = 1.0
    min_alpha: float = 1e-10
    max_ls_steps: int = 25

    # Curvature safeguard for storing (s,y)
    curvature_eps: float = 1e-12
    reset_history_on_bad_curvature: bool = False


@dataclass
class LBFGSResult:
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


def _two_loop_recursion(
    grad: torch.Tensor,
    s_list: List[torch.Tensor],
    y_list: List[torch.Tensor],
    rho_list: List[float],
) -> torch.Tensor:
    """Compute H_k * grad using L-BFGS two-loop recursion.

    Returns a vector r approximating (H_k) grad.
    """

    q = grad.clone()
    alpha_list: List[float] = []

    for s, y, rho in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
        alpha = float(rho * torch.dot(s, q).item())
        alpha_list.append(alpha)
        q = q - alpha * y

    if s_list:
        s_last = s_list[-1]
        y_last = y_list[-1]
        yTy = torch.dot(y_last, y_last)
        if float(yTy.item()) > 0.0:
            gamma = float(torch.dot(s_last, y_last).item() / yTy.item())
        else:
            gamma = 1.0
    else:
        gamma = 1.0

    r = gamma * q

    for s, y, rho, alpha in zip(s_list, y_list, rho_list, reversed(alpha_list)):
        beta = float(rho * torch.dot(y, r).item())
        r = r + s * (alpha - beta)

    return r


def lbfgs(
    theta0: torch.Tensor,
    *,
    loss_grad_fn: LossGradFn,
    loss_fn: Optional[LossFn] = None,
    options: Optional[LBFGSOptions] = None,
    on_iter_start: Optional[IterStartFn] = None,
    on_step: Optional[IterStepFn] = None,
    profile_flops: bool = False,
) -> LBFGSResult:
    """Limited-memory BFGS on a parameter vector (from scratch).

    - Stores only the last `m` (s,y) pairs.
    - Uses backtracking Armijo line search.
    - Skips storing updates when y^T s is too small/non-positive.
    """

    if options is None:
        options = LBFGSOptions()

    theta = theta0.detach().clone().contiguous()
    _assert_vector(theta, "theta0")

    d = theta.numel()

    n_loss_eval = 0
    n_grad_eval = 0

    def eval_loss(t: torch.Tensor) -> torch.Tensor:
        nonlocal n_loss_eval
        if loss_fn is None:
            l, _g = eval_loss_grad(t)
            return l
        n_loss_eval += 1
        return loss_fn(t)

    def eval_loss_grad(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal n_loss_eval, n_grad_eval
        n_loss_eval += 1
        n_grad_eval += 1
        loss, grad = loss_grad_fn(t)
        if loss.ndim != 0:
            raise ValueError(f"loss_grad_fn must return scalar loss, got shape {tuple(loss.shape)}")
        _assert_vector(grad, "grad")
        if grad.numel() != d:
            raise ValueError(f"grad has wrong length: expected {d}, got {grad.numel()}")
        return loss, grad

    t0 = time.perf_counter()

    history: Dict[str, List[float]] = {
        "loss": [],
        "grad_norm": [],
        "alpha": [],
        "y_dot_s": [],
        "skipped_update": [],
        "reset_direction": [],
        "ls_steps": [],
        "memory_size": [],
    }

    # L-BFGS memory (oldest -> newest)
    s_list: List[torch.Tensor] = []
    y_list: List[torch.Tensor] = []
    rho_list: List[float] = []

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

    for k in tqdm(range(options.max_iter), desc="L-BFGS Training", unit="iter"):
        if on_iter_start is not None:
            on_iter_start(k, theta)
            loss, grad = eval_loss_grad(theta)

        grad_norm = float(torch.linalg.vector_norm(grad).item())
        history["loss"].append(float(loss.item()))
        history["grad_norm"].append(grad_norm)
        history["memory_size"].append(float(len(s_list)))

        if grad_norm <= options.grad_tol:
            break

        step_flops: float | None = None
        if profile_flops and prof_profile is not None and prof_activities is not None:
            with prof_profile(activities=prof_activities, with_flops=True) as prof:
                # Compute direction p = -H g via two-loop recursion
                if s_list:
                    Hg = _two_loop_recursion(grad, s_list, y_list, rho_list)
                    p = -Hg
                else:
                    p = -grad

                gTp = float(torch.dot(grad, p).item())
                reset_direction = 0.0

                if not (gTp < 0.0):
                    p = -grad
                    gTp = float(torch.dot(grad, p).item())
                    reset_direction = 1.0

                    if options.reset_history_on_bad_curvature:
                        s_list.clear()
                        y_list.clear()
                        rho_list.clear()

                history["reset_direction"].append(reset_direction)

                # Backtracking Armijo line search
                alpha = options.alpha0
                phi0 = float(loss.item())
                ls_steps = 0

                while True:
                    theta_candidate = theta + alpha * p
                    phi = float(eval_loss(theta_candidate).item())
                    ls_steps += 1

                    if phi <= phi0 + options.c1 * alpha * gTp:
                        break

                    alpha *= options.tau
                    if alpha < options.min_alpha or ls_steps >= options.max_ls_steps:
                        alpha = 0.0
                        break

                history["alpha"].append(float(alpha))
                history["ls_steps"].append(float(ls_steps))

                if alpha == 0.0:
                    break

                theta_next = theta + alpha * p
                loss_next, grad_next = eval_loss_grad(theta_next)

                s = theta_next - theta
                y = grad_next - grad

                y_dot_s_t = torch.dot(y, s)
                y_dot_s = float(y_dot_s_t.item())
                history["y_dot_s"].append(y_dot_s)

                s_norm = float(torch.linalg.vector_norm(s).item())
                y_norm = float(torch.linalg.vector_norm(y).item())
                curvature_threshold = options.curvature_eps * max(1.0, s_norm * y_norm)

                skipped_update = 0.0
                if y_dot_s <= curvature_threshold or not torch.isfinite(y_dot_s_t):
                    skipped_update = 1.0
                    if options.reset_history_on_bad_curvature:
                        s_list.clear()
                        y_list.clear()
                        rho_list.clear()
                else:
                    rho = 1.0 / y_dot_s

                    s_list.append(s.detach())
                    y_list.append(y.detach())
                    rho_list.append(float(rho))

                    if len(s_list) > options.m:
                        s_list.pop(0)
                        y_list.pop(0)
                        rho_list.pop(0)

                history["skipped_update"].append(skipped_update)

                theta, loss, grad = theta_next, loss_next, grad_next

            step_flops = 0.0
            for event in prof.key_averages():
                flops = getattr(event, "flops", None)
                if flops:
                    step_flops += float(flops)
        else:
            # Compute direction p = -H g via two-loop recursion
            if s_list:
                Hg = _two_loop_recursion(grad, s_list, y_list, rho_list)
                p = -Hg
            else:
                p = -grad

            gTp = float(torch.dot(grad, p).item())
            reset_direction = 0.0

            if not (gTp < 0.0):
                p = -grad
                gTp = float(torch.dot(grad, p).item())
                reset_direction = 1.0

                if options.reset_history_on_bad_curvature:
                    s_list.clear()
                    y_list.clear()
                    rho_list.clear()

            history["reset_direction"].append(reset_direction)

            # Backtracking Armijo line search
            alpha = options.alpha0
            phi0 = float(loss.item())
            ls_steps = 0

            while True:
                theta_candidate = theta + alpha * p
                phi = float(eval_loss(theta_candidate).item())
                ls_steps += 1

                if phi <= phi0 + options.c1 * alpha * gTp:
                    break

                alpha *= options.tau
                if alpha < options.min_alpha or ls_steps >= options.max_ls_steps:
                    alpha = 0.0
                    break

            history["alpha"].append(float(alpha))
            history["ls_steps"].append(float(ls_steps))

            if alpha == 0.0:
                break

            theta_next = theta + alpha * p
            loss_next, grad_next = eval_loss_grad(theta_next)

            s = theta_next - theta
            y = grad_next - grad

            y_dot_s_t = torch.dot(y, s)
            y_dot_s = float(y_dot_s_t.item())
            history["y_dot_s"].append(y_dot_s)

            s_norm = float(torch.linalg.vector_norm(s).item())
            y_norm = float(torch.linalg.vector_norm(y).item())
            curvature_threshold = options.curvature_eps * max(1.0, s_norm * y_norm)

            skipped_update = 0.0
            if y_dot_s <= curvature_threshold or not torch.isfinite(y_dot_s_t):
                skipped_update = 1.0
                if options.reset_history_on_bad_curvature:
                    s_list.clear()
                    y_list.clear()
                    rho_list.clear()
            else:
                rho = 1.0 / y_dot_s

                s_list.append(s.detach())
                y_list.append(y.detach())
                rho_list.append(float(rho))

                if len(s_list) > options.m:
                    s_list.pop(0)
                    y_list.pop(0)
                    rho_list.pop(0)

            history["skipped_update"].append(skipped_update)

            theta, loss, grad = theta_next, loss_next, grad_next

        if on_step is not None:
            on_step(k, theta, loss, grad, step_flops)

    wall_time_s = time.perf_counter() - t0

    return LBFGSResult(
        theta=theta.detach(),
        loss=float(loss.item()),
        grad_norm=float(torch.linalg.vector_norm(grad).item()),
        n_iter=len(history["loss"]),
        n_loss_eval=n_loss_eval,
        n_grad_eval=n_grad_eval,
        wall_time_s=wall_time_s,
        history=history,
    )
