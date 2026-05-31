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
class BFGSOptions:
    max_iter: int = 50
    grad_tol: float = 1e-6

    # Backtracking Armijo line search
    c1: float = 1e-4
    tau: float = 0.5
    alpha0: float = 1.0
    min_alpha: float = 1e-10
    max_ls_steps: int = 25

    # Curvature safeguard for the BFGS update
    curvature_eps: float = 1e-12
    reset_H_on_bad_curvature: bool = True


@dataclass
class BFGSResult:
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


def bfgs(
    theta0: torch.Tensor,
    *,
    loss_grad_fn: LossGradFn,
    loss_fn: Optional[LossFn] = None,
    options: Optional[BFGSOptions] = None,
    on_iter_start: Optional[IterStartFn] = None,
    on_step: Optional[IterStepFn] = None,
    return_H: bool = False,
    profile_flops: bool = False,
) -> BFGSResult | tuple[BFGSResult, torch.Tensor]:
    """Full (dense) BFGS on a parameter vector.

    Notes:
    - `loss_grad_fn(theta)` must return (loss_scalar, grad_vector).
    - If provided, `loss_fn(theta)` should compute only the loss (no backward);
      this makes line search much cheaper.
    - This stores and updates a dense inverse Hessian approximation H (d x d),
      so memory is O(d^2).
    """

    if options is None:
        options = BFGSOptions()

    theta = theta0.detach().clone().contiguous()
    _assert_vector(theta, "theta0")

    d = theta.numel()

    n_loss_eval = 0
    n_grad_eval = 0

    def eval_loss(t: torch.Tensor) -> torch.Tensor:
        nonlocal n_loss_eval
        if loss_fn is None:
            # Fallback: compute loss via loss_grad_fn (wastes backward time).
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

    H = torch.eye(d, dtype=theta.dtype, device=theta.device)

    history: Dict[str, List[float]] = {
        "loss": [],
        "grad_norm": [],
        "reset_direction": [],
        "alpha": [],
        "y_dot_s": [],
        "skipped_update": [],
        "ls_steps": [],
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

    for k in tqdm(range(options.max_iter), desc="BFGS Training", unit="iter"):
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
                # Search direction p = -H g
                p = -torch.mv(H, grad)
                gTp = float(torch.dot(grad, p).item())

                reset_direction = 0.0

                # If H got corrupted (or problem is nonconvex), p might not be descent.
                if not (gTp < 0.0):
                    # Fall back to steepest descent and optionally reset H.
                    p = -grad
                    gTp = float(torch.dot(grad, p).item())
                    if options.reset_H_on_bad_curvature:
                        H.zero_()
                        H.diagonal().fill_(1.0)
                    reset_direction = 1.0

                history["reset_direction"].append(reset_direction)

                # Backtracking Armijo line search.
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
                        # No acceptable step found.
                        alpha = 0.0
                        break

                history["alpha"].append(float(alpha))
                history["ls_steps"].append(float(ls_steps))

                if alpha == 0.0:
                    # Give up rather than taking a nonsense step.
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
                    # Skip (or reset) update to avoid division by ~0 / negative curvature.
                    if options.reset_H_on_bad_curvature:
                        H.zero_()
                        H.diagonal().fill_(1.0)
                    skipped_update = 1.0
                else:
                    rho = 1.0 / y_dot_s

                    # Efficient inverse-BFGS rank-2 update (O(d^2)) without forming V matrices:
                    # H_{k+1} = H + (1 + rho * y^T H y) * rho * s s^T - rho * (H y s^T + s (H y)^T)
                    Hy = torch.mv(H, y)
                    yHy = float(torch.dot(y, Hy).item())
                    a = (1.0 + rho * yHy) * rho

                    # In-place outer-product updates to avoid extra dxd allocations.
                    H.addr_(s, s, alpha=a)
                    H.addr_(Hy, s, alpha=-rho)
                    H.addr_(s, Hy, alpha=-rho)

                history["skipped_update"].append(skipped_update)

                theta, loss, grad = theta_next, loss_next, grad_next

            step_flops = 0.0
            for event in prof.key_averages():
                flops = getattr(event, "flops", None)
                if flops:
                    step_flops += float(flops)
        else:
            # Search direction p = -H g
            p = -torch.mv(H, grad)
            gTp = float(torch.dot(grad, p).item())

            reset_direction = 0.0

            # If H got corrupted (or problem is nonconvex), p might not be descent.
            if not (gTp < 0.0):
                # Fall back to steepest descent and optionally reset H.
                p = -grad
                gTp = float(torch.dot(grad, p).item())
                if options.reset_H_on_bad_curvature:
                    H.zero_()
                    H.diagonal().fill_(1.0)
                reset_direction = 1.0

            history["reset_direction"].append(reset_direction)

            # Backtracking Armijo line search.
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
                    # No acceptable step found.
                    alpha = 0.0
                    break

            history["alpha"].append(float(alpha))
            history["ls_steps"].append(float(ls_steps))

            if alpha == 0.0:
                # Give up rather than taking a nonsense step.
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
                # Skip (or reset) update to avoid division by ~0 / negative curvature.
                if options.reset_H_on_bad_curvature:
                    H.zero_()
                    H.diagonal().fill_(1.0)
                skipped_update = 1.0
            else:
                rho = 1.0 / y_dot_s

                # Efficient inverse-BFGS rank-2 update (O(d^2)) without forming V matrices:
                # H_{k+1} = H + (1 + rho * y^T H y) * rho * s s^T - rho * (H y s^T + s (H y)^T)
                Hy = torch.mv(H, y)
                yHy = float(torch.dot(y, Hy).item())
                a = (1.0 + rho * yHy) * rho

                # In-place outer-product updates to avoid extra dxd allocations.
                H.addr_(s, s, alpha=a)
                H.addr_(Hy, s, alpha=-rho)
                H.addr_(s, Hy, alpha=-rho)

            history["skipped_update"].append(skipped_update)

            theta, loss, grad = theta_next, loss_next, grad_next

        if on_step is not None:
            on_step(k, theta, loss, grad, step_flops)

    wall_time_s = time.perf_counter() - t0

    result = BFGSResult(
        theta=theta.detach(),
        loss=float(loss.item()),
        grad_norm=float(torch.linalg.vector_norm(grad).item()),
        n_iter=len(history["loss"]),
        n_loss_eval=n_loss_eval,
        n_grad_eval=n_grad_eval,
        wall_time_s=wall_time_s,
        history=history,
    )

    if return_H:
        return result, H
    return result
