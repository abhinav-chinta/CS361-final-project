from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
import sys
from pathlib import Path
from typing import Callable, Tuple
from tqdm import tqdm

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

# Allow running as: python scripts/train_fashion_mnist.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.mlp import FashionMNISTMLP, mlp_parameter_count
from src.optim.bfgs import BFGSOptions, bfgs
from src.optim.lbfgs import LBFGSOptions, lbfgs
from src.utils.flatten import flatten_gradients, flatten_parameters, vector_to_parameters_
from src.utils.seed import set_seed


@dataclass
class EvalCounts:
    images_seen: int = 0


def make_fullbatch_objective(
    *,
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    counts: EvalCounts,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]]:
    """Objective over the entire loader (deterministic full-batch)."""

    # Precompute N for proper mean loss aggregation.
    N = len(loader.dataset)

    def loss_fn(theta: torch.Tensor) -> torch.Tensor:
        vector_to_parameters_(model, theta, strict=True)
        model.eval()
        total_loss = torch.zeros((), dtype=theta.dtype, device=theta.device)
        total_n = 0

        with torch.no_grad():
            for x, y in loader:
                x = x.to(device=theta.device, dtype=torch.float32)
                y = y.to(device=theta.device)
                logits = model(x)
                loss = criterion(logits, y)  # mean over batch
                batch_n = x.shape[0]
                total_loss += loss.to(dtype=theta.dtype) * (batch_n / N)
                total_n += batch_n

        counts.images_seen += total_n
        return total_loss

    def loss_grad_fn(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vector_to_parameters_(model, theta, strict=True)
        model.train()
        model.zero_grad(set_to_none=True)

        total_loss = torch.zeros((), dtype=theta.dtype, device=theta.device)
        total_n = 0

        for x, y in loader:
            x = x.to(device=theta.device, dtype=torch.float32)
            y = y.to(device=theta.device)
            logits = model(x)
            loss = criterion(logits, y)  # mean over batch
            batch_n = x.shape[0]
            (loss * (batch_n / N)).backward()
            total_loss += loss.detach().to(dtype=theta.dtype) * (batch_n / N)
            total_n += batch_n

        grad = flatten_gradients(model, device=theta.device, dtype=theta.dtype)
        counts.images_seen += total_n
        return total_loss, grad

    return loss_fn, loss_grad_fn


def make_minibatch_objective(
    *,
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    counts: EvalCounts,
) -> tuple[
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    Callable[[int, torch.Tensor], None],
]:
    """Objective that resamples a new mini-batch each BFGS iteration.

    Within an iteration, the same mini-batch is used for:
    - current loss+grad
    - line search loss evaluations
    - next loss+grad

    This keeps Armijo checks internally consistent while still injecting noise
    across iterations.
    """

    batch_iter = iter(loader)
    current_batch: Tuple[torch.Tensor, torch.Tensor] | None = None

    def _next_batch() -> Tuple[torch.Tensor, torch.Tensor]:
        nonlocal batch_iter
        try:
            return next(batch_iter)
        except StopIteration:
            batch_iter = iter(loader)
            return next(batch_iter)

    def on_iter_start(_k: int, _theta: torch.Tensor) -> None:
        nonlocal current_batch
        current_batch = _next_batch()

    # Initialize first batch
    on_iter_start(0, torch.empty(0))

    def _get_batch() -> Tuple[torch.Tensor, torch.Tensor]:
        if current_batch is None:
            raise RuntimeError("Mini-batch not initialized")
        return current_batch

    def loss_fn(theta: torch.Tensor) -> torch.Tensor:
        vector_to_parameters_(model, theta, strict=True)
        model.eval()
        x, y = _get_batch()

        with torch.no_grad():
            x = x.to(device=theta.device, dtype=torch.float32)
            y = y.to(device=theta.device)
            logits = model(x)
            loss = criterion(logits, y).to(dtype=theta.dtype)

        counts.images_seen += x.shape[0]
        return loss

    def loss_grad_fn(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vector_to_parameters_(model, theta, strict=True)
        model.train()
        model.zero_grad(set_to_none=True)

        x, y = _get_batch()
        x = x.to(device=theta.device, dtype=torch.float32)
        y = y.to(device=theta.device)
        logits = model(x)
        loss = criterion(logits, y).to(dtype=theta.dtype)
        loss.backward()

        grad = flatten_gradients(model, device=theta.device, dtype=theta.dtype)
        counts.images_seen += x.shape[0]
        return loss.detach(), grad

    return loss_fn, loss_grad_fn, on_iter_start


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0

    device = next(model.parameters()).device

    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32)
        y = y.to(device=device)
        logits = model(x)
        loss = float(criterion(logits, y).item())

        preds = logits.argmax(dim=1)
        total_correct += int((preds == y).sum().item())
        batch_n = x.shape[0]
        total_loss += loss * batch_n
        total_n += batch_n

    return total_loss / total_n, total_correct / total_n


def run_adam(
    *,
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    steps: int,
    lr: float,
    record_trajectory: bool = False,
    record_curves: bool = False,
    curve_store: dict[str, list[float]] | None = None,
    eval_loader: DataLoader | None = None,
    param_count: int | None = None,
    profile_flops: bool = False,
) -> tuple[list[float], float, int, list[torch.Tensor] | None, float | None]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    losses: list[float] = []
    images_seen = 0
    theta_path: list[torch.Tensor] | None = [] if record_trajectory else None

    if theta_path is not None:
        theta_path.append(flatten_parameters(model, dtype=torch.float32).detach().clone())

    t0 = time.perf_counter()

    batch_iter = iter(loader)

    def _next_batch() -> Tuple[torch.Tensor, torch.Tensor]:
        nonlocal batch_iter
        try:
            return next(batch_iter)
        except StopIteration:
            batch_iter = iter(loader)
            return next(batch_iter)

    if record_curves:
        if curve_store is None or eval_loader is None or param_count is None:
            raise ValueError("record_curves requires curve_store, eval_loader, and param_count")

    flops_total: float | None = 0.0 if profile_flops else None

    prof_profile = None
    prof_activities = None
    if profile_flops:
        try:
            from torch.profiler import ProfilerActivity, profile as prof_profile

            prof_activities = [ProfilerActivity.CPU]
            if device.type == "cuda":
                prof_activities.append(ProfilerActivity.CUDA)
        except Exception:
            profile_flops = False
            flops_total = None

    device = next(model.parameters()).device

    model.train()
    for step_idx in tqdm(range(steps), desc="Adam Training", unit="step"):
        step_flops = None
        if profile_flops and prof_profile is not None and prof_activities is not None:
            with prof_profile(activities=prof_activities, with_flops=True) as prof:
                opt.zero_grad(set_to_none=True)
                x, y = _next_batch()
                x = x.to(device=device, dtype=torch.float32)
                y = y.to(device=device)
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                losses.append(float(loss.item()))
                opt.step()

            step_flops = 0.0
            for event in prof.key_averages():
                flops = getattr(event, "flops", None)
                if flops:
                    step_flops += float(flops)
        else:
            opt.zero_grad(set_to_none=True)
            x, y = _next_batch()
            x = x.to(device=device, dtype=torch.float32)
            y = y.to(device=device)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            losses.append(float(loss.item()))
            opt.step()

        images_seen += int(x.shape[0])
        if theta_path is not None:
            theta_path.append(flatten_parameters(model, dtype=torch.float32).detach().clone())

        if record_curves:
            train_loss, train_acc = evaluate(model, eval_loader, criterion)
            curve_store["iter"].append(step_idx + 1)
            curve_store["wall_time_s"].append(time.perf_counter() - t0)
            curve_store["compute_proxy"].append(images_seen * param_count)
            if step_flops is not None and flops_total is not None:
                flops_total += step_flops
                if "compute_flops" in curve_store:
                    curve_store["compute_flops"].append(float(flops_total))
            curve_store["train_loss"].append(float(train_loss))
            curve_store["train_acc"].append(float(train_acc))
            model.train()

    wall = time.perf_counter() - t0
    return losses, wall, images_seen, theta_path, flops_total


def main() -> None:
    parser = argparse.ArgumentParser(description="Adam vs (dense) BFGS / (from-scratch) L-BFGS on Fashion-MNIST.")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subset-size", type=int, default=2000)
    parser.add_argument("--hidden-dim", type=int, default=12)

    parser.add_argument(
        "--qn",
        choices=["bfgs", "lbfgs"],
        default="bfgs",
        help="Quasi-Newton method to compare against Adam.",
    )
    parser.add_argument("--bfgs-iters", type=int, default=50, help="Max quasi-Newton iterations.")
    parser.add_argument(
        "--bfgs-grad-tol",
        type=float,
        default=1e-4,
        help="Early-stop when quasi-Newton grad_norm <= this value.",
    )
    parser.add_argument("--lbfgs-m", type=int, default=10, help="L-BFGS history size (ignored for dense BFGS).")
    parser.add_argument("--adam-steps", type=int, default=200)
    parser.add_argument("--adam-lr", type=float, default=1e-2)

    parser.add_argument(
        "--mode",
        choices=["deterministic", "stochastic"],
        default="deterministic",
        help="deterministic uses full-batch objective; stochastic uses mini-batches per BFGS iter",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size used in stochastic mode.")
    parser.add_argument("--minibatch-size", dest="batch_size", type=int, help="Alias for --batch-size")

    parser.add_argument(
        "--save-trajectory",
        type=str,
        default=None,
        help="Optional .npz path to save flattened parameter trajectories for PCA plotting.",
    )
    parser.add_argument(
        "--save-metrics",
        type=str,
        default=None,
        help="Optional .json path to save summary metrics (wall time, eval counts, accuracy, etc.).",
    )
    parser.add_argument(
        "--flops",
        choices=["proxy", "profiler"],
        default="proxy",
        help="How to compute FLOPs (proxy = images * params, profiler = torch profiler estimate).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device to run the experiment on.",
    )

    args = parser.parse_args()

    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available.")

    try:
        from torchvision import datasets, transforms
    except Exception as e:  # pragma: no cover
        raise SystemExit(f"This script requires torchvision. Import failed: {e}")

    transform = transforms.ToTensor()

    train_ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

    if args.subset_size > len(train_ds):
        raise SystemExit(f"subset-size {args.subset_size} > train set size {len(train_ds)}")

    subset_indices = list(range(args.subset_size))
    train_subset = Subset(train_ds, subset_indices)

    # Full-batch loader for deterministic Adam comparisons (one batch == entire subset)
    fullbatch_loader = DataLoader(train_subset, batch_size=len(train_subset), shuffle=False)

    # Loader for full objective evaluations (can be chunked)
    eval_loader = DataLoader(train_subset, batch_size=256, shuffle=False)

    # Mini-batch loader for stochastic BFGS mode
    minibatch_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)

    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    print("Experiment setup")
    print(f"  subset size:   {len(train_subset)}")
    print(f"  hidden dim:    {args.hidden_dim} (d ~ {mlp_parameter_count(args.hidden_dim)})")
    print(f"  mode:          {args.mode}")
    print(f"  qn method:     {args.qn}")
    print(f"  device:        {device.type}")
    if args.qn == "lbfgs":
        print(f"  lbfgs m:       {args.lbfgs_m}")
    print(f"  qn grad tol:   {args.bfgs_grad_tol:.1e}")
    if args.mode == "stochastic":
        print(f"  batch size:    {args.batch_size}")

    # -----------------
    # Quasi-Newton (BFGS / L-BFGS)
    # -----------------
    qn_model = FashionMNISTMLP(hidden_dim=args.hidden_dim)
    qn_model.to(device=device, dtype=torch.float32)

    theta0 = flatten_parameters(qn_model, dtype=torch.float32).to(device=device)
    param_count = int(theta0.numel())

    criterion = nn.CrossEntropyLoss()

    profile_flops = args.flops == "profiler"

    qn_counts = EvalCounts()

    save_traj = args.save_trajectory is not None
    record_curves = args.save_metrics is not None
    qn_theta_steps: list[torch.Tensor] = []
    qn_loss_after_step: list[float] = []
    qn_grad_norm_after_step: list[float] = []
    qn_curve: dict[str, list[float]] = {
        "iter": [],
        "wall_time_s": [],
        "compute_proxy": [],
        "compute_flops": [],
        "train_loss": [],
        "train_acc": [],
    }

    qn_t0 = time.perf_counter()

    qn_flops_total: float | None = 0.0 if profile_flops else None

    def on_qn_step(
        _k: int,
        theta: torch.Tensor,
        loss: torch.Tensor,
        grad: torch.Tensor,
        step_flops: float | None,
    ) -> None:
        nonlocal qn_flops_total
        qn_loss_after_step.append(float(loss.item()))
        qn_grad_norm_after_step.append(float(torch.linalg.vector_norm(grad).item()))
        if save_traj:
            qn_theta_steps.append(theta.detach().clone())
        if record_curves:
            vector_to_parameters_(qn_model, theta, strict=True)
            train_loss, train_acc = evaluate(qn_model, eval_loader, criterion)
            qn_curve["iter"].append(_k + 1)
            qn_curve["wall_time_s"].append(time.perf_counter() - qn_t0)
            qn_curve["compute_proxy"].append(qn_counts.images_seen * param_count)
            if step_flops is not None and qn_flops_total is not None:
                qn_flops_total += step_flops
                qn_curve["compute_flops"].append(float(qn_flops_total))
            qn_curve["train_loss"].append(float(train_loss))
            qn_curve["train_acc"].append(float(train_acc))

    if args.mode == "deterministic":
        loss_fn, loss_grad_fn = make_fullbatch_objective(
            model=qn_model,
            loader=eval_loader,
            criterion=criterion,
            counts=qn_counts,
        )
        on_iter_start = None
    else:
        loss_fn, loss_grad_fn, on_iter_start = make_minibatch_objective(
            model=qn_model,
            loader=minibatch_loader,
            criterion=criterion,
            counts=qn_counts,
        )

    if args.qn == "bfgs":
        qn_options = BFGSOptions(max_iter=args.bfgs_iters, grad_tol=args.bfgs_grad_tol)
        qn_result = bfgs(
            theta0,
            loss_fn=loss_fn,
            loss_grad_fn=loss_grad_fn,
            options=qn_options,
            on_iter_start=on_iter_start,
            on_step=on_qn_step,
            return_H=False,
            profile_flops=profile_flops,
        )
    else:
        qn_options = LBFGSOptions(max_iter=args.bfgs_iters, grad_tol=args.bfgs_grad_tol, m=args.lbfgs_m)
        qn_result = lbfgs(
            theta0,
            loss_fn=loss_fn,
            loss_grad_fn=loss_grad_fn,
            options=qn_options,
            on_iter_start=on_iter_start,
            on_step=on_qn_step,
            profile_flops=profile_flops,
        )

    vector_to_parameters_(qn_model, qn_result.theta, strict=True)
    qn_train_loss, qn_train_acc = evaluate(qn_model, eval_loader, criterion)
    qn_test_loss, qn_test_acc = evaluate(qn_model, test_loader, criterion)

    qn_label = args.qn.upper()
    print(f"\n{qn_label} results")
    print(f"  iters:          {qn_result.n_iter}")
    print(f"  final obj loss: {qn_result.loss:.6f}")
    print(f"  grad_norm:      {qn_result.grad_norm:.3e}")
    print(f"  loss evals:     {qn_result.n_loss_eval}")
    print(f"  grad evals:     {qn_result.n_grad_eval}")
    print(f"  images seen:    {qn_counts.images_seen}")
    print(f"  wall time(s):   {qn_result.wall_time_s:.3f}")
    print(f"  train acc:      {qn_train_acc*100:.2f}%")
    print(f"  test acc:       {qn_test_acc*100:.2f}%")

    if qn_result.history.get("y_dot_s"):
        yds = qn_result.history["y_dot_s"]
        skipped = sum(1 for v in qn_result.history.get("skipped_update", []) if v > 0.5)
        print(f"  y^T s (last):   {yds[-1]:.3e}")
        print(f"  y^T s (min):    {min(yds):.3e}")
        print(f"  skipped upd:    {skipped}")

    # -----------------
    # Adam baseline
    # -----------------
    set_seed(args.seed)  # re-seed so init matches BFGS model
    adam_model = FashionMNISTMLP(hidden_dim=args.hidden_dim)
    adam_model.to(device=device, dtype=torch.float32)

    adam_loader = fullbatch_loader if args.mode == "deterministic" else minibatch_loader

    adam_curve: dict[str, list[float]] = {
        "iter": [],
        "wall_time_s": [],
        "compute_proxy": [],
        "compute_flops": [],
        "train_loss": [],
        "train_acc": [],
    }

    adam_losses, adam_wall, adam_images_seen, adam_theta_path, adam_flops_total = run_adam(
        model=adam_model,
        loader=adam_loader,
        criterion=criterion,
        steps=args.adam_steps,
        lr=args.adam_lr,
        record_trajectory=save_traj,
        record_curves=record_curves,
        curve_store=adam_curve,
        eval_loader=eval_loader,
        param_count=param_count,
        profile_flops=profile_flops,
    )

    adam_train_loss, adam_train_acc = evaluate(adam_model, eval_loader, criterion)
    adam_test_loss, adam_test_acc = evaluate(adam_model, test_loader, criterion)

    adam_label = "Adam (full-batch)" if args.mode == "deterministic" else "Adam (mini-batch)"
    print(f"\n{adam_label}")
    print(f"  steps:         {len(adam_losses)}")
    print(f"  final loss:    {adam_losses[-1]:.6f}")
    print(f"  images seen:   {adam_images_seen}")
    print(f"  wall time(s):  {adam_wall:.3f}")
    print(f"  train acc:     {adam_train_acc*100:.2f}%")
    print(f"  test acc:      {adam_test_acc*100:.2f}%")

    if args.mode == "deterministic" and qn_result.n_iter >= 1:
        # Compare: how many Adam steps to reach the loss achieved after 1 BFGS iteration
        if args.qn == "bfgs":
            qn_1step = bfgs(
                theta0,
                loss_fn=loss_fn,
                loss_grad_fn=loss_grad_fn,
                options=BFGSOptions(max_iter=1, grad_tol=args.bfgs_grad_tol),
            )
        else:
            qn_1step = lbfgs(
                theta0,
                loss_fn=loss_fn,
                loss_grad_fn=loss_grad_fn,
                options=LBFGSOptions(max_iter=1, grad_tol=args.bfgs_grad_tol, m=args.lbfgs_m),
            )

        target = qn_1step.loss
        steps_to_target = next((i + 1 for i, l in enumerate(adam_losses) if l <= target), None)
        print("\nFunction-eval comparison")
        print(f"  target loss (after 1 {qn_label} step): {target:.6f}")
        print(f"  Adam steps to reach target:      {steps_to_target if steps_to_target is not None else 'not reached'}")
        print(
            f"  {qn_label} loss evals (1 step):        {qn_1step.n_loss_eval} (grad evals: {qn_1step.n_grad_eval})"
        )

        # Additional narrative metric: when/if QN beats Adam's final loss.
        if qn_loss_after_step:
            adam_final = float(adam_losses[-1])
            beat_step = next((i + 1 for i, l in enumerate(qn_loss_after_step) if l <= adam_final), None)
            print("\nInformation-efficiency check")
            print(f"  Adam final loss (after {len(adam_losses)} steps): {adam_final:.6f}")
            print(f"  {qn_label} steps to beat Adam final loss:       {beat_step if beat_step is not None else 'not reached'}")

    # -----------------
    # Optional saves
    # -----------------
    if args.save_metrics is not None:
        qn_compute_proxy = int(qn_counts.images_seen) * param_count
        adam_compute_proxy = int(adam_images_seen) * param_count
        qn_compute_flops = int(qn_flops_total) if qn_flops_total is not None else None
        adam_compute_flops = int(adam_flops_total) if adam_flops_total is not None else None

        metrics = {
            "config": {
                "seed": int(args.seed),
                "subset_size": int(args.subset_size),
                "hidden_dim": int(args.hidden_dim),
                "param_count": param_count,
                "mode": str(args.mode),
                "batch_size": int(args.batch_size),
            },
            "qn": {
                "method": str(args.qn),
                "max_iter": int(args.bfgs_iters),
                "grad_tol": float(args.bfgs_grad_tol),
                "lbfgs_m": int(args.lbfgs_m),
                "iters": int(qn_result.n_iter),
                "final_obj_loss": float(qn_result.loss),
                "final_grad_norm": float(qn_result.grad_norm),
                "loss_evals": int(qn_result.n_loss_eval),
                "grad_evals": int(qn_result.n_grad_eval),
                "images_seen": int(qn_counts.images_seen),
                "wall_time_s": float(qn_result.wall_time_s),
                "train_loss_eval": float(qn_train_loss),
                "train_acc": float(qn_train_acc),
                "test_loss": float(qn_test_loss),
                "test_acc": float(qn_test_acc),
                "compute_proxy": qn_compute_proxy,
                "compute_flops": qn_compute_flops,
            },
            "adam": {
                "steps": int(args.adam_steps),
                "lr": float(args.adam_lr),
                "final_loss": float(adam_losses[-1]),
                "images_seen": int(adam_images_seen),
                "wall_time_s": float(adam_wall),
                "train_loss_eval": float(adam_train_loss),
                "train_acc": float(adam_train_acc),
                "test_loss": float(adam_test_loss),
                "test_acc": float(adam_test_acc),
                "compute_proxy": adam_compute_proxy,
                "compute_flops": adam_compute_flops,
            },
            "curves": {
                "qn": qn_curve,
                "adam": adam_curve,
            },
        }

        Path(args.save_metrics).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"\nSaved metrics: {args.save_metrics}")

    if args.save_trajectory is not None:
        try:
            import numpy as np
        except Exception as e:  # pragma: no cover
            raise SystemExit(f"Saving trajectories requires numpy. Import failed: {e}")

        qn_theta_path = [theta0.detach().clone()] + qn_theta_steps
        if adam_theta_path is None:
            raise RuntimeError("Internal error: adam_theta_path missing despite record_trajectory=True")

        np.savez(
            args.save_trajectory,
            qn_method=np.array(args.qn),
            mode=np.array(args.mode),
            subset_size=np.array(args.subset_size),
            hidden_dim=np.array(args.hidden_dim),
            batch_size=np.array(args.batch_size),
            qn_theta=np.stack([t.detach().cpu().numpy() for t in qn_theta_path], axis=0),
            adam_theta=np.stack([t.detach().cpu().numpy() for t in adam_theta_path], axis=0),
            qn_loss_before=np.array(qn_result.history.get("loss", []), dtype=np.float64),
            qn_loss_after=np.array(qn_loss_after_step, dtype=np.float64),
            adam_loss=np.array(adam_losses, dtype=np.float64),
        )
        print(f"Saved trajectory: {args.save_trajectory}")


if __name__ == "__main__":
    main()
