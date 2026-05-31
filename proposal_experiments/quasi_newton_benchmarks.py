from __future__ import annotations

import argparse
import importlib
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
QN_ROOT = REPO_ROOT / "QN_methods"
if str(QN_ROOT) not in sys.path:
    sys.path.insert(0, str(QN_ROOT))

bfgs_module = importlib.import_module("src.optim.bfgs")
lbfgs_module = importlib.import_module("src.optim.lbfgs")


def _silent_tqdm(iterable, **_kwargs):
    return iterable


bfgs_module.tqdm = _silent_tqdm
lbfgs_module.tqdm = _silent_tqdm

BFGSOptions = bfgs_module.BFGSOptions
LBFGSOptions = lbfgs_module.LBFGSOptions
bfgs = bfgs_module.bfgs
lbfgs = lbfgs_module.lbfgs


LossFn = Callable[[torch.Tensor], torch.Tensor]
LossGradFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class ProblemInstance:
    name: str
    family: str
    dimension: int
    seed: int
    target: float
    theta0: torch.Tensor
    loss_fn: LossFn
    lr: float
    max_iter: int
    condition: float | None = None


@dataclass(frozen=True)
class RunResult:
    problem: str
    family: str
    algorithm: str
    dimension: int
    seed: int
    condition: float | None
    initial_loss: float
    final_loss: float
    target: float
    final_gap: float
    grad_norm: float
    iterations: int
    loss_evals: int
    grad_evals: int
    wall_time_s: float
    success: bool
    failed: bool
    failure_reason: str


def loss_and_grad(loss_fn: LossFn, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t = theta.detach().clone().requires_grad_(True)
    loss = loss_fn(t)
    if loss.ndim != 0:
        raise ValueError(f"loss function must return scalar, got {tuple(loss.shape)}")
    (grad,) = torch.autograd.grad(loss, t)
    return loss.detach(), grad.detach()


def rosenbrock_nd(theta: torch.Tensor) -> torch.Tensor:
    return torch.sum(100.0 * (theta[1:] - theta[:-1] ** 2) ** 2 + (1.0 - theta[:-1]) ** 2)


def himmelblau(theta: torch.Tensor) -> torch.Tensor:
    x, y = theta.unbind()
    return (x**2 + y - 11.0) ** 2 + (x + y**2 - 7.0) ** 2


def beale(theta: torch.Tensor) -> torch.Tensor:
    x, y = theta.unbind()
    return (1.5 - x + x * y) ** 2 + (2.25 - x + x * y**2) ** 2 + (2.625 - x + x * y**3) ** 2


def powell(theta: torch.Tensor) -> torch.Tensor:
    x1, x2, x3, x4 = theta.unbind()
    return (x1 + 10.0 * x2) ** 2 + 5.0 * (x3 - x4) ** 2 + (x2 - 2.0 * x3) ** 4 + 10.0 * (x1 - x4) ** 4


def rastrigin(theta: torch.Tensor) -> torch.Tensor:
    return 10.0 * theta.numel() + torch.sum(theta**2 - 10.0 * torch.cos(2.0 * math.pi * theta))


def styblinski_tang(theta: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.sum(theta**4 - 16.0 * theta**2 + 5.0 * theta)


def quadratic_loss_factory(matrix: torch.Tensor) -> LossFn:
    def loss(theta: torch.Tensor) -> torch.Tensor:
        return 0.5 * theta @ matrix @ theta

    return loss


def sample_initial(family: str, dim: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    if family == "rosenbrock_2d" and seed == 0:
        arr = np.array([-1.2, 1.0])
    elif family == "powell4" and seed == 0:
        arr = np.array([3.0, -1.0, 0.0, 1.0])
    elif family in {"rosenbrock_2d", "rosenbrock_nd"}:
        arr = rng.uniform(-2.0, 2.0, size=dim)
    elif family in {"himmelblau2", "styblinski_tang"}:
        arr = rng.uniform(-5.0, 5.0, size=dim)
    elif family == "beale2":
        arr = rng.uniform(-4.0, 4.0, size=dim)
    elif family == "powell4":
        arr = rng.uniform(-3.0, 3.0, size=dim)
    elif family == "rastrigin":
        arr = rng.uniform(-5.12, 5.12, size=dim)
    else:
        arr = rng.normal(0.0, 1.0, size=dim)
    return torch.tensor(arr, dtype=torch.float64)


def make_quadratic(dim: int, condition: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(10_000 + seed + dim + int(condition))
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    eigvals = np.geomspace(1.0, condition, dim)
    matrix = q @ np.diag(eigvals) @ q.T
    theta0 = rng.normal(0.0, 1.0, size=dim)
    return (
        torch.tensor(matrix, dtype=torch.float64),
        torch.tensor(theta0, dtype=torch.float64),
    )


def build_problem_set(profile: str) -> list[ProblemInstance]:
    if profile == "smoke":
        base_seeds = range(2)
        nd_seeds = range(2)
        quad_seeds = range(2)
        smooth_specs = [
            ("rosenbrock_2d", "rosenbrock_2d", 2, 0.0, rosenbrock_nd, 2e-3, 400),
            ("himmelblau2", "himmelblau2", 2, 0.0, himmelblau, 5e-3, 400),
        ]
        nd_dims = [10]
        quad_dims = [20]
        quad_conditions = [10.0]
    else:
        base_seeds = range(10)
        nd_seeds = range(6)
        quad_seeds = range(5)
        smooth_specs = [
            ("rosenbrock_2d", "rosenbrock_2d", 2, 0.0, rosenbrock_nd, 2e-3, 1200),
            ("himmelblau2", "himmelblau2", 2, 0.0, himmelblau, 5e-3, 900),
            ("beale2", "beale2", 2, 0.0, beale, 2e-3, 1200),
            ("powell4", "powell4", 4, 0.0, powell, 5e-4, 1400),
            ("rastrigin10", "rastrigin", 10, 0.0, rastrigin, 1e-3, 1600),
            ("styblinski10", "styblinski_tang", 10, -39.16616570377142 * 10, styblinski_tang, 5e-3, 1200),
        ]
        nd_dims = [10, 50, 100]
        quad_dims = [20, 100, 300]
        quad_conditions = [10.0, 1000.0, 100000.0]

    problems: list[ProblemInstance] = []
    for name, family, dim, target, fn, lr, max_iter in smooth_specs:
        for seed in base_seeds:
            problems.append(
                ProblemInstance(
                    name=f"{name}_seed{seed}",
                    family=family,
                    dimension=dim,
                    seed=seed,
                    target=target,
                    theta0=sample_initial(family, dim, seed),
                    loss_fn=fn,
                    lr=lr,
                    max_iter=max_iter,
                )
            )

    for dim in nd_dims:
        for seed in nd_seeds:
            problems.append(
                ProblemInstance(
                    name=f"rosenbrock_nd_d{dim}_seed{seed}",
                    family="rosenbrock_nd",
                    dimension=dim,
                    seed=seed,
                    target=0.0,
                    theta0=sample_initial("rosenbrock_nd", dim, seed + 100),
                    loss_fn=rosenbrock_nd,
                    lr=8e-4 if dim <= 50 else 4e-4,
                    max_iter=1800 if profile == "full" else 500,
                )
            )

    for dim in quad_dims:
        for condition in quad_conditions:
            for seed in quad_seeds:
                matrix, theta0 = make_quadratic(dim, condition, seed)
                problems.append(
                    ProblemInstance(
                        name=f"quadratic_d{dim}_cond{int(condition)}_seed{seed}",
                        family="quadratic",
                        dimension=dim,
                        seed=seed,
                        target=0.0,
                        theta0=theta0,
                        loss_fn=quadratic_loss_factory(matrix),
                        lr=0.8 / condition,
                        max_iter=1200 if profile == "full" else 400,
                        condition=condition,
                    )
                )
    return problems


def run_gd_armijo(problem: ProblemInstance) -> tuple[dict[str, float | int | bool | str], list[dict[str, float]]]:
    theta = problem.theta0.clone()
    history: list[dict[str, float]] = []
    n_loss = 0
    n_grad = 0
    failed = False
    reason = ""
    t0 = time.perf_counter()
    loss, grad = loss_and_grad(problem.loss_fn, theta)
    n_loss += 1
    n_grad += 1
    for iteration in range(problem.max_iter):
        grad_norm = float(torch.linalg.vector_norm(grad).item())
        history.append({"iteration": iteration, "loss": float(loss.item()), "grad_norm": grad_norm})
        if not math.isfinite(float(loss.item())) or not math.isfinite(grad_norm):
            failed = True
            reason = "nonfinite"
            break
        if grad_norm <= 1e-7:
            break
        direction = -grad
        gtp = float(torch.dot(grad, direction).item())
        alpha = 1.0
        accepted = False
        phi0 = float(loss.item())
        for _ in range(30):
            candidate = theta + alpha * direction
            candidate_loss = problem.loss_fn(candidate.detach())
            n_loss += 1
            if float(candidate_loss.item()) <= phi0 + 1e-4 * alpha * gtp:
                theta = candidate.detach()
                loss, grad = loss_and_grad(problem.loss_fn, theta)
                n_loss += 1
                n_grad += 1
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            failed = True
            reason = "line_search_failed"
            break
    return {
        "theta": theta,
        "loss": float(loss.item()),
        "grad_norm": float(torch.linalg.vector_norm(grad).item()),
        "iterations": len(history),
        "loss_evals": n_loss,
        "grad_evals": n_grad,
        "wall_time_s": time.perf_counter() - t0,
        "failed": failed,
        "failure_reason": reason,
    }, history


def run_momentum(problem: ProblemInstance) -> tuple[dict[str, float | int | bool | str], list[dict[str, float]]]:
    theta = problem.theta0.clone()
    velocity = torch.zeros_like(theta)
    lr = problem.lr
    momentum = 0.9
    history: list[dict[str, float]] = []
    n_loss = 0
    n_grad = 0
    failed = False
    reason = ""
    t0 = time.perf_counter()
    loss, grad = loss_and_grad(problem.loss_fn, theta)
    n_loss += 1
    n_grad += 1
    for iteration in range(problem.max_iter):
        grad_norm = float(torch.linalg.vector_norm(grad).item())
        history.append({"iteration": iteration, "loss": float(loss.item()), "grad_norm": grad_norm})
        if not math.isfinite(float(loss.item())) or not math.isfinite(grad_norm):
            failed = True
            reason = "nonfinite"
            break
        if grad_norm <= 1e-7:
            break
        clipped_grad = grad / max(1.0, grad_norm / 1_000.0)
        velocity = momentum * velocity - lr * clipped_grad
        theta_next = theta + velocity
        loss_next, grad_next = loss_and_grad(problem.loss_fn, theta_next)
        n_loss += 1
        n_grad += 1
        if not torch.isfinite(loss_next):
            failed = True
            reason = "nonfinite"
            break
        theta, loss, grad = theta_next.detach(), loss_next, grad_next
    return {
        "theta": theta,
        "loss": float(loss.item()),
        "grad_norm": float(torch.linalg.vector_norm(grad).item()),
        "iterations": len(history),
        "loss_evals": n_loss,
        "grad_evals": n_grad,
        "wall_time_s": time.perf_counter() - t0,
        "failed": failed,
        "failure_reason": reason,
    }, history


def run_adam(problem: ProblemInstance) -> tuple[dict[str, float | int | bool | str], list[dict[str, float]]]:
    theta = problem.theta0.clone()
    m = torch.zeros_like(theta)
    v = torch.zeros_like(theta)
    lr = min(0.05, max(problem.lr * 5.0, 1e-4))
    beta1 = 0.9
    beta2 = 0.999
    history: list[dict[str, float]] = []
    n_loss = 0
    n_grad = 0
    failed = False
    reason = ""
    t0 = time.perf_counter()
    loss, grad = loss_and_grad(problem.loss_fn, theta)
    n_loss += 1
    n_grad += 1
    for iteration in range(problem.max_iter):
        grad_norm = float(torch.linalg.vector_norm(grad).item())
        history.append({"iteration": iteration, "loss": float(loss.item()), "grad_norm": grad_norm})
        if not math.isfinite(float(loss.item())) or not math.isfinite(grad_norm):
            failed = True
            reason = "nonfinite"
            break
        if grad_norm <= 1e-7:
            break
        clipped_grad = grad / max(1.0, grad_norm / 1_000.0)
        step = iteration + 1
        m = beta1 * m + (1.0 - beta1) * clipped_grad
        v = beta2 * v + (1.0 - beta2) * clipped_grad.square()
        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)
        theta = (theta - lr * m_hat / (torch.sqrt(v_hat) + 1e-8)).detach()
        loss, grad = loss_and_grad(problem.loss_fn, theta)
        n_loss += 1
        n_grad += 1
    return {
        "theta": theta,
        "loss": float(loss.item()),
        "grad_norm": float(torch.linalg.vector_norm(grad).item()),
        "iterations": len(history),
        "loss_evals": n_loss,
        "grad_evals": n_grad,
        "wall_time_s": time.perf_counter() - t0,
        "failed": failed,
        "failure_reason": reason,
    }, history


def run_bfgs(problem: ProblemInstance) -> tuple[dict[str, float | int | bool | str], list[dict[str, float]]]:
    options = BFGSOptions(max_iter=problem.max_iter, grad_tol=1e-7, max_ls_steps=35)
    history: list[dict[str, float]] = []

    def lg(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return loss_and_grad(problem.loss_fn, theta)

    try:
        result = bfgs(problem.theta0, loss_fn=problem.loss_fn, loss_grad_fn=lg, options=options)
        for idx, (loss, grad_norm) in enumerate(zip(result.history["loss"], result.history["grad_norm"])):
            history.append({"iteration": idx, "loss": loss, "grad_norm": grad_norm})
        return {
            "theta": result.theta,
            "loss": result.loss,
            "grad_norm": result.grad_norm,
            "iterations": result.n_iter,
            "loss_evals": result.n_loss_eval,
            "grad_evals": result.n_grad_eval,
            "wall_time_s": result.wall_time_s,
            "failed": False,
            "failure_reason": "",
        }, history
    except Exception as exc:
        loss, grad = loss_and_grad(problem.loss_fn, problem.theta0)
        return {
            "theta": problem.theta0,
            "loss": float(loss.item()),
            "grad_norm": float(torch.linalg.vector_norm(grad).item()),
            "iterations": 0,
            "loss_evals": 1,
            "grad_evals": 1,
            "wall_time_s": 0.0,
            "failed": True,
            "failure_reason": repr(exc),
        }, history


def run_lbfgs(problem: ProblemInstance) -> tuple[dict[str, float | int | bool | str], list[dict[str, float]]]:
    options = LBFGSOptions(max_iter=problem.max_iter, grad_tol=1e-7, m=12, max_ls_steps=35)
    history: list[dict[str, float]] = []

    def lg(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return loss_and_grad(problem.loss_fn, theta)

    try:
        result = lbfgs(problem.theta0, loss_fn=problem.loss_fn, loss_grad_fn=lg, options=options)
        for idx, (loss, grad_norm) in enumerate(zip(result.history["loss"], result.history["grad_norm"])):
            history.append({"iteration": idx, "loss": loss, "grad_norm": grad_norm})
        return {
            "theta": result.theta,
            "loss": result.loss,
            "grad_norm": result.grad_norm,
            "iterations": result.n_iter,
            "loss_evals": result.n_loss_eval,
            "grad_evals": result.n_grad_eval,
            "wall_time_s": result.wall_time_s,
            "failed": False,
            "failure_reason": "",
        }, history
    except Exception as exc:
        loss, grad = loss_and_grad(problem.loss_fn, problem.theta0)
        return {
            "theta": problem.theta0,
            "loss": float(loss.item()),
            "grad_norm": float(torch.linalg.vector_norm(grad).item()),
            "iterations": 0,
            "loss_evals": 1,
            "grad_evals": 1,
            "wall_time_s": 0.0,
            "failed": True,
            "failure_reason": repr(exc),
        }, history


RUNNERS = {
    "bfgs": run_bfgs,
    "lbfgs": run_lbfgs,
    "gd_armijo": run_gd_armijo,
    "momentum": run_momentum,
    "adam": run_adam,
}


def allowed_algorithms(problem: ProblemInstance) -> list[str]:
    algorithms = list(RUNNERS.keys())
    if problem.dimension > 100:
        algorithms.remove("bfgs")
    return algorithms


def summarize_run(problem: ProblemInstance, algorithm: str, raw: dict[str, object]) -> RunResult:
    initial_loss, _ = loss_and_grad(problem.loss_fn, problem.theta0)
    final_loss = float(raw["loss"])
    grad_norm = float(raw["grad_norm"])
    final_gap = max(0.0, final_loss - problem.target)
    success = (not bool(raw["failed"])) and final_gap <= 1e-6 and grad_norm <= 1e-4
    return RunResult(
        problem=problem.name,
        family=problem.family,
        algorithm=algorithm,
        dimension=problem.dimension,
        seed=problem.seed,
        condition=problem.condition,
        initial_loss=float(initial_loss.item()),
        final_loss=final_loss,
        target=problem.target,
        final_gap=final_gap,
        grad_norm=grad_norm,
        iterations=int(raw["iterations"]),
        loss_evals=int(raw["loss_evals"]),
        grad_evals=int(raw["grad_evals"]),
        wall_time_s=float(raw["wall_time_s"]),
        success=success,
        failed=bool(raw["failed"]),
        failure_reason=str(raw["failure_reason"]),
    )


def run_suite(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    problems = build_problem_set(args.profile)
    results: list[RunResult] = []
    traces: list[dict[str, float | int | str | None]] = []
    total = sum(len(allowed_algorithms(problem)) for problem in problems)
    counter = 0
    for problem in problems:
        for algorithm in allowed_algorithms(problem):
            counter += 1
            print(f"[{counter:03d}/{total:03d}] {problem.name} :: {algorithm}", flush=True)
            raw, history = RUNNERS[algorithm](problem)
            results.append(summarize_run(problem, algorithm, raw))
            stride = max(1, len(history) // 200)
            for row in history[::stride]:
                traces.append(
                    {
                        "problem": problem.name,
                        "family": problem.family,
                        "algorithm": algorithm,
                        "dimension": problem.dimension,
                        "seed": problem.seed,
                        "condition": problem.condition,
                        "iteration": row["iteration"],
                        "loss": row["loss"],
                        "grad_norm": row["grad_norm"],
                        "gap": max(0.0, row["loss"] - problem.target),
                    }
                )

    summary = pd.DataFrame([result.__dict__ for result in results])
    trace_df = pd.DataFrame(traces)
    summary.to_csv(output_dir / "qn_benchmark_summary.csv", index=False)
    trace_df.to_csv(output_dir / "qn_benchmark_traces.csv", index=False)
    write_tables(summary, output_dir)
    plot_outputs(summary, trace_df, output_dir)
    write_report(summary, output_dir)
    print(f"Wrote quasi-Newton benchmark artifacts to {output_dir}")


def write_tables(summary: pd.DataFrame, output_dir: Path) -> None:
    algorithm_summary = (
        summary.groupby("algorithm")
        .agg(
            runs=("problem", "count"),
            success_rate=("success", "mean"),
            median_final_gap=("final_gap", "median"),
            p90_final_gap=("final_gap", lambda x: float(np.quantile(x, 0.9))),
            median_grad_norm=("grad_norm", "median"),
            median_grad_evals=("grad_evals", "median"),
            median_runtime_s=("wall_time_s", "median"),
            failure_rate=("failed", "mean"),
        )
        .reset_index()
        .sort_values(["success_rate", "median_final_gap"], ascending=[False, True])
    )
    family_summary = (
        summary.groupby(["family", "algorithm"])
        .agg(
            runs=("problem", "count"),
            success_rate=("success", "mean"),
            median_final_gap=("final_gap", "median"),
            median_runtime_s=("wall_time_s", "median"),
            median_grad_evals=("grad_evals", "median"),
        )
        .reset_index()
        .sort_values(["family", "success_rate", "median_final_gap"], ascending=[True, False, True])
    )
    scalability_summary = (
        summary.groupby(["family", "dimension", "condition", "algorithm"], dropna=False)
        .agg(
            runs=("problem", "count"),
            success_rate=("success", "mean"),
            median_final_gap=("final_gap", "median"),
            median_runtime_s=("wall_time_s", "median"),
            median_grad_evals=("grad_evals", "median"),
        )
        .reset_index()
        .sort_values(["family", "dimension", "condition", "algorithm"])
    )
    algorithm_summary.to_csv(output_dir / "algorithm_summary.csv", index=False)
    family_summary.to_csv(output_dir / "family_summary.csv", index=False)
    scalability_summary.to_csv(output_dir / "scalability_summary.csv", index=False)


def plot_outputs(summary: pd.DataFrame, traces: pd.DataFrame, output_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    order = ["bfgs", "lbfgs", "gd_armijo", "momentum", "adam"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric, title in zip(
        axes,
        ["final_gap", "grad_evals", "wall_time_s"],
        ["Final Optimality Gap", "Gradient Evaluations", "Runtime (s)"],
    ):
        data = [summary.loc[summary["algorithm"] == alg, metric].to_numpy() for alg in order if alg in set(summary["algorithm"])]
        labels = [alg for alg in order if alg in set(summary["algorithm"])]
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
        ax.set_yscale("log")
    fig.suptitle("Quasi-Newton vs first-order benchmark distribution")
    fig.tight_layout()
    fig.savefig(output_dir / "qn_algorithm_boxplots.png", dpi=180)
    plt.close(fig)

    rep = traces[(traces["family"] == "rosenbrock_2d") & (traces["seed"] == 0)]
    if not rep.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        for algorithm in order:
            group = rep[rep["algorithm"] == algorithm].sort_values("iteration")
            if not group.empty:
                ax.plot(group["iteration"], np.maximum(group["gap"], 1e-16), label=algorithm)
        ax.set_yscale("log")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Optimality gap")
        ax.set_title("Rosenbrock convergence from canonical start")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "rosenbrock_convergence.png", dpi=180)
        plt.close(fig)

    rosen_nd = summary[summary["family"] == "rosenbrock_nd"]
    if not rosen_nd.empty:
        agg = (
            rosen_nd.groupby(["algorithm", "dimension"], as_index=False)
            .agg(median_gap=("final_gap", "median"), median_runtime_s=("wall_time_s", "median"))
            .sort_values("dimension")
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for algorithm, group in agg.groupby("algorithm"):
            axes[0].plot(group["dimension"], np.maximum(group["median_gap"], 1e-16), marker="o", label=algorithm)
            axes[1].plot(group["dimension"], group["median_runtime_s"], marker="o", label=algorithm)
        axes[0].set_yscale("log")
        axes[1].set_yscale("log")
        axes[0].set_xlabel("Dimension")
        axes[1].set_xlabel("Dimension")
        axes[0].set_ylabel("Median final gap")
        axes[1].set_ylabel("Median runtime (s)")
        axes[0].set_title("Rosenbrock dimension scaling")
        axes[1].set_title("Runtime scaling")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "rosenbrock_scalability.png", dpi=180)
        plt.close(fig)

    quad = summary[summary["family"] == "quadratic"]
    if not quad.empty:
        agg = (
            quad.groupby(["algorithm", "condition"], as_index=False)
            .agg(median_gap=("final_gap", "median"), median_grad_evals=("grad_evals", "median"))
            .sort_values("condition")
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for algorithm, group in agg.groupby("algorithm"):
            axes[0].plot(group["condition"], np.maximum(group["median_gap"], 1e-16), marker="o", label=algorithm)
            axes[1].plot(group["condition"], group["median_grad_evals"], marker="o", label=algorithm)
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        axes[0].set_xlabel("Condition number")
        axes[1].set_xlabel("Condition number")
        axes[0].set_ylabel("Median final gap")
        axes[1].set_ylabel("Median gradient evals")
        axes[0].set_title("Ill-conditioned convex quadratics")
        axes[1].set_title("Evaluation cost")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "quadratic_conditioning.png", dpi=180)
        plt.close(fig)

    success = (
        summary.groupby(["family", "algorithm"], as_index=False)
        .agg(success_rate=("success", "mean"))
        .pivot(index="family", columns="algorithm", values="success_rate")
        .fillna(0.0)
    )
    success = success[[col for col in order if col in success.columns]]
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(success.to_numpy(), vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(success.columns)))
    ax.set_xticklabels(success.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(success.index)))
    ax.set_yticklabels(success.index)
    ax.set_title("Success rate by problem family")
    for i in range(success.shape[0]):
        for j in range(success.shape[1]):
            ax.text(j, i, f"{success.iloc[i, j]:.2f}", ha="center", va="center", color="white" if success.iloc[i, j] < 0.55 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "success_rate_heatmap.png", dpi=180)
    plt.close(fig)


def write_report(summary: pd.DataFrame, output_dir: Path) -> None:
    algorithm_summary = pd.read_csv(output_dir / "algorithm_summary.csv")
    family_summary = pd.read_csv(output_dir / "family_summary.csv")
    scalability_summary = pd.read_csv(output_dir / "scalability_summary.csv")
    best = algorithm_summary.iloc[0]["algorithm"]
    report = [
        "# Quasi-Newton Benchmark Experiments",
        "",
        "This suite evaluates dense BFGS and limited-memory BFGS against strong first-order baselines on smooth nonconvex functions,",
        "generalized Rosenbrock dimension scaling, and condition-controlled convex quadratics.",
        "",
        "Success requires final optimality gap <= `1e-6` and gradient norm <= `1e-4`.",
        "Dense BFGS is intentionally omitted for 300D quadratics because its inverse-Hessian state is O(d^2); L-BFGS covers that high-dimensional slice.",
        "Rastrigin and Styblinski-Tang use global optima as targets, so convergence to non-global stationary points is counted as failure.",
        "",
        "## Aggregate Results",
        "",
        algorithm_summary.to_markdown(index=False, floatfmt=".3e"),
        "",
        f"Best aggregate solver by success and median gap: `{best}`.",
        "",
        "## Problem Family Results",
        "",
        family_summary.to_markdown(index=False, floatfmt=".3e"),
        "",
        "## Scalability Slice",
        "",
        scalability_summary.head(60).to_markdown(index=False, floatfmt=".3e"),
        "",
        "## Artifacts",
        "",
        "- `qn_benchmark_summary.csv`: one row per optimizer/problem/seed.",
        "- `qn_benchmark_traces.csv`: sampled convergence traces.",
        "- `algorithm_summary.csv`, `family_summary.csv`, `scalability_summary.csv`: aggregate tables.",
        "- `qn_algorithm_boxplots.png`, `rosenbrock_convergence.png`, `rosenbrock_scalability.png`, `quadratic_conditioning.png`, `success_rate_heatmap.png`: figures for the paper.",
    ]
    (output_dir / "QUASI_NEWTON_REPORT.md").write_text("\n".join(report) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run quasi-Newton benchmark experiments.")
    parser.add_argument("--output-dir", default="results/quasi_newton_benchmarks")
    parser.add_argument("--profile", choices=["smoke", "full"], default="full")
    return parser.parse_args()


if __name__ == "__main__":
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    run_suite(parse_args())
