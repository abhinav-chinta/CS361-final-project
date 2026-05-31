from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from FO_methods.optim import (
    AdagradOptions,
    AdamOptions,
    GDOptions,
    RMSPropOptions,
    SGDOptions,
    SGDMomentumOptions,
    adagrad,
    adam,
    gd,
    rmsprop,
    sgd,
    sgd_momentum,
)
from QN_methods.src.objectives import (
    beale_loss,
    beale_loss_and_grad,
    himmelblau_loss,
    himmelblau_loss_and_grad,
    powell_loss,
    powell_loss_and_grad,
    rastrigin_loss,
    rastrigin_loss_and_grad,
    rosenbrock_loss,
    rosenbrock_loss_and_grad,
    styblinski_tang_loss,
    styblinski_tang_loss_and_grad,
)


@dataclass(frozen=True)
class ObjectiveSpec:
    name: str
    dim: int
    theta0: tuple[float, ...]
    minima: tuple[tuple[float, ...], ...]
    loss_fn: Callable[[torch.Tensor], torch.Tensor]
    loss_grad_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
    plot_kind: str
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    lr_defaults: dict[str, float] | None = None


OBJECTIVES: dict[str, ObjectiveSpec] = {
    "rosenbrock": ObjectiveSpec(
        name="Rosenbrock",
        dim=2,
        theta0=(-1.2, 1.0),
        minima=((1.0, 1.0),),
        loss_fn=rosenbrock_loss,
        loss_grad_fn=rosenbrock_loss_and_grad,
        plot_kind="contour",
        xlim=(-2.0, 2.0),
        ylim=(-1.0, 3.0),
        lr_defaults={
            "gd_lr": 1e-3,
            "sgd_lr": 1e-3,
            "momentum_lr": 1e-3,
            "adagrad_lr": 0.4,
            "rmsprop_lr": 2e-3,
            "adam_lr": 5e-2,
        },
    ),
    "beale": ObjectiveSpec(
        name="Beale",
        dim=2,
        theta0=(-3.0, 4.0),
        minima=((3.0, 0.5),),
        loss_fn=beale_loss,
        loss_grad_fn=beale_loss_and_grad,
        plot_kind="contour",
        xlim=(-4.5, 4.5),
        ylim=(-4.5, 4.5),
        lr_defaults={
            "gd_lr": 1e-5,
            "sgd_lr": 1e-5,
            "momentum_lr": 5e-6,
            "adagrad_lr": 5e-2,
            "rmsprop_lr": 1e-4,
            "adam_lr": 1e-3,
        },
    ),
    "himmelblau": ObjectiveSpec(
        name="Himmelblau",
        dim=2,
        theta0=(-4.0, 0.0),
        minima=(
            (3.0, 2.0),
            (-2.805118, 3.131312),
            (-3.77931, -3.283186),
            (3.584428, -1.848126),
        ),
        loss_fn=himmelblau_loss,
        loss_grad_fn=himmelblau_loss_and_grad,
        plot_kind="contour",
        xlim=(-6.0, 6.0),
        ylim=(-6.0, 6.0),
        lr_defaults={
            "gd_lr": 1e-3,
            "sgd_lr": 1e-3,
            "momentum_lr": 1e-3,
            "adagrad_lr": 2e-1,
            "rmsprop_lr": 1e-3,
            "adam_lr": 1e-2,
        },
    ),
    "rastrigin": ObjectiveSpec(
        name="Rastrigin",
        dim=2,
        theta0=(3.5, -4.0),
        minima=((0.0, 0.0),),
        loss_fn=rastrigin_loss,
        loss_grad_fn=rastrigin_loss_and_grad,
        plot_kind="contour",
        xlim=(-5.5, 5.5),
        ylim=(-5.5, 5.5),
        lr_defaults={
            "gd_lr": 1e-3,
            "sgd_lr": 1e-3,
            "momentum_lr": 1e-3,
            "adagrad_lr": 1e-1,
            "rmsprop_lr": 1e-3,
            "adam_lr": 1e-2,
        },
    ),
    "styblinski_tang": ObjectiveSpec(
        name="Styblinski-Tang",
        dim=2,
        theta0=(-4.0, 4.0),
        minima=((-2.903534, -2.903534),),
        loss_fn=styblinski_tang_loss,
        loss_grad_fn=styblinski_tang_loss_and_grad,
        plot_kind="contour",
        xlim=(-5.5, 5.5),
        ylim=(-5.5, 5.5),
        lr_defaults={
            "gd_lr": 1e-3,
            "sgd_lr": 1e-3,
            "momentum_lr": 1e-3,
            "adagrad_lr": 1e-1,
            "rmsprop_lr": 1e-3,
            "adam_lr": 1e-2,
        },
    ),
    "powell": ObjectiveSpec(
        name="Powell",
        dim=4,
        theta0=(3.0, -1.0, 0.0, 1.0),
        minima=((0.0, 0.0, 0.0, 0.0),),
        loss_fn=powell_loss,
        loss_grad_fn=powell_loss_and_grad,
        plot_kind="projection",
        xlim=(-4.0, 4.0),
        ylim=(-4.0, 4.0),
        lr_defaults={
            "gd_lr": 1e-3,
            "sgd_lr": 1e-3,
            "momentum_lr": 1e-3,
            "adagrad_lr": 4e-1,
            "rmsprop_lr": 2e-3,
            "adam_lr": 5e-2,
        },
    ),
}


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def bytes_per_scalar(precision: str) -> int:
    return {"fp16": 2, "fp32": 4, "fp64": 8}[precision]


def create_experiment_dir(root: Path, name: str) -> tuple[int, Path]:
    root.mkdir(parents=True, exist_ok=True)
    prefix_pattern = re.compile(r"^(\d{3})_")
    existing_numbers: list[int] = []
    for child in root.iterdir():
        if child.is_dir():
            match = prefix_pattern.match(child.name)
            if match is not None:
                existing_numbers.append(int(match.group(1)))

    experiment_number = 1 if not existing_numbers else max(existing_numbers) + 1
    experiment_dir = root / f"{experiment_number:03d}_{slugify(name)}"
    experiment_dir.mkdir(parents=True, exist_ok=False)
    return experiment_number, experiment_dir


def estimate_memory_bytes(num_params: int, optimizer_state_vectors: int, precision: str) -> dict:
    scalar_bytes = bytes_per_scalar(precision)
    parameter_bytes = num_params * scalar_bytes
    gradient_bytes = num_params * scalar_bytes
    state_bytes = optimizer_state_vectors * num_params * scalar_bytes
    total_bytes = parameter_bytes + gradient_bytes + state_bytes
    return {
        "parameter_bytes": parameter_bytes,
        "gradient_bytes": gradient_bytes,
        "state_bytes": state_bytes,
        "total_bytes": total_bytes,
    }


def format_bytes(num_bytes: float) -> str:
    if num_bytes < 1024:
        return f"{num_bytes:.0f} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.2f} KiB"
    return f"{num_bytes / (1024**2):.2f} MiB"


def nearest_minimum_distance(point: tuple[float, ...], minima: tuple[tuple[float, ...], ...]) -> float:
    return min(math.dist(point, minimum) for minimum in minima)


def evaluate_grid(spec: ObjectiveSpec, x_values, y_values):
    import numpy as np

    Z = np.zeros_like(x_values)
    for index in np.ndindex(x_values.shape):
        theta_values = [float(x_values[index]), float(y_values[index])]
        if spec.dim > 2:
            theta_values.extend([0.0] * (spec.dim - 2))
        theta = torch.tensor(theta_values, dtype=torch.float64)
        Z[index] = float(spec.loss_fn(theta).item())
    return Z


def run_method(
    name: str,
    optimizer_fn,
    options,
    theta0: torch.Tensor,
    spec: ObjectiveSpec,
    *,
    optimizer_state_vectors: int,
    memory_precision: str,
    profile_flops: bool,
) -> dict:
    path: list[tuple[float, ...]] = [tuple(float(value.item()) for value in theta0)]
    flops_per_iter: list[float] = []

    def loss_grad_fn(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return spec.loss_grad_fn(t)

    def on_step(
        _k: int,
        theta: torch.Tensor,
        _loss: torch.Tensor,
        _grad: torch.Tensor,
        step_flops: float | None,
    ) -> None:
        path.append(tuple(float(value.item()) for value in theta))
        flops_per_iter.append(float("nan") if step_flops is None else float(step_flops))

    result = optimizer_fn(
        theta0,
        loss_grad_fn=loss_grad_fn,
        options=options,
        on_step=on_step,
        profile_flops=profile_flops,
    )

    distances_to_min = [nearest_minimum_distance(point, spec.minima) for point in path]
    memory = estimate_memory_bytes(
        num_params=int(theta0.numel()),
        optimizer_state_vectors=optimizer_state_vectors,
        precision=memory_precision,
    )

    return {
        "name": name,
        "result": result,
        "path": path,
        "distance_to_min": distances_to_min,
        "flops_per_iter": flops_per_iter,
        "memory": memory,
    }


def make_landscape_plot(spec: ObjectiveSpec, results: list[dict], out_path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    n_panels = len(results)
    n_cols = 3
    n_rows = (n_panels + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
        squeeze=False,
    )

    X = Y = Z = None
    if spec.plot_kind == "contour":
        xg = np.linspace(spec.xlim[0], spec.xlim[1], 300)
        yg = np.linspace(spec.ylim[0], spec.ylim[1], 300)
        X, Y = np.meshgrid(xg, yg)
        Z = evaluate_grid(spec, X, Y)
        positive_values = Z[Z > 0.0]
        if positive_values.size:
            z_min = max(float(np.min(positive_values)), 1e-6)
            z_max = max(float(np.max(positive_values)), z_min * 10.0)
            levels = np.logspace(math.log10(z_min), math.log10(z_max), 20)
        else:
            levels = 20

    for index, run in enumerate(results):
        row = index // n_cols
        col = index % n_cols
        ax = axes[row][col]
        path = run["path"]
        xs = np.array([point[0] for point in path], dtype=float)
        ys = np.array([point[1] for point in path], dtype=float)
        result = run["result"]

        if spec.plot_kind == "contour":
            ax.contour(X, Y, Z, levels=levels)
        else:
            ax.axhline(0.0, color="0.75", linewidth=1.0)
            ax.axvline(0.0, color="0.75", linewidth=1.0)

        ax.plot(xs, ys, "-o", linewidth=1.5, markersize=2.5, color="tab:red")
        ax.scatter([xs[0]], [ys[0]], color="tab:orange", s=35, label="start")
        ax.scatter([xs[-1]], [ys[-1]], color="tab:green", s=35, label="end")
        ax.set_xlim(spec.xlim)
        ax.set_ylim(spec.ylim)
        ax.set_title(
            f"{run['name']}\n"
            f"iters={result.n_iter}, loss={result.loss:.2e}, "
            f"||g||={result.grad_norm:.2e}"
        )
        ax.set_xlabel("x0")
        ax.set_ylabel("x1")
        ax.legend(fontsize=8)

    for index in range(n_panels, n_rows * n_cols):
        axes[index // n_cols][index % n_cols].axis("off")

    fig.suptitle(
        f"{spec.name}: {'Contour Paths' if spec.plot_kind == 'contour' else 'Projected Trajectories'}",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_distance_plot(spec: ObjectiveSpec, results: list[dict], out_path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    plt.figure(figsize=(9, 6))
    for run in results:
        steps = np.arange(len(run["distance_to_min"]))
        plt.plot(steps, run["distance_to_min"], linewidth=2, label=run["name"])

    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Distance to nearest known minimizer")
    plt.title(f"{spec.name}: Convergence Speed")
    plt.grid(True, which="both", alpha=0.3, ls="--")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


def make_flops_plot(spec: ObjectiveSpec, results: list[dict], out_path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    plt.figure(figsize=(9, 6))
    any_profiled = False

    for run in results:
        flops = np.asarray(run["flops_per_iter"], dtype=float)
        if flops.size == 0 or np.all(np.isnan(flops)):
            continue
        any_profiled = True
        iterations = np.arange(1, flops.size + 1)
        plt.plot(iterations, flops, linewidth=2, label=run["name"])

    if any_profiled:
        plt.xlabel("Iteration")
        plt.ylabel("Estimated FLOPs per iteration")
        plt.title(f"{spec.name}: Per-Iteration FLOP Profile")
        plt.grid(True, alpha=0.3, ls="--")
        plt.legend()
    else:
        plt.text(0.5, 0.5, "FLOP profiling unavailable", ha="center", va="center")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


def make_memory_plot(spec: ObjectiveSpec, results: list[dict], out_path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [run["name"] for run in results]
    parameter_bytes = np.array([run["memory"]["parameter_bytes"] for run in results], dtype=float)
    gradient_bytes = np.array([run["memory"]["gradient_bytes"] for run in results], dtype=float)
    state_bytes = np.array([run["memory"]["state_bytes"] for run in results], dtype=float)
    positions = np.arange(len(results))

    plt.figure(figsize=(10, 6))
    plt.bar(positions, parameter_bytes, label="parameters")
    plt.bar(positions, gradient_bytes, bottom=parameter_bytes, label="gradients")
    plt.bar(
        positions,
        state_bytes,
        bottom=parameter_bytes + gradient_bytes,
        label="optimizer state",
    )
    plt.xticks(positions, labels, rotation=20, ha="right")
    plt.ylabel("Estimated bytes")
    plt.title(f"{spec.name}: Estimated Persistent Memory Footprint")
    plt.grid(True, axis="y", alpha=0.3, ls="--")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


def write_summary(
    spec: ObjectiveSpec,
    results: list[dict],
    out_path: Path,
    *,
    experiment_number: int,
    runtime_dtype: str,
    memory_precision: str,
    profile_flops: bool,
    max_iter: int,
    grad_tol: float,
) -> None:
    best_run = min(results, key=lambda run: run["result"].loss)
    theta0_str = ", ".join(f"{value:.6f}" for value in spec.theta0)
    minima_str = "; ".join(
        "[" + ", ".join(f"{value:.6f}" for value in minimum) + "]"
        for minimum in spec.minima
    )

    lines = [
        f"# Experiment {experiment_number:03d}: {spec.name} First-Order Comparison",
        "",
        "## Setup",
        "",
        f"- Objective: `{spec.name}`",
        f"- Dimension: `{spec.dim}`",
        f"- Start point: `[{theta0_str}]`",
        f"- Known minimizer(s): `{minima_str}`",
        f"- Runtime tensor dtype: `{runtime_dtype}`",
        f"- Memory estimate precision assumption: `{memory_precision}`",
        f"- Max iterations: `{max_iter}`",
        f"- Gradient tolerance: `{grad_tol}`",
        f"- FLOP profiling enabled: `{profile_flops}`",
        "",
        "## Artifacts",
        "",
        f"- `landscape.png`: {'contour paths' if spec.plot_kind == 'contour' else 'projected trajectories'}",
        "- `distance_to_min.png`: convergence speed by distance to nearest known minimizer",
        "- `flops_per_iteration.png`: estimated FLOPs per step",
        "- `memory_estimate.png`: estimated persistent memory footprint",
        "",
        "## Results",
        "",
        "| Method | Iters | Final Loss | Grad Norm | Final Dist to Min | Total Memory | Optimizer State |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for run in results:
        result = run["result"]
        memory = run["memory"]
        lines.append(
            f"| {run['name']} | {result.n_iter} | {result.loss:.3e} | "
            f"{result.grad_norm:.3e} | {run['distance_to_min'][-1]:.3e} | "
            f"{format_bytes(memory['total_bytes'])} | {format_bytes(memory['state_bytes'])} |"
        )

    notes = [
        "",
        "## Notes",
        "",
        f"- Lowest final loss in this run: `{best_run['name']}`.",
        "- Memory estimates count parameters, gradients, and persistent optimizer state vectors only.",
        "- FLOP counts come from PyTorch profiler when available and should be treated as comparative rather than exact hardware counts.",
    ]
    if spec.dim > 2:
        notes.append(
            "- The landscape plot is a projection onto the first two coordinates because this objective is higher-dimensional."
        )
    if spec.name in {"Rosenbrock", "Powell"}:
        notes.append(
            "- `GD` and `Mini-batch SGD` are identical here because the objective is deterministic and no stochastic batching/noise is injected."
        )
    lines.extend(notes)

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_path}")


def build_runs(spec: ObjectiveSpec, args, profile_flops: bool) -> list[dict]:
    dtype = getattr(torch, args.dtype)
    theta0 = torch.tensor(spec.theta0, dtype=dtype)
    lr_defaults = spec.lr_defaults or {}
    gd_lr = args.gd_lr if args.gd_lr is not None else lr_defaults["gd_lr"]
    sgd_lr = args.sgd_lr if args.sgd_lr is not None else lr_defaults["sgd_lr"]
    momentum_lr = (
        args.momentum_lr if args.momentum_lr is not None else lr_defaults["momentum_lr"]
    )
    adagrad_lr = (
        args.adagrad_lr if args.adagrad_lr is not None else lr_defaults["adagrad_lr"]
    )
    rmsprop_lr = (
        args.rmsprop_lr if args.rmsprop_lr is not None else lr_defaults["rmsprop_lr"]
    )
    adam_lr = args.adam_lr if args.adam_lr is not None else lr_defaults["adam_lr"]

    return [
        run_method(
            "GD",
            gd,
            GDOptions(max_iter=args.max_iter, grad_tol=args.grad_tol, lr=gd_lr),
            theta0,
            spec,
            optimizer_state_vectors=0,
            memory_precision=args.memory_precision,
            profile_flops=profile_flops,
        ),
        run_method(
            "Mini-batch SGD",
            sgd,
            SGDOptions(max_iter=args.max_iter, grad_tol=args.grad_tol, lr=sgd_lr),
            theta0,
            spec,
            optimizer_state_vectors=0,
            memory_precision=args.memory_precision,
            profile_flops=profile_flops,
        ),
        run_method(
            "SGD + Momentum",
            sgd_momentum,
            SGDMomentumOptions(
                max_iter=args.max_iter,
                grad_tol=args.grad_tol,
                lr=momentum_lr,
                momentum=args.momentum_beta,
            ),
            theta0,
            spec,
            optimizer_state_vectors=1,
            memory_precision=args.memory_precision,
            profile_flops=profile_flops,
        ),
        run_method(
            "Adagrad",
            adagrad,
            AdagradOptions(max_iter=args.max_iter, grad_tol=args.grad_tol, lr=adagrad_lr),
            theta0,
            spec,
            optimizer_state_vectors=1,
            memory_precision=args.memory_precision,
            profile_flops=profile_flops,
        ),
        run_method(
            "RMSProp",
            rmsprop,
            RMSPropOptions(
                max_iter=args.max_iter,
                grad_tol=args.grad_tol,
                lr=rmsprop_lr,
                beta=args.rmsprop_beta,
            ),
            theta0,
            spec,
            optimizer_state_vectors=1,
            memory_precision=args.memory_precision,
            profile_flops=profile_flops,
        ),
        run_method(
            "Adam",
            adam,
            AdamOptions(max_iter=args.max_iter, grad_tol=args.grad_tol, lr=adam_lr),
            theta0,
            spec,
            optimizer_state_vectors=2,
            memory_precision=args.memory_precision,
            profile_flops=profile_flops,
        ),
    ]


def run_single_experiment(spec: ObjectiveSpec, args, profile_flops: bool) -> Path:
    experiment_name = f"{args.name}_{slugify(spec.name)}"
    experiment_number, experiment_dir = create_experiment_dir(
        root=(PROJECT_ROOT / args.experiments_root).resolve(),
        name=experiment_name,
    )
    results = build_runs(spec, args, profile_flops)

    print(f"Experiment directory: {experiment_dir}")
    print(f"First-order results on {spec.name}")
    for run in results:
        result = run["result"]
        theta_str = ", ".join(f"{value:.6e}" for value in result.theta.tolist())
        print(f"\n{run['name']}")
        print(f"  iters:        {result.n_iter}")
        print(f"  loss:         {result.loss:.6e}")
        print(f"  grad_norm:    {result.grad_norm:.6e}")
        print(f"  theta*:       [{theta_str}]")
        print(f"  loss evals:   {result.n_loss_eval}")
        print(f"  grad evals:   {result.n_grad_eval}")
        print(f"  wall time(s): {result.wall_time_s:.3f}")
        print(f"  memory:       {format_bytes(run['memory']['total_bytes'])}")

    make_landscape_plot(spec, results, out_path=experiment_dir / "landscape.png")
    make_distance_plot(spec, results, out_path=experiment_dir / "distance_to_min.png")
    make_flops_plot(spec, results, out_path=experiment_dir / "flops_per_iteration.png")
    make_memory_plot(spec, results, out_path=experiment_dir / "memory_estimate.png")
    write_summary(
        spec,
        results,
        out_path=experiment_dir / "README.md",
        experiment_number=experiment_number,
        runtime_dtype=args.dtype,
        memory_precision=args.memory_precision,
        profile_flops=profile_flops,
        max_iter=args.max_iter,
        grad_tol=args.grad_tol,
    )
    return experiment_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run first-order optimizer experiments on benchmark objectives."
    )
    parser.add_argument(
        "--objective",
        type=str,
        default="all",
        choices=["all", *OBJECTIVES.keys()],
    )
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--grad-tol", type=float, default=1e-8)
    parser.add_argument("--dtype", type=str, default="float64")
    parser.add_argument(
        "--memory-precision",
        type=str,
        default="fp32",
        choices=["fp16", "fp32", "fp64"],
    )
    parser.add_argument("--experiments-root", type=str, default="FO_methods/experiments")
    parser.add_argument("--name", type=str, default="first_order_benchmark")
    parser.add_argument("--gd-lr", type=float, default=None)
    parser.add_argument("--sgd-lr", type=float, default=None)
    parser.add_argument("--momentum-lr", type=float, default=None)
    parser.add_argument("--momentum-beta", type=float, default=0.9)
    parser.add_argument("--adagrad-lr", type=float, default=None)
    parser.add_argument("--rmsprop-lr", type=float, default=None)
    parser.add_argument("--rmsprop-beta", type=float, default=0.9)
    parser.add_argument("--adam-lr", type=float, default=None)
    parser.add_argument("--no-profile-flops", action="store_true")
    args = parser.parse_args()

    profile_flops = not args.no_profile_flops
    selected_specs = (
        list(OBJECTIVES.values())
        if args.objective == "all"
        else [OBJECTIVES[args.objective]]
    )

    created_dirs: list[Path] = []
    for spec in selected_specs:
        created_dirs.append(run_single_experiment(spec, args, profile_flops))

    print("\nCreated experiment directories:")
    for path in created_dirs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
