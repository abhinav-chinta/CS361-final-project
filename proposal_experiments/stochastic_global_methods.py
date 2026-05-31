from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution


Array = np.ndarray


@dataclass(frozen=True)
class ObjectiveSpec:
    name: str
    family: str
    dimension: int
    bounds: tuple[float, float]
    target: float
    step_size: float
    noise_scale: float
    fn: Callable[[Array], float]
    grad: Callable[[Array], Array]


@dataclass(frozen=True)
class RunResult:
    objective: str
    family: str
    algorithm: str
    dimension: int
    seed: int
    final_value: float
    best_value: float
    target: float
    final_gap: float
    best_gap: float
    function_evals: int
    gradient_evals: int
    wall_time_s: float
    success: bool


def sphere(x: Array) -> float:
    return float(np.dot(x, x))


def sphere_grad(x: Array) -> Array:
    return 2.0 * x


def rastrigin(x: Array) -> float:
    return float(10.0 * x.size + np.sum(x * x - 10.0 * np.cos(2.0 * math.pi * x)))


def rastrigin_grad(x: Array) -> Array:
    return 2.0 * x + 20.0 * math.pi * np.sin(2.0 * math.pi * x)


def ackley(x: Array) -> float:
    n = x.size
    sq = np.sum(x * x)
    cos = np.sum(np.cos(2.0 * math.pi * x))
    return float(-20.0 * np.exp(-0.2 * np.sqrt(sq / n)) - np.exp(cos / n) + 20.0 + math.e)


def ackley_grad(x: Array) -> Array:
    n = x.size
    sq = np.sum(x * x)
    sqrt_term = np.sqrt(sq / n)
    if sqrt_term < 1e-12:
        first = np.zeros_like(x)
    else:
        first = 4.0 * x * np.exp(-0.2 * sqrt_term) / (n * sqrt_term)
    second = (2.0 * math.pi / n) * np.exp(np.sum(np.cos(2.0 * math.pi * x)) / n) * np.sin(2.0 * math.pi * x)
    return first + second


def rosenbrock(x: Array) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def rosenbrock_grad(x: Array) -> Array:
    grad = np.zeros_like(x)
    grad[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
    grad[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
    return grad


def styblinski_tang(x: Array) -> float:
    return float(0.5 * np.sum(x**4 - 16.0 * x * x + 5.0 * x))


def styblinski_tang_grad(x: Array) -> Array:
    return 2.0 * x**3 - 16.0 * x + 2.5


def himmelblau(x: Array) -> float:
    a = x[0] * x[0] + x[1] - 11.0
    b = x[0] + x[1] * x[1] - 7.0
    return float(a * a + b * b)


def himmelblau_grad(x: Array) -> Array:
    a = x[0] * x[0] + x[1] - 11.0
    b = x[0] + x[1] * x[1] - 7.0
    return np.array([4.0 * x[0] * a + 2.0 * b, 2.0 * a + 4.0 * x[1] * b], dtype=float)


def clip_to_bounds(x: Array, bounds: tuple[float, float]) -> Array:
    return np.clip(x, bounds[0], bounds[1])


def initial_point(rng: np.random.Generator, spec: ObjectiveSpec) -> Array:
    lo, hi = spec.bounds
    return rng.uniform(lo, hi, size=spec.dimension)


def record_trace(
    trace: list[dict[str, float | int | str]],
    spec: ObjectiveSpec,
    algorithm: str,
    seed: int,
    evals: int,
    best: float,
    current: float,
) -> None:
    trace.append(
        {
            "objective": spec.name,
            "family": spec.family,
            "algorithm": algorithm,
            "dimension": spec.dimension,
            "seed": seed,
            "function_evals": evals,
            "best_value": best,
            "current_value": current,
            "best_gap": max(0.0, best - spec.target),
        }
    )


def run_random_search(spec: ObjectiveSpec, seed: int, budget: int) -> tuple[RunResult, list[dict[str, float | int | str]]]:
    rng = np.random.default_rng(seed)
    lo, hi = spec.bounds
    best = float("inf")
    current = float("inf")
    trace: list[dict[str, float | int | str]] = []
    t0 = time.perf_counter()
    stride = max(1, budget // 200)
    for eval_idx in range(1, budget + 1):
        x = rng.uniform(lo, hi, size=spec.dimension)
        current = spec.fn(x)
        if current < best:
            best = current
        if eval_idx == 1 or eval_idx % stride == 0 or eval_idx == budget:
            record_trace(trace, spec, "random_search", seed, eval_idx, best, current)
    return make_result(spec, "random_search", seed, current, best, budget, 0, time.perf_counter() - t0), trace


def run_gradient_descent(spec: ObjectiveSpec, seed: int, budget: int) -> tuple[RunResult, list[dict[str, float | int | str]]]:
    rng = np.random.default_rng(seed)
    x = initial_point(rng, spec)
    current = spec.fn(x)
    best = current
    trace: list[dict[str, float | int | str]] = []
    t0 = time.perf_counter()
    grad_evals = 0
    stride = max(1, budget // 200)
    for eval_idx in range(1, budget + 1):
        grad = spec.grad(x)
        grad_evals += 1
        grad_norm = np.linalg.norm(grad)
        clipped = grad / max(1.0, grad_norm / 100.0)
        x = clip_to_bounds(x - spec.step_size * clipped, spec.bounds)
        current = spec.fn(x)
        if current < best:
            best = current
        if eval_idx == 1 or eval_idx % stride == 0 or eval_idx == budget:
            record_trace(trace, spec, "gradient_descent", seed, eval_idx, best, current)
    return make_result(spec, "gradient_descent", seed, current, best, budget, grad_evals, time.perf_counter() - t0), trace


def run_noisy_gradient(spec: ObjectiveSpec, seed: int, budget: int) -> tuple[RunResult, list[dict[str, float | int | str]]]:
    rng = np.random.default_rng(seed)
    x = initial_point(rng, spec)
    current = spec.fn(x)
    best = current
    trace: list[dict[str, float | int | str]] = []
    t0 = time.perf_counter()
    grad_evals = 0
    stride = max(1, budget // 200)
    for eval_idx in range(1, budget + 1):
        frac = eval_idx / budget
        temperature = (1.0 - frac) ** 1.5
        grad = spec.grad(x)
        grad_evals += 1
        grad_norm = np.linalg.norm(grad)
        clipped = grad / max(1.0, grad_norm / 100.0)
        noise = rng.normal(0.0, spec.noise_scale * temperature, size=spec.dimension)
        x = clip_to_bounds(x - spec.step_size * clipped + noise, spec.bounds)
        current = spec.fn(x)
        if current < best:
            best = current
        if eval_idx == 1 or eval_idx % stride == 0 or eval_idx == budget:
            record_trace(trace, spec, "noisy_gradient", seed, eval_idx, best, current)
    return make_result(spec, "noisy_gradient", seed, current, best, budget, grad_evals, time.perf_counter() - t0), trace


def run_simulated_annealing(spec: ObjectiveSpec, seed: int, budget: int) -> tuple[RunResult, list[dict[str, float | int | str]]]:
    rng = np.random.default_rng(seed)
    x = initial_point(rng, spec)
    current = spec.fn(x)
    best = current
    best_x = x.copy()
    trace: list[dict[str, float | int | str]] = []
    t0 = time.perf_counter()
    lo, hi = spec.bounds
    span = hi - lo
    t_initial = max(1.0, abs(current - spec.target) / max(1.0, spec.dimension))
    t_final = 1e-3
    stride = max(1, budget // 200)
    for eval_idx in range(1, budget + 1):
        frac = eval_idx / budget
        temperature = t_initial * (t_final / t_initial) ** frac
        proposal_scale = 0.25 * span * max(0.05, math.sqrt(temperature / t_initial))
        candidate = clip_to_bounds(x + rng.normal(0.0, proposal_scale, size=spec.dimension), spec.bounds)
        candidate_value = spec.fn(candidate)
        delta = candidate_value - current
        if delta <= 0.0 or rng.random() < math.exp(-delta / max(temperature, 1e-12)):
            x = candidate
            current = candidate_value
        if candidate_value < best:
            best = candidate_value
            best_x = candidate.copy()
        if eval_idx == 1 or eval_idx % stride == 0 or eval_idx == budget:
            record_trace(trace, spec, "simulated_annealing", seed, eval_idx, best, current)
    del best_x
    return make_result(spec, "simulated_annealing", seed, current, best, budget, 0, time.perf_counter() - t0), trace


def run_differential_evolution(spec: ObjectiveSpec, seed: int, budget: int) -> tuple[RunResult, list[dict[str, float | int | str]]]:
    t0 = time.perf_counter()
    eval_count = 0
    best = float("inf")
    current = float("inf")
    trace: list[dict[str, float | int | str]] = []
    stride = max(1, budget // 200)

    def wrapped(x: Array) -> float:
        nonlocal eval_count, best, current
        eval_count += 1
        current = spec.fn(np.asarray(x, dtype=float))
        if current < best:
            best = current
        if eval_count == 1 or eval_count % stride == 0:
            record_trace(trace, spec, "differential_evolution", seed, min(eval_count, budget), best, current)
        return current

    popsize = 5
    maxiter = max(1, budget // max(1, popsize * spec.dimension) - 1)
    result = differential_evolution(
        wrapped,
        bounds=[spec.bounds] * spec.dimension,
        seed=seed,
        maxiter=maxiter,
        popsize=popsize,
        polish=False,
        updating="immediate",
        workers=1,
        tol=0.0,
        atol=0.0,
    )
    best = min(best, float(result.fun))
    current = float(result.fun)
    record_trace(trace, spec, "differential_evolution", seed, eval_count, best, current)
    return make_result(spec, "differential_evolution", seed, current, best, eval_count, 0, time.perf_counter() - t0), trace


def make_result(
    spec: ObjectiveSpec,
    algorithm: str,
    seed: int,
    current: float,
    best: float,
    function_evals: int,
    gradient_evals: int,
    wall_time_s: float,
) -> RunResult:
    best_gap = max(0.0, best - spec.target)
    final_gap = max(0.0, current - spec.target)
    tolerance = 1e-3 if spec.dimension <= 10 else 5e-2
    return RunResult(
        objective=spec.name,
        family=spec.family,
        algorithm=algorithm,
        dimension=spec.dimension,
        seed=seed,
        final_value=current,
        best_value=best,
        target=spec.target,
        final_gap=final_gap,
        best_gap=best_gap,
        function_evals=function_evals,
        gradient_evals=gradient_evals,
        wall_time_s=wall_time_s,
        success=best_gap <= tolerance,
    )


RUNNERS = {
    "random_search": run_random_search,
    "gradient_descent": run_gradient_descent,
    "noisy_gradient": run_noisy_gradient,
    "simulated_annealing": run_simulated_annealing,
    "differential_evolution": run_differential_evolution,
}


def build_objectives(profile: str) -> list[ObjectiveSpec]:
    if profile == "smoke":
        dims = {"rastrigin": [2], "ackley": [5], "other": []}
    else:
        dims = {"rastrigin": [2, 10, 20], "ackley": [10, 20], "other": [10]}

    objectives: list[ObjectiveSpec] = [
        ObjectiveSpec("himmelblau_d2", "himmelblau", 2, (-5.0, 5.0), 0.0, 0.005, 0.15, himmelblau, himmelblau_grad),
        ObjectiveSpec("sphere_d20", "sphere", 20, (-5.0, 5.0), 0.0, 0.03, 0.08, sphere, sphere_grad),
    ]
    for dim in dims["rastrigin"]:
        objectives.append(ObjectiveSpec(f"rastrigin_d{dim}", "rastrigin", dim, (-5.12, 5.12), 0.0, 0.004, 0.20, rastrigin, rastrigin_grad))
    for dim in dims["ackley"]:
        objectives.append(ObjectiveSpec(f"ackley_d{dim}", "ackley", dim, (-32.768, 32.768), 0.0, 0.03, 0.45, ackley, ackley_grad))
    for dim in dims["other"]:
        objectives.append(ObjectiveSpec(f"rosenbrock_d{dim}", "rosenbrock", dim, (-3.0, 3.0), 0.0, 0.001, 0.05, rosenbrock, rosenbrock_grad))
        objectives.append(
            ObjectiveSpec(
                f"styblinski_tang_d{dim}",
                "styblinski_tang",
                dim,
                (-5.0, 5.0),
                -39.16616570377142 * dim,
                0.005,
                0.12,
                styblinski_tang,
                styblinski_tang_grad,
            )
        )
    return objectives


def run_suite(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    objectives = build_objectives(args.profile)
    seeds = range(3) if args.profile == "smoke" else range(12)
    budget = args.budget if args.budget is not None else (800 if args.profile == "smoke" else 2500)
    results: list[RunResult] = []
    traces: list[dict[str, float | int | str]] = []
    total = len(objectives) * len(list(seeds)) * len(RUNNERS)
    counter = 0
    for spec in objectives:
        for seed in seeds:
            for algorithm, runner in RUNNERS.items():
                counter += 1
                print(f"[{counter:03d}/{total:03d}] {spec.name} seed={seed} :: {algorithm}", flush=True)
                result, trace = runner(spec, seed, budget)
                results.append(result)
                traces.extend(trace)

    summary = pd.DataFrame([result.__dict__ for result in results])
    trace_df = pd.DataFrame(traces)
    summary.to_csv(output_dir / "stochastic_global_summary.csv", index=False)
    trace_df.to_csv(output_dir / "stochastic_global_traces.csv", index=False)
    write_tables(summary, output_dir)
    plot_outputs(summary, trace_df, output_dir)
    write_report(summary, output_dir, budget)
    print(f"Wrote stochastic/global optimization artifacts to {output_dir}")


def write_tables(summary: pd.DataFrame, output_dir: Path) -> None:
    algorithm_summary = (
        summary.groupby("algorithm", as_index=False)
        .agg(
            runs=("objective", "count"),
            success_rate=("success", "mean"),
            median_best_gap=("best_gap", "median"),
            p90_best_gap=("best_gap", lambda x: float(np.quantile(x, 0.9))),
            median_function_evals=("function_evals", "median"),
            median_runtime_s=("wall_time_s", "median"),
        )
        .sort_values(["success_rate", "median_best_gap"], ascending=[False, True])
    )
    family_summary = (
        summary.groupby(["family", "algorithm"], as_index=False)
        .agg(
            runs=("objective", "count"),
            success_rate=("success", "mean"),
            median_best_gap=("best_gap", "median"),
            median_runtime_s=("wall_time_s", "median"),
        )
        .sort_values(["family", "success_rate", "median_best_gap"], ascending=[True, False, True])
    )
    algorithm_summary.to_csv(output_dir / "algorithm_summary.csv", index=False)
    family_summary.to_csv(output_dir / "family_summary.csv", index=False)


def plot_outputs(summary: pd.DataFrame, traces: pd.DataFrame, output_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    order = ["differential_evolution", "simulated_annealing", "noisy_gradient", "gradient_descent", "random_search"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, metric, title in [
        (axes[0], "best_gap", "Best Optimality Gap"),
        (axes[1], "function_evals", "Function Evaluations"),
        (axes[2], "wall_time_s", "Runtime (s)"),
    ]:
        data = [summary.loc[summary["algorithm"] == alg, metric].to_numpy() for alg in order]
        ax.boxplot(data, tick_labels=order, showfliers=False)
        ax.set_title(title)
        ax.set_yscale("log")
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("Stochastic/global optimization benchmark distribution")
    fig.tight_layout()
    fig.savefig(output_dir / "stochastic_global_boxplots.png", dpi=180)
    plt.close(fig)

    rep = traces[(traces["objective"] == "rastrigin_d10") & (traces["seed"] == 0)]
    if not rep.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        for algorithm in order:
            group = rep[rep["algorithm"] == algorithm].sort_values("function_evals")
            if not group.empty:
                ax.plot(group["function_evals"], np.maximum(group["best_gap"], 1e-12), label=algorithm)
        ax.set_yscale("log")
        ax.set_xlabel("Function evaluations")
        ax.set_ylabel("Best optimality gap")
        ax.set_title("Rastrigin d=10 sample-efficiency")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "rastrigin_convergence.png", dpi=180)
        plt.close(fig)

    success = (
        summary.groupby(["family", "algorithm"], as_index=False)
        .agg(success_rate=("success", "mean"))
        .pivot(index="family", columns="algorithm", values="success_rate")
        .fillna(0.0)
    )
    success = success[[col for col in order if col in success.columns]]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    im = ax.imshow(success.to_numpy(), vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(success.columns)))
    ax.set_xticklabels(success.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(success.index)))
    ax.set_yticklabels(success.index)
    ax.set_title("Global-success rate by objective family")
    for i in range(success.shape[0]):
        for j in range(success.shape[1]):
            ax.text(j, i, f"{success.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if success.iloc[i, j] < 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "stochastic_success_heatmap.png", dpi=180)
    plt.close(fig)

    dimension = summary[summary["family"].isin(["rastrigin", "ackley"])]
    if not dimension.empty:
        agg = (
            dimension.groupby(["family", "dimension", "algorithm"], as_index=False)
            .agg(median_best_gap=("best_gap", "median"))
            .sort_values(["family", "dimension"])
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for ax, family in zip(axes, ["rastrigin", "ackley"]):
            fam = agg[agg["family"] == family]
            for algorithm in order:
                group = fam[fam["algorithm"] == algorithm]
                if not group.empty:
                    ax.plot(group["dimension"], np.maximum(group["median_best_gap"], 1e-12), marker="o", label=algorithm)
            ax.set_yscale("log")
            ax.set_xlabel("Dimension")
            ax.set_ylabel("Median best gap")
            ax.set_title(f"{family.title()} dimension scaling")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "global_dimension_scaling.png", dpi=180)
        plt.close(fig)


def write_report(summary: pd.DataFrame, output_dir: Path, budget: int) -> None:
    algorithm_summary = pd.read_csv(output_dir / "algorithm_summary.csv")
    family_summary = pd.read_csv(output_dir / "family_summary.csv")
    best = algorithm_summary.iloc[0]["algorithm"]
    report = [
        "# Stochastic and Global Optimization Experiments",
        "",
        "This suite covers the proposal's stochastic/global section with noisy gradient descent, simulated annealing,",
        "random search, deterministic gradient descent, and SciPy differential evolution as a strong global baseline.",
        f"Each stochastic run uses a nominal budget of {budget} function evaluations, with 12 seeds in the full profile.",
        "Aggregate success includes convex sanity checks; median-gap and family tables are the better lens for hard multimodal objectives.",
        "",
        "## Aggregate Results",
        "",
        algorithm_summary.to_markdown(index=False, floatfmt=".3e"),
        "",
        f"Best aggregate global-success method: `{best}`.",
        "",
        "## Family Results",
        "",
        family_summary.to_markdown(index=False, floatfmt=".3e"),
        "",
        "## Run Count",
        "",
        f"Total completed runs: {len(summary)}.",
        "",
        "## Artifacts",
        "",
        "- `stochastic_global_summary.csv`: one row per objective/seed/algorithm.",
        "- `stochastic_global_traces.csv`: sampled best-so-far traces.",
        "- `algorithm_summary.csv`, `family_summary.csv`: aggregate tables.",
        "- `stochastic_global_boxplots.png`, `rastrigin_convergence.png`, `stochastic_success_heatmap.png`, `global_dimension_scaling.png`: paper figures.",
    ]
    (output_dir / "STOCHASTIC_GLOBAL_REPORT.md").write_text("\n".join(report) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run stochastic/global optimization benchmark suite.")
    parser.add_argument("--output-dir", default="results/stochastic_global_methods")
    parser.add_argument("--profile", choices=["smoke", "full"], default="full")
    parser.add_argument("--budget", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run_suite(parse_args())
