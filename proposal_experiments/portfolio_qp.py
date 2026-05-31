from __future__ import annotations

import argparse
import io
import json
import math
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize


KEN_FRENCH_48_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "48_Industry_Portfolios_CSV.zip"
)


@dataclass(frozen=True)
class PortfolioProblem:
    name: str
    mu: np.ndarray
    sigma: np.ndarray
    cap: float
    gamma: float
    source: str
    seed: int
    dimension: int
    condition: float | None = None


@dataclass(frozen=True)
class SolverResult:
    scenario: str
    source: str
    algorithm: str
    seed: int
    dimension: int
    condition: float | None
    objective: float
    risk: float
    expected_return: float
    sharpe_proxy: float
    stationarity: float
    budget_violation: float
    lower_violation: float
    upper_violation: float
    wall_time_s: float
    iterations: int
    grad_evals: int
    success: bool


def objective(w: np.ndarray, mu: np.ndarray, sigma: np.ndarray, gamma: float) -> float:
    return float(0.5 * w @ sigma @ w - gamma * mu @ w)


def gradient(w: np.ndarray, mu: np.ndarray, sigma: np.ndarray, gamma: float) -> np.ndarray:
    return sigma @ w - gamma * mu


def project_capped_simplex(v: np.ndarray, cap: float, total: float = 1.0) -> np.ndarray:
    """Euclidean projection onto {w: sum(w)=total, 0<=w<=cap}."""

    n = v.size
    if cap * n + 1e-12 < total:
        raise ValueError(f"infeasible capped simplex: n={n}, cap={cap}, total={total}")

    lo = float(np.min(v - cap))
    hi = float(np.max(v))
    for _ in range(80):
        tau = 0.5 * (lo + hi)
        projected = np.clip(v - tau, 0.0, cap)
        if projected.sum() > total:
            lo = tau
        else:
            hi = tau
    w = np.clip(v - hi, 0.0, cap)
    correction = total - float(w.sum())
    if abs(correction) > 1e-10:
        free = np.where((w > 1e-10) & (w < cap - 1e-10))[0]
        if free.size:
            w[free] += correction / free.size
        else:
            idx = int(np.argmax(cap - w)) if correction > 0 else int(np.argmax(w))
            w[idx] = np.clip(w[idx] + correction, 0.0, cap)
    return w


def portfolio_metrics(
    w: np.ndarray, problem: PortfolioProblem, iterations: int, grad_evals: int, wall_time_s: float, success: bool
) -> dict[str, float | int | str | bool | None]:
    mu = problem.mu
    sigma = problem.sigma
    gamma = problem.gamma
    risk = float(math.sqrt(max(w @ sigma @ w, 0.0)))
    expected_return = float(mu @ w)
    lip = float(np.linalg.eigvalsh(sigma).max())
    step = 1.0 / max(lip, 1e-12)
    projected = project_capped_simplex(w - step * gradient(w, mu, sigma, gamma), problem.cap)
    return {
        "scenario": problem.name,
        "source": problem.source,
        "seed": problem.seed,
        "dimension": problem.dimension,
        "condition": problem.condition,
        "objective": objective(w, mu, sigma, gamma),
        "risk": risk,
        "expected_return": expected_return,
        "sharpe_proxy": expected_return / max(risk, 1e-12),
        "stationarity": float(np.linalg.norm(w - projected)),
        "budget_violation": abs(float(w.sum()) - 1.0),
        "lower_violation": max(0.0, -float(w.min())),
        "upper_violation": max(0.0, float(w.max() - problem.cap)),
        "wall_time_s": wall_time_s,
        "iterations": iterations,
        "grad_evals": grad_evals,
        "success": success,
    }


def parse_ken_french_zip(payload: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        csv_name = next(name for name in zf.namelist() if name.lower().endswith(".csv"))
        text = zf.read(csv_name).decode("latin1")

    lines = text.splitlines()
    header_idx = None
    for idx, line in enumerate(lines):
        cols = [part.strip() for part in line.split(",")]
        if cols and cols[0] == "" and len(cols) >= 20 and any(col for col in cols[1:]):
            header_idx = idx
            break
    if header_idx is None:
        raise ValueError("could not locate Ken French monthly return header")

    names = ["date"] + [col.strip() for col in lines[header_idx].split(",")[1:] if col.strip()]
    rows: list[list[str]] = []
    for line in lines[header_idx + 1 :]:
        cols = [part.strip() for part in line.split(",")]
        if not cols or not cols[0].isdigit() or len(cols[0]) != 6:
            if rows:
                break
            continue
        rows.append(cols[: len(names)])

    if not rows:
        raise ValueError("could not locate Ken French monthly return rows")

    df = pd.DataFrame(rows, columns=names)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m")
    for col in names[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce") / 100.0
    return df.dropna(axis=0).reset_index(drop=True)


def load_ken_french_returns(output_dir: Path) -> tuple[pd.DataFrame, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(KEN_FRENCH_48_URL, headers={"User-Agent": "meta-opt-experiment/1.0"})
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = response.read()
        df = parse_ken_french_zip(payload)
        source = "ken_french_48_industry_monthly"
        metadata = {
            "source": source,
            "url": KEN_FRENCH_48_URL,
            "start_date": str(df["date"].min().date()),
            "end_date": str(df["date"].max().date()),
            "n_months": int(len(df)),
            "n_assets": int(df.shape[1] - 1),
        }
    except Exception as exc:
        rng = np.random.default_rng(12345)
        n_months = 720
        n_assets = 48
        factors = rng.normal(0.004, 0.035, size=(n_months, 5))
        loadings = rng.normal(0.8, 0.25, size=(5, n_assets))
        idiosyncratic = rng.normal(0.001, 0.045, size=(n_months, n_assets))
        returns = factors @ loadings + idiosyncratic
        dates = pd.date_range("1965-01-31", periods=n_months, freq="ME")
        df = pd.DataFrame(returns, columns=[f"Synthetic_{idx:02d}" for idx in range(n_assets)])
        df.insert(0, "date", dates)
        source = "synthetic_factor_fallback"
        metadata = {
            "source": source,
            "url": KEN_FRENCH_48_URL,
            "download_error": repr(exc),
            "start_date": str(df["date"].min().date()),
            "end_date": str(df["date"].max().date()),
            "n_months": int(len(df)),
            "n_assets": int(df.shape[1] - 1),
        }
    (output_dir / "data_source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return df, source


def empirical_problem(df: pd.DataFrame, n_assets: int, seed: int, gamma: float) -> PortfolioProblem:
    rng = np.random.default_rng(seed)
    asset_cols = list(df.columns[1:])
    if n_assets < len(asset_cols):
        chosen = list(rng.choice(asset_cols, size=n_assets, replace=False))
    else:
        chosen = asset_cols[:n_assets]

    min_window = min(240, len(df))
    if len(df) > min_window:
        start = int(rng.integers(0, len(df) - min_window + 1))
        sample = df.iloc[start : start + min_window][chosen]
    else:
        sample = df[chosen]

    monthly = sample.to_numpy(dtype=float)
    mu = monthly.mean(axis=0) * 12.0
    sigma = np.cov(monthly, rowvar=False) * 12.0
    avg_var = float(np.trace(sigma) / n_assets)
    sigma = 0.92 * sigma + 0.08 * avg_var * np.eye(n_assets)
    sigma += 1e-6 * np.eye(n_assets)
    cap = max(0.08, min(0.35, 3.0 / n_assets))
    return PortfolioProblem(
        name=f"empirical_n{n_assets}_seed{seed}",
        mu=mu,
        sigma=sigma,
        cap=cap,
        gamma=gamma,
        source="ken_french_or_fallback",
        seed=seed,
        dimension=n_assets,
    )


def synthetic_problem(n_assets: int, condition: float, seed: int, gamma: float) -> PortfolioProblem:
    rng = np.random.default_rng(seed + 1000 * n_assets + int(condition))
    q, _ = np.linalg.qr(rng.normal(size=(n_assets, n_assets)))
    eigvals = np.geomspace(1.0, condition, n_assets)
    sigma = q @ np.diag(eigvals) @ q.T
    sigma /= float(np.trace(sigma) / n_assets)
    sigma += 1e-8 * np.eye(n_assets)
    market_beta = rng.normal(0.0, 1.0, size=n_assets)
    mu = 0.06 + 0.025 * market_beta + rng.normal(0.0, 0.015, size=n_assets)
    cap = max(0.05, min(0.35, 3.0 / n_assets))
    return PortfolioProblem(
        name=f"synthetic_n{n_assets}_cond{int(condition)}_seed{seed}",
        mu=mu,
        sigma=sigma,
        cap=cap,
        gamma=gamma,
        source="synthetic_conditioned_qp",
        seed=seed,
        dimension=n_assets,
        condition=condition,
    )


def solve_projected_gradient(
    problem: PortfolioProblem, max_iter: int, tol: float
) -> tuple[np.ndarray, list[dict[str, float]], int, int, float, bool]:
    w = project_capped_simplex(np.ones(problem.dimension) / problem.dimension, problem.cap)
    lip = float(np.linalg.eigvalsh(problem.sigma).max())
    step = 1.0 / max(lip, 1e-12)
    trace: list[dict[str, float]] = []
    t0 = time.perf_counter()
    grad_evals = 0
    success = False
    for it in range(max_iter):
        grad = gradient(w, problem.mu, problem.sigma, problem.gamma)
        grad_evals += 1
        w_next = project_capped_simplex(w - step * grad, problem.cap)
        stationarity = float(np.linalg.norm(w_next - w))
        if it % 5 == 0 or it == max_iter - 1:
            trace.append({"iteration": it, "objective": objective(w, problem.mu, problem.sigma, problem.gamma), "stationarity": stationarity})
        w = w_next
        if stationarity < tol:
            success = True
            break
    return w, trace, it + 1, grad_evals, time.perf_counter() - t0, success


def solve_accelerated_projected_gradient(
    problem: PortfolioProblem, max_iter: int, tol: float
) -> tuple[np.ndarray, list[dict[str, float]], int, int, float, bool]:
    w = project_capped_simplex(np.ones(problem.dimension) / problem.dimension, problem.cap)
    y = w.copy()
    t = 1.0
    lip = float(np.linalg.eigvalsh(problem.sigma).max())
    step = 1.0 / max(lip, 1e-12)
    trace: list[dict[str, float]] = []
    t0 = time.perf_counter()
    grad_evals = 0
    success = False
    for it in range(max_iter):
        grad = gradient(y, problem.mu, problem.sigma, problem.gamma)
        grad_evals += 1
        w_next = project_capped_simplex(y - step * grad, problem.cap)
        if objective(w_next, problem.mu, problem.sigma, problem.gamma) > objective(w, problem.mu, problem.sigma, problem.gamma):
            y = w.copy()
            t = 1.0
            grad = gradient(y, problem.mu, problem.sigma, problem.gamma)
            grad_evals += 1
            w_next = project_capped_simplex(y - step * grad, problem.cap)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = w_next + ((t - 1.0) / t_next) * (w_next - w)
        y = project_capped_simplex(y, problem.cap)
        stationarity = float(np.linalg.norm(w_next - w))
        if it % 5 == 0 or it == max_iter - 1:
            trace.append({"iteration": it, "objective": objective(w, problem.mu, problem.sigma, problem.gamma), "stationarity": stationarity})
        w = w_next
        t = t_next
        if stationarity < tol:
            success = True
            break
    return w, trace, it + 1, grad_evals, time.perf_counter() - t0, success


def solve_projected_adam(
    problem: PortfolioProblem, max_iter: int, tol: float
) -> tuple[np.ndarray, list[dict[str, float]], int, int, float, bool]:
    w = project_capped_simplex(np.ones(problem.dimension) / problem.dimension, problem.cap)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    lip = float(np.linalg.eigvalsh(problem.sigma).max())
    lr = 0.08 / max(math.sqrt(lip), 1e-12)
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    trace: list[dict[str, float]] = []
    t0 = time.perf_counter()
    grad_evals = 0
    success = False
    for it in range(max_iter):
        grad = gradient(w, problem.mu, problem.sigma, problem.gamma)
        grad_evals += 1
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** (it + 1))
        v_hat = v / (1.0 - beta2 ** (it + 1))
        w_next = project_capped_simplex(w - lr * m_hat / (np.sqrt(v_hat) + eps), problem.cap)
        stationarity = float(np.linalg.norm(w_next - w))
        if it % 5 == 0 or it == max_iter - 1:
            trace.append({"iteration": it, "objective": objective(w, problem.mu, problem.sigma, problem.gamma), "stationarity": stationarity})
        w = w_next
        if stationarity < tol:
            success = True
            break
    return w, trace, it + 1, grad_evals, time.perf_counter() - t0, success


def solve_slsqp(problem: PortfolioProblem, max_iter: int, tol: float) -> tuple[np.ndarray, list[dict[str, float]], int, int, float, bool]:
    x0 = project_capped_simplex(np.ones(problem.dimension) / problem.dimension, problem.cap)
    grad_evals = 0

    def fun(w: np.ndarray) -> float:
        return objective(w, problem.mu, problem.sigma, problem.gamma)

    def jac(w: np.ndarray) -> np.ndarray:
        nonlocal grad_evals
        grad_evals += 1
        return gradient(w, problem.mu, problem.sigma, problem.gamma)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)}]
    bounds = [(0.0, problem.cap) for _ in range(problem.dimension)]
    t0 = time.perf_counter()
    result = minimize(
        fun,
        x0,
        jac=jac,
        bounds=bounds,
        constraints=constraints,
        method="SLSQP",
        options={"ftol": tol, "maxiter": max_iter, "disp": False},
    )
    wall = time.perf_counter() - t0
    w = project_capped_simplex(np.asarray(result.x, dtype=float), problem.cap)
    trace = [{"iteration": int(getattr(result, "nit", 0)), "objective": objective(w, problem.mu, problem.sigma, problem.gamma), "stationarity": 0.0}]
    return w, trace, int(getattr(result, "nit", 0)), grad_evals, wall, bool(result.success)


SOLVERS: dict[str, Callable[[PortfolioProblem, int, float], tuple[np.ndarray, list[dict[str, float]], int, int, float, bool]]] = {
    "projected_gradient": solve_projected_gradient,
    "accelerated_projected_gradient": solve_accelerated_projected_gradient,
    "projected_adam": solve_projected_adam,
    "slsqp": solve_slsqp,
}


def run_solver(
    problem: PortfolioProblem, algorithm: str, max_iter: int, tol: float
) -> tuple[SolverResult, list[dict[str, float]], np.ndarray]:
    w, trace, iterations, grad_evals, wall, success = SOLVERS[algorithm](problem, max_iter, tol)
    metrics = portfolio_metrics(w, problem, iterations, grad_evals, wall, success)
    result = SolverResult(algorithm=algorithm, **metrics)
    for row in trace:
        row.update(
            {
                "scenario": problem.name,
                "algorithm": algorithm,
                "seed": problem.seed,
                "dimension": problem.dimension,
                "source": problem.source,
            }
        )
    return result, trace, w


def efficient_frontier(problem: PortfolioProblem, output_dir: Path, n_targets: int = 18) -> pd.DataFrame:
    min_var_problem = PortfolioProblem(
        name=problem.name + "_minvar",
        mu=problem.mu,
        sigma=problem.sigma,
        cap=problem.cap,
        gamma=0.0,
        source=problem.source,
        seed=problem.seed,
        dimension=problem.dimension,
        condition=problem.condition,
    )
    w_min, *_ = solve_slsqp(min_var_problem, 1000, 1e-10)
    min_ret = float(problem.mu @ w_min)
    high_ret = float(np.quantile(problem.mu, 0.85))
    targets = np.linspace(min_ret, high_ret, n_targets)
    rows = []
    x0 = w_min
    bounds = [(0.0, problem.cap) for _ in range(problem.dimension)]
    for target in targets:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)},
            {"type": "ineq", "fun": lambda w, target=target: float(problem.mu @ w - target), "jac": lambda w: problem.mu},
        ]
        result = minimize(
            lambda w: 0.5 * float(w @ problem.sigma @ w),
            x0,
            jac=lambda w: problem.sigma @ w,
            bounds=bounds,
            constraints=constraints,
            method="SLSQP",
            options={"ftol": 1e-10, "maxiter": 1000, "disp": False},
        )
        if result.success:
            x0 = project_capped_simplex(np.asarray(result.x, dtype=float), problem.cap)
            rows.append(
                {
                    "target_return": target,
                    "expected_return": float(problem.mu @ x0),
                    "risk": float(math.sqrt(max(x0 @ problem.sigma @ x0, 0.0))),
                    "objective_variance": 0.5 * float(x0 @ problem.sigma @ x0),
                    "return_violation": max(0.0, target - float(problem.mu @ x0)),
                    "max_weight": float(x0.max()),
                    "active_assets": int(np.sum(x0 > 1e-4)),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "efficient_frontier.csv", index=False)
    return df


def add_objective_gaps(summary: pd.DataFrame) -> pd.DataFrame:
    best = summary.groupby("scenario")["objective"].min().rename("best_objective")
    out = summary.join(best, on="scenario")
    out["objective_gap"] = out["objective"] - out["best_objective"]
    return out


def plot_outputs(summary: pd.DataFrame, traces: pd.DataFrame, frontier: pd.DataFrame, output_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    empirical = summary[summary["source"].str.contains("ken_french", na=False)]
    if not empirical.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for idx, metric in enumerate(["objective_gap", "stationarity", "wall_time_s"]):
            data = [
                empirical.loc[empirical["algorithm"] == alg, metric].to_numpy()
                for alg in sorted(empirical["algorithm"].unique())
            ]
            axes[idx].boxplot(data, tick_labels=sorted(empirical["algorithm"].unique()), showfliers=False)
            axes[idx].set_title(metric.replace("_", " ").title())
            axes[idx].tick_params(axis="x", rotation=25)
            if metric != "objective_gap":
                axes[idx].set_yscale("log")
        fig.suptitle("Empirical constrained portfolio QP solver comparison")
        fig.tight_layout()
        fig.savefig(output_dir / "portfolio_solver_comparison.png", dpi=180)
        plt.close(fig)

    rep = traces[(traces["source"].str.contains("ken_french", na=False)) & (traces["dimension"] == 25) & (traces["seed"] == 0)]
    if not rep.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        for alg, group in rep.groupby("algorithm"):
            group = group.sort_values("iteration")
            ax.plot(group["iteration"], group["objective"], label=alg)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Objective")
        ax.set_title("Representative empirical n=25 convergence")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "portfolio_objective_convergence.png", dpi=180)
        plt.close(fig)

    synth = summary[summary["source"] == "synthetic_conditioned_qp"]
    if not synth.empty:
        agg = (
            synth.groupby(["algorithm", "dimension"], as_index=False)
            .agg(objective_gap=("objective_gap", "median"), wall_time_s=("wall_time_s", "median"))
            .sort_values("dimension")
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for alg, group in agg.groupby("algorithm"):
            axes[0].plot(group["dimension"], group["objective_gap"], marker="o", label=alg)
            axes[1].plot(group["dimension"], group["wall_time_s"], marker="o", label=alg)
        axes[0].set_xlabel("Dimension")
        axes[0].set_ylabel("Median objective gap")
        axes[0].set_yscale("symlog", linthresh=1e-9)
        axes[1].set_xlabel("Dimension")
        axes[1].set_ylabel("Median runtime (s)")
        axes[1].set_yscale("log")
        axes[0].set_title("Synthetic scalability: optimality")
        axes[1].set_title("Synthetic scalability: runtime")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "portfolio_scalability.png", dpi=180)
        plt.close(fig)

    if not frontier.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(frontier["risk"], frontier["expected_return"], marker="o", color="#1f77b4")
        ax.set_xlabel("Annualized risk")
        ax.set_ylabel("Annualized expected return")
        ax.set_title("Mean-variance efficient frontier with return constraints")
        fig.tight_layout()
        fig.savefig(output_dir / "efficient_frontier.png", dpi=180)
        plt.close(fig)


def write_report(summary: pd.DataFrame, frontier: pd.DataFrame, output_dir: Path) -> None:
    algorithm_table = (
        summary.groupby("algorithm")
        .agg(
            runs=("scenario", "count"),
            median_objective_gap=("objective_gap", "median"),
            p90_objective_gap=("objective_gap", lambda x: float(np.quantile(x, 0.9))),
            median_stationarity=("stationarity", "median"),
            median_runtime_s=("wall_time_s", "median"),
            success_rate=("success", "mean"),
            max_budget_violation=("budget_violation", "max"),
            max_bound_violation=("upper_violation", "max"),
        )
        .reset_index()
        .sort_values("median_objective_gap")
    )
    dimension_table = (
        summary.groupby(["source", "dimension", "algorithm"])
        .agg(
            median_gap=("objective_gap", "median"),
            median_runtime_s=("wall_time_s", "median"),
            median_stationarity=("stationarity", "median"),
        )
        .reset_index()
        .sort_values(["source", "dimension", "algorithm"])
    )

    algorithm_table.to_csv(output_dir / "algorithm_summary.csv", index=False)
    dimension_table.to_csv(output_dir / "dimension_summary.csv", index=False)

    best_algorithm = algorithm_table.iloc[0]["algorithm"]
    report = [
        "# Portfolio Constrained QP Experiments",
        "",
        "This suite evaluates the proposal's constrained optimization component on long-only mean-variance portfolio QPs:",
        "",
        "`min_w 0.5 w^T Sigma w - gamma mu^T w` subject to `1^T w = 1` and `0 <= w_i <= cap`.",
        "",
        "It includes empirical Ken French 48-industry monthly returns when available, a deterministic synthetic fallback,",
        "condition-controlled synthetic QPs, exact feasibility diagnostics, SLSQP baselines, projected first-order methods,",
        "and an efficient frontier with explicit linear return constraints.",
        "",
        "## Aggregate Solver Results",
        "",
        algorithm_table.to_markdown(index=False, floatfmt=".3e"),
        "",
        f"Best median optimality gap: `{best_algorithm}`.",
        "",
        "## Dimension/Condition Results",
        "",
        dimension_table.head(40).to_markdown(index=False, floatfmt=".3e"),
        "",
        "## Efficient Frontier",
        "",
        f"Frontier points solved: {len(frontier)}.",
        "",
        "## Artifacts",
        "",
        "- `portfolio_qp_summary.csv`: one row per solver/problem run.",
        "- `portfolio_qp_traces.csv`: convergence traces for iterative methods.",
        "- `efficient_frontier.csv`: target-return constrained min-variance frontier.",
        "- `portfolio_solver_comparison.png`, `portfolio_objective_convergence.png`, `portfolio_scalability.png`, `efficient_frontier.png`: paper-ready figures.",
    ]
    (output_dir / "PORTFOLIO_QP_REPORT.md").write_text("\n".join(report) + "\n")


def build_problems(df: pd.DataFrame, gamma: float, profile: str) -> list[PortfolioProblem]:
    if profile == "smoke":
        empirical_dims = [10, 25]
        empirical_seeds = range(2)
        synthetic_dims = [20]
        synthetic_conditions = [10.0]
        synthetic_seeds = range(2)
    else:
        empirical_dims = [10, 25, min(48, df.shape[1] - 1)]
        empirical_seeds = range(8)
        synthetic_dims = [20, 50, 100]
        synthetic_conditions = [10.0, 1000.0]
        synthetic_seeds = range(5)

    problems: list[PortfolioProblem] = []
    for n_assets in empirical_dims:
        if n_assets <= 0:
            continue
        for seed in empirical_seeds:
            problems.append(empirical_problem(df, n_assets, seed, gamma))

    for n_assets in synthetic_dims:
        for condition in synthetic_conditions:
            for seed in synthetic_seeds:
                problems.append(synthetic_problem(n_assets, condition, seed, gamma))
    return problems


def run_experiment(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df, data_source = load_ken_french_returns(output_dir)
    problems = build_problems(df, args.gamma, args.profile)
    for idx, problem in enumerate(problems):
        if problem.source == "ken_french_or_fallback":
            problems[idx] = PortfolioProblem(
                name=problem.name,
                mu=problem.mu,
                sigma=problem.sigma,
                cap=problem.cap,
                gamma=problem.gamma,
                source=data_source,
                seed=problem.seed,
                dimension=problem.dimension,
                condition=problem.condition,
            )

    all_results: list[SolverResult] = []
    all_traces: list[dict[str, float | int | str]] = []
    allocation_rows: list[dict[str, float | int | str]] = []

    total = len(problems) * len(SOLVERS)
    counter = 0
    for problem in problems:
        for algorithm in SOLVERS:
            counter += 1
            print(f"[{counter:03d}/{total:03d}] {problem.name} :: {algorithm}", flush=True)
            result, trace, weights = run_solver(problem, algorithm, args.max_iter, args.tol)
            all_results.append(result)
            all_traces.extend(trace)
            if problem.source in {"ken_french_48_industry_monthly", "synthetic_factor_fallback"} and problem.seed == 0:
                for asset_idx, weight in enumerate(weights):
                    allocation_rows.append(
                        {
                            "scenario": problem.name,
                            "algorithm": algorithm,
                            "asset_index": asset_idx,
                            "weight": float(weight),
                            "dimension": problem.dimension,
                        }
                    )

    summary = pd.DataFrame([r.__dict__ for r in all_results])
    summary = add_objective_gaps(summary)
    traces = pd.DataFrame(all_traces)
    allocations = pd.DataFrame(allocation_rows)

    frontier_problem = empirical_problem(df, min(25, df.shape[1] - 1), 0, args.gamma)
    frontier_problem = PortfolioProblem(
        name=frontier_problem.name,
        mu=frontier_problem.mu,
        sigma=frontier_problem.sigma,
        cap=frontier_problem.cap,
        gamma=frontier_problem.gamma,
        source=data_source,
        seed=frontier_problem.seed,
        dimension=frontier_problem.dimension,
        condition=frontier_problem.condition,
    )
    frontier = efficient_frontier(frontier_problem, output_dir)

    summary.to_csv(output_dir / "portfolio_qp_summary.csv", index=False)
    traces.to_csv(output_dir / "portfolio_qp_traces.csv", index=False)
    allocations.to_csv(output_dir / "portfolio_allocations.csv", index=False)
    plot_outputs(summary, traces, frontier, output_dir)
    write_report(summary, frontier, output_dir)
    print(f"Wrote portfolio QP artifacts to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run constrained portfolio QP experiments.")
    parser.add_argument("--output-dir", default="results/portfolio_qp")
    parser.add_argument("--profile", choices=["smoke", "full"], default="full")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=800)
    parser.add_argument("--tol", type=float, default=1e-9)
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
