import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


POLICY_LABELS = {
    "historical_bo": "Historical BO",
    "random": "Random",
    "feasible_random": "Feasible random",
    "ei": "EI",
    "constrained_ei": "Constrained EI",
    "ei_per_cost": "Constrained EI / cost",
}

POLICY_COLORS = {
    "historical_bo": "black",
    "random": "tab:gray",
    "feasible_random": "tab:purple",
    "ei": "tab:blue",
    "constrained_ei": "tab:green",
    "ei_per_cost": "tab:red",
}


def standard_normal_pdf(values):
    return np.exp(-0.5 * values**2) / math.sqrt(2.0 * math.pi)


def standard_normal_cdf(values):
    erf = np.vectorize(math.erf)
    return 0.5 * (1.0 + erf(values / math.sqrt(2.0)))


def expected_improvement(means, variances, best_observed, xi=0.01):
    stds = np.sqrt(np.maximum(variances, 1e-12))
    improvement = means - best_observed - xi
    z_scores = np.divide(improvement, stds, out=np.zeros_like(improvement), where=stds > 0)
    ei = improvement * standard_normal_cdf(z_scores) + stds * standard_normal_pdf(z_scores)
    ei[stds <= 0] = 0.0
    return ei


class GaussianProcessND:
    def __init__(self, length_scale=0.35, signal_variance=1.0, noise=1e-5):
        self.length_scale = float(length_scale)
        self.signal_variance = float(signal_variance)
        self.noise = float(noise)

    def kernel(self, x_a, x_b):
        deltas = x_a[:, None, :] - x_b[None, :, :]
        sqdist = np.sum(deltas**2, axis=2)
        return self.signal_variance * np.exp(-0.5 * sqdist / (self.length_scale**2))

    def fit(self, x_train, y_train):
        self.x_train = np.asarray(x_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
        self.y_mean = float(np.mean(y_train))
        self.y_train = y_train - self.y_mean
        kernel = self.kernel(self.x_train, self.x_train)
        jitter = self.noise
        for _ in range(6):
            try:
                self.cholesky = np.linalg.cholesky(kernel + np.eye(len(self.x_train)) * jitter)
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        else:
            self.cholesky = np.linalg.cholesky(kernel + np.eye(len(self.x_train)) * jitter)
        self.alpha = np.linalg.solve(
            self.cholesky.T,
            np.linalg.solve(self.cholesky, self.y_train),
        )

    def predict(self, x_test):
        x_test = np.asarray(x_test, dtype=float)
        cross_kernel = self.kernel(self.x_train, x_test)
        mean = cross_kernel.T @ self.alpha + self.y_mean
        solve_term = np.linalg.solve(self.cholesky, cross_kernel)
        variance = self.signal_variance - np.sum(solve_term**2, axis=0)
        return mean, np.maximum(variance, 1e-12)


def parse_float_csv(raw):
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def load_trials(path):
    trials = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            trial = json.loads(line)
            trial.pop("losses", None)
            trial.pop("epoch_metrics", None)
            trials.append(trial)
    if not trials:
        raise ValueError(f"No trials loaded from {path}")
    return trials


def trial_weight_decay(trial):
    return float((trial.get("optimizer_params") or {}).get("weight_decay", 0.0))


def encode_trials(trials):
    raw = []
    for trial in trials:
        raw.append(
            [
                float(trial.get("log_lr", math.log10(float(trial["lr"])))),
                float(trial["epochs"]),
                float(trial["dropout_prob"]),
                float(trial["width_scale"]),
                float(trial["conv_depth"]),
                float(trial["hidden_depth"]),
                float(trial["max_conv_width"]),
                float(trial["max_hidden_width"]),
                float(trial["optimizer_id"]),
                float(trial["scheduler_id"]),
                trial_weight_decay(trial),
            ]
        )
    features = np.asarray(raw, dtype=float)
    mins = features.min(axis=0)
    maxs = features.max(axis=0)
    scales = np.where(maxs > mins, maxs - mins, 1.0)
    return (features - mins) / scales


def build_constraints(costs, quantiles):
    constraints = []
    for quantile in quantiles:
        threshold = float(np.quantile(costs, quantile))
        constraints.append(
            {
                "name": f"flops_q{int(round(quantile * 100))}",
                "label": f"FLOPs <= q{int(round(quantile * 100))}",
                "quantile": float(quantile),
                "threshold": threshold,
            }
        )
    return constraints


def best_feasible_state(observed, feasible_mask, values, test_values, candidate_ids):
    observed = np.asarray(observed, dtype=int)
    feasible_observed = observed[feasible_mask[observed]]
    if feasible_observed.size == 0:
        return float("nan"), float("nan"), -1
    best_pos = int(feasible_observed[np.argmax(values[feasible_observed])])
    return float(values[best_pos]), float(test_values[best_pos]), int(candidate_ids[best_pos])


def choose_by_gp(
    observed,
    unobserved,
    features,
    values,
    costs,
    feasible_mask,
    policy,
    threshold,
    length_scale,
    noise,
    xi,
    cost_power,
):
    observed = np.asarray(observed, dtype=int)
    unobserved = np.asarray(unobserved, dtype=int)
    gp = GaussianProcessND(length_scale=length_scale, noise=noise)
    gp.fit(features[observed], values[observed])
    means, variances = gp.predict(features[unobserved])

    feasible_observed = observed[feasible_mask[observed]]
    if policy in {"constrained_ei", "ei_per_cost"} and feasible_observed.size > 0:
        best_reference = float(np.max(values[feasible_observed]))
    else:
        best_reference = float(np.max(values[observed]))
    scores = expected_improvement(means, variances, best_reference, xi=xi)

    if policy in {"constrained_ei", "ei_per_cost"}:
        scores[~feasible_mask[unobserved]] = -np.inf
    if policy == "ei_per_cost":
        normalized_cost = np.maximum(costs[unobserved] / max(threshold, 1e-12), 1e-12)
        scores = scores / np.power(normalized_cost, cost_power)
        scores[~feasible_mask[unobserved]] = -np.inf

    if not np.any(np.isfinite(scores)):
        feasible_unobserved = unobserved[feasible_mask[unobserved]]
        if feasible_unobserved.size:
            return int(feasible_unobserved[0])
        return int(unobserved[0])
    return int(unobserved[int(np.argmax(scores))])


def run_single_replay(
    policy,
    repeat,
    seed,
    max_evals,
    n_init,
    features,
    values,
    test_values,
    costs,
    feasible_mask,
    candidate_ids,
    threshold,
    length_scale,
    noise,
    xi,
    cost_power,
):
    rng = np.random.default_rng(seed)
    n_trials = len(values)
    all_indices = np.arange(n_trials, dtype=int)

    if policy in {"feasible_random", "constrained_ei", "ei_per_cost"}:
        init_pool = all_indices[feasible_mask]
    else:
        init_pool = all_indices
    if len(init_pool) < n_init:
        raise ValueError(f"Policy {policy} has only {len(init_pool)} initialization candidates.")

    observed = [int(idx) for idx in rng.choice(init_pool, size=n_init, replace=False)]
    observed_mask = np.zeros(n_trials, dtype=bool)
    observed_mask[observed] = True
    rows = []
    cumulative_cost = 0.0
    feasible_count = 0

    for step, idx in enumerate(observed, start=1):
        cumulative_cost += float(costs[idx])
        feasible_count += int(feasible_mask[idx])
        best_val, best_test, best_candidate_id = best_feasible_state(
            observed[:step],
            feasible_mask,
            values,
            test_values,
            candidate_ids,
        )
        rows.append(
            {
                "policy": policy,
                "repeat": repeat,
                "step": step,
                "best_val_accuracy": best_val,
                "best_test_accuracy": best_test,
                "best_candidate_id": best_candidate_id,
                "cumulative_cost": cumulative_cost,
                "feasible_eval_rate": feasible_count / step,
            }
        )

    for step in range(n_init + 1, max_evals + 1):
        unobserved = all_indices[~observed_mask]
        if policy == "random":
            selected = int(rng.choice(unobserved))
        elif policy == "feasible_random":
            feasible_unobserved = unobserved[feasible_mask[unobserved]]
            selected = int(rng.choice(feasible_unobserved if feasible_unobserved.size else unobserved))
        else:
            selected = choose_by_gp(
                observed=observed,
                unobserved=unobserved,
                features=features,
                values=values,
                costs=costs,
                feasible_mask=feasible_mask,
                policy=policy,
                threshold=threshold,
                length_scale=length_scale,
                noise=noise,
                xi=xi,
                cost_power=cost_power,
            )

        observed.append(selected)
        observed_mask[selected] = True
        cumulative_cost += float(costs[selected])
        feasible_count += int(feasible_mask[selected])
        best_val, best_test, best_candidate_id = best_feasible_state(
            observed,
            feasible_mask,
            values,
            test_values,
            candidate_ids,
        )
        rows.append(
            {
                "policy": policy,
                "repeat": repeat,
                "step": step,
                "best_val_accuracy": best_val,
                "best_test_accuracy": best_test,
                "best_candidate_id": best_candidate_id,
                "cumulative_cost": cumulative_cost,
                "feasible_eval_rate": feasible_count / step,
            }
        )
    return rows


def run_historical_replay(max_evals, values, test_values, costs, feasible_mask, candidate_ids):
    rows = []
    observed = []
    cumulative_cost = 0.0
    feasible_count = 0
    for step, idx in enumerate(range(min(max_evals, len(values))), start=1):
        observed.append(idx)
        cumulative_cost += float(costs[idx])
        feasible_count += int(feasible_mask[idx])
        best_val, best_test, best_candidate_id = best_feasible_state(
            observed,
            feasible_mask,
            values,
            test_values,
            candidate_ids,
        )
        rows.append(
            {
                "policy": "historical_bo",
                "repeat": -1,
                "step": step,
                "best_val_accuracy": best_val,
                "best_test_accuracy": best_test,
                "best_candidate_id": best_candidate_id,
                "cumulative_cost": cumulative_cost,
                "feasible_eval_rate": feasible_count / step,
            }
        )
    return rows


def summarize_trace_rows(trace_rows, max_evals):
    final_rows = [row for row in trace_rows if int(row["step"]) == max_evals]
    grouped = defaultdict(list)
    for row in final_rows:
        grouped[(row["constraint_name"], row["policy"])].append(row)

    summary_rows = []
    for (constraint_name, policy), rows in sorted(grouped.items()):
        vals = np.array([float(row["best_val_accuracy"]) for row in rows], dtype=float)
        tests = np.array([float(row["best_test_accuracy"]) for row in rows], dtype=float)
        regrets = np.array([float(row["oracle_regret"]) for row in rows], dtype=float)
        feasible_rates = np.array([float(row["feasible_eval_rate"]) for row in rows], dtype=float)
        total_costs = np.array([float(row["cumulative_cost"]) for row in rows], dtype=float)
        count = len(rows)
        ci_scale = 0.0 if count <= 1 else 1.96 / math.sqrt(count)
        summary_rows.append(
            {
                "constraint_name": constraint_name,
                "constraint_label": rows[0]["constraint_label"],
                "constraint_threshold": rows[0]["constraint_threshold"],
                "feasible_pool_size": rows[0]["feasible_pool_size"],
                "oracle_val_accuracy": rows[0]["oracle_val_accuracy"],
                "oracle_test_accuracy": rows[0]["oracle_test_accuracy"],
                "policy": policy,
                "policy_label": POLICY_LABELS.get(policy, policy),
                "repeats": count,
                "mean_best_val_accuracy": float(np.nanmean(vals)),
                "ci95_best_val_accuracy": float(np.nanstd(vals, ddof=1) * ci_scale) if count > 1 else 0.0,
                "mean_best_test_accuracy": float(np.nanmean(tests)),
                "mean_oracle_regret": float(np.nanmean(regrets)),
                "ci95_oracle_regret": float(np.nanstd(regrets, ddof=1) * ci_scale) if count > 1 else 0.0,
                "mean_feasible_eval_rate": float(np.nanmean(feasible_rates)),
                "mean_cumulative_cost": float(np.nanmean(total_costs)),
            }
        )
    return summary_rows


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean_ci_by_step(rows, policy, constraint_name):
    grouped = defaultdict(list)
    for row in rows:
        if row["policy"] == policy and row["constraint_name"] == constraint_name:
            grouped[int(row["step"])].append(float(row["best_val_accuracy"]))
    steps = sorted(grouped)
    means = []
    cis = []
    for step in steps:
        vals = np.asarray(grouped[step], dtype=float)
        finite_vals = vals[np.isfinite(vals)]
        if finite_vals.size == 0:
            means.append(float("nan"))
            cis.append(0.0)
        elif finite_vals.size > 1:
            means.append(float(np.mean(finite_vals)))
            cis.append(float(1.96 * np.std(finite_vals, ddof=1) / math.sqrt(len(finite_vals))))
        else:
            means.append(float(finite_vals[0]))
            cis.append(0.0)
    return np.asarray(steps), np.asarray(means), np.asarray(cis)


def plot_incumbent_curves(trace_rows, constraints, policies, output_dir):
    fig, axes = plt.subplots(1, len(constraints), figsize=(6.2 * len(constraints), 4.6), squeeze=False)
    for ax, constraint in zip(axes[0], constraints):
        for policy in ["historical_bo"] + policies:
            steps, means, cis = mean_ci_by_step(trace_rows, policy, constraint["name"])
            if steps.size == 0:
                continue
            color = POLICY_COLORS.get(policy)
            linestyle = "--" if policy == "historical_bo" else "-"
            ax.plot(
                steps,
                means,
                label=POLICY_LABELS.get(policy, policy),
                color=color,
                linestyle=linestyle,
                linewidth=2.0 if policy in {"constrained_ei", "ei_per_cost"} else 1.6,
            )
            if np.any(cis > 0):
                ax.fill_between(steps, means - cis, means + cis, color=color, alpha=0.14, linewidth=0)
        ax.set_title(f"{constraint['label']}\nthreshold={constraint['threshold']:.2e}")
        ax.set_xlabel("Evaluated configurations")
        ax.set_ylabel("Best feasible validation accuracy")
        ax.grid(alpha=0.3, linestyle="--")
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(Path(output_dir) / "constrained_incumbent_curves.png", dpi=180)
    plt.close(fig)


def plot_final_regret(summary_rows, constraints, output_dir):
    policies = [row["policy"] for row in summary_rows if row["constraint_name"] == constraints[0]["name"]]
    x = np.arange(len(constraints))
    width = min(0.14, 0.8 / max(1, len(policies)))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for offset, policy in enumerate(policies):
        vals = []
        cis = []
        for constraint in constraints:
            row = next(
                r for r in summary_rows if r["constraint_name"] == constraint["name"] and r["policy"] == policy
            )
            vals.append(float(row["mean_oracle_regret"]))
            cis.append(float(row["ci95_oracle_regret"]))
        pos = x + (offset - (len(policies) - 1) / 2.0) * width
        ax.bar(
            pos,
            vals,
            width,
            yerr=cis,
            capsize=3,
            label=POLICY_LABELS.get(policy, policy),
            color=POLICY_COLORS.get(policy),
            alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([constraint["label"].replace(" <= ", "\n<= ") for constraint in constraints])
    ax.set_ylabel("Oracle regret after replay budget")
    ax.set_title("Final Regret to Best Feasible Observed Configuration")
    ax.grid(alpha=0.3, axis="y", linestyle="--")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "final_oracle_regret.png", dpi=180)
    plt.close(fig)


def plot_feasible_rates(summary_rows, constraints, output_dir):
    policies = [row["policy"] for row in summary_rows if row["constraint_name"] == constraints[0]["name"]]
    x = np.arange(len(constraints))
    width = min(0.14, 0.8 / max(1, len(policies)))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for offset, policy in enumerate(policies):
        vals = []
        for constraint in constraints:
            row = next(
                r for r in summary_rows if r["constraint_name"] == constraint["name"] and r["policy"] == policy
            )
            vals.append(float(row["mean_feasible_eval_rate"]))
        pos = x + (offset - (len(policies) - 1) / 2.0) * width
        ax.bar(
            pos,
            vals,
            width,
            label=POLICY_LABELS.get(policy, policy),
            color=POLICY_COLORS.get(policy),
            alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([constraint["label"].replace(" <= ", "\n<= ") for constraint in constraints])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Fraction of evaluated configurations feasible")
    ax.set_title("Feasibility Efficiency")
    ax.grid(alpha=0.3, axis="y", linestyle="--")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "feasible_eval_rates.png", dpi=180)
    plt.close(fig)


def pareto_frontier(costs, values):
    order = np.argsort(costs)
    frontier = []
    best = -np.inf
    for idx in order:
        if values[idx] > best:
            frontier.append(int(idx))
            best = float(values[idx])
    return np.asarray(frontier, dtype=int)


def plot_pareto(trials, values, test_values, costs, constraints, output_dir):
    params = np.asarray([float(trial["param_count"]) for trial in trials], dtype=float)
    epochs = np.asarray([int(trial["epochs"]) for trial in trials], dtype=int)
    frontier = pareto_frontier(costs, values)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    scatter = axes[0].scatter(costs, values, c=epochs, s=32, cmap="viridis", alpha=0.65)
    axes[0].plot(costs[frontier], values[frontier], color="black", marker="o", linewidth=1.8, label="Observed Pareto frontier")
    for constraint_idx, constraint in enumerate(constraints):
        axes[0].axvline(constraint["threshold"], linestyle="--", linewidth=1.2, alpha=0.7)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Estimated train FLOPs")
    axes[0].set_ylabel("Validation accuracy")
    axes[0].set_title("Accuracy vs Compute")
    axes[0].grid(alpha=0.3, linestyle="--")
    axes[0].legend(fontsize=8)
    fig.colorbar(scatter, ax=axes[0], label="Epochs")

    scatter = axes[1].scatter(params, test_values, c=values, s=32, cmap="plasma", alpha=0.65)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Parameter count")
    axes[1].set_ylabel("Test accuracy")
    axes[1].set_title("Held-Out Test Accuracy vs Model Size")
    axes[1].grid(alpha=0.3, linestyle="--")
    fig.colorbar(scatter, ax=axes[1], label="Validation accuracy")

    fig.tight_layout()
    fig.savefig(Path(output_dir) / "accuracy_cost_pareto.png", dpi=180)
    plt.close(fig)


def write_markdown_report(output_dir, args, constraints, summary_rows, best_overall):
    output_dir = Path(output_dir)
    lines = [
        "# Constrained Optimization Experiments",
        "",
        "## Protocol",
        "",
        f"- Source evaluations: `{args.input}`",
        f"- Replay budget: `{args.max_evals}` evaluated configurations, with `{args.n_init}` random initial configurations.",
        f"- Repeated replay seeds: `{args.repeats}` for stochastic policies.",
        "- Objective: maximize validation accuracy; test accuracy is reported only for the selected incumbent.",
        "- Constraint: deterministic per-trial estimated training FLOPs must be below the stated threshold.",
        "- Offline oracle: best feasible configuration among the 500 completed training evaluations for the same FLOP cap.",
        "",
        "## Constraint Levels",
        "",
        "| Constraint | FLOP threshold | Feasible pool | Oracle val | Oracle test |",
        "|---|---:|---:|---:|---:|",
    ]
    for constraint_idx, constraint in enumerate(constraints):
        row = next(r for r in summary_rows if r["constraint_name"] == constraint["name"])
        lines.append(
            f"| {constraint['label']} | {float(row['constraint_threshold']):.3e} | "
            f"{row['feasible_pool_size']} | {float(row['oracle_val_accuracy']):.4f} | "
            f"{float(row['oracle_test_accuracy']):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Final Replay Results",
            "",
            "| Constraint | Policy | Best val mean +/- 95% CI | Test mean | Regret mean +/- 95% CI | Feasible eval rate |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['constraint_label']} | {row['policy_label']} | "
            f"{float(row['mean_best_val_accuracy']):.4f} +/- {float(row['ci95_best_val_accuracy']):.4f} | "
            f"{float(row['mean_best_test_accuracy']):.4f} | "
            f"{float(row['mean_oracle_regret']):.4f} +/- {float(row['ci95_oracle_regret']):.4f} | "
            f"{float(row['mean_feasible_eval_rate']):.3f} |"
        )

    lines.extend(
        [
            "",
            "## Best Overall Observed Configuration",
            "",
            f"- Candidate id: `{best_overall['candidate_id']}`",
            f"- Validation accuracy: `{best_overall['val_accuracy']:.4f}`",
            f"- Test accuracy: `{best_overall['test_accuracy']:.4f}`",
            f"- Estimated train FLOPs: `{best_overall['estimated_train_flops']:.3e}`",
            f"- Parameters: `{best_overall['param_count']}`",
            f"- Config: lr=`{best_overall['lr']:.3e}`, epochs=`{best_overall['epochs']}`, "
            f"dropout=`{best_overall['dropout_prob']}`, optimizer=`{best_overall['optimizer_name']}`, "
            f"scheduler=`{best_overall['scheduler_name']}`, channels=`{best_overall['channels_list']}`, "
            f"hidden=`{best_overall['hidden_list']}`",
            "",
            "## Artifacts",
            "",
            "- `trace_rows.csv`: per-step incumbents for every replay.",
            "- `summary_table.csv`: final aggregate metrics and confidence intervals.",
            "- `constrained_incumbent_curves.png`: constrained incumbent curves by FLOP cap.",
            "- `final_oracle_regret.png`: final regret to the offline feasible oracle.",
            "- `feasible_eval_rates.png`: how often each policy spends evaluations on feasible candidates.",
            "- `accuracy_cost_pareto.png`: observed accuracy/compute frontier.",
            "",
            "## Interpretation Notes",
            "",
            "This is an offline replay benchmark over configurations that were already trained. It gives a controlled apples-to-apples comparison of acquisition rules under the same measured Fashion-MNIST evaluation pool, but it does not claim that the observed 500 points are an unbiased sample of the full 165,888-candidate search space.",
        ]
    )
    (output_dir / "CONSTRAINED_OPTIMIZATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="results/bo_large_scale_run_01/trials.jsonl")
    parser.add_argument("--output-dir", type=str, default="results/constrained_bo_replay")
    parser.add_argument("--max-evals", type=int, default=80)
    parser.add_argument("--n-init", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=48)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--constraint-quantiles", type=str, default="0.25,0.50,0.75")
    parser.add_argument("--policies", type=str, default="random,feasible_random,ei,constrained_ei,ei_per_cost")
    parser.add_argument("--length-scale", type=float, default=0.35)
    parser.add_argument("--noise", type=float, default=1e-5)
    parser.add_argument("--xi", type=float, default=0.01)
    parser.add_argument("--cost-power", type=float, default=1.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trials = load_trials(args.input)
    if args.max_evals > len(trials):
        raise ValueError("--max-evals cannot exceed the number of loaded trials.")
    if args.n_init >= args.max_evals:
        raise ValueError("--n-init must be smaller than --max-evals.")

    features = encode_trials(trials)
    values = np.asarray([float(trial["val_accuracy"]) for trial in trials], dtype=float)
    test_values = np.asarray([float(trial["test_accuracy"]) for trial in trials], dtype=float)
    costs = np.asarray([float(trial["estimated_train_flops"]) for trial in trials], dtype=float)
    candidate_ids = np.asarray([int(trial["candidate_id"]) for trial in trials], dtype=int)
    constraints = build_constraints(costs, parse_float_csv(args.constraint_quantiles))
    policies = [part.strip() for part in args.policies.split(",") if part.strip()]

    trace_rows = []
    best_overall = max(trials, key=lambda trial: float(trial["val_accuracy"]))
    for constraint_idx, constraint in enumerate(constraints):
        feasible_mask = costs <= constraint["threshold"]
        feasible_indices = np.flatnonzero(feasible_mask)
        if feasible_indices.size < args.n_init:
            raise ValueError(f"{constraint['name']} has fewer feasible points than n_init.")
        oracle_idx = int(feasible_indices[np.argmax(values[feasible_indices])])
        oracle_val = float(values[oracle_idx])
        oracle_test = float(test_values[oracle_idx])
        oracle_candidate_id = int(candidate_ids[oracle_idx])
        print(
            f"{constraint['name']}: threshold={constraint['threshold']:.3e}, "
            f"feasible={feasible_indices.size}/{len(trials)}, oracle_val={oracle_val:.4f}",
            flush=True,
        )

        constraint_rows = run_historical_replay(
            max_evals=args.max_evals,
            values=values,
            test_values=test_values,
            costs=costs,
            feasible_mask=feasible_mask,
            candidate_ids=candidate_ids,
        )
        for row in constraint_rows:
            row.update(
                {
                    "constraint_name": constraint["name"],
                    "constraint_label": constraint["label"],
                    "constraint_threshold": constraint["threshold"],
                    "feasible_pool_size": int(feasible_indices.size),
                    "oracle_val_accuracy": oracle_val,
                    "oracle_test_accuracy": oracle_test,
                    "oracle_candidate_id": oracle_candidate_id,
                    "oracle_regret": oracle_val - float(row["best_val_accuracy"]),
                }
            )
        trace_rows.extend(constraint_rows)

        for policy_idx, policy in enumerate(policies):
            print(f"  running policy={policy}", flush=True)
            for repeat in range(args.repeats):
                rows = run_single_replay(
                    policy=policy,
                    repeat=repeat,
                    seed=args.seed + 1009 * repeat + 9173 * constraint_idx + 104729 * policy_idx,
                    max_evals=args.max_evals,
                    n_init=args.n_init,
                    features=features,
                    values=values,
                    test_values=test_values,
                    costs=costs,
                    feasible_mask=feasible_mask,
                    candidate_ids=candidate_ids,
                    threshold=constraint["threshold"],
                    length_scale=args.length_scale,
                    noise=args.noise,
                    xi=args.xi,
                    cost_power=args.cost_power,
                )
                for row in rows:
                    row.update(
                        {
                            "constraint_name": constraint["name"],
                            "constraint_label": constraint["label"],
                            "constraint_threshold": constraint["threshold"],
                            "feasible_pool_size": int(feasible_indices.size),
                            "oracle_val_accuracy": oracle_val,
                            "oracle_test_accuracy": oracle_test,
                            "oracle_candidate_id": oracle_candidate_id,
                            "oracle_regret": oracle_val - float(row["best_val_accuracy"]),
                        }
                    )
                trace_rows.extend(rows)

    trace_fieldnames = [
        "constraint_name",
        "constraint_label",
        "constraint_threshold",
        "feasible_pool_size",
        "oracle_val_accuracy",
        "oracle_test_accuracy",
        "oracle_candidate_id",
        "policy",
        "repeat",
        "step",
        "best_val_accuracy",
        "best_test_accuracy",
        "best_candidate_id",
        "oracle_regret",
        "cumulative_cost",
        "feasible_eval_rate",
    ]
    write_csv(output_dir / "trace_rows.csv", trace_rows, fieldnames=trace_fieldnames)
    summary_rows = summarize_trace_rows(trace_rows, max_evals=args.max_evals)
    write_csv(output_dir / "summary_table.csv", summary_rows)
    plot_incumbent_curves(trace_rows, constraints, policies, output_dir)
    plot_final_regret(summary_rows, constraints, output_dir)
    plot_feasible_rates(summary_rows, constraints, output_dir)
    plot_pareto(trials, values, test_values, costs, constraints, output_dir)
    write_markdown_report(output_dir, args, constraints, summary_rows, best_overall)

    run_summary = {
        "input": args.input,
        "output_dir": str(output_dir),
        "num_trials": len(trials),
        "max_evals": args.max_evals,
        "n_init": args.n_init,
        "repeats": args.repeats,
        "policies": policies,
        "constraints": constraints,
        "best_overall": {
            "candidate_id": int(best_overall["candidate_id"]),
            "val_accuracy": float(best_overall["val_accuracy"]),
            "test_accuracy": float(best_overall["test_accuracy"]),
            "estimated_train_flops": float(best_overall["estimated_train_flops"]),
            "param_count": int(best_overall["param_count"]),
        },
    }
    (output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote constrained replay artifacts to {output_dir}")


if __name__ == "__main__":
    main()
