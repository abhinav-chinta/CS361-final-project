import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from BO_meta_opt.constrained_replay import POLICY_COLORS, POLICY_LABELS, write_csv


DEFAULT_RUNS = [
    "q20:results/local_constrained_bo_q20",
    "q50:results/local_constrained_bo_q50",
]


def parse_run_spec(spec):
    if ":" not in spec:
        raise ValueError(f"Run spec must be label:path, got `{spec}`")
    label, path = spec.split(":", 1)
    return label, Path(path)


def load_rows(run_specs):
    rows = []
    run_meta = []
    for spec in run_specs:
        label, path = parse_run_spec(spec)
        summary_path = path / "online_summary.csv"
        run_summary_path = path / "run_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(summary_path)
        if not run_summary_path.exists():
            raise FileNotFoundError(run_summary_path)

        run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
        run_meta.append(
            {
                "constraint_label": label,
                "path": str(path),
                "constraint_quantile": run_summary["constraint_quantile"],
                "constraint_threshold": run_summary["constraint_threshold"],
                "candidate_pool_size": run_summary["candidate_pool_size"],
                "feasible_pool_size": run_summary["feasible_pool_size"],
                "max_evals": run_summary["max_evals"],
                "n_init": run_summary["n_init"],
                "repeats": run_summary["repeats"],
                "num_unique_fresh_evaluations": run_summary["num_unique_fresh_evaluations"],
            }
        )
        with summary_path.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                row = dict(row)
                row["constraint_label"] = label
                row["constraint_quantile"] = run_summary["constraint_quantile"]
                row["constraint_threshold"] = run_summary["constraint_threshold"]
                row["candidate_pool_size"] = run_summary["candidate_pool_size"]
                row["feasible_pool_size"] = run_summary["feasible_pool_size"]
                row["max_evals"] = run_summary["max_evals"]
                row["n_init"] = run_summary["n_init"]
                rows.append(row)
    return run_meta, rows


def plot_metric(rows, constraints, policies, metric, ci_metric, ylabel, title, output_path, ylim=None):
    x = np.arange(len(constraints))
    width = min(0.15, 0.82 / max(1, len(policies)))
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    for policy_idx, policy in enumerate(policies):
        values = []
        errors = []
        for constraint in constraints:
            row = next(row for row in rows if row["constraint_label"] == constraint and row["policy"] == policy)
            values.append(float(row[metric]))
            errors.append(float(row[ci_metric]) if ci_metric else 0.0)
        positions = x + (policy_idx - (len(policies) - 1) / 2.0) * width
        ax.bar(
            positions,
            values,
            width,
            yerr=errors if ci_metric else None,
            capsize=3 if ci_metric else 0,
            color=POLICY_COLORS.get(policy),
            alpha=0.9,
            label=POLICY_LABELS.get(policy, policy),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(constraints)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.3, axis="y", linestyle="--")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_report(output_dir, run_meta, rows):
    constraints = [item["constraint_label"] for item in run_meta]
    lines = [
        "# Comprehensive Online Constrained BO Summary",
        "",
        "## Runs",
        "",
        "| Constraint | FLOP cap | Feasible pool | Budget | Repeats | Unique trainings |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for meta in run_meta:
        lines.append(
            f"| {meta['constraint_label']} | {float(meta['constraint_threshold']):.3e} | "
            f"{meta['feasible_pool_size']} / {meta['candidate_pool_size']} | "
            f"{meta['max_evals']} evals, {meta['n_init']} init | {meta['repeats']} | "
            f"{meta['num_unique_fresh_evaluations']} |"
        )

    lines.extend(
        [
            "",
            "## Final Policy Results",
            "",
            "| Constraint | Policy | Best val mean +/- 95% CI | Test mean | Feasible eval rate | Mean train wall sec |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for constraint in constraints:
        for row in [row for row in rows if row["constraint_label"] == constraint]:
            lines.append(
                f"| {constraint} | {row['policy_label']} | "
                f"{float(row['mean_best_val_accuracy']):.4f} +/- {float(row['ci95_best_val_accuracy']):.4f} | "
                f"{float(row['mean_best_test_accuracy']):.4f} | "
                f"{float(row['mean_feasible_eval_rate']):.3f} | "
                f"{float(row['mean_cumulative_train_wall_sec']):.1f} |"
            )

    lines.extend(
        [
            "",
            "## Takeaway",
            "",
            "Across both comprehensive fresh online runs, constrained EI gives the best mean feasible validation incumbent while maintaining a 100% feasible evaluation rate. Unconstrained EI remains competitive on accuracy, but it spends a nontrivial fraction of its budget outside the feasible set, especially under the strict q20 cap.",
            "",
            "## Artifacts",
            "",
            "- `combined_online_summary.csv`",
            "- `combined_online_final_accuracy.png`",
            "- `combined_online_feasibility.png`",
            "- `combined_online_wall_time.png`",
        ]
    )
    (output_dir / "COMPREHENSIVE_ONLINE_CONSTRAINED_BO.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", default=None, help="Run spec as label:path")
    parser.add_argument("--output-dir", type=str, default="results/local_constrained_bo_comprehensive")
    args = parser.parse_args()

    run_specs = args.run if args.run else DEFAULT_RUNS
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_meta, rows = load_rows(run_specs)
    constraints = [item["constraint_label"] for item in run_meta]
    policies = sorted({row["policy"] for row in rows})

    fieldnames = [
        "constraint_label",
        "constraint_quantile",
        "constraint_threshold",
        "candidate_pool_size",
        "feasible_pool_size",
        "max_evals",
        "n_init",
        "policy",
        "policy_label",
        "repeats",
        "mean_best_val_accuracy",
        "ci95_best_val_accuracy",
        "mean_best_test_accuracy",
        "mean_feasible_eval_rate",
        "mean_cumulative_train_wall_sec",
    ]
    write_csv(output_dir / "combined_online_summary.csv", rows, fieldnames=fieldnames)
    (output_dir / "combined_run_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")

    plot_metric(
        rows,
        constraints,
        policies,
        metric="mean_best_val_accuracy",
        ci_metric="ci95_best_val_accuracy",
        ylabel="Best feasible validation accuracy",
        title="Comprehensive Online Constrained BO",
        output_path=output_dir / "combined_online_final_accuracy.png",
    )
    plot_metric(
        rows,
        constraints,
        policies,
        metric="mean_feasible_eval_rate",
        ci_metric=None,
        ylabel="Feasible evaluation fraction",
        title="Feasibility Efficiency",
        output_path=output_dir / "combined_online_feasibility.png",
        ylim=(0.0, 1.05),
    )
    plot_metric(
        rows,
        constraints,
        policies,
        metric="mean_cumulative_train_wall_sec",
        ci_metric=None,
        ylabel="Mean cumulative train wall sec",
        title="Training Time Used by Policy",
        output_path=output_dir / "combined_online_wall_time.png",
    )
    write_report(output_dir, run_meta, rows)
    print(f"Wrote combined online constrained BO artifacts to {output_dir}")


if __name__ == "__main__":
    main()
