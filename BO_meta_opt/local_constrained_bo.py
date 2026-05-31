import argparse
import contextlib
import csv
import io
import json
import math
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from BO_meta_opt.bo_meta_opt import attach_pretrain_cost_estimates, build_candidate_pool
from BO_meta_opt.constrained_replay import (
    POLICY_COLORS,
    POLICY_LABELS,
    choose_by_gp,
    parse_float_csv,
    write_csv,
)
from train import main as train_main


def parse_int_csv(raw):
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def build_args_namespace(args):
    return argparse.Namespace(
        min_log_lr=args.min_log_lr,
        max_log_lr=args.max_log_lr,
        num_lr_candidates=args.num_lr_candidates,
        epoch_choices=args.epoch_choices,
        dropout_choices=args.dropout_choices,
        width_scales=args.width_scales,
        weight_decay_choices=args.weight_decay_choices,
        lr_decay_gamma_choices=args.lr_decay_gamma_choices,
    )


def candidate_label(candidate):
    wd = candidate["optimizer_params"].get("weight_decay", 0.0)
    return (
        f"lr={candidate['lr']:.2e} ep={candidate['epochs']} drop={candidate['dropout_prob']:.2f} "
        f"ws={candidate['width_scale']:.2f} opt={candidate['optimizer_name']} wd={wd:.1e} "
        f"sch={candidate['scheduler_name']} ch={candidate['channels_list']} hid={candidate['hidden_list']}"
    )


def evaluate_candidate(candidate, args, repeat, eval_cache):
    cache_key = (repeat, int(candidate["candidate_id"]))
    if cache_key in eval_cache:
        return eval_cache[cache_key]

    eval_seed = int(args.seed + 1009 * repeat)
    start = time.perf_counter()
    train_kwargs = {
        "lr": candidate["lr"],
        "epochs": candidate["epochs"],
        "hidden_list": candidate["hidden_list"],
        "channels_list": candidate["channels_list"],
        "dropout_prob": candidate["dropout_prob"],
        "optimizer_name": candidate["optimizer_name"],
        "optimizer_params": candidate["optimizer_params"],
        "scheduler_name": candidate["scheduler_name"],
        "scheduler_params": candidate["scheduler_params"],
        "val_fraction": args.val_fraction,
        "seed": eval_seed,
        "train_subset_size": args.train_subset_size,
        "test_subset_size": args.test_subset_size,
        "batch_size": args.batch_size,
    }
    if args.verbose_train:
        result = train_main(**train_kwargs)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            result = train_main(**train_kwargs)
    result = dict(result)
    for key, value in candidate.items():
        result[key] = value
    result["repeat"] = int(repeat)
    result["eval_seed"] = eval_seed
    result["label"] = candidate_label(candidate)
    result["outer_wall_clock_sec"] = float(time.perf_counter() - start)
    eval_cache[cache_key] = result
    return result


def best_feasible_trial(history, threshold):
    feasible = [trial for trial in history if trial["pretrain_estimated_train_flops"] <= threshold]
    if not feasible:
        return None
    return max(feasible, key=lambda trial: float(trial["val_accuracy"]))


def select_next_candidate(
    policy,
    history,
    candidate_pool,
    candidate_features,
    costs,
    feasible_mask,
    rng,
    threshold,
    length_scale,
    noise,
    xi,
    cost_power,
):
    observed = np.array([int(trial["candidate_id"]) for trial in history], dtype=int)
    observed_mask = np.zeros(len(candidate_pool), dtype=bool)
    observed_mask[observed] = True
    unobserved = np.flatnonzero(~observed_mask)

    if policy == "random":
        return candidate_pool[int(rng.choice(unobserved))]

    if policy == "feasible_random":
        feasible_unobserved = unobserved[feasible_mask[unobserved]]
        if feasible_unobserved.size:
            return candidate_pool[int(rng.choice(feasible_unobserved))]
        return candidate_pool[int(rng.choice(unobserved))]

    values = np.full(len(candidate_pool), np.nan, dtype=float)
    for trial in history:
        values[int(trial["candidate_id"])] = float(trial["val_accuracy"])

    selected_idx = choose_by_gp(
        observed=observed,
        unobserved=unobserved,
        features=candidate_features,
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
    return candidate_pool[int(selected_idx)]


def append_trace_rows(policy, repeat, history, threshold, trace_rows):
    feasible_count = 0
    cumulative_cost = 0.0
    cumulative_wall = 0.0
    prefix = []
    for step, trial in enumerate(history, start=1):
        prefix.append(trial)
        cumulative_cost += float(trial["pretrain_estimated_train_flops"])
        cumulative_wall += float(trial["wall_clock_sec"])
        feasible_count += int(trial["pretrain_estimated_train_flops"] <= threshold)
        best = best_feasible_trial(prefix, threshold)
        trace_rows.append(
            {
                "policy": policy,
                "policy_label": POLICY_LABELS.get(policy, policy),
                "repeat": int(repeat),
                "step": int(step),
                "best_val_accuracy": float(best["val_accuracy"]) if best is not None else float("nan"),
                "best_test_accuracy": float(best["test_accuracy"]) if best is not None else float("nan"),
                "best_candidate_id": int(best["candidate_id"]) if best is not None else -1,
                "cumulative_pretrain_flops": cumulative_cost,
                "cumulative_train_wall_sec": cumulative_wall,
                "feasible_eval_rate": feasible_count / step,
                "selected_candidate_id": int(trial["candidate_id"]),
                "selected_val_accuracy": float(trial["val_accuracy"]),
                "selected_test_accuracy": float(trial["test_accuracy"]),
                "selected_pretrain_flops": float(trial["pretrain_estimated_train_flops"]),
                "selected_is_feasible": int(trial["pretrain_estimated_train_flops"] <= threshold),
            }
        )


def summarize(trace_rows, max_evals):
    final_rows = [row for row in trace_rows if int(row["step"]) == max_evals]
    grouped = defaultdict(list)
    for row in final_rows:
        grouped[row["policy"]].append(row)

    summary_rows = []
    for policy, rows in sorted(grouped.items()):
        vals = np.array([float(row["best_val_accuracy"]) for row in rows], dtype=float)
        tests = np.array([float(row["best_test_accuracy"]) for row in rows], dtype=float)
        feasible_rates = np.array([float(row["feasible_eval_rate"]) for row in rows], dtype=float)
        walls = np.array([float(row["cumulative_train_wall_sec"]) for row in rows], dtype=float)
        count = len(rows)
        ci_scale = 0.0 if count <= 1 else 1.96 / math.sqrt(count)
        summary_rows.append(
            {
                "policy": policy,
                "policy_label": POLICY_LABELS.get(policy, policy),
                "repeats": count,
                "mean_best_val_accuracy": float(np.nanmean(vals)),
                "ci95_best_val_accuracy": float(np.nanstd(vals, ddof=1) * ci_scale) if count > 1 else 0.0,
                "mean_best_test_accuracy": float(np.nanmean(tests)),
                "mean_feasible_eval_rate": float(np.nanmean(feasible_rates)),
                "mean_cumulative_train_wall_sec": float(np.nanmean(walls)),
            }
        )
    return summary_rows


def mean_ci_by_step(trace_rows, policy):
    grouped = defaultdict(list)
    for row in trace_rows:
        if row["policy"] == policy:
            grouped[int(row["step"])].append(float(row["best_val_accuracy"]))
    steps = sorted(grouped)
    means = []
    cis = []
    for step in steps:
        vals = np.asarray(grouped[step], dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            means.append(float("nan"))
            cis.append(0.0)
        elif finite.size == 1:
            means.append(float(finite[0]))
            cis.append(0.0)
        else:
            means.append(float(np.mean(finite)))
            cis.append(float(1.96 * np.std(finite, ddof=1) / math.sqrt(len(finite))))
    return np.asarray(steps), np.asarray(means), np.asarray(cis)


def plot_online_results(trace_rows, summary_rows, evaluations, threshold, output_dir):
    output_dir = Path(output_dir)
    policies = [row["policy"] for row in summary_rows]

    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for policy in policies:
        steps, means, cis = mean_ci_by_step(trace_rows, policy)
        color = POLICY_COLORS.get(policy)
        ax.plot(steps, means, label=POLICY_LABELS.get(policy, policy), color=color, linewidth=2.0)
        if np.any(cis > 0):
            ax.fill_between(steps, means - cis, means + cis, color=color, alpha=0.16, linewidth=0)
    ax.set_xlabel("Fresh training evaluations")
    ax.set_ylabel("Best feasible validation accuracy")
    ax.set_title("Online Constrained BO on Fashion-MNIST Subset")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "online_incumbent_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(summary_rows))
    vals = [float(row["mean_best_val_accuracy"]) for row in summary_rows]
    cis = [float(row["ci95_best_val_accuracy"]) for row in summary_rows]
    labels = [row["policy_label"] for row in summary_rows]
    colors = [POLICY_COLORS.get(row["policy"]) for row in summary_rows]
    axes[0].bar(x, vals, yerr=cis, color=colors, capsize=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right")
    axes[0].set_ylabel("Best feasible validation accuracy")
    axes[0].set_title("Final Online Incumbent")
    axes[0].grid(alpha=0.3, axis="y", linestyle="--")

    rates = [float(row["mean_feasible_eval_rate"]) for row in summary_rows]
    axes[1].bar(x, rates, color=colors)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=25, ha="right")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Feasible evaluation fraction")
    axes[1].set_title("Online Feasibility Efficiency")
    axes[1].grid(alpha=0.3, axis="y", linestyle="--")
    fig.tight_layout()
    fig.savefig(output_dir / "online_final_summary.png", dpi=180)
    plt.close(fig)

    costs = np.asarray([float(row["pretrain_estimated_train_flops"]) for row in evaluations], dtype=float)
    vals = np.asarray([float(row["val_accuracy"]) for row in evaluations], dtype=float)
    policies_seen = [row["policy"] for row in evaluations]
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    for policy in sorted(set(policies_seen)):
        idxs = [idx for idx, item in enumerate(policies_seen) if item == policy]
        ax.scatter(
            costs[idxs],
            vals[idxs],
            label=POLICY_LABELS.get(policy, policy),
            color=POLICY_COLORS.get(policy),
            alpha=0.72,
            s=34,
        )
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label="FLOP cap")
    ax.set_xscale("log")
    ax.set_xlabel("Estimated train FLOPs")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Fresh Evaluations: Accuracy vs Compute")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "online_accuracy_cost_scatter.png", dpi=180)
    plt.close(fig)


def write_report(output_dir, args, threshold, feasible_count, pool_size, summary_rows, best_eval):
    output_dir = Path(output_dir)
    lines = [
        "# Online Constrained BO Experiment",
        "",
        "## Protocol",
        "",
        f"- Fresh Fashion-MNIST training evaluations were run locally with train subset `{args.train_subset_size}` and test subset `{args.test_subset_size}`.",
        f"- Replay budget per policy/repeat: `{args.max_evals}` evaluations with `{args.n_init}` common feasible initial points.",
        f"- Repeats: `{args.repeats}`.",
        f"- FLOP cap: q{int(round(args.constraint_quantile * 100))} of the deterministic candidate pool cost distribution, `{threshold:.3e}`.",
        f"- Feasible candidate pool: `{feasible_count}` / `{pool_size}`.",
        "",
        "## Final Results",
        "",
        "| Policy | Best val mean +/- 95% CI | Test mean | Feasible eval rate | Mean train wall sec |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['policy_label']} | {float(row['mean_best_val_accuracy']):.4f} +/- "
            f"{float(row['ci95_best_val_accuracy']):.4f} | {float(row['mean_best_test_accuracy']):.4f} | "
            f"{float(row['mean_feasible_eval_rate']):.3f} | {float(row['mean_cumulative_train_wall_sec']):.1f} |"
        )

    lines.extend(
        [
            "",
            "## Best Fresh Evaluation",
            "",
            f"- Policy: `{best_eval['policy']}`",
            f"- Repeat: `{best_eval['repeat']}`",
            f"- Candidate id: `{best_eval['candidate_id']}`",
            f"- Validation accuracy: `{float(best_eval['val_accuracy']):.4f}`",
            f"- Test accuracy: `{float(best_eval['test_accuracy']):.4f}`",
            f"- Estimated train FLOPs: `{float(best_eval['pretrain_estimated_train_flops']):.3e}`",
            f"- Config: {best_eval['label']}",
            "",
            "## Artifacts",
            "",
            "- `online_trace.csv`: per-step online incumbents.",
            "- `online_summary.csv`: aggregate policy metrics.",
            "- `online_evaluations.jsonl`: every unique fresh training evaluation.",
            "- `online_incumbent_curves.png`: best feasible validation accuracy over time.",
            "- `online_final_summary.png`: final accuracy and feasibility bars.",
            "- `online_accuracy_cost_scatter.png`: fresh evaluation accuracy/cost scatter.",
        ]
    )
    (output_dir / "ONLINE_CONSTRAINED_BO_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=str, default="results/local_constrained_bo")
    parser.add_argument("--policies", type=str, default="random,feasible_random,ei,constrained_ei,ei_per_cost")
    parser.add_argument("--max-evals", type=int, default=12)
    parser.add_argument("--n-init", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--constraint-quantile", type=float, default=0.30)
    parser.add_argument("--train-subset-size", type=int, default=768)
    parser.add_argument("--test-subset-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--verbose-train", action="store_true")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--min-log-lr", type=float, default=-4.5)
    parser.add_argument("--max-log-lr", type=float, default=-2.0)
    parser.add_argument("--num-lr-candidates", type=int, default=5)
    parser.add_argument("--epoch-choices", type=str, default="1,2")
    parser.add_argument("--dropout-choices", type=str, default="0.0,0.2")
    parser.add_argument("--width-scales", type=str, default="0.5,0.75")
    parser.add_argument("--weight-decay-choices", type=str, default="0.0,1e-4")
    parser.add_argument("--lr-decay-gamma-choices", type=str, default="0.95")
    parser.add_argument("--length-scale", type=float, default=0.35)
    parser.add_argument("--noise", type=float, default=1e-5)
    parser.add_argument("--xi", type=float, default=0.01)
    parser.add_argument("--cost-power", type=float, default=1.0)
    args = parser.parse_args()

    if args.n_init >= args.max_evals:
        raise ValueError("--n-init must be smaller than --max-evals")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_pool, candidate_features = build_candidate_pool(build_args_namespace(args))
    attach_pretrain_cost_estimates(
        candidate_pool,
        val_fraction=args.val_fraction,
        trainset_size=args.train_subset_size,
    )
    costs = np.asarray([candidate["pretrain_estimated_train_flops"] for candidate in candidate_pool], dtype=float)
    threshold = float(np.quantile(costs, args.constraint_quantile))
    feasible_mask = costs <= threshold
    feasible_indices = np.flatnonzero(feasible_mask)
    if len(feasible_indices) < args.n_init:
        raise ValueError("The FLOP cap leaves too few feasible candidates for initialization.")

    policies = [part.strip() for part in args.policies.split(",") if part.strip()]
    eval_cache = {}
    trace_rows = []
    evaluation_rows = []
    run_started = datetime.now(UTC).isoformat()

    print(
        f"candidate_pool={len(candidate_pool)} feasible={len(feasible_indices)} "
        f"threshold={threshold:.3e} policies={policies}",
        flush=True,
    )

    for repeat in range(args.repeats):
        init_rng = np.random.default_rng(args.seed + repeat)
        init_indices = [int(idx) for idx in init_rng.choice(feasible_indices, size=args.n_init, replace=False)]
        for policy_idx, policy in enumerate(policies):
            rng = np.random.default_rng(args.seed + 10007 * repeat + 104729 * policy_idx)
            history = []
            print(f"repeat={repeat} policy={policy}", flush=True)
            for idx in init_indices:
                trial = evaluate_candidate(candidate_pool[idx], args, repeat, eval_cache)
                history.append(trial)
            while len(history) < args.max_evals:
                candidate = select_next_candidate(
                    policy=policy,
                    history=history,
                    candidate_pool=candidate_pool,
                    candidate_features=candidate_features,
                    costs=costs,
                    feasible_mask=feasible_mask,
                    rng=rng,
                    threshold=threshold,
                    length_scale=args.length_scale,
                    noise=args.noise,
                    xi=args.xi,
                    cost_power=args.cost_power,
                )
                trial = evaluate_candidate(candidate, args, repeat, eval_cache)
                history.append(trial)
                print(
                    f"  step={len(history)}/{args.max_evals} val={trial['val_accuracy']:.4f} "
                    f"feasible={trial['pretrain_estimated_train_flops'] <= threshold}",
                    flush=True,
                )
            append_trace_rows(policy, repeat, history, threshold, trace_rows)
            for trial in history:
                evaluation_rows.append(
                    {
                        "policy": policy,
                        "repeat": int(repeat),
                        "candidate_id": int(trial["candidate_id"]),
                        "val_accuracy": float(trial["val_accuracy"]),
                        "test_accuracy": float(trial["test_accuracy"]),
                        "val_loss": float(trial["val_loss"]),
                        "test_loss": float(trial["test_loss"]),
                        "pretrain_estimated_train_flops": float(trial["pretrain_estimated_train_flops"]),
                        "estimated_train_flops": float(trial["estimated_train_flops"]),
                        "wall_clock_sec": float(trial["wall_clock_sec"]),
                        "lr": float(trial["lr"]),
                        "epochs": int(trial["epochs"]),
                        "dropout_prob": float(trial["dropout_prob"]),
                        "optimizer_name": trial["optimizer_name"],
                        "optimizer_params": trial["optimizer_params"],
                        "scheduler_name": trial["scheduler_name"],
                        "scheduler_params": trial["scheduler_params"],
                        "channels_list": trial["channels_list"],
                        "hidden_list": trial["hidden_list"],
                        "label": trial["label"],
                    }
                )

    unique_evaluations = {}
    for row in evaluation_rows:
        unique_evaluations.setdefault((row["repeat"], row["candidate_id"]), row)
    unique_evaluation_rows = list(unique_evaluations.values())
    summary_rows = summarize(trace_rows, max_evals=args.max_evals)
    best_eval = max(
        [row for row in unique_evaluation_rows if row["pretrain_estimated_train_flops"] <= threshold],
        key=lambda row: float(row["val_accuracy"]),
    )

    write_csv(output_dir / "online_trace.csv", trace_rows)
    write_csv(output_dir / "online_summary.csv", summary_rows)
    with (output_dir / "online_evaluations.jsonl").open("w", encoding="utf-8") as handle:
        for row in unique_evaluation_rows:
            handle.write(json.dumps(row) + "\n")
    run_summary = {
        "started_at": run_started,
        "finished_at": datetime.now(UTC).isoformat(),
        "candidate_pool_size": len(candidate_pool),
        "feasible_pool_size": int(len(feasible_indices)),
        "constraint_quantile": args.constraint_quantile,
        "constraint_threshold": threshold,
        "max_evals": args.max_evals,
        "n_init": args.n_init,
        "repeats": args.repeats,
        "policies": policies,
        "num_unique_fresh_evaluations": len(unique_evaluation_rows),
        "best_feasible_fresh_evaluation": best_eval,
    }
    (output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
    plot_online_results(trace_rows, summary_rows, unique_evaluation_rows, threshold, output_dir)
    write_report(output_dir, args, threshold, len(feasible_indices), len(candidate_pool), summary_rows, best_eval)
    print(f"Wrote online constrained BO artifacts to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
