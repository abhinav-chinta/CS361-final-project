from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train import main as train_main


def parse_csv_ints(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def load_trials(path: Path) -> list[dict[str, object]]:
    trials = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                trials.append(json.loads(line))
    return trials


def config_key(trial: dict[str, object]) -> tuple[object, ...]:
    return (
        tuple(trial["channels_list"]),
        tuple(trial["hidden_list"]),
        float(trial["dropout_prob"]),
        str(trial["optimizer_name"]),
        json.dumps(trial["optimizer_params"], sort_keys=True),
        str(trial["scheduler_name"]),
        json.dumps(trial["scheduler_params"], sort_keys=True),
        float(trial["lr"]),
    )


def select_finalists(trials: list[dict[str, object]], top_k: int) -> list[dict[str, object]]:
    selected = []
    seen = set()
    for trial in sorted(trials, key=lambda row: float(row["val_accuracy"]), reverse=True):
        key = config_key(trial)
        if key in seen:
            continue
        seen.add(key)
        selected.append(trial)
        if len(selected) >= top_k:
            break
    return selected


def shard_items(items: list[dict[str, object]], shard_index: int, num_shards: int) -> list[dict[str, object]]:
    return [item for idx, item in enumerate(items) if idx % num_shards == shard_index]


def train_kwargs_for(trial: dict[str, object], args: argparse.Namespace, seed: int) -> dict[str, object]:
    kwargs = {
        "lr": float(trial["lr"]),
        "epochs": int(args.epochs),
        "hidden_list": [int(v) for v in trial["hidden_list"]],
        "channels_list": [int(v) for v in trial["channels_list"]],
        "dropout_prob": float(trial["dropout_prob"]),
        "optimizer_name": str(trial["optimizer_name"]),
        "optimizer_params": dict(trial.get("optimizer_params") or {}),
        "scheduler_name": str(trial["scheduler_name"]),
        "scheduler_params": dict(trial.get("scheduler_params") or {}),
        "val_fraction": float(args.val_fraction),
        "seed": int(seed),
    }
    signature = inspect.signature(train_main)
    if "train_subset_size" in signature.parameters and args.train_subset_size is not None:
        kwargs["train_subset_size"] = args.train_subset_size
    if "test_subset_size" in signature.parameters and args.test_subset_size is not None:
        kwargs["test_subset_size"] = args.test_subset_size
    if "batch_size" in signature.parameters:
        kwargs["batch_size"] = args.batch_size
    return kwargs


def run_one(finalist_rank: int, trial: dict[str, object], seed: int, args: argparse.Namespace) -> tuple[dict[str, object], list[dict[str, object]]]:
    result = train_main(**train_kwargs_for(trial, args, seed))
    run_id = f"rank{finalist_rank:02d}_candidate{int(trial['candidate_id'])}_seed{seed}"
    summary = {
        "run_id": run_id,
        "finalist_rank": finalist_rank,
        "source_candidate_id": int(trial["candidate_id"]),
        "seed": int(seed),
        "source_val_accuracy": float(trial["val_accuracy"]),
        "source_test_accuracy": float(trial["test_accuracy"]),
        "source_epochs": int(trial["epochs"]),
        "retrain_epochs": int(args.epochs),
        "lr": float(result["lr"]),
        "dropout_prob": float(result["dropout_prob"]),
        "optimizer": str(result["optimizer_name"]),
        "optimizer_params": json.dumps(result["optimizer_params"], sort_keys=True),
        "scheduler": str(result["scheduler_name"]),
        "scheduler_params": json.dumps(result["scheduler_params"], sort_keys=True),
        "channels_list": ",".join(str(v) for v in result["channels_list"]),
        "hidden_list": ",".join(str(v) for v in result["hidden_list"]),
        "best_val_accuracy": max(float(row["val_accuracy"]) for row in result["epoch_metrics"]),
        "final_val_accuracy": float(result["val_accuracy"]),
        "final_val_loss": float(result["val_loss"]),
        "test_accuracy": float(result["test_accuracy"]),
        "test_loss": float(result["test_loss"]),
        "wall_clock_sec": float(result["wall_clock_sec"]),
        "param_count": int(result["param_count"]),
        "estimated_train_flops": float(result["estimated_train_flops"]),
    }
    traces = []
    for row in result["epoch_metrics"]:
        traces.append(
            {
                "run_id": run_id,
                "finalist_rank": finalist_rank,
                "source_candidate_id": int(trial["candidate_id"]),
                "seed": int(seed),
                "optimizer": str(result["optimizer_name"]),
                "epoch": int(row["epoch"]),
                "train_loss": float(row["train_loss"]),
                "train_accuracy": float(row["train_accuracy"]),
                "val_loss": float(row["val_loss"]),
                "val_accuracy": float(row["val_accuracy"]),
                "lr": float(row["lr"]),
            }
        )
    return summary, traces


def run_shard(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    finalists = select_finalists(load_trials(Path(args.input)), args.top_k)
    seeds = parse_csv_ints(args.seeds)
    jobs = []
    for rank, trial in enumerate(finalists, start=1):
        for seed in seeds:
            jobs.append({"rank": rank, "trial": trial, "seed": seed})
    jobs = shard_items(jobs, args.shard_index, args.num_shards)

    summaries = []
    traces = []
    for idx, job in enumerate(jobs, start=1):
        trial = job["trial"]
        print(
            f"[{idx:02d}/{len(jobs):02d}] rank={job['rank']} candidate={trial['candidate_id']} "
            f"optimizer={trial['optimizer_name']} seed={job['seed']}",
            flush=True,
        )
        summary, run_traces = run_one(int(job["rank"]), trial, int(job["seed"]), args)
        summaries.append(summary)
        traces.extend(run_traces)
        pd.DataFrame(summaries).to_csv(output_dir / f"topk_retrain_summary_shard{args.shard_index}.csv", index=False)
        pd.DataFrame(traces).to_csv(output_dir / f"topk_retrain_traces_shard{args.shard_index}.csv", index=False)

    (output_dir / f"run_config_shard{args.shard_index}.json").write_text(
        json.dumps(vars(args), indent=2) + "\n",
        encoding="utf-8",
    )


def read_sharded_csv(output_dir: Path, pattern: str) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in sorted(output_dir.glob(pattern))]
    if not frames:
        raise FileNotFoundError(f"no files matched {output_dir / pattern}")
    return pd.concat(frames, ignore_index=True)


def aggregate(output_dir: Path) -> None:
    summary = read_sharded_csv(output_dir, "topk_retrain_summary_shard*.csv")
    traces = read_sharded_csv(output_dir, "topk_retrain_traces_shard*.csv")
    summary.to_csv(output_dir / "topk_retrain_summary.csv", index=False)
    traces.to_csv(output_dir / "topk_retrain_traces.csv", index=False)

    finalist_summary = (
        summary.groupby(["finalist_rank", "source_candidate_id", "optimizer", "channels_list", "hidden_list"], as_index=False)
        .agg(
            runs=("run_id", "count"),
            source_val_accuracy=("source_val_accuracy", "first"),
            source_test_accuracy=("source_test_accuracy", "first"),
            mean_best_val_accuracy=("best_val_accuracy", "mean"),
            std_best_val_accuracy=("best_val_accuracy", "std"),
            mean_test_accuracy=("test_accuracy", "mean"),
            std_test_accuracy=("test_accuracy", "std"),
            median_wall_clock_sec=("wall_clock_sec", "median"),
            median_train_flops=("estimated_train_flops", "median"),
        )
        .sort_values("mean_test_accuracy", ascending=False)
    )
    finalist_summary.to_csv(output_dir / "finalist_summary.csv", index=False)
    make_plots(summary, traces, finalist_summary, output_dir)
    write_report(summary, finalist_summary, output_dir)


def make_plots(summary: pd.DataFrame, traces: pd.DataFrame, finalist_summary: pd.DataFrame, output_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    labels = [f"r{int(row.finalist_rank)}\\n#{int(row.source_candidate_id)}" for row in finalist_summary.itertuples()]
    x = np.arange(len(finalist_summary))
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.bar(x - 0.18, finalist_summary["source_test_accuracy"], width=0.36, label="Source test", color="#adb5bd")
    ax.bar(x + 0.18, finalist_summary["mean_test_accuracy"], width=0.36, yerr=finalist_summary["std_test_accuracy"].fillna(0.0), capsize=3, label="Retrained test", color="#1d4ed8")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel("Test accuracy")
    ax.set_title("BO Top-k Finalist Retraining")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "topk_retrain_test_accuracy.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    for rank, group in traces.groupby("finalist_rank"):
        curve = group.groupby("epoch", as_index=False).agg(val_accuracy=("val_accuracy", "mean"))
        ax.plot(curve["epoch"], curve["val_accuracy"], marker="o", label=f"rank {rank}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Retraining Validation Curves")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "topk_retrain_validation_curves.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.scatter(summary["source_val_accuracy"], summary["test_accuracy"], c=summary["finalist_rank"], cmap="viridis", s=58)
    ax.set_xlabel("Original BO validation accuracy")
    ax.set_ylabel("Retrained test accuracy")
    ax.set_title("Validation-to-Test Transfer for BO Finalists")
    fig.tight_layout()
    fig.savefig(output_dir / "topk_retrain_val_test_transfer.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.scatter(summary["estimated_train_flops"], summary["test_accuracy"], c=summary["wall_clock_sec"], cmap="plasma", s=58)
    ax.set_xscale("log")
    ax.set_xlabel("Estimated train FLOPs")
    ax.set_ylabel("Retrained test accuracy")
    ax.set_title("Finalist Accuracy / Compute Tradeoff")
    fig.tight_layout()
    fig.savefig(output_dir / "topk_retrain_accuracy_compute.png", dpi=180)
    plt.close(fig)


def write_report(summary: pd.DataFrame, finalist_summary: pd.DataFrame, output_dir: Path) -> None:
    best = finalist_summary.iloc[0]
    lines = [
        "# BO Top-k Finalist Retraining",
        "",
        "This experiment takes the strongest validation configurations from the 500-trial BO run and retrains them for a longer, matched epoch budget across multiple seeds. The goal is to check whether short-run BO winners remain strong when promoted to a higher-fidelity training budget and evaluated on the held-out test set.",
        "",
        "## Finalist Summary",
        "",
        finalist_summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        f"Best retrained finalist: rank `{int(best['finalist_rank'])}` / candidate `{int(best['source_candidate_id'])}` with mean test accuracy `{float(best['mean_test_accuracy']):.4f}`.",
        "",
        "## Run Count",
        "",
        f"Completed retraining runs: {len(summary)}.",
        "",
        "## Artifacts",
        "",
        "- `topk_retrain_summary.csv`",
        "- `topk_retrain_traces.csv`",
        "- `finalist_summary.csv`",
        "- `topk_retrain_test_accuracy.png`",
        "- `topk_retrain_validation_curves.png`",
        "- `topk_retrain_val_test_transfer.png`",
        "- `topk_retrain_accuracy_compute.png`",
    ]
    (output_dir / "BO_TOPK_FINALIST_RETRAINING_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrain top-k BO finalists at a longer fidelity.")
    parser.add_argument("--input", default="results/bo_large_scale_run_01/trials.jsonl")
    parser.add_argument("--output-dir", default="results/bo_topk_finalist_retraining")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--seeds", default="10,11,12")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--train-subset-size", type=int, default=None)
    parser.add_argument("--test-subset-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    parsed = parse_args()
    out = Path(parsed.output_dir)
    if parsed.aggregate_only:
        aggregate(out)
    else:
        run_shard(parsed)
