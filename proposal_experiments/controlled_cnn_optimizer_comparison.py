from __future__ import annotations

import argparse
import json
import math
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


OPTIMIZER_CONFIGS = {
    "adam": {
        "lr": 1e-3,
        "optimizer_params": {"beta1": 0.9, "beta2": 0.999, "weight_decay": 0.0},
        "scheduler_name": "cosine",
        "scheduler_params": {"eta_min": 0.0},
    },
    "adamw": {
        "lr": 1e-3,
        "optimizer_params": {"beta1": 0.9, "beta2": 0.999, "weight_decay": 1e-4},
        "scheduler_name": "cosine",
        "scheduler_params": {"eta_min": 0.0},
    },
    "sgd": {
        "lr": 5e-2,
        "optimizer_params": {"momentum": 0.9, "weight_decay": 1e-4, "nesterov": True},
        "scheduler_name": "cosine",
        "scheduler_params": {"eta_min": 0.0},
    },
    "rmsprop": {
        "lr": 1e-3,
        "optimizer_params": {"momentum": 0.9, "alpha": 0.99, "weight_decay": 1e-4},
        "scheduler_name": "cosine",
        "scheduler_params": {"eta_min": 0.0},
    },
}


def parse_csv_ints(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_int_list(raw: str) -> list[int]:
    return parse_csv_ints(raw)


def build_jobs(args: argparse.Namespace) -> list[dict[str, object]]:
    seeds = parse_csv_ints(args.seeds)
    optimizers = [part.strip() for part in args.optimizers.split(",") if part.strip()]
    jobs = []
    for seed in seeds:
        for optimizer in optimizers:
            if optimizer not in OPTIMIZER_CONFIGS:
                raise ValueError(f"Unknown optimizer `{optimizer}`")
            jobs.append({"seed": seed, "optimizer": optimizer})
    return jobs


def shard_jobs(jobs: list[dict[str, object]], shard_index: int, num_shards: int) -> list[dict[str, object]]:
    return [job for idx, job in enumerate(jobs) if idx % num_shards == shard_index]


def run_job(job: dict[str, object], args: argparse.Namespace) -> tuple[dict[str, object], list[dict[str, object]]]:
    optimizer = str(job["optimizer"])
    seed = int(job["seed"])
    config = OPTIMIZER_CONFIGS[optimizer]
    result = train_main(
        lr=float(config["lr"]),
        epochs=args.epochs,
        hidden_list=parse_int_list(args.hidden_list),
        channels_list=parse_int_list(args.channels_list),
        dropout_prob=args.dropout_prob,
        optimizer_name=optimizer,
        optimizer_params=dict(config["optimizer_params"]),
        scheduler_name=str(config["scheduler_name"]),
        scheduler_params=dict(config["scheduler_params"]),
        val_fraction=args.val_fraction,
        seed=seed,
        train_subset_size=args.train_subset_size,
        test_subset_size=args.test_subset_size,
        batch_size=args.batch_size,
    )

    run_id = f"{optimizer}_seed{seed}"
    summary = {
        "run_id": run_id,
        "optimizer": optimizer,
        "seed": seed,
        "lr": float(result["lr"]),
        "epochs": int(result["epochs"]),
        "dropout_prob": float(result["dropout_prob"]),
        "channels_list": ",".join(str(v) for v in result["channels_list"]),
        "hidden_list": ",".join(str(v) for v in result["hidden_list"]),
        "optimizer_params": json.dumps(result["optimizer_params"], sort_keys=True),
        "scheduler_name": str(result["scheduler_name"]),
        "scheduler_params": json.dumps(result["scheduler_params"], sort_keys=True),
        "best_val_accuracy": max(float(row["val_accuracy"]) for row in result["epoch_metrics"]),
        "final_val_accuracy": float(result["val_accuracy"]),
        "final_val_loss": float(result["val_loss"]),
        "test_accuracy": float(result["test_accuracy"]),
        "test_loss": float(result["test_loss"]),
        "wall_clock_sec": float(result["wall_clock_sec"]),
        "param_count": int(result["param_count"]),
        "estimated_train_flops": float(result["estimated_train_flops"]),
        "estimated_macs_per_forward": float(result["estimated_macs_per_forward"]),
        "train_subset_size": int(result.get("train_subset_size", args.train_subset_size or 60000)),
        "test_subset_size": int(result.get("test_subset_size", args.test_subset_size or 10000)),
        "batch_size": int(result.get("batch_size", args.batch_size)),
    }

    traces = []
    for row in result["epoch_metrics"]:
        traces.append(
            {
                "run_id": run_id,
                "optimizer": optimizer,
                "seed": seed,
                "epoch": int(row["epoch"]),
                "train_loss": float(row["train_loss"]),
                "train_accuracy": float(row["train_accuracy"]),
                "val_loss": float(row["val_loss"]),
                "val_accuracy": float(row["val_accuracy"]),
                "lr": float(row["lr"]),
            }
        )
    return summary, traces


def read_sharded_csv(output_dir: Path, pattern: str) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in sorted(output_dir.glob(pattern))]
    if not frames:
        raise FileNotFoundError(f"no files matched {output_dir / pattern}")
    return pd.concat(frames, ignore_index=True)


def aggregate(output_dir: Path) -> None:
    summary = read_sharded_csv(output_dir, "controlled_cnn_summary_shard*.csv")
    traces = read_sharded_csv(output_dir, "controlled_cnn_traces_shard*.csv")
    summary.to_csv(output_dir / "controlled_cnn_optimizer_summary.csv", index=False)
    traces.to_csv(output_dir / "controlled_cnn_optimizer_traces.csv", index=False)

    optimizer_summary = (
        summary.groupby("optimizer", as_index=False)
        .agg(
            runs=("run_id", "count"),
            mean_test_accuracy=("test_accuracy", "mean"),
            std_test_accuracy=("test_accuracy", "std"),
            mean_best_val_accuracy=("best_val_accuracy", "mean"),
            mean_final_val_accuracy=("final_val_accuracy", "mean"),
            median_wall_clock_sec=("wall_clock_sec", "median"),
            median_train_flops=("estimated_train_flops", "median"),
            mean_param_count=("param_count", "mean"),
        )
        .sort_values("mean_test_accuracy", ascending=False)
    )
    optimizer_summary.to_csv(output_dir / "optimizer_summary.csv", index=False)
    make_plots(summary, traces, optimizer_summary, output_dir)
    write_report(summary, optimizer_summary, output_dir)


def make_plots(
    summary: pd.DataFrame,
    traces: pd.DataFrame,
    optimizer_summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    order = ["adam", "adamw", "sgd", "rmsprop"]
    present = [opt for opt in order if opt in set(summary["optimizer"])]

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    data = [summary.loc[summary["optimizer"] == opt, "test_accuracy"].to_numpy() for opt in present]
    ax.boxplot(data, tick_labels=present, showfliers=False)
    ax.scatter(
        np.repeat(np.arange(1, len(present) + 1), [len(values) for values in data]),
        np.concatenate(data),
        s=24,
        alpha=0.7,
        color="#1d3557",
    )
    ax.set_ylabel("Test accuracy")
    ax.set_title("Controlled CNN Optimizer Comparison")
    fig.tight_layout()
    fig.savefig(output_dir / "controlled_cnn_test_accuracy_boxplot.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    for optimizer in present:
        curve = (
            traces[traces["optimizer"] == optimizer]
            .groupby("epoch", as_index=False)
            .agg(mean_val_accuracy=("val_accuracy", "mean"), std_val_accuracy=("val_accuracy", "std"))
        )
        x = curve["epoch"].to_numpy()
        y = curve["mean_val_accuracy"].to_numpy()
        err = curve["std_val_accuracy"].fillna(0.0).to_numpy()
        ax.plot(x, y, marker="o", label=optimizer)
        ax.fill_between(x, y - err, y + err, alpha=0.14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Mean Validation Accuracy by Optimizer")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "controlled_cnn_validation_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    axes[0].bar(optimizer_summary["optimizer"], optimizer_summary["median_wall_clock_sec"], color="#0b7285")
    axes[0].set_ylabel("Median wall time (s)")
    axes[0].set_title("Runtime")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(optimizer_summary["optimizer"], optimizer_summary["median_train_flops"], color="#f59f00")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Median estimated train FLOPs")
    axes[1].set_title("Compute")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_dir / "controlled_cnn_runtime_compute.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    ax.scatter(summary["wall_clock_sec"], summary["test_accuracy"], c=summary["estimated_train_flops"], cmap="viridis", s=54)
    for _, row in summary.iterrows():
        ax.text(float(row["wall_clock_sec"]), float(row["test_accuracy"]), str(row["optimizer"]), fontsize=7, alpha=0.7)
    ax.set_xlabel("Wall-clock seconds")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy / Runtime Tradeoff")
    fig.tight_layout()
    fig.savefig(output_dir / "controlled_cnn_accuracy_runtime_scatter.png", dpi=180)
    plt.close(fig)


def write_report(summary: pd.DataFrame, optimizer_summary: pd.DataFrame, output_dir: Path) -> None:
    best = optimizer_summary.iloc[0]
    lines = [
        "# Controlled CNN Optimizer Comparison",
        "",
        "This experiment fixes the CNN architecture, dropout, scheduler family, train/validation split, and epoch budget, then varies only the inner optimizer family across multiple initialization seeds.",
        "",
        "## Optimizer Summary",
        "",
        optimizer_summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        f"Best mean test accuracy: `{best['optimizer']}` with `{float(best['mean_test_accuracy']):.4f}`.",
        "",
        "## Run Count",
        "",
        f"Completed runs: {len(summary)}.",
        "",
        "## Artifacts",
        "",
        "- `controlled_cnn_optimizer_summary.csv`",
        "- `controlled_cnn_optimizer_traces.csv`",
        "- `optimizer_summary.csv`",
        "- `controlled_cnn_test_accuracy_boxplot.png`",
        "- `controlled_cnn_validation_curves.png`",
        "- `controlled_cnn_runtime_compute.png`",
        "- `controlled_cnn_accuracy_runtime_scatter.png`",
    ]
    (output_dir / "CONTROLLED_CNN_OPTIMIZER_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_shard(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = shard_jobs(build_jobs(args), args.shard_index, args.num_shards)
    summaries = []
    traces = []
    for idx, job in enumerate(jobs, start=1):
        print(f"[{idx:02d}/{len(jobs):02d}] optimizer={job['optimizer']} seed={job['seed']}", flush=True)
        summary, run_traces = run_job(job, args)
        summaries.append(summary)
        traces.extend(run_traces)
        pd.DataFrame(summaries).to_csv(output_dir / f"controlled_cnn_summary_shard{args.shard_index}.csv", index=False)
        pd.DataFrame(traces).to_csv(output_dir / f"controlled_cnn_traces_shard{args.shard_index}.csv", index=False)

    config = vars(args).copy()
    (output_dir / f"run_config_shard{args.shard_index}.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a controlled Fashion-MNIST CNN optimizer comparison.")
    parser.add_argument("--output-dir", default="results/controlled_cnn_optimizer")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--optimizers", default="adam,adamw,sgd,rmsprop")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--channels-list", default="1,32,64")
    parser.add_argument("--hidden-list", default="128")
    parser.add_argument("--dropout-prob", type=float, default=0.2)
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
