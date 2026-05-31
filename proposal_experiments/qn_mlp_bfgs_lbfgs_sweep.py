from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "QN_methods" / "scripts" / "train_fashion_mnist.py"


@dataclass(frozen=True)
class SweepConfig:
    qn: str
    mode: str
    hidden_dim: int
    subset_size: int
    batch_size: int
    bfgs_iters: int
    grad_tol: float
    lbfgs_m: int
    adam_steps: int
    adam_lr: float

    @property
    def name(self) -> str:
        return f"{self.qn}_{self.mode}_h{self.hidden_dim}_n{self.subset_size}"


def parse_csv_ints(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def build_configs(profile: str) -> list[SweepConfig]:
    if profile == "smoke":
        return [
            SweepConfig("bfgs", "deterministic", 12, 1000, 128, 10, 1e-4, 10, 30, 1e-2),
            SweepConfig("lbfgs", "deterministic", 32, 1000, 128, 10, 1e-4, 10, 30, 1e-2),
        ]
    return [
        SweepConfig("bfgs", "deterministic", 12, 2000, 128, 80, 1e-4, 10, 240, 1e-2),
        SweepConfig("bfgs", "stochastic", 12, 2000, 128, 80, 1e-4, 10, 240, 1e-2),
        SweepConfig("lbfgs", "deterministic", 64, 3000, 256, 100, 1e-4, 20, 240, 1e-2),
        SweepConfig("lbfgs", "stochastic", 64, 3000, 256, 100, 1e-4, 20, 240, 1e-2),
    ]


def build_jobs(args: argparse.Namespace) -> list[tuple[SweepConfig, int]]:
    seeds = parse_csv_ints(args.seeds)
    return [(config, seed) for config in build_configs(args.profile) for seed in seeds]


def shard_jobs(jobs: list[tuple[SweepConfig, int]], shard_index: int, num_shards: int) -> list[tuple[SweepConfig, int]]:
    return [job for idx, job in enumerate(jobs) if idx % num_shards == shard_index]


def run_config(config: SweepConfig, seed: int, output_dir: Path, device: str) -> Path:
    metrics_dir = output_dir / "metrics"
    logs_dir = output_dir / "logs"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / f"{config.name}_seed{seed}.json"
    log_path = logs_dir / f"{config.name}_seed{seed}.log"
    if metrics_path.exists():
        print(f"skipping existing {metrics_path}", flush=True)
        return metrics_path

    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--seed",
        str(seed),
        "--subset-size",
        str(config.subset_size),
        "--hidden-dim",
        str(config.hidden_dim),
        "--qn",
        config.qn,
        "--mode",
        config.mode,
        "--batch-size",
        str(config.batch_size),
        "--bfgs-iters",
        str(config.bfgs_iters),
        "--bfgs-grad-tol",
        str(config.grad_tol),
        "--lbfgs-m",
        str(config.lbfgs_m),
        "--adam-steps",
        str(config.adam_steps),
        "--adam-lr",
        str(config.adam_lr),
        "--save-metrics",
        str(metrics_path),
        "--flops",
        "proxy",
        "--device",
        device,
    ]
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(cmd) + "\n")
        handle.flush()
        subprocess.run(cmd, cwd=REPO_ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
    return metrics_path


def flatten_metrics(metrics_path: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    config = payload["config"]
    rows = []
    for family in ["qn", "adam"]:
        block = payload[family]
        method = block["method"] if family == "qn" else "adam"
        rows.append(
            {
                "run_id": metrics_path.stem,
                "metrics_file": str(metrics_path),
                "comparison_role": family,
                "method": method,
                "qn_method": payload["qn"]["method"],
                "mode": config["mode"],
                "seed": int(config["seed"]),
                "hidden_dim": int(config["hidden_dim"]),
                "subset_size": int(config["subset_size"]),
                "batch_size": int(config["batch_size"]),
                "param_count": int(config["param_count"]),
                "final_loss": float(block.get("final_obj_loss", block.get("final_loss"))),
                "final_grad_norm": float(block.get("final_grad_norm", np.nan)),
                "loss_evals": int(block.get("loss_evals", block.get("steps", 0))),
                "grad_evals": int(block.get("grad_evals", block.get("steps", 0))),
                "images_seen": int(block["images_seen"]),
                "wall_time_s": float(block["wall_time_s"]),
                "train_acc": float(block["train_acc"]),
                "test_acc": float(block["test_acc"]),
                "compute_proxy": int(block["compute_proxy"]),
            }
        )

    trace_rows = []
    for method_key in ["qn", "adam"]:
        curve = payload["curves"][method_key]
        method = payload["qn"]["method"] if method_key == "qn" else "adam"
        for i, iteration in enumerate(curve["iter"]):
            trace_rows.append(
                {
                    "run_id": metrics_path.stem,
                    "comparison_role": method_key,
                    "method": method,
                    "qn_method": payload["qn"]["method"],
                    "mode": config["mode"],
                    "seed": int(config["seed"]),
                    "hidden_dim": int(config["hidden_dim"]),
                    "subset_size": int(config["subset_size"]),
                    "iteration": int(iteration),
                    "wall_time_s": float(curve["wall_time_s"][i]),
                    "compute_proxy": float(curve["compute_proxy"][i]),
                    "train_loss": float(curve["train_loss"][i]),
                    "train_acc": float(curve["train_acc"][i]),
                }
            )
    return rows, trace_rows


def run_shard(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = shard_jobs(build_jobs(args), args.shard_index, args.num_shards)
    all_rows = []
    all_trace_rows = []
    for idx, (config, seed) in enumerate(jobs, start=1):
        print(f"[{idx:02d}/{len(jobs):02d}] {config.name} seed={seed}", flush=True)
        metrics_path = run_config(config, seed, output_dir, args.device)
        rows, traces = flatten_metrics(metrics_path)
        all_rows.extend(rows)
        all_trace_rows.extend(traces)
        pd.DataFrame(all_rows).to_csv(output_dir / f"qn_mlp_summary_shard{args.shard_index}.csv", index=False)
        pd.DataFrame(all_trace_rows).to_csv(output_dir / f"qn_mlp_traces_shard{args.shard_index}.csv", index=False)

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
    summary = read_sharded_csv(output_dir, "qn_mlp_summary_shard*.csv")
    traces = read_sharded_csv(output_dir, "qn_mlp_traces_shard*.csv")
    summary.to_csv(output_dir / "qn_mlp_optimizer_summary.csv", index=False)
    traces.to_csv(output_dir / "qn_mlp_optimizer_traces.csv", index=False)

    method_summary = (
        summary.groupby(["mode", "qn_method", "comparison_role", "method", "hidden_dim"], as_index=False)
        .agg(
            runs=("run_id", "count"),
            mean_test_acc=("test_acc", "mean"),
            std_test_acc=("test_acc", "std"),
            median_final_loss=("final_loss", "median"),
            median_wall_time_s=("wall_time_s", "median"),
            median_images_seen=("images_seen", "median"),
            median_grad_evals=("grad_evals", "median"),
            median_compute_proxy=("compute_proxy", "median"),
        )
        .sort_values(["mode", "qn_method", "comparison_role"])
    )
    method_summary.to_csv(output_dir / "method_summary.csv", index=False)
    make_plots(summary, traces, method_summary, output_dir)
    write_report(summary, method_summary, output_dir)


def make_plots(summary: pd.DataFrame, traces: pd.DataFrame, method_summary: pd.DataFrame, output_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    label_order = method_summary.copy()
    label_order["label"] = label_order.apply(
        lambda row: f"{row['method']}\\n{row['mode']}\\nh{int(row['hidden_dim'])}",
        axis=1,
    )
    fig, ax = plt.subplots(figsize=(12.0, 5.6))
    x = np.arange(len(label_order))
    ax.bar(x, label_order["mean_test_acc"], yerr=label_order["std_test_acc"].fillna(0.0), capsize=3, color="#1d4ed8")
    ax.set_xticks(x)
    ax.set_xticklabels(label_order["label"], rotation=35, ha="right")
    ax.set_ylabel("Mean test accuracy")
    ax.set_title("Fashion-MNIST MLP: Quasi-Newton vs Adam")
    fig.tight_layout()
    fig.savefig(output_dir / "qn_mlp_test_accuracy.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    axes[0].scatter(summary["wall_time_s"], summary["test_acc"], c=summary["hidden_dim"], cmap="viridis", s=56)
    axes[0].set_xlabel("Wall-clock seconds")
    axes[0].set_ylabel("Test accuracy")
    axes[0].set_title("Accuracy / Time")
    axes[1].scatter(summary["compute_proxy"], summary["test_acc"], c=summary["hidden_dim"], cmap="viridis", s=56)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Compute proxy")
    axes[1].set_ylabel("Test accuracy")
    axes[1].set_title("Accuracy / Compute")
    fig.tight_layout()
    fig.savefig(output_dir / "qn_mlp_efficiency_scatter.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for (method, mode, hidden_dim), group in traces.groupby(["method", "mode", "hidden_dim"]):
        curve = group.groupby("iteration", as_index=False).agg(train_loss=("train_loss", "mean"))
        ax.plot(curve["iteration"], curve["train_loss"], label=f"{method} {mode} h{hidden_dim}")
    ax.set_yscale("log")
    ax.set_xlabel("Iteration / step")
    ax.set_ylabel("Mean train loss")
    ax.set_title("Training Loss Trajectories")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "qn_mlp_loss_curves.png", dpi=180)
    plt.close(fig)


def write_report(summary: pd.DataFrame, method_summary: pd.DataFrame, output_dir: Path) -> None:
    best = method_summary.sort_values("mean_test_acc", ascending=False).iloc[0]
    lines = [
        "# Fashion-MNIST MLP BFGS / L-BFGS Experiment",
        "",
        "This experiment runs the explicit quasi-Newton neural-network training commands rather than only analytic test functions. Dense BFGS is kept on a small hidden layer, while L-BFGS is run on a larger hidden layer to test the limited-memory scaling story. Each run also includes an Adam baseline from the same initialization.",
        "",
        "## Method Summary",
        "",
        method_summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        f"Best mean test accuracy: `{best['method']}` in `{best['mode']}` mode with hidden dimension `{int(best['hidden_dim'])}`.",
        "",
        "## Run Count",
        "",
        f"Completed method rows: {len(summary)}.",
        "",
        "## Artifacts",
        "",
        "- `metrics/*.json`",
        "- `logs/*.log`",
        "- `qn_mlp_optimizer_summary.csv`",
        "- `qn_mlp_optimizer_traces.csv`",
        "- `method_summary.csv`",
        "- `qn_mlp_test_accuracy.png`",
        "- `qn_mlp_efficiency_scatter.png`",
        "- `qn_mlp_loss_curves.png`",
    ]
    (output_dir / "QN_MLP_BFGS_LBFGS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Fashion-MNIST MLP BFGS/L-BFGS sweep.")
    parser.add_argument("--output-dir", default="results/qn_mlp_bfgs_lbfgs")
    parser.add_argument("--profile", choices=["smoke", "full"], default="full")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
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
