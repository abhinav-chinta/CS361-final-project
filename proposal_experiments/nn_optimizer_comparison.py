from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


REPO_ROOT = Path(__file__).resolve().parents[1]
QN_ROOT = REPO_ROOT / "QN_methods"
if str(QN_ROOT) not in sys.path:
    sys.path.insert(0, str(QN_ROOT))

from src.models.mlp import FashionMNISTMLP, mlp_parameter_count


@dataclass(frozen=True)
class RunConfig:
    optimizer: str
    seed: int
    hidden_dim: int
    train_subset_size: int
    val_fraction: float
    test_subset_size: int
    batch_size: int
    epochs: int
    lbfgs_steps: int
    lbfgs_inner_iter: int
    lr: float
    momentum: float = 0.0

    @property
    def run_id(self) -> str:
        return f"{self.optimizer}_h{self.hidden_dim}_seed{self.seed}"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def build_configs(profile: str) -> list[RunConfig]:
    if profile == "smoke":
        seeds = [0]
        hidden_dims = [32]
        train_subset_size = 3000
        test_subset_size = 1000
        epochs = 2
        lbfgs_steps = 2
        lbfgs_inner_iter = 3
    else:
        seeds = [0, 1, 2, 3, 4]
        hidden_dims = [32, 64]
        train_subset_size = 12000
        test_subset_size = 5000
        epochs = 12
        lbfgs_steps = 12
        lbfgs_inner_iter = 6

    configs: list[RunConfig] = []
    for hidden_dim in hidden_dims:
        for seed in seeds:
            configs.extend(
                [
                    RunConfig("sgd", seed, hidden_dim, train_subset_size, 0.2, test_subset_size, 256, epochs, lbfgs_steps, lbfgs_inner_iter, 0.10),
                    RunConfig("momentum", seed, hidden_dim, train_subset_size, 0.2, test_subset_size, 256, epochs, lbfgs_steps, lbfgs_inner_iter, 0.08, momentum=0.9),
                    RunConfig("adam", seed, hidden_dim, train_subset_size, 0.2, test_subset_size, 256, epochs, lbfgs_steps, lbfgs_inner_iter, 1e-3),
                    RunConfig("lbfgs", seed, hidden_dim, train_subset_size, 0.2, test_subset_size, 1024, epochs, lbfgs_steps, lbfgs_inner_iter, 0.8),
                ]
            )
    return configs


def build_datasets(config: RunConfig):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ]
    )
    train_ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

    data_generator = torch.Generator().manual_seed(424242)
    train_indices = torch.randperm(len(train_ds), generator=data_generator)[: config.train_subset_size].tolist()
    test_indices = torch.randperm(len(test_ds), generator=data_generator)[: config.test_subset_size].tolist()

    val_size = int(round(config.train_subset_size * config.val_fraction))
    train_size = config.train_subset_size - val_size
    train_subset = Subset(train_ds, train_indices[:train_size])
    val_subset = Subset(train_ds, train_indices[train_size:])
    test_subset = Subset(test_ds, test_indices)
    return train_subset, val_subset, test_subset


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for x, y in loader:
        x = x.to(device=device, non_blocking=True)
        y = y.to(device=device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        batch_size = y.numel()
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total_count += batch_size
    return total_loss / total_count, total_correct / total_count


def make_loaders(config: RunConfig, device: torch.device):
    train_subset, val_subset, test_subset = build_datasets(config)
    pin = device.type == "cuda"
    train_generator = torch.Generator().manual_seed(10_000 + config.seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=2,
        pin_memory=pin,
    )
    full_train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=pin,
    )
    eval_train_loader = DataLoader(train_subset, batch_size=1024, shuffle=False, num_workers=2, pin_memory=pin)
    val_loader = DataLoader(val_subset, batch_size=1024, shuffle=False, num_workers=2, pin_memory=pin)
    test_loader = DataLoader(test_subset, batch_size=1024, shuffle=False, num_workers=2, pin_memory=pin)
    return train_loader, full_train_loader, eval_train_loader, val_loader, test_loader


def run_first_order(
    config: RunConfig,
    model: nn.Module,
    train_loader: DataLoader,
    eval_train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[dict[str, float | int | str | bool], list[dict[str, float | int | str]]]:
    if config.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=config.lr)
    elif config.optimizer == "momentum":
        optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=config.momentum, nesterov=True)
    elif config.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    else:
        raise ValueError(f"not a first-order optimizer: {config.optimizer}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    traces: list[dict[str, float | int | str]] = []
    images_seen = 0
    grad_evals = 0
    t0 = time.perf_counter()
    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_count = 0
        for x, y in train_loader:
            x = x.to(device=device, non_blocking=True)
            y = y.to(device=device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            batch_size = y.numel()
            images_seen += batch_size
            grad_evals += 1
            running_loss += float(loss.item()) * batch_size
            running_correct += int((logits.argmax(dim=1) == y).sum().item())
            running_count += batch_size
        scheduler.step()
        wall = time.perf_counter() - t0
        train_loss, train_acc = running_loss / running_count, running_correct / running_count
        eval_train_loss, eval_train_acc = evaluate(model, eval_train_loader, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        traces.append(
            {
                "run_id": config.run_id,
                "optimizer": config.optimizer,
                "seed": config.seed,
                "hidden_dim": config.hidden_dim,
                "epoch": epoch + 1,
                "wall_time_s": wall,
                "images_seen": images_seen,
                "grad_evals": grad_evals,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "eval_train_loss": eval_train_loss,
                "eval_train_accuracy": eval_train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    best_val_acc = max(float(row["val_accuracy"]) for row in traces)
    best_val_loss = min(float(row["val_loss"]) for row in traces)
    return (
        {
            "run_id": config.run_id,
            "optimizer": config.optimizer,
            "seed": config.seed,
            "hidden_dim": config.hidden_dim,
            "param_count": mlp_parameter_count(config.hidden_dim),
            "train_subset_size": config.train_subset_size,
            "test_subset_size": config.test_subset_size,
            "batch_size": config.batch_size,
            "epochs_or_steps": config.epochs,
            "lr": config.lr,
            "momentum": config.momentum,
            "wall_time_s": time.perf_counter() - t0,
            "images_seen": images_seen,
            "grad_evals": grad_evals,
            "best_val_accuracy": best_val_acc,
            "best_val_loss": best_val_loss,
            "final_val_accuracy": float(traces[-1]["val_accuracy"]),
            "final_val_loss": float(traces[-1]["val_loss"]),
            "test_accuracy": test_acc,
            "test_loss": test_loss,
            "success_80": best_val_acc >= 0.80,
            "device": str(device),
        },
        traces,
    )


def run_lbfgs(
    config: RunConfig,
    model: nn.Module,
    full_train_loader: DataLoader,
    eval_train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[dict[str, float | int | str | bool], list[dict[str, float | int | str]]]:
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=config.lr,
        max_iter=config.lbfgs_inner_iter,
        history_size=10,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-5,
        tolerance_change=1e-9,
    )
    traces: list[dict[str, float | int | str]] = []
    closure_calls = 0
    images_seen = 0
    t0 = time.perf_counter()
    train_count = len(full_train_loader.dataset)

    for step in range(config.lbfgs_steps):
        last_loss = torch.tensor(float("nan"), device=device)

        def closure():
            nonlocal closure_calls, images_seen, last_loss
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device)
            total_count = 0
            for x, y in full_train_loader:
                x = x.to(device=device, non_blocking=True)
                y = y.to(device=device, non_blocking=True)
                logits = model(x)
                loss = criterion(logits, y)
                batch_size = y.numel()
                (loss * (batch_size / train_count)).backward()
                total_loss = total_loss + loss.detach() * (batch_size / train_count)
                total_count += batch_size
            closure_calls += 1
            images_seen += total_count
            last_loss = total_loss.detach()
            return total_loss

        model.train()
        optimizer.step(closure)
        wall = time.perf_counter() - t0
        eval_train_loss, eval_train_acc = evaluate(model, eval_train_loader, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        traces.append(
            {
                "run_id": config.run_id,
                "optimizer": config.optimizer,
                "seed": config.seed,
                "hidden_dim": config.hidden_dim,
                "epoch": step + 1,
                "wall_time_s": wall,
                "images_seen": images_seen,
                "grad_evals": closure_calls,
                "train_loss": float(last_loss.item()),
                "train_accuracy": eval_train_acc,
                "eval_train_loss": eval_train_loss,
                "eval_train_accuracy": eval_train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "lr": config.lr,
            }
        )

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    best_val_acc = max(float(row["val_accuracy"]) for row in traces)
    best_val_loss = min(float(row["val_loss"]) for row in traces)
    return (
        {
            "run_id": config.run_id,
            "optimizer": config.optimizer,
            "seed": config.seed,
            "hidden_dim": config.hidden_dim,
            "param_count": mlp_parameter_count(config.hidden_dim),
            "train_subset_size": config.train_subset_size,
            "test_subset_size": config.test_subset_size,
            "batch_size": config.batch_size,
            "epochs_or_steps": config.lbfgs_steps,
            "lr": config.lr,
            "momentum": config.momentum,
            "wall_time_s": time.perf_counter() - t0,
            "images_seen": images_seen,
            "grad_evals": closure_calls,
            "best_val_accuracy": best_val_acc,
            "best_val_loss": best_val_loss,
            "final_val_accuracy": float(traces[-1]["val_accuracy"]),
            "final_val_loss": float(traces[-1]["val_loss"]),
            "test_accuracy": test_acc,
            "test_loss": test_loss,
            "success_80": best_val_acc >= 0.80,
            "device": str(device),
        },
        traces,
    )


def run_config(config: RunConfig, device: torch.device):
    set_seed(config.seed)
    train_loader, full_train_loader, eval_train_loader, val_loader, test_loader = make_loaders(config, device)
    model = FashionMNISTMLP(hidden_dim=config.hidden_dim).to(device=device)
    criterion = nn.CrossEntropyLoss()
    if config.optimizer == "lbfgs":
        return run_lbfgs(config, model, full_train_loader, eval_train_loader, val_loader, test_loader, criterion, device)
    return run_first_order(config, model, train_loader, eval_train_loader, val_loader, test_loader, criterion, device)


def shard_items(items: list[RunConfig], shard_index: int, num_shards: int) -> list[RunConfig]:
    return [item for idx, item in enumerate(items) if idx % num_shards == shard_index]


def run_shard(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    configs = shard_items(build_configs(args.profile), args.shard_index, args.num_shards)
    all_summaries: list[dict[str, float | int | str | bool]] = []
    all_traces: list[dict[str, float | int | str]] = []
    total = len(configs)
    for idx, config in enumerate(configs, start=1):
        print(f"[shard {args.shard_index}] [{idx:02d}/{total:02d}] {config.run_id} on {device}", flush=True)
        summary, traces = run_config(config, device)
        all_summaries.append(summary)
        all_traces.extend(traces)
        pd.DataFrame(all_summaries).to_csv(output_dir / f"nn_summary_shard{args.shard_index}.csv", index=False)
        pd.DataFrame(all_traces).to_csv(output_dir / f"nn_traces_shard{args.shard_index}.csv", index=False)
    write_config(output_dir, args)


def read_sharded_csv(output_dir: Path, pattern: str) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in sorted(output_dir.glob(pattern))]
    if not frames:
        raise FileNotFoundError(f"no files matched {output_dir / pattern}")
    return pd.concat(frames, ignore_index=True)


def time_to_threshold(traces: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows = []
    for run_id, group in traces.sort_values("epoch").groupby("run_id"):
        hit = group[group["val_accuracy"] >= threshold]
        row = {
            "run_id": run_id,
            f"time_to_{int(threshold * 100)}": float(hit.iloc[0]["wall_time_s"]) if not hit.empty else math.nan,
            f"images_to_{int(threshold * 100)}": int(hit.iloc[0]["images_seen"]) if not hit.empty else math.nan,
            f"grad_evals_to_{int(threshold * 100)}": int(hit.iloc[0]["grad_evals"]) if not hit.empty else math.nan,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_results(output_dir: Path) -> None:
    summary = read_sharded_csv(output_dir, "nn_summary_shard*.csv")
    traces = read_sharded_csv(output_dir, "nn_traces_shard*.csv")
    threshold = time_to_threshold(traces, 0.80)
    summary = summary.drop(columns=[col for col in summary.columns if col.startswith("time_to_")], errors="ignore")
    summary = summary.merge(threshold, on="run_id", how="left")
    summary.to_csv(output_dir / "nn_optimizer_summary.csv", index=False)
    traces.to_csv(output_dir / "nn_optimizer_traces.csv", index=False)

    algorithm_summary = (
        summary.groupby(["optimizer", "hidden_dim"], as_index=False)
        .agg(
            runs=("run_id", "count"),
            mean_test_accuracy=("test_accuracy", "mean"),
            std_test_accuracy=("test_accuracy", "std"),
            mean_best_val_accuracy=("best_val_accuracy", "mean"),
            median_wall_time_s=("wall_time_s", "median"),
            median_images_seen=("images_seen", "median"),
            median_grad_evals=("grad_evals", "median"),
            success_80_rate=("success_80", "mean"),
            median_time_to_80=("time_to_80", "median"),
            median_images_to_80=("images_to_80", "median"),
        )
        .sort_values(["hidden_dim", "mean_test_accuracy"], ascending=[True, False])
    )
    optimizer_summary = (
        summary.groupby("optimizer", as_index=False)
        .agg(
            runs=("run_id", "count"),
            mean_test_accuracy=("test_accuracy", "mean"),
            std_test_accuracy=("test_accuracy", "std"),
            mean_best_val_accuracy=("best_val_accuracy", "mean"),
            median_wall_time_s=("wall_time_s", "median"),
            median_images_seen=("images_seen", "median"),
            median_grad_evals=("grad_evals", "median"),
            success_80_rate=("success_80", "mean"),
            median_time_to_80=("time_to_80", "median"),
        )
        .sort_values("mean_test_accuracy", ascending=False)
    )
    algorithm_summary.to_csv(output_dir / "algorithm_hidden_summary.csv", index=False)
    optimizer_summary.to_csv(output_dir / "optimizer_summary.csv", index=False)
    plot_outputs(summary, traces, output_dir)
    write_report(summary, algorithm_summary, optimizer_summary, output_dir)


def plot_outputs(summary: pd.DataFrame, traces: pd.DataFrame, output_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    order = ["sgd", "momentum", "adam", "lbfgs"]

    fig, ax = plt.subplots(figsize=(8, 5))
    data = [summary.loc[summary["optimizer"] == opt, "test_accuracy"].to_numpy() for opt in order]
    ax.boxplot(data, tick_labels=order, showfliers=False)
    ax.set_ylabel("Test accuracy")
    ax.set_title("FashionMNIST optimizer comparison")
    fig.tight_layout()
    fig.savefig(output_dir / "nn_test_accuracy_boxplot.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for hidden_dim, group in traces.groupby("hidden_dim"):
        for optimizer in order:
            opt_group = group[group["optimizer"] == optimizer]
            if opt_group.empty:
                continue
            curve = opt_group.groupby("epoch", as_index=False).agg(val_accuracy=("val_accuracy", "mean"))
            axes[0].plot(curve["epoch"], curve["val_accuracy"], marker="o", label=f"{optimizer}, h={hidden_dim}")
    axes[0].set_xlabel("Epoch / L-BFGS outer step")
    axes[0].set_ylabel("Mean validation accuracy")
    axes[0].set_title("Validation accuracy trajectory")
    axes[0].legend(fontsize=7, ncol=2)

    for optimizer in order:
        group = traces[traces["optimizer"] == optimizer]
        if group.empty:
            continue
        curve = group.groupby("images_seen", as_index=False).agg(val_accuracy=("val_accuracy", "mean"))
        axes[1].plot(curve["images_seen"], curve["val_accuracy"], marker=".", label=optimizer)
    axes[1].set_xlabel("Training images processed")
    axes[1].set_ylabel("Mean validation accuracy")
    axes[1].set_title("Sample-efficiency trajectory")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "nn_learning_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, metric, title in [
        (axes[0], "wall_time_s", "Wall-clock time"),
        (axes[1], "images_seen", "Images processed"),
    ]:
        data = [summary.loc[summary["optimizer"] == opt, metric].to_numpy() for opt in order]
        ax.boxplot(data, tick_labels=order, showfliers=False)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_dir / "nn_efficiency_boxplots.png", dpi=180)
    plt.close(fig)

    pivot = summary.pivot_table(index="hidden_dim", columns="optimizer", values="test_accuracy", aggfunc="mean")
    pivot = pivot[[col for col in order if col in pivot.columns]]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    im = ax.imshow(pivot.to_numpy(), vmin=0.65, vmax=max(0.9, float(pivot.max().max())), cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(idx) for idx in pivot.index])
    ax.set_xlabel("Optimizer")
    ax.set_ylabel("Hidden dimension")
    ax.set_title("Mean test accuracy by model size")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.3f}", ha="center", va="center", color="white" if pivot.iloc[i, j] < 0.78 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "nn_accuracy_heatmap.png", dpi=180)
    plt.close(fig)


def write_report(
    summary: pd.DataFrame,
    algorithm_summary: pd.DataFrame,
    optimizer_summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    best = optimizer_summary.iloc[0]["optimizer"]
    report = [
        "# Neural Network Optimizer Comparison",
        "",
        "This suite evaluates SGD, Nesterov momentum, Adam, and full-batch PyTorch L-BFGS on a shared FashionMNIST MLP.",
        "The experiment uses fixed train/validation/test subsets, five initialization seeds, two hidden sizes, and two-GPU sharded execution.",
        "",
        "## Optimizer Summary",
        "",
        optimizer_summary.to_markdown(index=False, floatfmt=".3f"),
        "",
        f"Best mean test accuracy: `{best}`.",
        "",
        "## Hidden-Size Breakdown",
        "",
        algorithm_summary.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Run Count",
        "",
        f"Total completed runs: {len(summary)}.",
        "",
        "## Artifacts",
        "",
        "- `nn_optimizer_summary.csv`: one row per optimizer/hidden-size/seed.",
        "- `nn_optimizer_traces.csv`: epoch/outer-step learning curves.",
        "- `optimizer_summary.csv`, `algorithm_hidden_summary.csv`: aggregate tables.",
        "- `nn_test_accuracy_boxplot.png`, `nn_learning_curves.png`, `nn_efficiency_boxplots.png`, `nn_accuracy_heatmap.png`: figures for the paper.",
    ]
    (output_dir / "NN_OPTIMIZER_REPORT.md").write_text("\n".join(report) + "\n")


def write_config(output_dir: Path, args: argparse.Namespace) -> None:
    payload = {
        "profile": args.profile,
        "num_shards": args.num_shards,
        "created_by": "proposal_experiments/nn_optimizer_comparison.py",
    }
    (output_dir / "experiment_config.json").write_text(json.dumps(payload, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FashionMNIST optimizer comparison.")
    parser.add_argument("--output-dir", default="results/nn_optimizer_comparison")
    parser.add_argument("--profile", choices=["smoke", "full"], default="full")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out = Path(args.output_dir)
    if args.aggregate_only:
        aggregate_results(out)
    else:
        run_shard(args)
