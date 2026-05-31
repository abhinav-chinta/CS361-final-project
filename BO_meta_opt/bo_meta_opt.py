import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modal_train import app, run_training


CONSTRAINT_ALIASES = {
    "estimated_train_flops": "pretrain_estimated_train_flops",
    "param_count": "pretrain_param_count",
}


def standard_normal_pdf(values):
    return np.exp(-0.5 * values**2) / math.sqrt(2.0 * math.pi)


def standard_normal_cdf(values):
    erf = np.vectorize(math.erf)
    return 0.5 * (1.0 + erf(values / math.sqrt(2.0)))


class GaussianProcessND:
    def __init__(self, length_scale=0.3, signal_variance=1.0, noise=1e-6):
        self.length_scale = length_scale
        self.signal_variance = signal_variance
        self.noise = noise

    def kernel(self, x_a, x_b):
        deltas = x_a[:, None, :] - x_b[None, :, :]
        sqdist = np.sum(deltas**2, axis=2)
        return self.signal_variance * np.exp(-0.5 * sqdist / (self.length_scale**2))

    def fit(self, x_train, y_train):
        self.x_train = np.asarray(x_train, dtype=float)
        self.y_train = np.asarray(y_train, dtype=float)
        kernel = self.kernel(self.x_train, self.x_train)
        kernel += np.eye(len(self.x_train)) * self.noise
        self.cholesky = np.linalg.cholesky(kernel)
        self.alpha = np.linalg.solve(self.cholesky.T, np.linalg.solve(self.cholesky, self.y_train))

    def predict(self, x_test):
        x_test = np.asarray(x_test, dtype=float)
        cross_kernel = self.kernel(self.x_train, x_test)
        mean = cross_kernel.T @ self.alpha
        solve_term = np.linalg.solve(self.cholesky, cross_kernel)
        variance = self.signal_variance - np.sum(solve_term**2, axis=0)
        return mean, np.maximum(variance, 1e-12)


def expected_improvement(means, variances, best_observed, xi=0.01):
    stds = np.sqrt(variances)
    improvement = means - best_observed - xi
    z_scores = np.divide(improvement, stds, out=np.zeros_like(improvement), where=stds > 0)
    ei = improvement * standard_normal_cdf(z_scores) + stds * standard_normal_pdf(z_scores)
    ei[stds <= 0] = 0.0
    return ei


def parse_int_csv(raw):
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_float_csv(raw):
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def parse_str_csv(raw):
    return [part.strip() for part in raw.split(",") if part.strip()]


def build_architectures(width_scales):
    base_convs = [[16], [32], [32, 64], [32, 64, 128], [64, 128], [64, 128, 256]]
    base_hiddens = [[128], [256], [512], [256, 128], [512, 256], [512, 256, 128]]
    arch = []
    for ws in width_scales:
        for conv in base_convs:
            for hidden in base_hiddens:
                channels = [1] + [max(8, int(round(ws * c))) for c in conv]
                hiddens = [max(32, int(round(ws * h))) for h in hidden]
                arch.append(
                    {
                        "channels_list": channels,
                        "hidden_list": hiddens,
                        "width_scale": float(ws),
                        "conv_depth": len(channels) - 1,
                        "hidden_depth": len(hiddens),
                        "max_conv_width": max(channels[1:]),
                        "max_hidden_width": max(hiddens),
                    }
                )
    return arch


def build_optimizer_regularizer_candidates(weight_decays):
    candidates = []
    for wd in weight_decays:
        candidates.append({"optimizer_name": "adamw", "optimizer_params": {"beta1": 0.9, "beta2": 0.999, "weight_decay": float(wd)}})
        candidates.append({"optimizer_name": "adam", "optimizer_params": {"beta1": 0.9, "beta2": 0.999, "weight_decay": float(wd)}})
        candidates.append({"optimizer_name": "sgd", "optimizer_params": {"momentum": 0.9, "weight_decay": float(wd), "nesterov": True}})
        candidates.append({"optimizer_name": "rmsprop", "optimizer_params": {"momentum": 0.9, "alpha": 0.99, "weight_decay": float(wd)}})
    return candidates


def build_scheduler_candidates(decay_gammas):
    candidates = [{"scheduler_name": "none", "scheduler_params": {}}]
    for gamma in decay_gammas:
        candidates.append({"scheduler_name": "step", "scheduler_params": {"gamma": float(gamma)}})
        candidates.append({"scheduler_name": "exp", "scheduler_params": {"gamma": float(gamma)}})
    candidates.append({"scheduler_name": "cosine", "scheduler_params": {"eta_min": 0.0}})
    return candidates


def normalize_features(features):
    features = np.asarray(features, dtype=float)
    mins = features.min(axis=0)
    maxs = features.max(axis=0)
    scales = np.where(maxs > mins, maxs - mins, 1.0)
    return (features - mins) / scales


def build_candidate_pool(args):
    log_lrs = np.linspace(args.min_log_lr, args.max_log_lr, args.num_lr_candidates)
    epochs_choices = parse_int_csv(args.epoch_choices)
    dropout_choices = parse_float_csv(args.dropout_choices)
    width_scales = parse_float_csv(args.width_scales)
    weight_decays = parse_float_csv(args.weight_decay_choices)
    decay_gammas = parse_float_csv(args.lr_decay_gamma_choices)

    architectures = build_architectures(width_scales)
    optimizer_candidates = build_optimizer_regularizer_candidates(weight_decays)
    scheduler_candidates = build_scheduler_candidates(decay_gammas)

    candidates = []
    raw_features = []

    for arch_id, arch in enumerate(architectures):
        for opt_id, opt in enumerate(optimizer_candidates):
            for sch_id, sch in enumerate(scheduler_candidates):
                for epochs in epochs_choices:
                    for dropout in dropout_choices:
                        for log_lr in log_lrs:
                            trial = {
                                "candidate_id": len(candidates),
                                "architecture_id": int(arch_id),
                                "optimizer_id": int(opt_id),
                                "scheduler_id": int(sch_id),
                                "lr": float(10**log_lr),
                                "log_lr": float(log_lr),
                                "epochs": int(epochs),
                                "dropout_prob": float(dropout),
                                **arch,
                                **opt,
                                **sch,
                            }
                            candidates.append(trial)
                            raw_features.append(
                                [
                                    trial["log_lr"],
                                    trial["epochs"],
                                    trial["dropout_prob"],
                                    trial["width_scale"],
                                    trial["conv_depth"],
                                    trial["hidden_depth"],
                                    trial["max_conv_width"],
                                    trial["max_hidden_width"],
                                    trial["optimizer_id"],
                                    trial["scheduler_id"],
                                    trial["optimizer_params"].get("weight_decay", 0.0),
                                ]
                            )

    return candidates, normalize_features(raw_features)


def estimate_model_macs_cpu(model, input_shape=(1, 1, 28, 28)):
    import torch

    conv_linear_macs = {"value": 0}
    hooks = []

    def conv_hook(module, inputs, outputs):
        x = inputs[0]
        batch_size = x.shape[0]
        out_channels, out_h, out_w = outputs.shape[1], outputs.shape[2], outputs.shape[3]
        kernel_h, kernel_w = module.kernel_size
        in_channels = module.in_channels
        groups = module.groups
        macs = batch_size * out_channels * out_h * out_w * (in_channels // groups) * kernel_h * kernel_w
        conv_linear_macs["value"] += int(macs)

    def linear_hook(module, inputs, outputs):
        x = inputs[0]
        batch_size = x.shape[0]
        macs = batch_size * module.in_features * module.out_features
        conv_linear_macs["value"] += int(macs)

    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, torch.nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))

    with torch.no_grad():
        dummy = torch.zeros(*input_shape)
        model(dummy)

    for hook in hooks:
        hook.remove()

    return int(conv_linear_macs["value"])


def attach_pretrain_cost_estimates(candidates, val_fraction, trainset_size=60000):
    from model import Model

    cache = {}
    train_samples_per_epoch = int(trainset_size * (1.0 - val_fraction))
    for candidate in candidates:
        key = (
            tuple(candidate["channels_list"]),
            tuple(candidate["hidden_list"]),
            float(candidate["dropout_prob"]),
        )
        if key not in cache:
            model = Model(
                hidden_list=list(candidate["hidden_list"]),
                channels_list=list(candidate["channels_list"]),
                dropout_prob=float(candidate["dropout_prob"]),
            )
            cache[key] = {
                "pretrain_param_count": int(sum(param.numel() for param in model.parameters())),
                "pretrain_macs_per_forward": int(estimate_model_macs_cpu(model)),
            }
        cost = cache[key]
        candidate["pretrain_param_count"] = cost["pretrain_param_count"]
        candidate["pretrain_macs_per_forward"] = cost["pretrain_macs_per_forward"]
        candidate["pretrain_estimated_train_flops"] = float(
            2.0
            * 3.0
            * cost["pretrain_macs_per_forward"]
            * train_samples_per_epoch
            * int(candidate["epochs"])
        )


def resolve_constraint_metric(metric):
    if metric in (None, "", "none"):
        return None
    return CONSTRAINT_ALIASES.get(metric, metric)


def candidate_constraint_values(candidate_pool, constraint_metric):
    metric = resolve_constraint_metric(constraint_metric)
    if metric is None:
        return None
    missing = [idx for idx, candidate in enumerate(candidate_pool) if metric not in candidate]
    if missing:
        raise ValueError(
            f"Constraint metric `{constraint_metric}` resolved to `{metric}`, "
            f"but it is missing from {len(missing)} candidates. "
            "Call attach_pretrain_cost_estimates before constrained proposal."
        )
    return np.array([candidate[metric] for candidate in candidate_pool], dtype=float)


def candidate_label(c):
    wd = c["optimizer_params"].get("weight_decay", 0.0)
    return (
        f"lr={c['lr']:.2e} ep={c['epochs']} drop={c['dropout_prob']:.2f} ws={c['width_scale']:.2f} "
        f"opt={c['optimizer_name']} wd={wd:.1e} sch={c['scheduler_name']}"
    )


def evaluate_candidate(candidate, val_fraction, seed):
    out = run_training.remote(
        lr=candidate["lr"],
        epochs=candidate["epochs"],
        hidden_list=candidate["hidden_list"],
        channels_list=candidate["channels_list"],
        dropout_prob=candidate["dropout_prob"],
        optimizer_name=candidate["optimizer_name"],
        optimizer_params=candidate["optimizer_params"],
        scheduler_name=candidate["scheduler_name"],
        scheduler_params=candidate["scheduler_params"],
        val_fraction=val_fraction,
        seed=seed,
    )
    out = dict(out)
    for key, value in candidate.items():
        out[key] = value
    out["label"] = candidate_label(candidate)
    return out


def propose_next(
    history,
    candidate_pool,
    candidate_features,
    acquisition_mode="ei",
    constraint_metric=None,
    constraint_max=None,
    cost_power=1.0,
):
    observed_indices = np.array([trial["candidate_id"] for trial in history], dtype=int)
    observed_features = candidate_features[observed_indices]
    observed_scores = np.array([trial["val_accuracy"] for trial in history], dtype=float)

    gp = GaussianProcessND()
    gp.fit(observed_features, observed_scores)
    means, variances = gp.predict(candidate_features)

    constraint_values = candidate_constraint_values(candidate_pool, constraint_metric)
    feasible_mask = np.ones(len(candidate_pool), dtype=bool)
    if constraint_values is not None and constraint_max is not None:
        feasible_mask = constraint_values <= float(constraint_max)

    if acquisition_mode in {"constrained_ei", "ei_per_cost"}:
        feasible_observed = feasible_mask[observed_indices]
        if np.any(feasible_observed):
            best_reference = float(np.max(observed_scores[feasible_observed]))
        else:
            best_reference = float(np.max(observed_scores))
    else:
        best_reference = float(np.max(observed_scores))

    acquisition = expected_improvement(means, variances, best_reference)
    acquisition[observed_indices] = -np.inf

    if acquisition_mode in {"constrained_ei", "ei_per_cost"}:
        acquisition[~feasible_mask] = -np.inf

    if acquisition_mode == "ei_per_cost" and constraint_values is not None:
        normalized_cost = np.maximum(constraint_values / max(float(constraint_max), 1e-12), 1e-12)
        acquisition = acquisition / np.power(normalized_cost, float(cost_power))
        acquisition[observed_indices] = -np.inf
        acquisition[~feasible_mask] = -np.inf

    selected_index = int(np.argmax(acquisition))
    if not np.isfinite(acquisition[selected_index]):
        available = np.ones(len(candidate_pool), dtype=bool)
        available[observed_indices] = False
        if acquisition_mode in {"constrained_ei", "ei_per_cost"} and np.any(available & feasible_mask):
            available &= feasible_mask
        fallback_indices = np.flatnonzero(available)
        if fallback_indices.size == 0:
            raise ValueError("No unevaluated candidates remain.")
        selected_index = int(fallback_indices[0])
    return candidate_pool[selected_index], means, variances, acquisition


def build_surrogate_snapshot(history, candidate_pool, means, variances, acquisition, selected_candidate):
    def slice_for(dim_key):
        if dim_key == "lr":
            filtered = [
                c
                for c in candidate_pool
                if c["architecture_id"] == selected_candidate["architecture_id"]
                and c["optimizer_id"] == selected_candidate["optimizer_id"]
                and c["scheduler_id"] == selected_candidate["scheduler_id"]
                and c["epochs"] == selected_candidate["epochs"]
                and abs(c["dropout_prob"] - selected_candidate["dropout_prob"]) < 1e-12
            ]
        elif dim_key == "dropout_prob":
            filtered = [
                c
                for c in candidate_pool
                if c["architecture_id"] == selected_candidate["architecture_id"]
                and c["optimizer_id"] == selected_candidate["optimizer_id"]
                and c["scheduler_id"] == selected_candidate["scheduler_id"]
                and c["epochs"] == selected_candidate["epochs"]
                and abs(c["lr"] - selected_candidate["lr"]) < 1e-16
            ]
        else:  # width_scale
            filtered = [
                c
                for c in candidate_pool
                if c["optimizer_id"] == selected_candidate["optimizer_id"]
                and c["scheduler_id"] == selected_candidate["scheduler_id"]
                and c["epochs"] == selected_candidate["epochs"]
                and abs(c["lr"] - selected_candidate["lr"]) < 1e-16
                and abs(c["dropout_prob"] - selected_candidate["dropout_prob"]) < 1e-12
                and c["conv_depth"] == selected_candidate["conv_depth"]
                and c["hidden_depth"] == selected_candidate["hidden_depth"]
            ]

        if not filtered:
            return None
        filtered = sorted(filtered, key=lambda c: c[dim_key])
        idxs = [c["candidate_id"] for c in filtered]
        observed = [
            (t[dim_key], t["val_accuracy"])
            for t in history
            if t["candidate_id"] in idxs
        ]
        return {
            "x": np.array([c[dim_key] for c in filtered], dtype=float),
            "mean": means[idxs],
            "var": variances[idxs],
            "ei": acquisition[idxs],
            "obs_x": np.array([x for x, _ in observed], dtype=float) if observed else np.array([]),
            "obs_y": np.array([y for _, y in observed], dtype=float) if observed else np.array([]),
            "selected_x": float(selected_candidate[dim_key]),
        }

    return {
        "lr": slice_for("lr"),
        "dropout_prob": slice_for("dropout_prob"),
        "width_scale": slice_for("width_scale"),
    }


def write_logs(history, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "trials.jsonl"
    csv_path = output_dir / "trials.csv"

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for trial in history:
            handle.write(json.dumps(trial) + "\n")

    flat_rows = []
    for trial in history:
        wd = trial["optimizer_params"].get("weight_decay", 0.0)
        flat_rows.append(
            {
                "candidate_id": trial["candidate_id"],
                "val_accuracy": trial["val_accuracy"],
                "val_loss": trial["val_loss"],
                "test_accuracy": trial["test_accuracy"],
                "test_loss": trial["test_loss"],
                "lr": trial["lr"],
                "epochs": trial["epochs"],
                "dropout_prob": trial["dropout_prob"],
                "optimizer": trial["optimizer_name"],
                "weight_decay": wd,
                "scheduler": trial["scheduler_name"],
                "wall_clock_sec": trial["wall_clock_sec"],
                "estimated_train_flops": trial["estimated_train_flops"],
                "param_count": trial["param_count"],
                "pretrain_estimated_train_flops": trial.get("pretrain_estimated_train_flops", ""),
                "pretrain_param_count": trial.get("pretrain_param_count", ""),
            }
        )

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_rows)


def plot_bo_progress(history, output_dir):
    vals = np.array([trial["val_accuracy"] for trial in history], dtype=float)
    best_so_far = np.maximum.accumulate(vals)
    plt.figure(figsize=(10, 5))
    plt.plot(np.arange(1, len(vals) + 1), vals, marker="o", alpha=0.7, label="Sampled val acc")
    plt.plot(np.arange(1, len(vals) + 1), best_so_far, linewidth=2.0, label="Best so far")
    plt.xlabel("BO evaluation")
    plt.ylabel("Validation accuracy")
    plt.grid(alpha=0.3, ls="--")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "bo_progress.png", dpi=150)
    plt.close()


def plot_bo_canonical(history, output_dir, n_init):
    vals = np.array([trial["val_accuracy"] for trial in history], dtype=float)
    steps = np.arange(1, len(vals) + 1)
    incumbent = np.maximum.accumulate(vals)
    improvements = np.diff(incumbent, prepend=incumbent[0])
    improvements[:n_init] = 0.0

    init_vals = vals[:n_init]
    bo_vals = vals[n_init:]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].plot(steps, vals, marker="o", alpha=0.55, linewidth=1.0, label="Observed val acc")
    axes[0].plot(steps, incumbent, linewidth=2.0, color="tab:red", label="Incumbent (best so far)")
    if n_init > 0:
        axes[0].axvspan(1, n_init, color="tab:gray", alpha=0.15, label="Initialization")
        axes[0].axvline(n_init + 0.5, color="tab:gray", linestyle="--")
    axes[0].set_xlabel("Evaluation")
    axes[0].set_ylabel("Validation accuracy")
    axes[0].set_title("BO Trace With Incumbent")
    axes[0].grid(alpha=0.3, ls="--")
    axes[0].legend(fontsize=8)

    labels = ["Init", "BO iterations"]
    values = [
        float(np.max(init_vals)) if init_vals.size else float("nan"),
        float(np.max(bo_vals)) if bo_vals.size else float("nan"),
    ]
    bars = axes[1].bar(labels, values, color=["tab:gray", "tab:blue"], alpha=0.9)
    for bar, value in zip(bars, values):
        if np.isfinite(value):
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, value, f"{value:.4f}", ha="center", va="bottom")
    axes[1].set_ylabel("Best validation accuracy")
    axes[1].set_title("Best Found: Init vs BO")
    axes[1].grid(alpha=0.3, axis="y", ls="--")

    bo_steps = np.arange(1, len(improvements[n_init:]) + 1)
    axes[2].bar(bo_steps, improvements[n_init:], color="tab:green", alpha=0.85)
    axes[2].set_xlabel("BO iteration")
    axes[2].set_ylabel("Incumbent improvement")
    axes[2].set_title("Per-Iteration Improvement")
    axes[2].grid(alpha=0.3, axis="y", ls="--")

    fig.tight_layout()
    fig.savefig(output_dir / "bo_canonical_diagnostics.png", dpi=150)
    plt.close(fig)


def plot_overfitting(history, output_dir):
    best = max(history, key=lambda row: row["val_accuracy"])
    metrics = best["epoch_metrics"]
    epochs = [row["epoch"] for row in metrics]

    train_loss = [row["train_loss"] for row in metrics]
    val_loss = [row["val_loss"] for row in metrics]
    train_acc = [row["train_accuracy"] for row in metrics]
    val_acc = [row["val_accuracy"] for row in metrics]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, marker="o", label="Train loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Val loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Best Trial Loss Curves")
    axes[0].grid(alpha=0.3, ls="--")
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", label="Train acc")
    axes[1].plot(epochs, val_acc, marker="s", label="Val acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Best Trial Accuracy Curves")
    axes[1].grid(alpha=0.3, ls="--")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "best_trial_overfitting.png", dpi=150)
    plt.close(fig)


def plot_costs(history, output_dir):
    flops = np.array([trial["estimated_train_flops"] for trial in history], dtype=float)
    times = np.array([trial["wall_clock_sec"] for trial in history], dtype=float)
    vals = np.array([trial["val_accuracy"] for trial in history], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    s1 = axes[0].scatter(flops, vals, c=times, cmap="viridis", alpha=0.8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Estimated train FLOPs")
    axes[0].set_ylabel("Validation accuracy")
    axes[0].set_title("Accuracy vs FLOPs")
    axes[0].grid(alpha=0.3, ls="--")
    fig.colorbar(s1, ax=axes[0], label="Wall clock (s)")

    s2 = axes[1].scatter(times, vals, c=flops, cmap="plasma", alpha=0.8)
    axes[1].set_xlabel("Wall clock (s)")
    axes[1].set_ylabel("Validation accuracy")
    axes[1].set_title("Accuracy vs Runtime")
    axes[1].grid(alpha=0.3, ls="--")
    fig.colorbar(s2, ax=axes[1], label="Estimated train FLOPs")

    fig.tight_layout()
    fig.savefig(output_dir / "cost_tradeoffs.png", dpi=150)
    plt.close(fig)


def plot_trial_grid(history, output_dir, max_trials=36):
    chosen = sorted(history, key=lambda row: row["val_accuracy"], reverse=True)[:max_trials]
    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.2 * rows), squeeze=False)
    legend_handles_left = []
    legend_labels_left = []
    legend_handles_right = []
    legend_labels_right = []

    for idx, trial in enumerate(chosen):
        r = idx // cols
        c = idx % cols
        ax = axes[r][c]
        em = trial["epoch_metrics"]
        x = [row["epoch"] for row in em]
        ax.plot(x, [row["train_loss"] for row in em], label="train_loss", alpha=0.8)
        ax.plot(x, [row["val_loss"] for row in em], label="val_loss", alpha=0.8)
        ax2 = ax.twinx()
        ax2.plot(x, [row["train_accuracy"] for row in em], "--", label="train_acc", alpha=0.7, color="tab:green")
        ax2.plot(x, [row["val_accuracy"] for row in em], "--", label="val_acc", alpha=0.7, color="tab:red")
        ax.set_title(f"#{trial['candidate_id']} val={trial['val_accuracy']:.3f}")
        ax.grid(alpha=0.2)
        if idx == 0:
            legend_handles_left, legend_labels_left = ax.get_legend_handles_labels()
            legend_handles_right, legend_labels_right = ax2.get_legend_handles_labels()
    for idx in range(len(chosen), rows * cols):
        r = idx // cols
        c = idx % cols
        axes[r][c].axis("off")

    fig.legend(
        legend_handles_left + legend_handles_right,
        legend_labels_left + legend_labels_right,
        ncol=4,
        loc="upper center",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_dir / "top_trials_overfitting_grid.png", dpi=150)
    plt.close(fig)


def plot_surrogate_slices(snapshots, output_dir):
    if not snapshots:
        return
    dimensions = [
        ("lr", "Learning rate", True),
        ("dropout_prob", "Dropout probability", False),
        ("width_scale", "Width scale", False),
    ]
    for dim_key, xlabel, use_log in dimensions:
        subset = [snap for snap in snapshots if snap["slices"].get(dim_key) is not None]
        if not subset:
            continue
        fig, axes = plt.subplots(len(subset), 2, figsize=(12, max(4.2 * len(subset), 5.0)), squeeze=False)
        for row, snap in enumerate(subset):
            d = snap["slices"][dim_key]
            x = np.asarray(d["x"], dtype=float)
            mean = np.asarray(d["mean"], dtype=float)
            std = np.sqrt(np.asarray(d["var"], dtype=float))
            ei = np.asarray(d["ei"], dtype=float)

            ax1 = axes[row, 0]
            ax2 = axes[row, 1]
            ax1.plot(x, mean, color="tab:blue", label="GP mean")
            ax1.fill_between(x, mean - 1.96 * std, mean + 1.96 * std, color="tab:blue", alpha=0.2, label="95% CI")
            if d["obs_x"].size:
                ax1.scatter(d["obs_x"], d["obs_y"], color="tab:orange", s=28, label="Observed")
            ax1.axvline(d["selected_x"], color="tab:red", linestyle="--", label="Selected")
            if use_log:
                ax1.set_xscale("log")
            ax1.set_xlabel(xlabel)
            ax1.set_ylabel("Validation accuracy")
            ax1.set_title(f"Iteration {snap['iteration']} surrogate slice")
            ax1.grid(alpha=0.3, ls="--")
            ax1.legend(fontsize=8)

            ax2.plot(x, ei, color="tab:green", label="Expected improvement")
            ax2.axvline(d["selected_x"], color="tab:red", linestyle="--", label="Selected")
            if use_log:
                ax2.set_xscale("log")
            ax2.set_xlabel(xlabel)
            ax2.set_ylabel("EI")
            ax2.set_title(f"Iteration {snap['iteration']} acquisition")
            ax2.grid(alpha=0.3, ls="--")
            ax2.legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(output_dir / f"surrogate_slices_{dim_key}.png", dpi=150)
        plt.close(fig)


def maybe_init_wandb(args, pool_size):
    if not args.use_wandb:
        return None

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B logging requested but `wandb` is not installed. "
            "Install it with `pip install wandb`."
        ) from exc

    tags = parse_str_csv(args.wandb_tags) if args.wandb_tags else []
    config = {
        "n_init": args.n_init,
        "n_iters": args.n_iters,
        "min_log_lr": args.min_log_lr,
        "max_log_lr": args.max_log_lr,
        "num_lr_candidates": args.num_lr_candidates,
        "epoch_choices": args.epoch_choices,
        "dropout_choices": args.dropout_choices,
        "width_scales": args.width_scales,
        "weight_decay_choices": args.weight_decay_choices,
        "lr_decay_gamma_choices": args.lr_decay_gamma_choices,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "candidate_pool_size": pool_size,
        "output_dir": args.output_dir,
        "acquisition_mode": args.acquisition_mode,
        "constraint_metric": args.constraint_metric,
        "constraint_max": args.constraint_max,
        "init_feasible_only": args.init_feasible_only,
        "cost_power": args.cost_power,
    }
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity if args.wandb_entity else None,
        name=args.wandb_run_name if args.wandb_run_name else None,
        group=args.wandb_group if args.wandb_group else None,
        tags=tags,
        config=config,
    )


def maybe_log_trial_to_wandb(wandb_run, trial, bo_step, best_val):
    if wandb_run is None:
        return
    import wandb

    wd = trial["optimizer_params"].get("weight_decay", 0.0)
    wandb.log(
        {
            "bo/step": bo_step,
            "bo/val_accuracy": trial["val_accuracy"],
            "bo/val_loss": trial["val_loss"],
            "bo/test_accuracy": trial["test_accuracy"],
            "bo/test_loss": trial["test_loss"],
            "bo/best_val_accuracy_so_far": best_val,
            "hp/lr": trial["lr"],
            "hp/epochs": trial["epochs"],
            "hp/dropout_prob": trial["dropout_prob"],
            "hp/optimizer": trial["optimizer_name"],
            "hp/weight_decay": wd,
            "hp/scheduler": trial["scheduler_name"],
            "cost/wall_clock_sec": trial["wall_clock_sec"],
            "cost/estimated_train_flops": trial["estimated_train_flops"],
            "cost/param_count": trial["param_count"],
        }
    )

    epoch_rows = trial.get("epoch_metrics", [])
    for row in epoch_rows:
        wandb.log(
            {
                "epoch/trial_candidate_id": trial["candidate_id"],
                "epoch/epoch": row["epoch"],
                "epoch/train_loss": row["train_loss"],
                "epoch/val_loss": row["val_loss"],
                "epoch/train_accuracy": row["train_accuracy"],
                "epoch/val_accuracy": row["val_accuracy"],
                "epoch/lr": row["lr"],
            }
        )


def maybe_log_summary_to_wandb(wandb_run, history, summary, output_dir):
    if wandb_run is None:
        return
    import wandb

    columns = [
        "candidate_id",
        "val_accuracy",
        "val_loss",
        "test_accuracy",
        "test_loss",
        "lr",
        "epochs",
        "dropout_prob",
        "optimizer_name",
        "weight_decay",
        "scheduler_name",
        "wall_clock_sec",
        "estimated_train_flops",
        "param_count",
    ]
    table = wandb.Table(columns=columns)
    for trial in history:
        table.add_data(
            trial["candidate_id"],
            trial["val_accuracy"],
            trial["val_loss"],
            trial["test_accuracy"],
            trial["test_loss"],
            trial["lr"],
            trial["epochs"],
            trial["dropout_prob"],
            trial["optimizer_name"],
            trial["optimizer_params"].get("weight_decay", 0.0),
            trial["scheduler_name"],
            trial["wall_clock_sec"],
            trial["estimated_train_flops"],
            trial["param_count"],
        )
    wandb.log({"summary/trials_table": table})
    wandb.summary.update(summary)

    for filename in (
        "bo_progress.png",
        "bo_canonical_diagnostics.png",
        "best_trial_overfitting.png",
        "cost_tradeoffs.png",
        "top_trials_overfitting_grid.png",
        "surrogate_slices_lr.png",
        "surrogate_slices_dropout_prob.png",
        "surrogate_slices_width_scale.png",
        "trials.csv",
        "trials.jsonl",
        "run_summary.json",
    ):
        path = output_dir / filename
        if path.exists():
            wandb.save(str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-init", type=int, default=24)
    parser.add_argument("--n-iters", type=int, default=120)
    parser.add_argument("--min-log-lr", type=float, default=-5.5)
    parser.add_argument("--max-log-lr", type=float, default=-1.5)
    parser.add_argument("--num-lr-candidates", type=int, default=24)
    parser.add_argument("--epoch-choices", type=str, default="2,4,6,8,10")
    parser.add_argument("--dropout-choices", type=str, default="0.0,0.1,0.2,0.3,0.4")
    parser.add_argument("--width-scales", type=str, default="0.75,1.0,1.25,1.5")
    parser.add_argument("--weight-decay-choices", type=str, default="0.0,1e-6,1e-5,1e-4,1e-3,1e-2")
    parser.add_argument("--lr-decay-gamma-choices", type=str, default="0.95,0.9,0.8")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="results/bo_large")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="meta-opt-bo")
    parser.add_argument("--wandb-entity", type=str, default="")
    parser.add_argument("--wandb-run-name", type=str, default="")
    parser.add_argument("--wandb-group", type=str, default="")
    parser.add_argument("--wandb-tags", type=str, default="fashion-mnist,bo,modal")
    parser.add_argument("--surrogate-slice-count", type=int, default=8)
    parser.add_argument(
        "--acquisition-mode",
        type=str,
        default="ei",
        choices=["ei", "constrained_ei", "ei_per_cost"],
        help="Candidate proposal rule. constrained_ei and ei_per_cost require a constraint metric and max.",
    )
    parser.add_argument(
        "--constraint-metric",
        type=str,
        default="none",
        choices=[
            "none",
            "estimated_train_flops",
            "param_count",
            "pretrain_estimated_train_flops",
            "pretrain_param_count",
        ],
        help="Deterministic pre-training candidate constraint used by constrained acquisition modes.",
    )
    parser.add_argument("--constraint-max", type=float, default=None)
    parser.add_argument(
        "--init-feasible-only",
        action="store_true",
        help="Draw random initialization candidates only from the feasible set when a constraint is active.",
    )
    parser.add_argument("--cost-power", type=float, default=1.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_pool, candidate_features = build_candidate_pool(args)
    constraint_metric = resolve_constraint_metric(args.constraint_metric)
    constraint_active = constraint_metric is not None and args.constraint_max is not None
    if args.acquisition_mode != "ei" and not constraint_active:
        raise ValueError("--acquisition-mode constrained_ei/ei_per_cost requires --constraint-metric and --constraint-max")
    if constraint_metric is not None:
        attach_pretrain_cost_estimates(candidate_pool, val_fraction=args.val_fraction)
        if args.constraint_max is not None:
            constraint_values = candidate_constraint_values(candidate_pool, args.constraint_metric)
            feasible_count = int(np.sum(constraint_values <= float(args.constraint_max)))
            print(
                f"constraint={args.constraint_metric} <= {args.constraint_max:.6g} | "
                f"feasible_candidates={feasible_count}/{len(candidate_pool)}"
            )
            if feasible_count == 0:
                raise ValueError("Constraint leaves no feasible candidates.")
    print(f"candidate_pool_size={len(candidate_pool)}")
    wandb_run = maybe_init_wandb(args, pool_size=len(candidate_pool))

    if args.n_init + args.n_iters > len(candidate_pool):
        raise ValueError("n_init + n_iters must be <= candidate_pool_size")

    history = []
    surrogate_snapshots = []
    rng = np.random.default_rng(args.seed)
    initial_pool = np.arange(len(candidate_pool))
    if constraint_active and args.init_feasible_only:
        constraint_values = candidate_constraint_values(candidate_pool, args.constraint_metric)
        initial_pool = np.flatnonzero(constraint_values <= float(args.constraint_max))
    if args.n_init > len(initial_pool):
        raise ValueError("n_init exceeds the available initialization candidate pool.")
    initial_indices = rng.choice(initial_pool, size=args.n_init, replace=False)

    with app.run():
        for idx, candidate_index in enumerate(initial_indices, start=1):
            trial = evaluate_candidate(candidate_pool[int(candidate_index)], args.val_fraction, args.seed)
            history.append(trial)
            best = max(history, key=lambda row: row["val_accuracy"])
            maybe_log_trial_to_wandb(wandb_run, trial, bo_step=idx, best_val=best["val_accuracy"])
            print(f"init {idx}/{args.n_init} | val={trial['val_accuracy']:.4f} | test={trial['test_accuracy']:.4f} | {trial['label']}")

        for it in range(1, args.n_iters + 1):
            candidate, means, variances, acquisition = propose_next(
                history,
                candidate_pool,
                candidate_features,
                acquisition_mode=args.acquisition_mode,
                constraint_metric=args.constraint_metric,
                constraint_max=args.constraint_max,
                cost_power=args.cost_power,
            )
            trial = evaluate_candidate(candidate, args.val_fraction, args.seed)
            history.append(trial)
            stride = max(1, args.n_iters // max(1, args.surrogate_slice_count))
            if it == 1 or it == args.n_iters or (it % stride == 0):
                surrogate_snapshots.append(
                    {
                        "iteration": it,
                        "slices": build_surrogate_snapshot(
                            history,
                            candidate_pool,
                            means,
                            variances,
                            acquisition,
                            candidate,
                        ),
                    }
                )
            best = max(history, key=lambda row: row["val_accuracy"])
            maybe_log_trial_to_wandb(
                wandb_run,
                trial,
                bo_step=args.n_init + it,
                best_val=best["val_accuracy"],
            )
            print(f"iter {it}/{args.n_iters} | val={trial['val_accuracy']:.4f} | test={trial['test_accuracy']:.4f} | best_val={best['val_accuracy']:.4f}")

    write_logs(history, output_dir)
    plot_bo_progress(history, output_dir)
    plot_bo_canonical(history, output_dir, n_init=args.n_init)
    plot_overfitting(history, output_dir)
    plot_costs(history, output_dir)
    plot_trial_grid(history, output_dir)
    plot_surrogate_slices(surrogate_snapshots, output_dir)

    best = max(history, key=lambda row: row["val_accuracy"])
    summary = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "num_trials": len(history),
        "best_val_accuracy": best["val_accuracy"],
        "best_test_accuracy": best["test_accuracy"],
        "best_val_loss": best["val_loss"],
        "best_test_loss": best["test_loss"],
        "best_config": {
            "lr": best["lr"],
            "epochs": best["epochs"],
            "dropout_prob": best["dropout_prob"],
            "channels_list": best["channels_list"],
            "hidden_list": best["hidden_list"],
            "optimizer_name": best["optimizer_name"],
            "optimizer_params": best["optimizer_params"],
            "scheduler_name": best["scheduler_name"],
            "scheduler_params": best["scheduler_params"],
        },
        "acquisition_mode": args.acquisition_mode,
        "constraint_metric": args.constraint_metric,
        "constraint_max": args.constraint_max,
        "init_feasible_only": args.init_feasible_only,
    }
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    maybe_log_summary_to_wandb(wandb_run, history, summary, output_dir)
    if wandb_run is not None:
        wandb_run.finish()

    print("\\nFinal best:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
