from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot convergence curves from a saved metrics JSON.")
    parser.add_argument("--metrics", required=True, help="Path to metrics JSON produced by train_fashion_mnist.py")
    parser.add_argument("--output", default="efficiency.png", help="Output image path")
    args = parser.parse_args()

    data = json.loads(Path(args.metrics).read_text(encoding="utf-8"))

    qn = data["qn"]
    adam = data["adam"]
    config = data.get("config", {})
    curves = data.get("curves", {})
    qn_curve = curves.get("qn")
    adam_curve = curves.get("adam")
    if qn_curve is None or adam_curve is None:
        raise SystemExit("Missing curves in metrics JSON. Re-run with --save-metrics to record curves.")

    qn_name = str(qn.get("method", "qn")).upper()
    adam_name = "ADAM"

    qn_iter = qn_curve.get("iter", [])
    adam_iter = adam_curve.get("iter", [])
    qn_wall = qn_curve.get("wall_time_s", [])
    adam_wall = adam_curve.get("wall_time_s", [])
    qn_compute = qn_curve.get("compute_flops") or qn_curve.get("compute_proxy", [])
    adam_compute = adam_curve.get("compute_flops") or adam_curve.get("compute_proxy", [])
    compute_label = "FLOPs estimate" if qn_curve.get("compute_flops") else "FLOPs proxy"
    qn_loss = qn_curve.get("train_loss", [])
    adam_loss = adam_curve.get("train_loss", [])
    qn_acc = [float(v) * 100.0 for v in qn_curve.get("train_acc", [])]
    adam_acc = [float(v) * 100.0 for v in adam_curve.get("train_acc", [])]

    try:
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        raise SystemExit(f"This script requires matplotlib. Import failed: {e}")

    mode = str(config.get("mode", "unknown"))
    batch_size = int(config.get("batch_size", 0))
    subset_size = int(config.get("subset_size", 0))
    hidden_dim = int(config.get("hidden_dim", 0))

    if mode == "deterministic":
        mode_label = "deterministic full-batch"
    else:
        mode_label = f"stochastic minibatch (batch={batch_size})"

    run_label = f"mode={mode_label}, qn={qn_name}, subset={subset_size}, hidden_dim={hidden_dim}"

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))

    axes[0, 0].plot(qn_iter, qn_loss, label=qn_name)
    axes[0, 0].plot(adam_iter, adam_loss, label=adam_name)
    axes[0, 0].set_title(f"Loss convergence vs iterations ")
    axes[0, 0].set_xlabel("Iteration")
    axes[0, 0].set_ylabel("Train loss")

    axes[0, 1].plot(qn_wall, qn_loss, label=qn_name)
    axes[0, 1].plot(adam_wall, adam_loss, label=adam_name)
    axes[0, 1].set_title(f"Loss convergence vs seconds ")
    axes[0, 1].set_xlabel("Wall time (s)")
    axes[0, 1].set_ylabel("Train loss")

    axes[0, 2].plot(qn_compute, qn_loss, label=qn_name)
    axes[0, 2].plot(adam_compute, adam_loss, label=adam_name)
    axes[0, 2].set_title(f"Loss convergence vs {compute_label} ")
    axes[0, 2].set_xlabel(compute_label)
    axes[0, 2].set_ylabel("Train loss")

    axes[1, 0].plot(qn_iter, qn_acc, label=qn_name)
    axes[1, 0].plot(adam_iter, adam_acc, label=adam_name)
    axes[1, 0].set_title(f"Train accuracy vs iterations ")
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 0].set_ylabel("Train accuracy (%)")

    axes[1, 1].plot(qn_wall, qn_acc, label=qn_name)
    axes[1, 1].plot(adam_wall, adam_acc, label=adam_name)
    axes[1, 1].set_title(f"Train accuracy vs seconds ")
    axes[1, 1].set_xlabel("Wall time (s)")
    axes[1, 1].set_ylabel("Train accuracy (%)")

    axes[1, 2].plot(qn_compute, qn_acc, label=qn_name)
    axes[1, 2].plot(adam_compute, adam_acc, label=adam_name)
    axes[1, 2].set_title(f"Train accuracy vs {compute_label} ")
    axes[1, 2].set_xlabel(compute_label)
    axes[1, 2].set_ylabel("Train accuracy (%)")

    for ax in axes.flat:
        ax.legend(fontsize=8)

    fig.suptitle(f"Convergence comparison ({run_label})")
    fig.tight_layout()
    fig.savefig(args.output, dpi=200)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
