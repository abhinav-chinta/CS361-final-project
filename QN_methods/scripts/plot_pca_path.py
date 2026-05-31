from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Allow running as: python scripts/plot_pca_path.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def pca_via_gram(X: np.ndarray, *, n_components: int = 2, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA for n_samples << d via Gram matrix eigendecomposition.

    Returns:
    - mean: (d,)
    - components: (d, n_components) principal directions
    - scores: (n_samples, n_components) projected coordinates
    """

    if X.ndim != 2:
        raise ValueError(f"X must be 2D (n,d); got shape {X.shape}")

    mean = X.mean(axis=0)
    A = X - mean

    # Gram matrix (n x n)
    G = A @ A.T
    eigvals, eigvecs = np.linalg.eigh(G)

    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    keep = eigvals > eps
    if keep.sum() < n_components:
        raise ValueError(
            f"Not enough nonzero PCA components (have {keep.sum()}, need {n_components}). Try more points."
        )

    eigvals_k = eigvals[keep][:n_components]
    eigvecs_k = eigvecs[:, keep][:, :n_components]

    # scores = U * sqrt(lambda)
    scores = eigvecs_k * np.sqrt(eigvals_k)[None, :]

    # components in R^d: V = A^T U / sqrt(lambda)
    components = (A.T @ eigvecs_k) / np.sqrt(eigvals_k)[None, :]

    return mean, components, scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Adam vs (BFGS/L-BFGS) search paths in a 2D PCA plane.")
    parser.add_argument("--input", required=True, help="Path to .npz trajectory produced by train_fashion_mnist.py")
    parser.add_argument("--output", default="pca_path.png", help="Output image path")

    parser.add_argument(
        "--contour",
        action="store_true",
        help="Also draw a loss contour map in the PCA plane (deterministic runs only; can be slow).",
    )
    parser.add_argument("--grid", type=int, default=35, help="Contour grid resolution per axis")

    args = parser.parse_args()

    data = np.load(args.input, allow_pickle=False)

    qn_method = str(data["qn_method"].tolist()) if "qn_method" in data else "qn"
    mode = str(data["mode"].tolist()) if "mode" in data else "unknown"

    qn_theta = np.asarray(data["qn_theta"], dtype=np.float32)
    adam_theta = np.asarray(data["adam_theta"], dtype=np.float32)

    n_qn = qn_theta.shape[0]
    n_adam = adam_theta.shape[0]

    X = np.concatenate([qn_theta, adam_theta], axis=0)

    mean, components, scores = pca_via_gram(X, n_components=2)

    qn_scores = scores[:n_qn]
    adam_scores = scores[n_qn : n_qn + n_adam]

    try:
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        raise SystemExit(f"This script requires matplotlib. Import failed: {e}")

    fig, ax = plt.subplots(figsize=(7, 5))

    if args.contour:
        if mode != "deterministic":
            raise SystemExit("--contour is only supported for deterministic runs (mode=deterministic).")

        hidden_dim = int(data["hidden_dim"].tolist())
        subset_size = int(data["subset_size"].tolist())

        try:
            import torch
            from torch import nn
            from torch.utils.data import DataLoader, Subset
            from torchvision import datasets, transforms
        except Exception as e:  # pragma: no cover
            raise SystemExit(f"Contour plotting requires torch+torchvision. Import failed: {e}")

        from src.models.mlp import FashionMNISTMLP
        from src.utils.flatten import vector_to_parameters_

        transform = transforms.ToTensor()
        train_ds = datasets.FashionMNIST(root="./data", train=True, download=False, transform=transform)
        subset = Subset(train_ds, list(range(subset_size)))
        loader = DataLoader(subset, batch_size=256, shuffle=False)

        model = FashionMNISTMLP(hidden_dim=hidden_dim).to(dtype=torch.float32)
        criterion = nn.CrossEntropyLoss(reduction="sum")

        @torch.no_grad()
        def loss_on_theta(theta_vec: np.ndarray) -> float:
            theta_t = torch.from_numpy(theta_vec).to(dtype=torch.float32)
            vector_to_parameters_(model, theta_t, strict=True)

            total = 0.0
            n = 0
            for x, y in loader:
                x = x.to(dtype=torch.float32)
                logits = model(x)
                total += float(criterion(logits, y).item())
                n += int(x.shape[0])
            return total / n

        # Build grid range from observed scores
        xs = np.concatenate([qn_scores[:, 0], adam_scores[:, 0]])
        ys = np.concatenate([qn_scores[:, 1], adam_scores[:, 1]])

        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = float(ys.min()), float(ys.max())

        x_pad = 0.15 * max(1e-6, (x_max - x_min))
        y_pad = 0.15 * max(1e-6, (y_max - y_min))

        xg = np.linspace(x_min - x_pad, x_max + x_pad, args.grid)
        yg = np.linspace(y_min - y_pad, y_max + y_pad, args.grid)

        Z = np.zeros((args.grid, args.grid), dtype=np.float64)

        # Reconstruct theta in the PCA plane: theta = mean + x * v1 + y * v2
        v1 = components[:, 0]
        v2 = components[:, 1]

        for i, yy in enumerate(yg):
            for j, xx in enumerate(xg):
                theta_plane = mean + xx * v1 + yy * v2
                Z[i, j] = loss_on_theta(theta_plane.astype(np.float32, copy=False))

        ax.contour(xg, yg, Z, levels=15, linewidths=0.8, alpha=0.7)

    ax.plot(qn_scores[:, 0], qn_scores[:, 1], "-o", markersize=2, label=qn_method.upper())
    ax.plot(adam_scores[:, 0], adam_scores[:, 1], "-o", markersize=2, label="ADAM")

    ax.scatter([qn_scores[0, 0]], [qn_scores[0, 1]], s=35, marker="s", label=f"{qn_method.upper()} start")
    ax.scatter([qn_scores[-1, 0]], [qn_scores[-1, 1]], s=35, marker="*", label=f"{qn_method.upper()} end")

    ax.scatter([adam_scores[0, 0]], [adam_scores[0, 1]], s=35, marker="s", label="ADAM start")
    ax.scatter([adam_scores[-1, 0]], [adam_scores[-1, 1]], s=35, marker="*", label="ADAM end")

    ax.set_title(f"PCA search paths (mode={mode})")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=8)
    fig.tight_layout()

    fig.savefig(args.output, dpi=200)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
