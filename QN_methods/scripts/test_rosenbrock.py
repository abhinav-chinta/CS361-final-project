from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Allow running as: python scripts/test_rosenbrock.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.objectives.rosenbrock import rosenbrock_loss, rosenbrock_loss_and_grad
from src.optim.bfgs import BFGSOptions, bfgs


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify dense BFGS on the 2D Rosenbrock function.")
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--grad-tol", type=float, default=1e-10)
    parser.add_argument("--plot", action="store_true", help="Save a 2D path plot as rosenbrock_path.png")
    args = parser.parse_args()

    theta0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)

    path: list[tuple[float, float]] = []

    def loss_fn(t: torch.Tensor) -> torch.Tensor:
        return rosenbrock_loss(t)

    def loss_grad_fn(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        loss, grad = rosenbrock_loss_and_grad(t)
        path.append((float(t[0].item()), float(t[1].item())))
        return loss, grad

    options = BFGSOptions(max_iter=args.max_iter, grad_tol=args.grad_tol)
    result = bfgs(theta0, loss_fn=loss_fn, loss_grad_fn=loss_grad_fn, options=options)

    print("BFGS on Rosenbrock")
    print(f"  iters:        {result.n_iter}")
    print(f"  loss:         {result.loss:.6e}")
    print(f"  grad_norm:    {result.grad_norm:.6e}")
    print(f"  theta*:       [{result.theta[0].item():.6e}, {result.theta[1].item():.6e}]")
    print(f"  loss evals:   {result.n_loss_eval}")
    print(f"  grad evals:   {result.n_grad_eval}")
    print(f"  wall time(s): {result.wall_time_s:.3f}")

    if args.plot:
        try:
            import matplotlib.pyplot as plt
            import numpy as np
        except Exception as e:  # pragma: no cover
            raise SystemExit(f"Plotting requires matplotlib+numpy. Import failed: {e}")

        xs = np.array([p[0] for p in path])
        ys = np.array([p[1] for p in path])

        # Contour plot
        xg = np.linspace(-2.0, 2.0, 400)
        yg = np.linspace(-1.0, 3.0, 400)
        X, Y = np.meshgrid(xg, yg)
        Z = (1 - X) ** 2 + 100 * (Y - X**2) ** 2

        plt.figure(figsize=(7, 5))
        levels = np.logspace(-1, 3, 20)
        plt.contour(X, Y, Z, levels=levels)
        plt.plot(xs, ys, "-o", markersize=2)
        plt.title("BFGS path on Rosenbrock")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.tight_layout()
        plt.savefig("rosenbrock_path.png", dpi=200)
        print("Saved rosenbrock_path.png")


if __name__ == "__main__":
    main()
