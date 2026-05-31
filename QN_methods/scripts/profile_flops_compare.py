from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

# Allow running as: python scripts/profile_flops_compare.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.mlp import FashionMNISTMLP


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare torch.profiler FLOPs for a single Adam step.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=12)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for Nsight Compute comparisons.")

    device = torch.device("cuda")
    model = FashionMNISTMLP(hidden_dim=args.hidden_dim).to(device=device, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    x = torch.randn(args.batch_size, 1, 28, 28, device=device)
    y = torch.randint(0, 10, (args.batch_size,), device=device)

    try:
        from torch.profiler import ProfilerActivity, profile
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"torch.profiler unavailable: {exc}")

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_flops=True) as prof:
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        opt.step()

    torch.cuda.synchronize()

    total_flops = 0.0
    for event in prof.key_averages():
        flops = getattr(event, "flops", None)
        if flops:
            total_flops += float(flops)

    print(f"torch.profiler FLOPs: {total_flops:.3e}")


if __name__ == "__main__":
    main()
