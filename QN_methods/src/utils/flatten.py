from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import torch
from torch import nn


@dataclass(frozen=True)
class ParameterSlice:
    """Metadata describing a parameter's segment inside a flattened vector."""

    name: str
    shape: torch.Size
    numel: int


def parameter_slices(model: nn.Module, *, requires_grad_only: bool = True) -> List[ParameterSlice]:
    """Return a stable description of how we flatten `model` parameters.

    The order is exactly the iteration order of `model.named_parameters()`.
    """

    slices: List[ParameterSlice] = []
    for name, param in model.named_parameters():
        if requires_grad_only and not param.requires_grad:
            continue
        slices.append(ParameterSlice(name=name, shape=param.shape, numel=param.numel()))
    return slices


def count_parameters(model: nn.Module, *, requires_grad_only: bool = True) -> int:
    return sum(s.numel for s in parameter_slices(model, requires_grad_only=requires_grad_only))


def flatten_parameters(
    model: nn.Module,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    requires_grad_only: bool = True,
) -> torch.Tensor:
    """Flatten model parameters into a single 1D tensor of shape (d,)."""

    vecs: List[torch.Tensor] = []
    for _, param in model.named_parameters():
        if requires_grad_only and not param.requires_grad:
            continue
        t = param.detach().reshape(-1)
        if device is not None or dtype is not None:
            t = t.to(device=device or t.device, dtype=dtype or t.dtype)
        vecs.append(t)

    if not vecs:
        return torch.empty(0, device=device, dtype=dtype or torch.float32)
    return torch.cat(vecs)


def vector_to_parameters_(
    model: nn.Module,
    vector: torch.Tensor,
    *,
    requires_grad_only: bool = True,
    strict: bool = True,
) -> None:
    """Copy a flat parameter vector back into the model parameters in-place."""

    offset = 0
    with torch.no_grad():
        for _, param in model.named_parameters():
            if requires_grad_only and not param.requires_grad:
                continue

            numel = param.numel()
            if offset + numel > vector.numel():
                raise ValueError(
                    f"Vector too small: need at least {offset + numel} elements, got {vector.numel()}"
                )

            segment = vector[offset : offset + numel].view_as(param)
            param.copy_(segment.to(device=param.device, dtype=param.dtype))
            offset += numel

    if strict and offset != vector.numel():
        raise ValueError(f"Vector has extra elements: used {offset}, got {vector.numel()}")


def flatten_gradients(
    model: nn.Module,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    requires_grad_only: bool = True,
) -> torch.Tensor:
    """Flatten parameter gradients into a single 1D tensor of shape (d,).

    Any None gradients are treated as zeros.
    """

    grads: List[torch.Tensor] = []
    for _, param in model.named_parameters():
        if requires_grad_only and not param.requires_grad:
            continue

        if param.grad is None:
            g = torch.zeros_like(param).reshape(-1)
        else:
            g = param.grad.detach().reshape(-1)

        if device is not None or dtype is not None:
            g = g.to(device=device or g.device, dtype=dtype or g.dtype)
        grads.append(g)

    if not grads:
        return torch.empty(0, device=device, dtype=dtype or torch.float32)
    return torch.cat(grads)
