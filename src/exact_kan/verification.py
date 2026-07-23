"""Numerical verification helpers for model conversions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class EquivalenceReport:
    """Observed output and input vector-Jacobian-product discrepancies."""

    output_max_abs_error: float
    output_max_rel_error: float
    input_vjp_max_abs_error: float
    input_vjp_max_rel_error: float


def compare_models(
    first: nn.Module,
    second: nn.Module,
    inputs: Tensor,
    *,
    probe: Optional[Tensor] = None,
) -> EquivalenceReport:
    """Compare outputs and one input VJP on a fixed input batch.

    This is a numerical diagnostic, not a proof and not a comparison of the
    complete Jacobian. At ReLU breakpoints, functionally identical models may
    legitimately return different autograd subgradients.
    """

    first_inputs = inputs.detach().clone().requires_grad_(True)
    second_inputs = inputs.detach().clone().requires_grad_(True)

    first_outputs = first(first_inputs)
    second_outputs = second(second_inputs)
    if first_outputs.shape != second_outputs.shape:
        raise ValueError(
            "model outputs have different shapes: "
            f"{tuple(first_outputs.shape)} != {tuple(second_outputs.shape)}"
        )

    if probe is None:
        generator = torch.Generator(device=first_outputs.device)
        generator.manual_seed(0)
        probe = torch.randn(
            first_outputs.shape,
            generator=generator,
            device=first_outputs.device,
            dtype=first_outputs.dtype,
        )
    elif probe.shape != first_outputs.shape:
        raise ValueError("probe must have the same shape as model outputs")

    first_gradient = torch.autograd.grad(
        (first_outputs * probe).sum(), first_inputs
    )[0]
    second_gradient = torch.autograd.grad(
        (second_outputs * probe).sum(), second_inputs
    )[0]

    output_abs, output_rel = _errors(first_outputs, second_outputs)
    gradient_abs, gradient_rel = _errors(
        first_gradient, second_gradient
    )
    return EquivalenceReport(
        output_max_abs_error=output_abs,
        output_max_rel_error=output_rel,
        input_vjp_max_abs_error=gradient_abs,
        input_vjp_max_rel_error=gradient_rel,
    )


def _errors(first: Tensor, second: Tensor) -> tuple[float, float]:
    absolute = (first - second).abs()
    denominator = torch.maximum(first.abs(), second.abs()).clamp_min(
        torch.finfo(first.dtype).tiny
    )
    relative = absolute / denominator
    return absolute.max().item(), relative.max().item()
