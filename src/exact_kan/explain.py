"""Faithful local and aggregate explanations for piecewise-linear KANs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from torch import Tensor

from .layers import PiecewiseLinearKAN


@dataclass(frozen=True)
class LayerTrace:
    """Values and local slopes observed at one KAN layer."""

    layer_index: int
    inputs: Tensor
    edge_values: Tensor
    edge_slopes: Tensor
    bias: Tensor
    outputs: Tensor


@dataclass(frozen=True)
class LocalAffineExplanation:
    r"""An exact local affine representation at a batch of inputs.

    For the selected output and each sample, the report satisfies

    .. math::

        f(x) = r_x + \sum_i J_i(x_i-\bar{x}_i),

    where ``J`` is the exact local Jacobian row selected at ``x``. The residual
    ``r_x`` is defined by this equality. It is not necessarily ``f(baseline)``
    when the segment between the baseline and ``x`` crosses KAN breakpoints.
    """

    output_index: int
    inputs: Tensor
    baseline: Tensor
    output_values: Tensor
    coefficients: Tensor
    centered_contributions: Tensor
    residual: Tensor

    @property
    def reconstructed_outputs(self) -> Tensor:
        return self.residual + self.centered_contributions.sum(dim=-1)

    @property
    def max_reconstruction_error(self) -> float:
        return (
            self.reconstructed_outputs - self.output_values
        ).abs().max().item()


@dataclass(frozen=True)
class FeatureSummary:
    """Aggregate local statistics for one input feature."""

    index: int
    name: str
    mean_local_coefficient: float
    mean_abs_local_coefficient: float
    mean_centered_contribution: float
    mean_abs_centered_contribution: float


@dataclass(frozen=True)
class GlobalFeatureExplanation:
    """Dataset-level aggregation of faithful local KAN explanations."""

    output_index: int
    sample_count: int
    baseline: Tensor
    features: tuple[FeatureSummary, ...]

    def ranked_by_contribution(self) -> tuple[FeatureSummary, ...]:
        return tuple(
            sorted(
                self.features,
                key=lambda item: item.mean_abs_centered_contribution,
                reverse=True,
            )
        )

    def ranked_by_sensitivity(self) -> tuple[FeatureSummary, ...]:
        return tuple(
            sorted(
                self.features,
                key=lambda item: item.mean_abs_local_coefficient,
                reverse=True,
            )
        )


def trace_kan(kan: PiecewiseLinearKAN, inputs: Tensor) -> tuple[LayerTrace, ...]:
    """Trace all edge contributions and local slopes for ``inputs``."""

    if not isinstance(kan, PiecewiseLinearKAN):
        raise TypeError("kan must be a PiecewiseLinearKAN")
    _validate_batch_inputs(kan, inputs)

    traces: list[LayerTrace] = []
    activations = inputs.detach()
    with torch.no_grad():
        for index, layer in enumerate(kan.layers):
            edge_values = layer.edge_values(activations)
            edge_slopes = layer.edge_slopes(activations)
            outputs = edge_values.sum(dim=-1) + layer.bias
            traces.append(
                LayerTrace(
                    layer_index=index,
                    inputs=activations.clone(),
                    edge_values=edge_values,
                    edge_slopes=edge_slopes,
                    bias=layer.bias.detach().clone(),
                    outputs=outputs,
                )
            )
            activations = outputs
    return tuple(traces)


def local_affine_explanation(
    kan: PiecewiseLinearKAN,
    inputs: Tensor,
    *,
    output_index: int = 0,
    baseline: Optional[Tensor] = None,
) -> LocalAffineExplanation:
    """Compute the exact affine map active at every supplied input."""

    if not isinstance(kan, PiecewiseLinearKAN):
        raise TypeError("kan must be a PiecewiseLinearKAN")
    _validate_batch_inputs(kan, inputs)
    if not 0 <= output_index < kan.layers[-1].out_features:
        raise IndexError("output_index is outside the KAN output dimension")

    reference = _prepare_baseline(inputs, baseline)
    batch_size, input_width = inputs.shape

    with torch.no_grad():
        activations = inputs.detach()
        jacobian = torch.eye(
            input_width, device=inputs.device, dtype=inputs.dtype
        ).expand(batch_size, input_width, input_width)

        for layer in kan.layers:
            layer_jacobian = layer.edge_slopes(activations)
            jacobian = torch.bmm(layer_jacobian, jacobian)
            activations = layer(activations)

        coefficients = jacobian[:, output_index, :]
        output_values = activations[:, output_index]
        contributions = coefficients * (inputs - reference)
        residual = output_values - contributions.sum(dim=-1)

    return LocalAffineExplanation(
        output_index=output_index,
        inputs=inputs.detach().clone(),
        baseline=reference.detach().clone(),
        output_values=output_values,
        coefficients=coefficients,
        centered_contributions=contributions,
        residual=residual,
    )


def explain_global_features(
    kan: PiecewiseLinearKAN,
    inputs: Tensor,
    feature_names: Sequence[str],
    *,
    output_index: int = 0,
    baseline: Optional[Tensor] = None,
    batch_size: int = 1024,
) -> GlobalFeatureExplanation:
    """Aggregate local slopes and centered contributions over a dataset."""

    if not isinstance(kan, PiecewiseLinearKAN):
        raise TypeError("kan must be a PiecewiseLinearKAN")
    _validate_batch_inputs(kan, inputs)
    if len(feature_names) != inputs.shape[-1]:
        raise ValueError("feature_names must match the input dimension")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    reference = _prepare_global_baseline(inputs, baseline)
    input_width = inputs.shape[-1]
    sums = {
        "coefficient": torch.zeros(input_width, dtype=torch.float64),
        "abs_coefficient": torch.zeros(input_width, dtype=torch.float64),
        "contribution": torch.zeros(input_width, dtype=torch.float64),
        "abs_contribution": torch.zeros(input_width, dtype=torch.float64),
    }

    for start in range(0, len(inputs), batch_size):
        batch = inputs[start : start + batch_size]
        explanation = local_affine_explanation(
            kan,
            batch,
            output_index=output_index,
            baseline=reference,
        )
        coefficients = explanation.coefficients.detach().double().cpu()
        contributions = (
            explanation.centered_contributions.detach().double().cpu()
        )
        sums["coefficient"] += coefficients.sum(dim=0)
        sums["abs_coefficient"] += coefficients.abs().sum(dim=0)
        sums["contribution"] += contributions.sum(dim=0)
        sums["abs_contribution"] += contributions.abs().sum(dim=0)

    count = len(inputs)
    features = tuple(
        FeatureSummary(
            index=index,
            name=str(name),
            mean_local_coefficient=(
                sums["coefficient"][index] / count
            ).item(),
            mean_abs_local_coefficient=(
                sums["abs_coefficient"][index] / count
            ).item(),
            mean_centered_contribution=(
                sums["contribution"][index] / count
            ).item(),
            mean_abs_centered_contribution=(
                sums["abs_contribution"][index] / count
            ).item(),
        )
        for index, name in enumerate(feature_names)
    )
    return GlobalFeatureExplanation(
        output_index=output_index,
        sample_count=count,
        baseline=reference.detach().cpu().clone(),
        features=features,
    )


def _validate_batch_inputs(
    kan: PiecewiseLinearKAN, inputs: Tensor
) -> None:
    if inputs.ndim != 2:
        raise ValueError("explanation inputs must have shape (batch, features)")
    if inputs.shape[0] == 0:
        raise ValueError("explanation inputs must contain at least one sample")
    if inputs.shape[1] != kan.layers[0].in_features:
        raise ValueError("input width does not match the KAN")
    if not inputs.is_floating_point():
        raise TypeError("explanation inputs must use a floating dtype")


def _prepare_baseline(
    inputs: Tensor, baseline: Optional[Tensor]
) -> Tensor:
    if baseline is None:
        return torch.zeros_like(inputs)
    baseline = baseline.to(device=inputs.device, dtype=inputs.dtype)
    if baseline.shape == (inputs.shape[-1],):
        return baseline.unsqueeze(0).expand_as(inputs)
    if baseline.shape != inputs.shape:
        raise ValueError(
            "baseline must have shape (features,) or match inputs"
        )
    return baseline


def _prepare_global_baseline(
    inputs: Tensor, baseline: Optional[Tensor]
) -> Tensor:
    if baseline is None:
        return torch.zeros(
            inputs.shape[-1], device=inputs.device, dtype=inputs.dtype
        )
    baseline = baseline.to(device=inputs.device, dtype=inputs.dtype)
    if baseline.shape != (inputs.shape[-1],):
        raise ValueError(
            "global baseline must have shape (features,)"
        )
    return baseline
