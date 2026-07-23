"""Exact path explanations for canonical two-layer ReLU KANs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from torch import Tensor

from .layers import PiecewiseLinearKAN


@dataclass(frozen=True)
class ExactPathExplanation:
    """Local sensitivities and exact straight-line Integrated Gradients.

    Shapes use ``(sample, selected_output, input_feature)`` for coefficient
    and attribution tensors. ``integrated_gradients`` is complete with respect
    to the supplied baseline and the straight path from it to each sample.
    """

    output_indices: tuple[int, ...]
    inputs: Tensor
    baseline: Tensor
    output_values: Tensor
    baseline_output_values: Tensor
    local_coefficients: Tensor
    centered_local_contributions: Tensor
    local_residuals: Tensor
    path_average_coefficients: Tensor
    integrated_gradients: Tensor
    crossed_hidden_units: Tensor
    boundary_hidden_units: Tensor

    @property
    def reconstructed_local_outputs(self) -> Tensor:
        return (
            self.local_residuals
            + self.centered_local_contributions.sum(dim=-1)
        )

    @property
    def reconstructed_path_deltas(self) -> Tensor:
        return self.integrated_gradients.sum(dim=-1)

    @property
    def output_deltas(self) -> Tensor:
        return self.output_values - self.baseline_output_values

    @property
    def max_local_reconstruction_error(self) -> float:
        return (
            self.reconstructed_local_outputs - self.output_values
        ).abs().max().item()

    @property
    def max_path_completeness_error(self) -> float:
        return (
            self.reconstructed_path_deltas - self.output_deltas
        ).abs().max().item()


def explain_two_layer_relu_paths_exact(
    kan: PiecewiseLinearKAN,
    inputs: Tensor,
    output_indices: Sequence[int],
    *,
    baseline: Optional[Tensor] = None,
) -> ExactPathExplanation:
    r"""Explain a canonical ``Linear-ReLU-Linear`` conversion exactly.

    Along the straight path

    .. math:: x(t)=\bar{x}+t(x-\bar{x}),

    every hidden preactivation is affine and crosses zero at most once. Its
    exact active fraction on ``t in [0, 1]`` therefore has a closed form.
    Integrating the KAN edge slopes with those fractions yields exact
    Integrated Gradients without numerical quadrature.
    """

    first, second = _validate_two_layer_relu_kan(kan)
    _validate_inputs(first.in_features, inputs)
    selected = _validate_output_indices(
        second.out_features, output_indices
    )
    reference = _prepare_baseline(inputs, baseline)

    with torch.no_grad():
        start_hidden = first(reference.unsqueeze(0))
        end_hidden = first(inputs)
        active_fraction = _positive_fraction(start_hidden, end_hidden)

        output_selector = torch.tensor(
            selected, device=inputs.device, dtype=torch.long
        )
        output_weights = second.hinge_coefficients[
            output_selector, :, 0
        ]
        first_weights = first.base_slopes

        local_hidden_slopes = (
            (end_hidden > 0).to(inputs.dtype).unsqueeze(1)
            * output_weights.unsqueeze(0)
        )
        path_hidden_slopes = (
            active_fraction.unsqueeze(1)
            * output_weights.unsqueeze(0)
        )
        local_coefficients = torch.matmul(
            local_hidden_slopes, first_weights
        )
        path_average_coefficients = torch.matmul(
            path_hidden_slopes, first_weights
        )

        centered = inputs - reference
        centered_local_contributions = (
            local_coefficients * centered.unsqueeze(1)
        )
        integrated_gradients = (
            path_average_coefficients * centered.unsqueeze(1)
        )

        selected_bias = second.bias.index_select(0, output_selector)
        output_values = torch.nn.functional.linear(
            torch.relu(end_hidden), output_weights, selected_bias
        )
        baseline_outputs = torch.nn.functional.linear(
            torch.relu(start_hidden), output_weights, selected_bias
        )
        baseline_output_values = baseline_outputs.expand_as(output_values)
        local_residuals = (
            output_values
            - centered_local_contributions.sum(dim=-1)
        )

        start_sign = start_hidden > 0
        end_sign = end_hidden > 0
        crossed_hidden_units = (
            start_sign != end_sign
        ).sum(dim=-1)
        boundary_hidden_units = (end_hidden == 0).sum(dim=-1)

    return ExactPathExplanation(
        output_indices=selected,
        inputs=inputs.detach().clone(),
        baseline=reference.detach().clone(),
        output_values=output_values,
        baseline_output_values=baseline_output_values,
        local_coefficients=local_coefficients,
        centered_local_contributions=centered_local_contributions,
        local_residuals=local_residuals,
        path_average_coefficients=path_average_coefficients,
        integrated_gradients=integrated_gradients,
        crossed_hidden_units=crossed_hidden_units,
        boundary_hidden_units=boundary_hidden_units,
    )


def _positive_fraction(start: Tensor, end: Tensor) -> Tensor:
    """Measure the fraction of a linear segment strictly above zero."""

    if start.shape[-1] != end.shape[-1]:
        raise ValueError("hidden widths do not match")
    if start.shape[0] == 1 and end.shape[0] != 1:
        start = start.expand_as(end)
    elif start.shape != end.shape:
        raise ValueError("hidden activation shapes are incompatible")

    fractions = torch.zeros_like(end)
    both_positive = (start > 0) & (end > 0)
    rising = (start <= 0) & (end > 0)
    falling = (start > 0) & (end <= 0)
    fractions[both_positive] = 1
    fractions[rising] = (
        end[rising] / (end[rising] - start[rising])
    )
    fractions[falling] = (
        start[falling] / (start[falling] - end[falling])
    )
    return fractions


def _validate_two_layer_relu_kan(kan: PiecewiseLinearKAN):
    if not isinstance(kan, PiecewiseLinearKAN):
        raise TypeError("kan must be a PiecewiseLinearKAN")
    if len(kan.layers) != 2:
        raise ValueError(
            "exact closed-form path explanation requires two KAN layers"
        )
    first, second = kan.layers
    if first.num_hinges != 0:
        raise ValueError("the first KAN layer must be affine")
    if second.num_hinges != 1:
        raise ValueError(
            "the second KAN layer must have one ReLU hinge per edge"
        )
    if torch.count_nonzero(second.base_slopes.detach()).item() != 0:
        raise ValueError("the second KAN layer must have zero base slopes")
    if torch.count_nonzero(second.breakpoints.detach()).item() != 0:
        raise ValueError("the second KAN layer hinges must be at zero")
    return first, second


def _validate_inputs(input_width: int, inputs: Tensor) -> None:
    if inputs.ndim != 2 or inputs.shape[0] == 0:
        raise ValueError("inputs must have shape (nonempty_batch, features)")
    if inputs.shape[1] != input_width:
        raise ValueError("input width does not match the KAN")
    if not inputs.is_floating_point():
        raise TypeError("inputs must use a floating dtype")


def _validate_output_indices(
    output_width: int, output_indices: Sequence[int]
) -> tuple[int, ...]:
    selected = tuple(output_indices)
    if not selected:
        raise ValueError("output_indices must not be empty")
    if any(type(index) is not int for index in selected):
        raise TypeError("output indices must be integers")
    if len(set(selected)) != len(selected):
        raise ValueError("output_indices must not contain duplicates")
    if any(index < 0 or index >= output_width for index in selected):
        raise IndexError("an output index is outside the KAN output width")
    return selected


def _prepare_baseline(
    inputs: Tensor, baseline: Optional[Tensor]
) -> Tensor:
    if baseline is None:
        return torch.zeros(
            inputs.shape[1], device=inputs.device, dtype=inputs.dtype
        )
    baseline = baseline.to(device=inputs.device, dtype=inputs.dtype)
    if baseline.shape != (inputs.shape[1],):
        raise ValueError("baseline must have shape (features,)")
    return baseline


__all__ = [
    "ExactPathExplanation",
    "explain_two_layer_relu_paths_exact",
]
