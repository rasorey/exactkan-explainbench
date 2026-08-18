"""Exact straight-line path explanations for ReLU MLPs and canonical KANs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

import torch
from torch import Tensor, nn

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


class PathBoundaryAmbiguityError(ValueError):
    """Raised when a path follows a ReLU boundary for positive length."""


@dataclass(frozen=True)
class DeepExactPathExplanation:
    """ExactLine-style explanation for a ReLU network of arbitrary depth.

    The path from the common ``baseline`` to every input is partitioned into
    intervals on which the complete network is affine. Coefficient and
    attribution tensors use shape ``(sample, selected_output, input_feature)``.

    ``boundary_hidden_unit_segments`` counts hidden-unit/interval pairs whose
    preactivation is identically zero. Such paths have no unique ordinary
    ambient gradient. The ``zero`` policy follows PyTorch's ``ReLU'(0)=0``
    convention and reports the ambiguity; the ``raise`` policy rejects it.
    Isolated breakpoints and endpoint crossings have measure zero and do not
    create this ambiguity.
    """

    source_kind: str
    boundary_policy: str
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
    path_breakpoints: tuple[tuple[float, ...], ...]
    interval_counts: Tensor
    layer_unique_breakpoint_counts: Tensor
    layer_crossing_event_counts: Tensor
    layer_coincident_event_counts: Tensor
    boundary_hidden_unit_segments: Tensor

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

    @property
    def has_boundary_segments(self) -> bool:
        return bool(
            torch.count_nonzero(self.boundary_hidden_unit_segments).item()
        )


@dataclass(frozen=True)
class _LineSegment:
    left: float
    right: float
    slope: Tensor
    intercept: Tensor
    jacobian: Tensor


def explain_relu_mlp_paths_exact(
    model: nn.Sequential,
    inputs: Tensor,
    output_indices: Sequence[int],
    *,
    baseline: Optional[Tensor] = None,
    boundary_policy: Literal["raise", "zero"] = "raise",
    max_intervals: int = 100_000,
) -> DeepExactPathExplanation:
    r"""Compute exact straight-line Integrated Gradients for a ReLU MLP.

    The accepted architecture is ``Linear, ReLU, ..., Linear``. Unlike
    numerical quadrature, the method discovers every affine interval of the
    network along each requested path, evaluates its constant Jacobian, and
    integrates with the exact interval lengths represented by the working
    floating-point dtype.
    """

    weights, biases = _extract_relu_mlp_stack(model)
    return _explain_linear_relu_stack_exact(
        weights,
        biases,
        inputs,
        output_indices,
        baseline=baseline,
        boundary_policy=boundary_policy,
        max_intervals=max_intervals,
        source_kind="relu_mlp",
    )


def explain_relu_kan_paths_exact(
    kan: PiecewiseLinearKAN,
    inputs: Tensor,
    output_indices: Sequence[int],
    *,
    baseline: Optional[Tensor] = None,
    boundary_policy: Literal["raise", "zero"] = "raise",
    max_intervals: int = 100_000,
) -> DeepExactPathExplanation:
    r"""Compute exact straight-line Integrated Gradients for a canonical KAN.

    A canonical KAN is the direct image of a
    ``Linear, ReLU, ..., Linear`` MLP under :func:`exact_kan.mlp_to_kan`.
    Its edge functions are decoded algebraically; no fitting, sampling, or
    numerical differentiation is used.
    """

    weights, biases = _extract_canonical_relu_kan_stack(kan)
    return _explain_linear_relu_stack_exact(
        weights,
        biases,
        inputs,
        output_indices,
        baseline=baseline,
        boundary_policy=boundary_policy,
        max_intervals=max_intervals,
        source_kind="canonical_relu_kan",
    )


def _explain_linear_relu_stack_exact(
    weights: Sequence[Tensor],
    biases: Sequence[Tensor],
    inputs: Tensor,
    output_indices: Sequence[int],
    *,
    baseline: Optional[Tensor],
    boundary_policy: str,
    max_intervals: int,
    source_kind: str,
) -> DeepExactPathExplanation:
    if not weights:
        raise ValueError("the network must contain at least one Linear layer")
    _validate_inputs(weights[0].shape[1], inputs)
    _validate_stack_tensors(weights, biases, inputs)
    selected = _validate_output_indices(
        weights[-1].shape[0], output_indices
    )
    reference = _prepare_baseline(inputs, baseline)
    if not torch.isfinite(reference).all():
        raise ValueError("baseline must contain only finite values")
    if boundary_policy not in {"raise", "zero"}:
        raise ValueError("boundary_policy must be 'raise' or 'zero'")
    if (
        isinstance(max_intervals, bool)
        or not isinstance(max_intervals, int)
        or max_intervals <= 0
    ):
        raise ValueError("max_intervals must be a positive integer")

    with torch.no_grad():
        output_selector = torch.tensor(
            selected, device=inputs.device, dtype=torch.long
        )
        output_values, local_all = _stack_values_and_jacobians(
            weights, biases, inputs
        )
        baseline_values, _ = _stack_values_and_jacobians(
            weights, biases, reference.unsqueeze(0)
        )
        output_values = output_values.index_select(1, output_selector)
        baseline_output_values = baseline_values.index_select(
            1, output_selector
        ).expand(inputs.shape[0], -1)
        local_coefficients = local_all.index_select(1, output_selector)

        path_coefficients: list[Tensor] = []
        all_breakpoints: list[tuple[float, ...]] = []
        interval_counts: list[int] = []
        layer_unique_counts: list[list[int]] = []
        layer_event_counts: list[list[int]] = []
        layer_coincident_counts: list[list[int]] = []
        boundary_counts: list[list[int]] = []

        for sample_index, input_row in enumerate(inputs):
            (
                average_jacobian,
                breakpoints,
                unique_counts,
                event_counts,
                coincident_counts,
                sample_boundary_counts,
            ) = _enumerate_sample_path(
                weights,
                biases,
                reference,
                input_row,
                output_selector,
                boundary_policy=boundary_policy,
                max_intervals=max_intervals,
                sample_index=sample_index,
                zero_path_local_jacobian=local_coefficients[sample_index],
            )
            path_coefficients.append(average_jacobian)
            all_breakpoints.append(breakpoints)
            interval_counts.append(len(breakpoints) + 1)
            layer_unique_counts.append(unique_counts)
            layer_event_counts.append(event_counts)
            layer_coincident_counts.append(coincident_counts)
            boundary_counts.append(sample_boundary_counts)

        path_average_coefficients = torch.stack(path_coefficients)
        centered = inputs - reference
        centered_local_contributions = (
            local_coefficients * centered.unsqueeze(1)
        )
        integrated_gradients = (
            path_average_coefficients * centered.unsqueeze(1)
        )
        local_residuals = (
            output_values
            - centered_local_contributions.sum(dim=-1)
        )
        hidden_layers = len(weights) - 1
        diagnostic_shape = (inputs.shape[0], hidden_layers)

        def diagnostic_tensor(rows: list[list[int]]) -> Tensor:
            if hidden_layers == 0:
                return torch.empty(
                    diagnostic_shape,
                    device=inputs.device,
                    dtype=torch.long,
                )
            return torch.tensor(
                rows, device=inputs.device, dtype=torch.long
            )

    return DeepExactPathExplanation(
        source_kind=source_kind,
        boundary_policy=boundary_policy,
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
        path_breakpoints=tuple(all_breakpoints),
        interval_counts=torch.tensor(
            interval_counts, device=inputs.device, dtype=torch.long
        ),
        layer_unique_breakpoint_counts=diagnostic_tensor(
            layer_unique_counts
        ),
        layer_crossing_event_counts=diagnostic_tensor(
            layer_event_counts
        ),
        layer_coincident_event_counts=diagnostic_tensor(
            layer_coincident_counts
        ),
        boundary_hidden_unit_segments=diagnostic_tensor(
            boundary_counts
        ),
    )


def _enumerate_sample_path(
    weights: Sequence[Tensor],
    biases: Sequence[Tensor],
    baseline: Tensor,
    input_row: Tensor,
    output_selector: Tensor,
    *,
    boundary_policy: str,
    max_intervals: int,
    sample_index: int,
    zero_path_local_jacobian: Tensor,
) -> tuple[
    Tensor,
    tuple[float, ...],
    list[int],
    list[int],
    list[int],
    list[int],
]:
    direction = input_row - baseline
    hidden_layers = len(weights) - 1
    if torch.count_nonzero(direction).item() == 0:
        boundary_counts = _zero_path_boundary_counts(
            weights, biases, baseline
        )
        return (
            zero_path_local_jacobian,
            (),
            [0] * hidden_layers,
            [0] * hidden_layers,
            [0] * hidden_layers,
            boundary_counts,
        )

    input_width = baseline.numel()
    segments = [
        _LineSegment(
            left=0.0,
            right=1.0,
            slope=direction,
            intercept=baseline,
            jacobian=torch.eye(
                input_width,
                device=baseline.device,
                dtype=baseline.dtype,
            ),
        )
    ]
    layer_unique_counts: list[int] = []
    layer_event_counts: list[int] = []
    layer_coincident_counts: list[int] = []
    boundary_counts: list[int] = []

    for layer_index, (weight, bias) in enumerate(
        zip(weights[:-1], biases[:-1])
    ):
        next_segments: list[_LineSegment] = []
        event_count = 0
        unique_count = 0
        boundary_count = 0
        for segment in segments:
            preactivation_slope = weight @ segment.slope
            preactivation_intercept = (
                weight @ segment.intercept + bias
            )
            preactivation_jacobian = weight @ segment.jacobian
            aligned = (
                (preactivation_slope == 0)
                & (preactivation_intercept == 0)
            )
            aligned_count = int(aligned.sum().item())
            if aligned_count and boundary_policy == "raise":
                raise PathBoundaryAmbiguityError(
                    "sample "
                    f"{sample_index} follows a ReLU boundary in hidden "
                    f"layer {layer_index} on "
                    f"({segment.left:.17g}, {segment.right:.17g}); "
                    "use boundary_policy='zero' to apply PyTorch's "
                    "zero-derivative convention explicitly"
                )

            roots: list[float] = []
            nonconstant = torch.nonzero(
                preactivation_slope != 0, as_tuple=False
            ).flatten()
            for unit_index in nonconstant.tolist():
                root = float(
                    (
                        -preactivation_intercept[unit_index]
                        / preactivation_slope[unit_index]
                    ).item()
                )
                if segment.left < root < segment.right:
                    roots.append(root)
            event_count += len(roots)
            unique_roots = _deduplicate_roots(
                sorted(roots), dtype=baseline.dtype
            )
            boundary_count += aligned_count * (len(unique_roots) + 1)
            unique_count += len(unique_roots)
            cuts = [segment.left, *unique_roots, segment.right]
            for left, right in zip(cuts, cuts[1:]):
                midpoint = _strict_midpoint(left, right)
                midpoint_tensor = baseline.new_tensor(midpoint)
                active = (
                    preactivation_slope * midpoint_tensor
                    + preactivation_intercept
                    > 0
                )
                next_segments.append(
                    _LineSegment(
                        left=left,
                        right=right,
                        slope=preactivation_slope * active,
                        intercept=preactivation_intercept * active,
                        jacobian=(
                            preactivation_jacobian
                            * active.unsqueeze(-1)
                        ),
                    )
                )
                if len(next_segments) > max_intervals:
                    raise RuntimeError(
                        "exact path partition exceeded max_intervals="
                        f"{max_intervals} for sample {sample_index} after "
                        f"hidden layer {layer_index}"
                    )
        segments = next_segments
        layer_unique_counts.append(unique_count)
        layer_event_counts.append(event_count)
        layer_coincident_counts.append(event_count - unique_count)
        boundary_counts.append(boundary_count)

    final_weight = weights[-1].index_select(0, output_selector)
    average_jacobian = baseline.new_zeros(
        (output_selector.numel(), baseline.numel())
    )
    for segment in segments:
        final_jacobian = final_weight @ segment.jacobian
        average_jacobian += (
            segment.right - segment.left
        ) * final_jacobian

    breakpoints = tuple(segment.right for segment in segments[:-1])
    return (
        average_jacobian,
        breakpoints,
        layer_unique_counts,
        layer_event_counts,
        layer_coincident_counts,
        boundary_counts,
    )


def _zero_path_boundary_counts(
    weights: Sequence[Tensor],
    biases: Sequence[Tensor],
    point: Tensor,
) -> list[int]:
    activation = point
    counts: list[int] = []
    for weight, bias in zip(weights[:-1], biases[:-1]):
        preactivation = weight @ activation + bias
        counts.append(int((preactivation == 0).sum().item()))
        activation = torch.relu(preactivation)
    return counts


def _deduplicate_roots(
    roots: Sequence[float], *, dtype: torch.dtype
) -> list[float]:
    if not roots:
        return []
    if dtype not in {torch.float32, torch.float64}:
        raise TypeError(
            "exact path enumeration supports torch.float32 and torch.float64"
        )
    result = [roots[0]]
    for root in roots[1:]:
        if root == result[-1]:
            continue
        result.append(root)
    return result


def _strict_midpoint(left: float, right: float) -> float:
    if not (math.isfinite(left) and math.isfinite(right) and left < right):
        raise RuntimeError("path partition contains an invalid interval")
    midpoint = left + (right - left) / 2
    if not left < midpoint < right:
        midpoint = math.nextafter(left, right)
    if not left < midpoint < right:
        raise RuntimeError(
            "two distinct path breakpoints have no representable midpoint"
        )
    return midpoint


def _stack_values_and_jacobians(
    weights: Sequence[Tensor],
    biases: Sequence[Tensor],
    inputs: Tensor,
) -> tuple[Tensor, Tensor]:
    batch_size, input_width = inputs.shape
    activation = inputs
    jacobian = torch.eye(
        input_width, device=inputs.device, dtype=inputs.dtype
    ).expand(batch_size, input_width, input_width)
    for index, (weight, bias) in enumerate(zip(weights, biases)):
        preactivation = torch.nn.functional.linear(
            activation, weight, bias
        )
        jacobian = torch.matmul(weight, jacobian)
        if index + 1 < len(weights):
            active = preactivation > 0
            activation = torch.relu(preactivation)
            jacobian = jacobian * active.unsqueeze(-1)
        else:
            activation = preactivation
    return activation, jacobian


def _extract_relu_mlp_stack(
    model: nn.Sequential,
) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
    if not isinstance(model, nn.Sequential):
        raise TypeError("model must be an nn.Sequential")
    modules = list(model.children())
    if not modules or len(modules) % 2 == 0:
        raise ValueError(
            "expected Linear, ReLU, ..., Linear with at least one Linear"
        )
    linear_layers: list[nn.Linear] = []
    for index, module in enumerate(modules):
        expected = nn.Linear if index % 2 == 0 else nn.ReLU
        if type(module) is not expected:
            raise TypeError(
                f"module {index} must be exactly {expected.__name__}, "
                f"got {type(module).__name__}"
            )
        if isinstance(module, nn.Linear):
            if (
                linear_layers
                and linear_layers[-1].out_features != module.in_features
            ):
                raise ValueError(
                    "adjacent Linear layer dimensions are incompatible"
                )
            linear_layers.append(module)
    weights = tuple(layer.weight.detach() for layer in linear_layers)
    biases = tuple(
        (
            layer.bias.detach()
            if layer.bias is not None
            else layer.weight.detach().new_zeros(layer.out_features)
        )
        for layer in linear_layers
    )
    return weights, biases


def _extract_canonical_relu_kan_stack(
    kan: PiecewiseLinearKAN,
) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
    if not isinstance(kan, PiecewiseLinearKAN):
        raise TypeError("kan must be a PiecewiseLinearKAN")
    first = kan.layers[0]
    if first.num_hinges != 0:
        raise ValueError("the first KAN layer must be affine")
    weights: list[Tensor] = [first.base_slopes.detach()]
    biases: list[Tensor] = [first.bias.detach()]
    for layer_index, layer in enumerate(kan.layers[1:], start=1):
        if layer.num_hinges != 1:
            raise ValueError(
                f"KAN layer {layer_index} must have one ReLU hinge per edge"
            )
        if torch.count_nonzero(layer.base_slopes.detach()).item() != 0:
            raise ValueError(
                f"KAN layer {layer_index} must have zero base slopes"
            )
        if torch.count_nonzero(layer.breakpoints.detach()).item() != 0:
            raise ValueError(
                f"KAN layer {layer_index} hinges must be at zero"
            )
        weights.append(layer.hinge_coefficients[..., 0].detach())
        biases.append(layer.bias.detach())
    return tuple(weights), tuple(biases)


def _validate_stack_tensors(
    weights: Sequence[Tensor],
    biases: Sequence[Tensor],
    inputs: Tensor,
) -> None:
    if len(weights) != len(biases):
        raise ValueError("weights and biases must have the same length")
    previous_width = inputs.shape[1]
    for index, (weight, bias) in enumerate(zip(weights, biases)):
        if weight.ndim != 2 or weight.shape[1] != previous_width:
            raise ValueError(
                f"Linear layer {index} has incompatible dimensions"
            )
        if bias.shape != (weight.shape[0],):
            raise ValueError(f"Linear layer {index} has an invalid bias")
        if weight.dtype != inputs.dtype or bias.dtype != inputs.dtype:
            raise TypeError(
                "inputs and all network parameters must have the same dtype"
            )
        if weight.device != inputs.device or bias.device != inputs.device:
            raise ValueError(
                "inputs and all network parameters must use the same device"
            )
        if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise ValueError("network parameters must contain only finite values")
        previous_width = weight.shape[0]
    if inputs.dtype not in {torch.float32, torch.float64}:
        raise TypeError(
            "exact path enumeration supports torch.float32 and torch.float64"
        )
    if not torch.isfinite(inputs).all():
        raise ValueError("inputs must contain only finite values")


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
    "DeepExactPathExplanation",
    "ExactPathExplanation",
    "PathBoundaryAmbiguityError",
    "explain_relu_kan_paths_exact",
    "explain_relu_mlp_paths_exact",
    "explain_two_layer_relu_paths_exact",
]
