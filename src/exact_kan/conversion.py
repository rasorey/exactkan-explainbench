"""Bidirectional compilers for ReLU MLPs and piecewise-linear KANs."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn

from .layers import PiecewiseLinearKAN, PiecewiseLinearKANLayer


def mlp_to_kan(model: nn.Sequential) -> PiecewiseLinearKAN:
    r"""Convert ``Linear, ReLU, ..., Linear`` to an equivalent KAN.

    For the first affine layer, each edge is linear. Every later edge absorbs
    the preceding node activation:

    .. math::

        \phi^\ell_{ji}(t) = W^\ell_{ji}\operatorname{ReLU}(t).

    No data, fitting, or retraining is involved.
    """

    linear_layers = _validate_relu_mlp(model)
    kan_layers: list[PiecewiseLinearKANLayer] = []
    source_bias_flags: list[bool] = []

    for index, linear in enumerate(linear_layers):
        weight = linear.weight.detach()
        bias = (
            linear.bias.detach()
            if linear.bias is not None
            else weight.new_zeros(linear.out_features)
        )
        source_bias_flags.append(linear.bias is not None)

        if index == 0:
            kan_layer = PiecewiseLinearKANLayer.from_components(
                base_slopes=weight,
                bias=bias,
            )
        else:
            zeros = torch.zeros_like(weight)
            breakpoints = weight.new_zeros(
                (linear.out_features, linear.in_features, 1)
            )
            coefficients = weight.unsqueeze(-1)
            kan_layer = PiecewiseLinearKANLayer.from_components(
                base_slopes=zeros,
                bias=bias,
                breakpoints=breakpoints,
                hinge_coefficients=coefficients,
            )
        kan_layers.append(kan_layer)

    kan = PiecewiseLinearKAN(
        kan_layers, source_bias_flags=source_bias_flags
    )
    kan.train(model.training)
    return kan


def kan_to_mlp(
    kan: PiecewiseLinearKAN,
    *,
    prefer_canonical: bool = True,
    fold_adjacent_linears: bool = True,
) -> nn.Sequential:
    """Compile a piecewise-linear KAN into a conventional ReLU MLP.

    A canonical KAN created by :func:`mlp_to_kan` is decoded without expanding
    its width. A general edited KAN is represented with hinge features and may
    require a wider, sparse MLP.
    """

    if not isinstance(kan, PiecewiseLinearKAN):
        raise TypeError("kan must be a PiecewiseLinearKAN")

    if prefer_canonical and _is_canonical_relu_kan(kan):
        model = _decode_canonical_relu_kan(kan)
    else:
        modules: list[nn.Module] = []
        for layer in kan.layers:
            modules.extend(_compile_general_kan_layer(layer))
        if fold_adjacent_linears:
            modules = _fold_linears(modules)
        model = nn.Sequential(*modules)

    model.train(kan.training)
    return model


def _validate_relu_mlp(model: nn.Sequential) -> list[nn.Linear]:
    if not isinstance(model, nn.Sequential):
        raise TypeError("model must be an nn.Sequential")
    modules = list(model.children())
    if not modules:
        raise ValueError("model must not be empty")
    if len(modules) % 2 == 0:
        raise ValueError(
            "expected an odd number of modules ending in nn.Linear"
        )

    linear_layers: list[nn.Linear] = []
    for index, module in enumerate(modules):
        expected_type = nn.Linear if index % 2 == 0 else nn.ReLU
        if type(module) is not expected_type:
            raise TypeError(
                f"module {index} must be exactly {expected_type.__name__}, "
                f"got {type(module).__name__}"
            )
        if isinstance(module, nn.Linear):
            if linear_layers and (
                linear_layers[-1].out_features != module.in_features
            ):
                raise ValueError(
                    "adjacent Linear layer dimensions are incompatible"
                )
            linear_layers.append(module)

    reference = linear_layers[0].weight
    for linear in linear_layers[1:]:
        if linear.weight.dtype != reference.dtype:
            raise TypeError("all Linear layers must have the same dtype")
        if linear.weight.device != reference.device:
            raise ValueError("all Linear layers must be on the same device")
    return linear_layers


def _is_canonical_relu_kan(kan: PiecewiseLinearKAN) -> bool:
    first = kan.layers[0]
    if first.num_hinges != 0:
        return False

    for layer in kan.layers[1:]:
        if layer.num_hinges != 1:
            return False
        if torch.count_nonzero(layer.base_slopes.detach()).item() != 0:
            return False
        if torch.count_nonzero(layer.breakpoints.detach()).item() != 0:
            return False
    return True


def _decode_canonical_relu_kan(
    kan: PiecewiseLinearKAN,
) -> nn.Sequential:
    modules: list[nn.Module] = []
    bias_flags = kan.source_bias_flags

    for index, layer in enumerate(kan.layers):
        if index:
            modules.append(nn.ReLU())
            weight = layer.hinge_coefficients[..., 0]
        else:
            weight = layer.base_slopes

        source_had_bias = (
            bias_flags[index] if bias_flags is not None else True
        )
        has_current_bias = (
            torch.count_nonzero(layer.bias.detach()).item() != 0
        )
        use_bias = source_had_bias or has_current_bias
        linear = nn.Linear(
            layer.in_features,
            layer.out_features,
            bias=use_bias,
            device=weight.device,
            dtype=weight.dtype,
        )
        with torch.no_grad():
            linear.weight.copy_(weight)
            if linear.bias is not None:
                linear.bias.copy_(layer.bias)
        modules.append(linear)

    return nn.Sequential(*modules)


def _compile_general_kan_layer(
    layer: PiecewiseLinearKANLayer,
) -> list[nn.Module]:
    slopes = layer.base_slopes.detach()
    coefficients = layer.hinge_coefficients.detach()
    breakpoints = layer.breakpoints.detach()
    bias = layer.bias.detach()

    has_hinges = (
        layer.num_hinges > 0
        and torch.count_nonzero(coefficients).item() != 0
    )
    if not has_hinges:
        linear = nn.Linear(
            layer.in_features,
            layer.out_features,
            bias=True,
            device=slopes.device,
            dtype=slopes.dtype,
        )
        with torch.no_grad():
            linear.weight.copy_(slopes)
            linear.bias.copy_(bias)
        return [linear]

    # Each feature is ReLU(sign * x_i + offset). Reusing identical features
    # across outputs avoids one hidden neuron per edge when breakpoints match.
    feature_indices: dict[tuple[int, float, float], int] = {}
    feature_specs: list[tuple[int, float, float]] = []
    contributions: list[tuple[int, int, Tensor]] = []

    def ensure_feature(
        input_index: int, sign: float, offset: float
    ) -> int:
        key = (input_index, sign, offset)
        if key not in feature_indices:
            feature_indices[key] = len(feature_specs)
            feature_specs.append(key)
        return feature_indices[key]

    nonzero_slopes = torch.nonzero(slopes, as_tuple=False)
    for output_index, input_index in nonzero_slopes.tolist():
        positive = ensure_feature(input_index, 1.0, 0.0)
        negative = ensure_feature(input_index, -1.0, 0.0)
        slope = slopes[output_index, input_index]
        contributions.append((output_index, positive, slope))
        contributions.append((output_index, negative, -slope))

    nonzero_hinges = torch.nonzero(coefficients, as_tuple=False)
    for output_index, input_index, hinge_index in nonzero_hinges.tolist():
        breakpoint = float(
            breakpoints[
                output_index, input_index, hinge_index
            ].item()
        )
        feature = ensure_feature(input_index, 1.0, -breakpoint)
        coefficient = coefficients[
            output_index, input_index, hinge_index
        ]
        contributions.append((output_index, feature, coefficient))

    hidden_width = len(feature_specs)
    hidden = nn.Linear(
        layer.in_features,
        hidden_width,
        bias=True,
        device=slopes.device,
        dtype=slopes.dtype,
    )
    output = nn.Linear(
        hidden_width,
        layer.out_features,
        bias=True,
        device=slopes.device,
        dtype=slopes.dtype,
    )

    with torch.no_grad():
        hidden.weight.zero_()
        hidden.bias.zero_()
        for feature_index, (
            input_index,
            sign,
            offset,
        ) in enumerate(feature_specs):
            hidden.weight[feature_index, input_index] = sign
            hidden.bias[feature_index] = offset

        output.weight.zero_()
        output.bias.copy_(bias)
        for output_index, feature_index, value in contributions:
            output.weight[output_index, feature_index] += value

    return [hidden, nn.ReLU(), output]


def _fold_linears(modules: Iterable[nn.Module]) -> list[nn.Module]:
    folded: list[nn.Module] = []
    for module in modules:
        if (
            folded
            and isinstance(folded[-1], nn.Linear)
            and isinstance(module, nn.Linear)
        ):
            folded[-1] = _compose_linears(folded[-1], module)
        else:
            folded.append(module)
    return folded


def _compose_linears(first: nn.Linear, second: nn.Linear) -> nn.Linear:
    if first.out_features != second.in_features:
        raise ValueError("cannot compose incompatible Linear layers")
    if first.bias is None or second.bias is None:
        raise ValueError("internal compiler expects biased Linear layers")

    combined = nn.Linear(
        first.in_features,
        second.out_features,
        bias=True,
        device=first.weight.device,
        dtype=first.weight.dtype,
    )
    with torch.no_grad():
        combined.weight.copy_(second.weight @ first.weight)
        combined.bias.copy_(
            second.weight @ first.bias + second.bias
        )
    return combined
