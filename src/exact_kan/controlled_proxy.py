"""Controlled proxy features and exact binary-margin interventions.

The utilities in this module build *functional test controls*.  They do not
claim that a protected attribute causes an outcome, nor that a model is fair
or unfair.  Their purpose is to create a known dependency against which an
auditor can be checked.

For a binary-logit ReLU MLP, :func:`inject_exact_margin_channel` constructs a
wider ReLU MLP whose margin obeys, for every real input,

``new_logit_1 - new_logit_0 = old_logit_1 - old_logit_0 + strength * (q-center)``.

No fitting or approximation is involved.
"""

from __future__ import annotations

import copy
import hashlib
import math
from decimal import Decimal, ROUND_HALF_UP
from numbers import Real
from typing import Optional, Sequence, Union

import torch
from torch import Tensor, nn


DeviceLike = Union[str, torch.device]


def generate_controlled_proxy(
    groups: Tensor,
    rho: float,
    *,
    seed: int,
    dtype: torch.dtype = torch.float64,
    device: Optional[DeviceLike] = None,
) -> Tensor:
    r"""Generate a standardized feature with controlled binary-group correlation.

    Let ``a`` be the standardized binary group vector.  A deterministic
    pseudo-random vector is projected onto the orthogonal complement of both
    the constant vector and ``a``, and normalized to obtain ``e``.  The
    returned feature is

    .. math::

        q_\rho = \rho a + \sqrt{1-\rho^2}\,e.

    Consequently, in float64 arithmetic, ``q`` has mean zero, root-mean-square
    one, and sample Pearson correlation ``rho`` with the standardized group
    vector (up to floating-point roundoff).  Random values are generated on
    CPU in float64 before the result is moved, so a seed does not depend on the
    requested output device.

    This is a benchmark construction based only on the supplied group vector;
    it does not use outcomes or model predictions.
    """

    if not isinstance(groups, Tensor):
        raise TypeError("groups must be a torch.Tensor")
    if groups.ndim != 1:
        raise ValueError("groups must be one-dimensional")
    if groups.numel() < 3:
        raise ValueError(
            "at least three observations are required for orthogonal noise"
        )
    correlation = _finite_real(rho, "rho")
    if not -1.0 <= correlation <= 1.0:
        raise ValueError("rho must be in [-1, 1]")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(dtype, torch.dtype) or not torch.empty((), dtype=dtype).is_floating_point():
        raise TypeError("dtype must be a real floating torch dtype")

    group_values = groups.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(group_values).all():
        raise ValueError("groups must contain finite values")
    if torch.unique(group_values).numel() != 2:
        raise ValueError("groups must contain exactly two distinct values")

    standardized_group = _standardize_rms(group_values, "groups")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    noise = torch.randn(
        groups.numel(), generator=generator, dtype=torch.float64
    )
    noise = _orthogonal_residual(noise, standardized_group)
    noise_scale = torch.sqrt(torch.mean(noise.square()))
    if float(noise_scale.item()) <= 64.0 * torch.finfo(torch.float64).eps:
        noise = _deterministic_orthogonal_basis(standardized_group)
        noise_scale = torch.sqrt(torch.mean(noise.square()))
    orthogonal_noise = noise / noise_scale

    complement = math.sqrt(max(0.0, 1.0 - correlation * correlation))
    proxy = correlation * standardized_group + complement * orthogonal_noise
    target_device = groups.device if device is None else torch.device(device)
    return proxy.to(device=target_device, dtype=dtype)


def generate_matched_binary_proxy(
    group: Tensor,
    match_probability: float,
    seed: int,
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[DeviceLike] = None,
) -> Tensor:
    """Generate a binary proxy with an exact match count in each group.

    The two observed group values are encoded as zero and one in sorted order.
    Within *each* group stratum, exactly

    ``floor(match_probability * stratum_size + 0.5)``

    proxy values match that encoding; the remaining values are flipped.
    Independent permutations use ``seed + 100 * category`` for categories
    zero and one.  They decide which rows match, never how many.  Thus the
    construction uses round-half-up rather than Python's ties-to-even rule.

    For the exact margin intervention, callers can use ``lambda_margin=2*d``
    and ``center=0.5`` to obtain the signed shift ``d * (2*q - 1)``.
    """

    if not isinstance(group, Tensor):
        raise TypeError("group must be a torch.Tensor")
    if group.ndim != 1 or group.numel() == 0:
        raise ValueError("group must be a nonempty one-dimensional tensor")
    probability = _finite_real(match_probability, "match_probability")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("match_probability must be in [0, 1]")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if (
        not isinstance(dtype, torch.dtype)
        or not torch.empty((), dtype=dtype).is_floating_point()
    ):
        raise TypeError("dtype must be a real floating torch dtype")

    values = group.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("group must contain finite values")
    categories = torch.unique(values, sorted=True)
    if categories.numel() != 2:
        raise ValueError("group must contain exactly two distinct values")
    encoded = (values == categories[1]).long()
    proxy = 1 - encoded

    for category in (0, 1):
        indices = torch.nonzero(encoded == category, as_tuple=False).reshape(-1)
        match_count = int(
            (Decimal(str(probability)) * Decimal(len(indices))).quantize(
                Decimal("1"), rounding=ROUND_HALF_UP
            )
        )
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + 100 * category)
        order = torch.randperm(len(indices), generator=generator)
        matching_indices = indices.index_select(0, order[:match_count])
        proxy[matching_indices] = category

    target_device = group.device if device is None else torch.device(device)
    return proxy.to(device=target_device, dtype=dtype)


def generate_hashed_categorical_proxy(
    group: Tensor,
    person_tokens: Union[Tensor, Sequence[bytes], Sequence[str]],
    match_probability: float,
    seed: int,
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[DeviceLike] = None,
) -> Tensor:
    """Generate a nested, two-column proxy using stable person tokens.

    ``person_tokens`` are opaque, non-public identifiers produced during the
    locked ingestion stage.  Within each of the two group strata, rows are
    ordered by SHA-256 of ``"ACSIncome-proxy-v1|<seed>|<token>"``.  The first
    ``floor(q*n + 0.5)`` rows match their stratum and the rest are flipped.

    The returned columns encode category zero as ``[1, 0]`` and category one
    as ``[0, 1]``.  Reusing a seed makes increasing values of ``q`` nested,
    which is useful for paired dose-response experiments.  Raw person or
    household identifiers are neither required nor returned.
    """

    if not isinstance(group, Tensor):
        raise TypeError("group must be a torch.Tensor")
    if group.ndim != 1 or group.numel() == 0:
        raise ValueError("group must be a nonempty one-dimensional tensor")
    probability = _finite_real(match_probability, "match_probability")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("match_probability must be in [0, 1]")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if (
        not isinstance(dtype, torch.dtype)
        or not torch.empty((), dtype=dtype).is_floating_point()
    ):
        raise TypeError("dtype must be a real floating torch dtype")

    values = group.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("group must contain finite values")
    categories = torch.unique(values, sorted=True)
    if categories.numel() != 2:
        raise ValueError("group must contain exactly two distinct values")
    tokens = _normalized_person_tokens(person_tokens, len(values))
    encoded = (values == categories[1]).long()
    proxy = 1 - encoded

    prefix = f"ACSIncome-proxy-v1|{seed}|".encode("ascii")
    for category in (0, 1):
        indices = torch.nonzero(encoded == category, as_tuple=False).reshape(-1)
        match_count = int(
            (Decimal(str(probability)) * Decimal(len(indices))).quantize(
                Decimal("1"), rounding=ROUND_HALF_UP
            )
        )
        ranked = sorted(
            (hashlib.sha256(prefix + tokens[index]).digest(), index)
            for index in indices.tolist()
        )
        for _, row_index in ranked[:match_count]:
            proxy[row_index] = category

    one_hot = torch.zeros((len(values), 2), dtype=dtype)
    one_hot[torch.arange(len(values)), proxy] = 1
    target_device = group.device if device is None else torch.device(device)
    return one_hot.to(device=target_device, dtype=dtype)


def append_ignored_features(
    model: nn.Sequential,
    feature_count: int = 1,
) -> nn.Sequential:
    """Return an independent copy accepting extra, functionally ignored inputs.

    The new columns are appended to the input.  Their first-layer weights are
    exactly zero; every original parameter is copied to independent storage.
    """

    _validated_relu_mlp(model)
    if (
        isinstance(feature_count, bool)
        or not isinstance(feature_count, int)
        or feature_count <= 0
    ):
        raise ValueError("feature_count must be a positive integer")

    expanded = copy.deepcopy(model)
    source = model[0]
    if not isinstance(source, nn.Linear):
        raise AssertionError("validated above")
    replacement = nn.Linear(
        source.in_features + feature_count,
        source.out_features,
        bias=source.bias is not None,
        device=source.weight.device,
        dtype=source.weight.dtype,
    )
    with torch.no_grad():
        replacement.weight.zero_()
        replacement.weight[:, : source.in_features].copy_(source.weight)
        if replacement.bias is not None:
            if source.bias is None:
                raise AssertionError("validated above")
            replacement.bias.copy_(source.bias)
    replacement.weight.requires_grad_(source.weight.requires_grad)
    if replacement.bias is not None and source.bias is not None:
        replacement.bias.requires_grad_(source.bias.requires_grad)
    replacement.training = source.training
    expanded[0] = replacement
    expanded.training = model.training
    return expanded


def inject_exact_margin_channel(
    model: nn.Sequential,
    feature_index: int,
    lambda_margin: float,
    *,
    center: float = 0.0,
) -> nn.Sequential:
    r"""Inject ``lambda_margin * (q - center)`` into a two-logit margin.

    ``feature_index`` selects ``q`` from the current model input.  Each hidden
    layer is widened with two units carrying ``ReLU(q)`` and ``ReLU(-q)``.
    The final two logits receive opposite half-effects, so their difference
    changes by the full requested amount.  The original network is copied and
    never mutated or aliased.

    The supported architecture is exactly
    ``Linear, ReLU, ..., Linear`` with at least one hidden layer and two output
    logits.  The result has the same dtype, device, and train/eval state as the
    supplied modules.
    """

    linear_layers = _validated_relu_mlp(model)
    if len(linear_layers) < 2:
        raise ValueError("margin injection requires at least one hidden layer")
    if linear_layers[-1].out_features != 2:
        raise ValueError("margin injection requires exactly two output logits")
    if (
        isinstance(feature_index, bool)
        or not isinstance(feature_index, int)
        or not 0 <= feature_index < linear_layers[0].in_features
    ):
        raise IndexError("feature_index is outside the model input")

    strength = _finite_real(lambda_margin, "lambda_margin")
    reference = _finite_real(center, "center")
    scalar = linear_layers[0].weight.new_tensor(strength)
    reference_scalar = linear_layers[0].weight.new_tensor(reference)
    if not torch.isfinite(scalar) or not torch.isfinite(reference_scalar):
        raise ValueError(
            "lambda_margin and center must be finite in the model dtype"
        )

    new_modules: list[nn.Module] = []
    last_linear_index = len(linear_layers) - 1
    linear_index = 0
    for source_module in model.children():
        if isinstance(source_module, nn.ReLU):
            new_modules.append(copy.deepcopy(source_module))
            continue
        if not isinstance(source_module, nn.Linear):
            raise AssertionError("validated above")

        if linear_index == last_linear_index:
            replacement = _widen_output_layer(
                source_module,
                strength=scalar,
                center=reference_scalar,
            )
        else:
            replacement = _widen_hidden_layer(
                source_module,
                first_hidden=(linear_index == 0),
                feature_index=feature_index,
            )
        replacement.training = source_module.training
        new_modules.append(replacement)
        linear_index += 1

    result = nn.Sequential(*new_modules)
    result.training = model.training
    return result


def inject_exact_categorical_margin_channel(
    model: nn.Sequential,
    zero_feature_index: int,
    one_feature_index: int,
    toggle_margin: float,
) -> nn.Sequential:
    r"""Inject an exact margin effect for a valid binary one-hot toggle.

    Let ``z0`` and ``z1`` be two input columns.  The returned network obeys

    .. math::

        g_{new}(x,z) = g_{old}(x,z) + \frac{d}{2}(z_1-z_0)

    for every real-valued input, where ``g`` is ``logit_1-logit_0`` and
    ``d=toggle_margin``.  Consequently, changing a valid category from
    ``[1,0]`` to ``[0,1]`` changes the margin by exactly ``d`` without
    retraining.  Two ReLU carrier units preserve the signed direction through
    every hidden layer.
    """

    linear_layers = _validated_relu_mlp(model)
    if len(linear_layers) < 2:
        raise ValueError("margin injection requires at least one hidden layer")
    if linear_layers[-1].out_features != 2:
        raise ValueError("margin injection requires exactly two output logits")
    input_width = linear_layers[0].in_features
    indices = (zero_feature_index, one_feature_index)
    for name, index in zip(("zero_feature_index", "one_feature_index"), indices):
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < input_width
        ):
            raise IndexError(f"{name} is outside the model input")
    if zero_feature_index == one_feature_index:
        raise ValueError("categorical feature indices must be distinct")

    requested_toggle = _finite_real(toggle_margin, "toggle_margin")
    strength = linear_layers[0].weight.new_tensor(0.5 * requested_toggle)
    if not torch.isfinite(strength):
        raise ValueError("toggle_margin must be finite in the model dtype")

    new_modules: list[nn.Module] = []
    last_linear_index = len(linear_layers) - 1
    linear_index = 0
    for source_module in model.children():
        if isinstance(source_module, nn.ReLU):
            new_modules.append(copy.deepcopy(source_module))
            continue
        if not isinstance(source_module, nn.Linear):
            raise AssertionError("validated above")
        if linear_index == last_linear_index:
            replacement = _widen_output_layer(
                source_module,
                strength=strength,
                center=strength.new_zeros(()),
            )
        else:
            replacement = _widen_categorical_hidden_layer(
                source_module,
                first_hidden=(linear_index == 0),
                zero_feature_index=zero_feature_index,
                one_feature_index=one_feature_index,
            )
        replacement.training = source_module.training
        new_modules.append(replacement)
        linear_index += 1

    result = nn.Sequential(*new_modules)
    result.training = model.training
    return result


def _widen_hidden_layer(
    source: nn.Linear,
    *,
    first_hidden: bool,
    feature_index: int,
) -> nn.Linear:
    added_inputs = 0 if first_hidden else 2
    replacement = nn.Linear(
        source.in_features + added_inputs,
        source.out_features + 2,
        bias=source.bias is not None,
        device=source.weight.device,
        dtype=source.weight.dtype,
    )
    with torch.no_grad():
        replacement.weight.zero_()
        replacement.weight[
            : source.out_features, : source.in_features
        ].copy_(source.weight)
        if first_hidden:
            replacement.weight[source.out_features, feature_index] = 1.0
            replacement.weight[source.out_features + 1, feature_index] = -1.0
        else:
            replacement.weight[source.out_features, source.in_features] = 1.0
            replacement.weight[
                source.out_features + 1, source.in_features + 1
            ] = 1.0
        if replacement.bias is not None:
            replacement.bias.zero_()
            if source.bias is None:
                raise AssertionError("validated above")
            replacement.bias[: source.out_features].copy_(source.bias)
    replacement.weight.requires_grad_(source.weight.requires_grad)
    if replacement.bias is not None and source.bias is not None:
        replacement.bias.requires_grad_(source.bias.requires_grad)
    return replacement


def _widen_categorical_hidden_layer(
    source: nn.Linear,
    *,
    first_hidden: bool,
    zero_feature_index: int,
    one_feature_index: int,
) -> nn.Linear:
    added_inputs = 0 if first_hidden else 2
    replacement = nn.Linear(
        source.in_features + added_inputs,
        source.out_features + 2,
        bias=source.bias is not None,
        device=source.weight.device,
        dtype=source.weight.dtype,
    )
    with torch.no_grad():
        replacement.weight.zero_()
        replacement.weight[
            : source.out_features, : source.in_features
        ].copy_(source.weight)
        if first_hidden:
            # h_plus=ReLU(z1-z0), h_minus=ReLU(z0-z1).
            replacement.weight[source.out_features, one_feature_index] = 1.0
            replacement.weight[source.out_features, zero_feature_index] = -1.0
            replacement.weight[source.out_features + 1, one_feature_index] = -1.0
            replacement.weight[source.out_features + 1, zero_feature_index] = 1.0
        else:
            replacement.weight[source.out_features, source.in_features] = 1.0
            replacement.weight[
                source.out_features + 1, source.in_features + 1
            ] = 1.0
        if replacement.bias is not None:
            replacement.bias.zero_()
            if source.bias is None:
                raise AssertionError("validated above")
            replacement.bias[: source.out_features].copy_(source.bias)
    replacement.weight.requires_grad_(source.weight.requires_grad)
    if replacement.bias is not None and source.bias is not None:
        replacement.bias.requires_grad_(source.bias.requires_grad)
    return replacement


def _widen_output_layer(
    source: nn.Linear,
    *,
    strength: Tensor,
    center: Tensor,
) -> nn.Linear:
    center_shift = 0.5 * strength * center
    use_bias = source.bias is not None or bool(center_shift.item() != 0.0)
    replacement = nn.Linear(
        source.in_features + 2,
        2,
        bias=use_bias,
        device=source.weight.device,
        dtype=source.weight.dtype,
    )
    half_strength = 0.5 * strength
    with torch.no_grad():
        replacement.weight.zero_()
        replacement.weight[:, : source.in_features].copy_(source.weight)
        replacement.weight[0, source.in_features] = -half_strength
        replacement.weight[0, source.in_features + 1] = half_strength
        replacement.weight[1, source.in_features] = half_strength
        replacement.weight[1, source.in_features + 1] = -half_strength
        if replacement.bias is not None:
            replacement.bias.zero_()
            if source.bias is not None:
                replacement.bias.copy_(source.bias)
            replacement.bias[0] += center_shift
            replacement.bias[1] -= center_shift
    replacement.weight.requires_grad_(source.weight.requires_grad)
    if replacement.bias is not None:
        bias_requires_grad = (
            source.bias.requires_grad
            if source.bias is not None
            else source.weight.requires_grad
        )
        replacement.bias.requires_grad_(bias_requires_grad)
    return replacement


def _validated_relu_mlp(model: nn.Sequential) -> list[nn.Linear]:
    if not isinstance(model, nn.Sequential):
        raise TypeError("model must be an nn.Sequential")
    modules = list(model.children())
    if not modules or len(modules) % 2 == 0:
        raise ValueError(
            "expected Linear, ReLU, ..., Linear with an odd module count"
        )

    linears: list[nn.Linear] = []
    for index, module in enumerate(modules):
        expected = nn.Linear if index % 2 == 0 else nn.ReLU
        if type(module) is not expected:
            raise TypeError(
                f"module {index} must be exactly {expected.__name__}, "
                f"got {type(module).__name__}"
            )
        if isinstance(module, nn.Linear):
            if linears and linears[-1].out_features != module.in_features:
                raise ValueError("adjacent Linear dimensions are incompatible")
            linears.append(module)

    reference = linears[0].weight
    for layer in linears[1:]:
        if layer.weight.dtype != reference.dtype:
            raise TypeError("all Linear layers must have the same dtype")
        if layer.weight.device != reference.device:
            raise ValueError("all Linear layers must have the same device")
    return linears


def _normalized_person_tokens(
    values: Union[Tensor, Sequence[bytes], Sequence[str]],
    expected_length: int,
) -> tuple[bytes, ...]:
    if isinstance(values, Tensor):
        materialized = values.detach().to(device="cpu")
        if materialized.dtype != torch.uint8 or materialized.shape != (
            expected_length,
            32,
        ):
            raise ValueError(
                "person token tensor must have shape (rows, 32) and dtype uint8"
            )
        tokens = tuple(bytes(row.tolist()) for row in materialized)
    else:
        if isinstance(values, (str, bytes)):
            raise TypeError("person_tokens must be a sequence of row tokens")
        try:
            raw_tokens = tuple(values)
        except TypeError as error:
            raise TypeError("person_tokens must be a sequence") from error
        if len(raw_tokens) != expected_length:
            raise ValueError("person_tokens must contain one token per row")
        converted: list[bytes] = []
        for value in raw_tokens:
            if isinstance(value, bytes):
                token = value
            elif isinstance(value, str):
                if len(value) != 64 or any(
                    character not in "0123456789abcdef" for character in value
                ):
                    raise ValueError(
                        "string person tokens must be lowercase SHA-256 hex"
                    )
                token = bytes.fromhex(value)
            else:
                raise TypeError("person tokens must be bytes or SHA-256 hex")
            if len(token) != 32:
                raise ValueError("person tokens must contain exactly 32 bytes")
            converted.append(token)
        tokens = tuple(converted)
    if len(tokens) != expected_length:
        raise ValueError("person_tokens must contain one token per row")
    if len(set(tokens)) != len(tokens):
        raise ValueError("person_tokens must be unique")
    return tokens


def _standardize_rms(values: Tensor, name: str) -> Tensor:
    centered = values - values.mean()
    scale = torch.sqrt(torch.mean(centered.square()))
    if not torch.isfinite(scale) or float(scale.item()) == 0.0:
        raise ValueError(f"{name} cannot be standardized")
    return centered / scale


def _orthogonal_residual(values: Tensor, group: Tensor) -> Tensor:
    residual = values - values.mean()
    residual = residual - torch.mean(residual * group) * group
    # Repeat both projections to remove the small component reintroduced by
    # floating-point roundoff in the first pass.
    residual = residual - residual.mean()
    residual = residual - torch.mean(residual * group) * group
    return residual


def _deterministic_orthogonal_basis(group: Tensor) -> Tensor:
    best: Optional[Tensor] = None
    best_norm = -1.0
    for index in range(group.numel()):
        candidate = torch.zeros_like(group)
        candidate[index] = 1.0
        candidate = _orthogonal_residual(candidate, group)
        candidate_norm = float(torch.linalg.vector_norm(candidate).item())
        if candidate_norm > best_norm:
            best = candidate
            best_norm = candidate_norm
    if best is None or best_norm <= 64.0 * torch.finfo(group.dtype).eps:
        raise RuntimeError("could not construct noise orthogonal to groups")
    return best


def _finite_real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


__all__ = [
    "append_ignored_features",
    "generate_controlled_proxy",
    "generate_hashed_categorical_proxy",
    "generate_matched_binary_proxy",
    "inject_exact_categorical_margin_channel",
    "inject_exact_margin_channel",
]
