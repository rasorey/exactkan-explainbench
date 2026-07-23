"""Piecewise-linear Kolmogorov-Arnold network layers."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class PiecewiseLinearKANLayer(nn.Module):
    r"""A KAN layer whose edge functions use a hinge representation.

    The layer computes

    .. math::

        y_j = b_j + \sum_i \left[
            s_{ji} x_i
            + \sum_r c_{jir}\operatorname{ReLU}(x_i-\tau_{jir})
        \right].

    Constants are stored in the node bias ``b`` rather than distributed over
    edges. This is a canonical representation: edge-wise constants are not
    identifiable because only their sum affects the output.
    """

    in_features: int
    out_features: int
    num_hinges: int

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_hinges: int = 0,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        if in_features <= 0:
            raise ValueError("in_features must be positive")
        if out_features <= 0:
            raise ValueError("out_features must be positive")
        if num_hinges < 0:
            raise ValueError("num_hinges must be non-negative")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.num_hinges = int(num_hinges)

        factory_kwargs = {"device": device, "dtype": dtype}
        self.base_slopes = nn.Parameter(
            torch.empty((out_features, in_features), **factory_kwargs)
        )
        self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        self.breakpoints = nn.Parameter(
            torch.empty(
                (out_features, in_features, num_hinges), **factory_kwargs
            )
        )
        self.hinge_coefficients = nn.Parameter(
            torch.empty(
                (out_features, in_features, num_hinges), **factory_kwargs
            )
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.base_slopes, a=math.sqrt(5))
        bound = 1 / math.sqrt(self.in_features)
        nn.init.uniform_(self.bias, -bound, bound)
        with torch.no_grad():
            self.breakpoints.zero_()
            self.hinge_coefficients.zero_()

    @classmethod
    def from_components(
        cls,
        base_slopes: Tensor,
        bias: Optional[Tensor] = None,
        breakpoints: Optional[Tensor] = None,
        hinge_coefficients: Optional[Tensor] = None,
    ) -> "PiecewiseLinearKANLayer":
        """Build a layer from explicit tensors, copying all inputs."""

        if base_slopes.ndim != 2:
            raise ValueError("base_slopes must have shape (out, in)")
        out_features, in_features = base_slopes.shape

        if (breakpoints is None) != (hinge_coefficients is None):
            raise ValueError(
                "breakpoints and hinge_coefficients must be supplied together"
            )

        if breakpoints is None:
            num_hinges = 0
            expected_shape = (out_features, in_features, 0)
            breakpoints = base_slopes.new_empty(expected_shape)
            hinge_coefficients = base_slopes.new_empty(expected_shape)
        else:
            if breakpoints.ndim != 3:
                raise ValueError("breakpoints must have shape (out, in, hinges)")
            if breakpoints.shape[:2] != base_slopes.shape:
                raise ValueError(
                    "breakpoints leading dimensions must match base_slopes"
                )
            if hinge_coefficients is None:
                raise AssertionError("validated above")
            if hinge_coefficients.shape != breakpoints.shape:
                raise ValueError(
                    "hinge_coefficients must have the same shape as breakpoints"
                )
            num_hinges = breakpoints.shape[-1]

        if bias is None:
            bias = base_slopes.new_zeros(out_features)
        elif bias.shape != (out_features,):
            raise ValueError("bias must have shape (out,)")

        layer = cls(
            in_features,
            out_features,
            num_hinges,
            device=base_slopes.device,
            dtype=base_slopes.dtype,
        )
        with torch.no_grad():
            layer.base_slopes.copy_(base_slopes)
            layer.bias.copy_(bias.to(base_slopes))
            layer.breakpoints.copy_(breakpoints.to(base_slopes))
            layer.hinge_coefficients.copy_(hinge_coefficients.to(base_slopes))
        return layer

    def edge_values(self, inputs: Tensor) -> Tensor:
        """Return each edge contribution before summation.

        The returned shape is ``(*inputs.shape[:-1], out_features,
        in_features)``. Node biases are deliberately excluded.
        """

        self._validate_inputs(inputs)
        values = inputs.unsqueeze(-2) * self.base_slopes
        if self.num_hinges:
            shifted = (
                inputs.unsqueeze(-2).unsqueeze(-1) - self.breakpoints
            )
            values = values + (
                F.relu(shifted) * self.hinge_coefficients
            ).sum(dim=-1)
        return values

    def edge_slopes(self, inputs: Tensor) -> Tensor:
        """Return local derivatives of every edge at ``inputs``.

        At a breakpoint, the returned derivative follows PyTorch's ReLU
        convention and uses a zero derivative for that hinge.
        """

        self._validate_inputs(inputs)
        target_shape = (
            *inputs.shape[:-1],
            self.out_features,
            self.in_features,
        )
        slopes = self.base_slopes.expand(target_shape)
        if self.num_hinges:
            active = (
                inputs.unsqueeze(-2).unsqueeze(-1) > self.breakpoints
            )
            slopes = slopes + (
                active * self.hinge_coefficients
            ).sum(dim=-1)
        return slopes

    def forward(self, inputs: Tensor) -> Tensor:
        self._validate_inputs(inputs)
        outputs = F.linear(inputs, self.base_slopes, self.bias)
        if self.num_hinges:
            shifted = (
                inputs.unsqueeze(-2).unsqueeze(-1) - self.breakpoints
            )
            outputs = outputs + (
                F.relu(shifted) * self.hinge_coefficients
            ).sum(dim=(-1, -2))
        return outputs

    def _validate_inputs(self, inputs: Tensor) -> None:
        if inputs.ndim == 0 or inputs.shape[-1] != self.in_features:
            raise ValueError(
                f"expected input with final dimension {self.in_features}, "
                f"got shape {tuple(inputs.shape)}"
            )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"num_hinges={self.num_hinges}"
        )


class PiecewiseLinearKAN(nn.Module):
    """A composition of :class:`PiecewiseLinearKANLayer` objects."""

    def __init__(
        self,
        layers: Iterable[PiecewiseLinearKANLayer],
        *,
        source_bias_flags: Optional[Iterable[bool]] = None,
    ) -> None:
        super().__init__()
        materialized_layers = list(layers)
        if not materialized_layers:
            raise ValueError("a KAN must contain at least one layer")
        for left, right in zip(
            materialized_layers, materialized_layers[1:]
        ):
            if left.out_features != right.in_features:
                raise ValueError(
                    "adjacent KAN layer dimensions are incompatible: "
                    f"{left.out_features} != {right.in_features}"
                )

        self.layers = nn.ModuleList(materialized_layers)
        if source_bias_flags is None:
            self.source_bias_flags: Optional[tuple[bool, ...]] = None
        else:
            flags = tuple(bool(flag) for flag in source_bias_flags)
            if len(flags) != len(materialized_layers):
                raise ValueError(
                    "source_bias_flags must have one entry per layer"
                )
            self.source_bias_flags = flags

    @property
    def widths(self) -> tuple[int, ...]:
        return (
            self.layers[0].in_features,
            *(layer.out_features for layer in self.layers),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        outputs = inputs
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def get_extra_state(self) -> dict[str, Any]:
        return {
            "source_bias_flags": (
                list(self.source_bias_flags)
                if self.source_bias_flags is not None
                else None
            )
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        flags = state.get("source_bias_flags")
        self.source_bias_flags = (
            tuple(bool(flag) for flag in flags)
            if flags is not None
            else None
        )
