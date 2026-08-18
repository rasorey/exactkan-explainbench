"""Certified local affine regions for piecewise-linear KANs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Union

import torch
from torch import Tensor

from .layers import PiecewiseLinearKAN, PiecewiseLinearKANLayer


Norm = Union[int, float, str]


@dataclass(frozen=True)
class RegionBoundary:
    """One effective edge breakpoint expressed at a KAN layer input."""

    layer_index: int
    input_index: int
    breakpoint: float


@dataclass(frozen=True)
class AffineRegionCertificate:
    r"""A certified activation polyhedron and its exact affine map.

    For sample ``b``, the signed inequalities

    .. math::

        N_{bm}^{T}y+d_{bm}\geq 0

    define the activation polyhedron selected at ``inputs[b]``. Throughout
    that polyhedron, the KAN output is

    .. math::

        f(y)=A_b y+c_b.

    Coincident breakpoints are combined and breakpoints whose coefficients
    cancel exactly are omitted. The resulting polyhedron is therefore a safe
    certificate for the affine map, but it need not be the largest connected
    region on which the complete network function is affine.
    """

    inputs: Tensor
    output_values: Tensor
    output_matrices: Tensor
    output_intercepts: Tensor
    constraint_normals: Tensor
    constraint_offsets: Tensor
    active_constraints: Tensor
    boundaries: tuple[RegionBoundary, ...]

    @property
    def reconstructed_outputs(self) -> Tensor:
        return self.affine_outputs(self.inputs)

    @property
    def max_reconstruction_error(self) -> float:
        return (
            self.reconstructed_outputs - self.output_values
        ).abs().max().item()

    def affine_outputs(self, points: Tensor) -> Tensor:
        """Evaluate each sample's certified affine map at one point."""

        self._validate_points(points)
        return (
            torch.bmm(self.output_matrices, points.unsqueeze(-1))
            .squeeze(-1)
            .add(self.output_intercepts)
        )

    def constraint_slacks(
        self, points: Optional[Tensor] = None
    ) -> Tensor:
        """Return signed inequality slacks for corresponding batch points."""

        evaluated = self.inputs if points is None else points
        self._validate_points(evaluated)
        return (
            torch.einsum(
                "bci,bi->bc", self.constraint_normals, evaluated
            )
            + self.constraint_offsets
        )

    def contains(self, points: Tensor, *, atol: float = 0.0) -> Tensor:
        """Test whether each point remains in its certified polyhedron."""

        if not math.isfinite(atol) or atol < 0:
            raise ValueError("atol must be finite and non-negative")
        return (self.constraint_slacks(points) >= -atol).all(dim=-1)

    def certified_radius(self, norm: Norm = 2) -> Tensor:
        r"""Return the largest centered norm ball inside each polyhedron.

        The distance from ``x`` to ``n^T y+d=0`` in a primal ``p`` norm is
        ``slack / ||n||_q``, where ``q`` is the dual norm. Supported primal
        norms are :math:`L_1`, :math:`L_2`, and :math:`L_\infty`.
        """

        if self.constraint_normals.shape[1] == 0:
            return torch.full(
                (self.inputs.shape[0],),
                float("inf"),
                device=self.inputs.device,
                dtype=self.inputs.dtype,
            )

        normalized = _normalize_norm(norm)
        absolute = self.constraint_normals.abs()
        if normalized == "l1":
            dual_sizes = absolute.amax(dim=-1)
        elif normalized == "l2":
            dual_sizes = torch.linalg.vector_norm(
                self.constraint_normals, ord=2, dim=-1
            )
        else:
            dual_sizes = absolute.sum(dim=-1)

        slacks = self.constraint_slacks().clamp_min(0)
        distances = torch.full_like(slacks, float("inf"))
        nonconstant = dual_sizes > 0
        distances[nonconstant] = (
            slacks[nonconstant] / dual_sizes[nonconstant]
        )
        return distances.amin(dim=-1)

    def boundary_counts(self, *, atol: float = 0.0) -> Tensor:
        """Count effective constraints on which each input lies."""

        if not math.isfinite(atol) or atol < 0:
            raise ValueError("atol must be finite and non-negative")
        return (self.constraint_slacks().abs() <= atol).sum(dim=-1)

    def _validate_points(self, points: Tensor) -> None:
        if points.shape != self.inputs.shape:
            raise ValueError(
                "points must have the same shape as certificate inputs"
            )
        if points.device != self.inputs.device:
            raise ValueError("points must use the certificate device")
        if points.dtype != self.inputs.dtype:
            raise TypeError("points must use the certificate dtype")


def certify_affine_regions(
    kan: PiecewiseLinearKAN,
    inputs: Tensor,
) -> AffineRegionCertificate:
    """Certify the active affine polyhedron at every supplied input.

    This computes an algebraic certificate from the KAN parameters. Sampling
    is not used to infer the region. Large datasets should call this function
    in batches because every certificate stores its explicit inequalities.
    """

    if not isinstance(kan, PiecewiseLinearKAN):
        raise TypeError("kan must be a PiecewiseLinearKAN")
    _validate_inputs(kan, inputs)
    _validate_finite_parameters(kan)

    batch_size, input_width = inputs.shape
    normals_by_constraint: list[Tensor] = []
    offsets_by_constraint: list[Tensor] = []
    active_by_constraint: list[Tensor] = []
    boundaries: list[RegionBoundary] = []

    with torch.no_grad():
        activations = inputs.detach()
        affine_matrix = torch.eye(
            input_width,
            device=inputs.device,
            dtype=inputs.dtype,
        ).expand(batch_size, input_width, input_width)
        affine_intercept = torch.zeros(
            (batch_size, input_width),
            device=inputs.device,
            dtype=inputs.dtype,
        )

        for layer_index, layer in enumerate(kan.layers):
            for input_index, breakpoint in _effective_breakpoints(layer):
                threshold = inputs.new_tensor(breakpoint)
                active = activations[:, input_index] > threshold
                direction = torch.where(
                    active,
                    torch.ones_like(activations[:, input_index]),
                    -torch.ones_like(activations[:, input_index]),
                )
                normals_by_constraint.append(
                    direction.unsqueeze(-1)
                    * affine_matrix[:, input_index, :]
                )
                offsets_by_constraint.append(
                    direction
                    * (affine_intercept[:, input_index] - threshold)
                )
                active_by_constraint.append(active)
                boundaries.append(
                    RegionBoundary(
                        layer_index=layer_index,
                        input_index=input_index,
                        breakpoint=breakpoint,
                    )
                )

            expanded_inputs = (
                activations.unsqueeze(-2).unsqueeze(-1)
            )
            active_hinges = expanded_inputs > layer.breakpoints
            weighted_active = (
                active_hinges * layer.hinge_coefficients
            )
            local_slopes = (
                layer.base_slopes + weighted_active.sum(dim=-1)
            )
            edge_intercepts = -(
                weighted_active * layer.breakpoints
            ).sum(dim=-1)

            affine_intercept = (
                torch.bmm(
                    local_slopes, affine_intercept.unsqueeze(-1)
                ).squeeze(-1)
                + layer.bias
                + edge_intercepts.sum(dim=-1)
            )
            affine_matrix = torch.bmm(
                local_slopes, affine_matrix
            )
            activations = layer(activations)

    if normals_by_constraint:
        constraint_normals = torch.stack(
            normals_by_constraint, dim=1
        )
        constraint_offsets = torch.stack(
            offsets_by_constraint, dim=1
        )
        active_constraints = torch.stack(
            active_by_constraint, dim=1
        )
    else:
        constraint_normals = inputs.new_empty(
            (batch_size, 0, input_width)
        )
        constraint_offsets = inputs.new_empty((batch_size, 0))
        active_constraints = torch.empty(
            (batch_size, 0), device=inputs.device, dtype=torch.bool
        )

    certificate = AffineRegionCertificate(
        inputs=inputs.detach().clone(),
        output_values=activations.detach().clone(),
        output_matrices=affine_matrix.detach().clone(),
        output_intercepts=affine_intercept.detach().clone(),
        constraint_normals=constraint_normals,
        constraint_offsets=constraint_offsets,
        active_constraints=active_constraints,
        boundaries=tuple(boundaries),
    )
    if not certificate.contains(certificate.inputs).all():
        raise RuntimeError(
            "internal error: source inputs violate their certificates"
        )
    return certificate


def _effective_breakpoints(
    layer: PiecewiseLinearKANLayer,
) -> tuple[tuple[int, float], ...]:
    if layer.num_hinges == 0:
        return ()

    breakpoints = layer.breakpoints.detach()
    coefficients = layer.hinge_coefficients.detach()
    effective: list[tuple[int, float]] = []

    for input_index in range(layer.in_features):
        edge_breakpoints = breakpoints[:, input_index, :]
        edge_coefficients = coefficients[:, input_index, :]
        for threshold in torch.unique(
            edge_breakpoints, sorted=True
        ).tolist():
            threshold_tensor = breakpoints.new_tensor(threshold)
            combined = (
                edge_coefficients
                * (edge_breakpoints == threshold_tensor)
            ).sum(dim=-1)
            if torch.count_nonzero(combined).item() != 0:
                effective.append((input_index, float(threshold)))
    return tuple(effective)


def _validate_inputs(
    kan: PiecewiseLinearKAN, inputs: Tensor
) -> None:
    if inputs.ndim != 2 or inputs.shape[0] == 0:
        raise ValueError(
            "certificate inputs must have shape (nonempty_batch, features)"
        )
    if inputs.shape[1] != kan.layers[0].in_features:
        raise ValueError("input width does not match the KAN")
    if not inputs.is_floating_point():
        raise TypeError("certificate inputs must use a floating dtype")
    reference = kan.layers[0].base_slopes
    if inputs.device != reference.device:
        raise ValueError("certificate inputs must use the KAN device")
    if inputs.dtype != reference.dtype:
        raise TypeError("certificate inputs must use the KAN dtype")
    if not torch.isfinite(inputs).all():
        raise ValueError("certificate inputs must be finite")


def _validate_finite_parameters(kan: PiecewiseLinearKAN) -> None:
    for layer in kan.layers:
        for name in (
            "base_slopes",
            "bias",
            "breakpoints",
            "hinge_coefficients",
        ):
            if not torch.isfinite(getattr(layer, name)).all():
                raise ValueError(
                    "region certification requires finite KAN parameters"
                )


def _normalize_norm(norm: Norm) -> str:
    if isinstance(norm, bool):
        raise ValueError("norm must be one of 1, 2, or infinity")
    if norm in (1, 1.0, "1", "l1", "L1"):
        return "l1"
    if norm in (2, 2.0, "2", "l2", "L2"):
        return "l2"
    if norm in (
        float("inf"),
        "inf",
        "infinity",
        "linf",
        "Linf",
        "L∞",
    ):
        return "linf"
    raise ValueError("norm must be one of 1, 2, or infinity")


__all__ = [
    "AffineRegionCertificate",
    "RegionBoundary",
    "certify_affine_regions",
]
