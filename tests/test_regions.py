from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from exact_kan import (
    PiecewiseLinearKAN,
    PiecewiseLinearKANLayer,
    certify_affine_regions,
    local_affine_explanation,
    mlp_to_kan,
)


def test_affine_network_has_unbounded_certificate() -> None:
    dtype = torch.float64
    layer = PiecewiseLinearKANLayer.from_components(
        base_slopes=torch.tensor(
            [[2.0, -1.0], [0.5, 3.0]], dtype=dtype
        ),
        bias=torch.tensor([0.25, -0.75], dtype=dtype),
    )
    kan = PiecewiseLinearKAN([layer])
    inputs = torch.tensor(
        [[-1.0, 2.0], [0.5, -0.25]], dtype=dtype
    )

    certificate = certify_affine_regions(kan, inputs)

    assert certificate.constraint_normals.shape == (2, 0, 2)
    assert certificate.contains(inputs).all()
    assert torch.isinf(certificate.certified_radius()).all()
    torch.testing.assert_close(
        certificate.reconstructed_outputs, kan(inputs)
    )
    torch.testing.assert_close(
        certificate.output_matrices,
        layer.base_slopes.expand(2, -1, -1),
    )
    torch.testing.assert_close(
        certificate.output_intercepts,
        layer.bias.expand(2, -1),
    )


def test_certificate_reconstructs_deep_kan_and_local_jacobian() -> None:
    torch.manual_seed(101)
    dtype = torch.float64
    mlp = nn.Sequential(
        nn.Linear(3, 5, dtype=dtype),
        nn.ReLU(),
        nn.Linear(5, 4, dtype=dtype),
        nn.ReLU(),
        nn.Linear(4, 2, dtype=dtype),
    )
    kan = mlp_to_kan(mlp)
    inputs = torch.tensor(
        [[-0.8, 0.2, 1.1], [0.4, -1.3, 0.6]], dtype=dtype
    )

    certificate = certify_affine_regions(kan, inputs)
    explanation = local_affine_explanation(
        kan, inputs, output_index=1
    )

    assert certificate.contains(inputs).all()
    torch.testing.assert_close(
        certificate.reconstructed_outputs, kan(inputs)
    )
    torch.testing.assert_close(
        certificate.output_matrices[:, 1, :],
        explanation.coefficients,
    )


def test_certified_radii_use_the_correct_dual_norms() -> None:
    dtype = torch.float64
    first = nn.Linear(2, 2, dtype=dtype)
    second = nn.Linear(2, 1, dtype=dtype)
    with torch.no_grad():
        first.weight.copy_(
            torch.tensor([[1.0, 2.0], [-1.0, 1.0]], dtype=dtype)
        )
        first.bias.copy_(torch.tensor([-1.0, 0.5], dtype=dtype))
        second.weight.copy_(torch.tensor([[3.0, -4.0]], dtype=dtype))
        second.bias.fill_(0.2)
    kan = mlp_to_kan(nn.Sequential(first, nn.ReLU(), second))
    inputs = torch.tensor([[2.0, 0.0]], dtype=dtype)

    certificate = certify_affine_regions(kan, inputs)

    assert len(certificate.boundaries) == 2
    torch.testing.assert_close(
        certificate.constraint_slacks(),
        torch.tensor([[1.0, 1.5]], dtype=dtype),
    )
    torch.testing.assert_close(
        certificate.certified_radius(1),
        torch.tensor([0.5], dtype=dtype),
    )
    torch.testing.assert_close(
        certificate.certified_radius(2),
        torch.tensor([1.0 / math.sqrt(5.0)], dtype=dtype),
    )
    torch.testing.assert_close(
        certificate.certified_radius(float("inf")),
        torch.tensor([1.0 / 3.0], dtype=dtype),
    )


def test_inside_points_share_the_certified_affine_map() -> None:
    dtype = torch.float64
    first = nn.Linear(2, 2, dtype=dtype)
    second = nn.Linear(2, 1, dtype=dtype)
    with torch.no_grad():
        first.weight.copy_(
            torch.tensor([[1.0, 2.0], [-1.0, 1.0]], dtype=dtype)
        )
        first.bias.copy_(torch.tensor([-1.0, 0.5], dtype=dtype))
        second.weight.copy_(torch.tensor([[3.0, -4.0]], dtype=dtype))
        second.bias.fill_(0.2)
    kan = mlp_to_kan(nn.Sequential(first, nn.ReLU(), second))
    inputs = torch.tensor([[2.0, 0.0]], dtype=dtype)
    certificate = certify_affine_regions(kan, inputs)
    radius = certificate.certified_radius(2).item()
    direction = torch.tensor([[0.0, 1.0]], dtype=dtype)
    inside = inputs + 0.9 * radius * direction

    assert certificate.contains(inside).item()
    torch.testing.assert_close(
        certificate.affine_outputs(inside), kan(inside)
    )


def test_effectively_cancelled_hinges_do_not_shrink_region() -> None:
    dtype = torch.float64
    layer = PiecewiseLinearKANLayer.from_components(
        base_slopes=torch.tensor([[2.0]], dtype=dtype),
        bias=torch.tensor([0.1], dtype=dtype),
        breakpoints=torch.tensor([[[0.5, 0.5]]], dtype=dtype),
        hinge_coefficients=torch.tensor([[[3.0, -3.0]]], dtype=dtype),
    )
    kan = PiecewiseLinearKAN([layer])
    inputs = torch.tensor([[0.5], [2.0]], dtype=dtype)

    certificate = certify_affine_regions(kan, inputs)

    assert len(certificate.boundaries) == 0
    assert torch.isinf(certificate.certified_radius()).all()
    torch.testing.assert_close(
        certificate.reconstructed_outputs, kan(inputs)
    )


def test_boundary_has_zero_radius_when_it_can_be_crossed() -> None:
    dtype = torch.float64
    first = nn.Linear(1, 1, dtype=dtype)
    second = nn.Linear(1, 1, dtype=dtype)
    with torch.no_grad():
        first.weight.fill_(2.0)
        first.bias.fill_(-1.0)
        second.weight.fill_(3.0)
        second.bias.zero_()
    kan = mlp_to_kan(nn.Sequential(first, nn.ReLU(), second))
    inputs = torch.tensor([[0.5]], dtype=dtype)

    certificate = certify_affine_regions(kan, inputs)

    assert certificate.certified_radius().item() == 0.0
    assert certificate.boundary_counts().item() == 1


def test_general_deep_kan_certificate_with_arbitrary_breakpoints() -> None:
    torch.manual_seed(131)
    dtype = torch.float64
    first = PiecewiseLinearKANLayer(2, 3, num_hinges=2).to(dtype)
    second = PiecewiseLinearKANLayer(3, 1, num_hinges=2).to(dtype)
    with torch.no_grad():
        first.breakpoints.uniform_(-0.8, 0.8)
        first.hinge_coefficients.normal_()
        second.breakpoints.uniform_(-0.8, 0.8)
        second.hinge_coefficients.normal_()
    kan = PiecewiseLinearKAN([first, second])
    inputs = torch.tensor(
        [[-1.2, 0.3], [0.4, 1.1], [1.5, -0.7]], dtype=dtype
    )

    certificate = certify_affine_regions(kan, inputs)
    radii = certificate.certified_radius(2)
    directions = torch.tensor(
        [[0.6, 0.8], [-0.8, 0.6], [1.0, 0.0]], dtype=dtype
    )
    interior = inputs + 0.5 * radii.unsqueeze(-1) * directions

    assert torch.isfinite(radii).all()
    assert (radii > 0).all()
    assert certificate.contains(interior).all()
    torch.testing.assert_close(
        certificate.affine_outputs(interior),
        kan(interior),
        rtol=1e-12,
        atol=1e-12,
    )


def test_certificate_validates_inputs_points_and_norms() -> None:
    kan = mlp_to_kan(
        nn.Sequential(
            nn.Linear(2, 2, dtype=torch.float64),
            nn.ReLU(),
            nn.Linear(2, 1, dtype=torch.float64),
        )
    )

    with pytest.raises(ValueError, match="nonempty_batch"):
        certify_affine_regions(
            kan, torch.empty(0, 2, dtype=torch.float64)
        )
    with pytest.raises(TypeError, match="KAN dtype"):
        certify_affine_regions(kan, torch.zeros(1, 2))

    certificate = certify_affine_regions(
        kan, torch.zeros(1, 2, dtype=torch.float64)
    )
    with pytest.raises(ValueError, match="same shape"):
        certificate.contains(torch.zeros(2, 2, dtype=torch.float64))
    with pytest.raises(ValueError, match="norm"):
        certificate.certified_radius(3)
    with pytest.raises(ValueError, match="atol"):
        certificate.contains(
            torch.zeros(1, 2, dtype=torch.float64), atol=-1
        )
