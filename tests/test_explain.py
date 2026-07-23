from __future__ import annotations

import torch
from torch import nn

from exact_kan import (
    PiecewiseLinearKAN,
    PiecewiseLinearKANLayer,
    explain_global_features,
    local_affine_explanation,
    mlp_to_kan,
    trace_kan,
)


def test_edge_slopes_match_autograd_away_from_breakpoints() -> None:
    dtype = torch.float64
    layer = PiecewiseLinearKANLayer.from_components(
        base_slopes=torch.tensor(
            [[1.0, -0.5], [0.3, 0.8]], dtype=dtype
        ),
        bias=torch.tensor([0.2, -0.1], dtype=dtype),
        breakpoints=torch.tensor(
            [
                [[-0.4, 0.7], [0.2, 1.1]],
                [[-0.8, 0.5], [-0.2, 0.9]],
            ],
            dtype=dtype,
        ),
        hinge_coefficients=torch.tensor(
            [
                [[0.4, -0.2], [0.6, 0.1]],
                [[-0.3, 0.7], [0.2, -0.5]],
            ],
            dtype=dtype,
        ),
    )
    inputs = torch.tensor([[0.1, 0.4]], dtype=dtype)
    expected = layer.edge_slopes(inputs)[0]
    sample = inputs[0].clone().requires_grad_(True)

    observed = torch.autograd.functional.jacobian(layer, sample)

    torch.testing.assert_close(observed, expected)


def test_local_affine_explanation_reconstructs_outputs_and_jacobian() -> None:
    torch.manual_seed(31)
    dtype = torch.float64
    mlp = nn.Sequential(
        nn.Linear(3, 5, dtype=dtype),
        nn.ReLU(),
        nn.Linear(5, 2, dtype=dtype),
    )
    kan = mlp_to_kan(mlp)
    inputs = torch.tensor(
        [[-0.9, 0.2, 1.1], [0.4, -1.2, 0.7]], dtype=dtype
    )
    baseline = torch.tensor([0.1, -0.2, 0.3], dtype=dtype)
    explanation = local_affine_explanation(
        kan, inputs, output_index=1, baseline=baseline
    )

    assert explanation.max_reconstruction_error < 1e-12

    for row, expected in zip(inputs, explanation.coefficients):
        sample = row.clone().requires_grad_(True)
        output = kan(sample)[1]
        observed = torch.autograd.grad(output, sample)[0]
        torch.testing.assert_close(observed, expected)


def test_trace_reconstructs_every_layer() -> None:
    torch.manual_seed(37)
    mlp = nn.Sequential(
        nn.Linear(2, 3, dtype=torch.float64),
        nn.ReLU(),
        nn.Linear(3, 1, dtype=torch.float64),
    )
    kan = mlp_to_kan(mlp)
    inputs = torch.randn(4, 2, dtype=torch.float64)

    traces = trace_kan(kan, inputs)

    assert len(traces) == 2
    for trace in traces:
        reconstructed = trace.edge_values.sum(dim=-1) + trace.bias
        torch.testing.assert_close(reconstructed, trace.outputs)
    torch.testing.assert_close(traces[-1].outputs, kan(inputs))


def test_global_explanation_ranks_planted_linear_feature_first() -> None:
    dtype = torch.float64
    layer = PiecewiseLinearKANLayer.from_components(
        base_slopes=torch.tensor([[4.0, 0.0, 0.5]], dtype=dtype),
        bias=torch.tensor([0.0], dtype=dtype),
    )
    kan = PiecewiseLinearKAN([layer])
    inputs = torch.tensor(
        [
            [-1.0, -1.0, -1.0],
            [-0.5, 0.5, 0.5],
            [0.5, -0.5, -0.5],
            [1.0, 1.0, 1.0],
        ],
        dtype=dtype,
    )

    explanation = explain_global_features(
        kan, inputs, ["primary", "noise", "secondary"]
    )
    ranked = explanation.ranked_by_contribution()

    assert ranked[0].name == "primary"
    assert ranked[-1].name == "noise"
    assert ranked[-1].mean_abs_centered_contribution == 0.0


def test_global_explanation_validates_feature_names_and_baseline() -> None:
    layer = PiecewiseLinearKANLayer(2, 1).double()
    kan = PiecewiseLinearKAN([layer])
    inputs = torch.randn(3, 2, dtype=torch.float64)

    try:
        explain_global_features(kan, inputs, ["only_one"])
    except ValueError as error:
        assert "feature_names" in str(error)
    else:
        raise AssertionError("expected feature_names validation")

    try:
        local_affine_explanation(
            kan, inputs, baseline=torch.zeros(3, dtype=torch.float64)
        )
    except ValueError as error:
        assert "baseline" in str(error)
    else:
        raise AssertionError("expected baseline validation")

    try:
        explain_global_features(  # type: ignore[arg-type]
            nn.Linear(2, 1), inputs, ["a", "b"]
        )
    except TypeError as error:
        assert "PiecewiseLinearKAN" in str(error)
    else:
        raise AssertionError("expected KAN type validation")
