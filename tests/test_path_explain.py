from __future__ import annotations

import pytest
import torch
from torch import nn

from exact_kan import mlp_to_kan
from exact_kan.path_explain import (
    PathBoundaryAmbiguityError,
    explain_relu_kan_paths_exact,
    explain_relu_mlp_paths_exact,
    explain_two_layer_relu_paths_exact,
)


def _deep_crossing_fixture() -> nn.Sequential:
    dtype = torch.float64
    first = nn.Linear(2, 5, dtype=dtype)
    second = nn.Linear(5, 2, dtype=dtype)
    third = nn.Linear(2, 2, dtype=dtype)
    with torch.no_grad():
        first.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.0, 1.0],
                ],
                dtype=dtype,
            )
        )
        first.bias.copy_(
            torch.tensor(
                [0.0, -0.25, -0.5, -0.75, 0.0], dtype=dtype
            )
        )
        second.weight.copy_(
            torch.tensor(
                [
                    [1.0, -2.0, 2.0, -2.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0],
                ],
                dtype=dtype,
            )
        )
        second.bias.copy_(torch.tensor([-0.125, 0.0], dtype=dtype))
        third.weight.copy_(
            torch.tensor([[1.0, 2.0], [-3.0, 0.5]], dtype=dtype)
        )
        third.bias.copy_(torch.tensor([0.2, -0.4], dtype=dtype))
    return nn.Sequential(
        first, nn.ReLU(), second, nn.ReLU(), third
    )


def test_exact_path_explanation_is_complete_across_relu_crossings() -> None:
    dtype = torch.float64
    first = nn.Linear(2, 3, dtype=dtype)
    second = nn.Linear(3, 2, dtype=dtype)
    with torch.no_grad():
        first.weight.copy_(
            torch.tensor(
                [[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]],
                dtype=dtype,
            )
        )
        first.bias.copy_(torch.tensor([-0.5, 0.5, 0.0], dtype=dtype))
        second.weight.copy_(
            torch.tensor(
                [[2.0, -1.0, 0.5], [-0.4, 1.3, 2.0]],
                dtype=dtype,
            )
        )
        second.bias.copy_(torch.tensor([0.2, -0.3], dtype=dtype))
    kan = mlp_to_kan(nn.Sequential(first, nn.ReLU(), second))
    baseline = torch.tensor([-1.0, -1.0], dtype=dtype)
    inputs = torch.tensor(
        [[1.0, 2.0], [0.25, -0.75], [2.0, 2.0]], dtype=dtype
    )

    explanation = explain_two_layer_relu_paths_exact(
        kan, inputs, [0, 1], baseline=baseline
    )

    assert explanation.max_path_completeness_error < 1e-12
    assert explanation.max_local_reconstruction_error < 1e-12
    assert torch.any(explanation.crossed_hidden_units > 0)


def test_path_coefficients_match_gradient_when_no_region_is_crossed() -> None:
    dtype = torch.float64
    torch.manual_seed(53)
    model = nn.Sequential(
        nn.Linear(3, 5, dtype=dtype),
        nn.ReLU(),
        nn.Linear(5, 2, dtype=dtype),
    )
    kan = mlp_to_kan(model)
    baseline = torch.tensor([0.1, -0.2, 0.3], dtype=dtype)
    inputs = baseline.repeat(4, 1)

    explanation = explain_two_layer_relu_paths_exact(
        kan, inputs, [1], baseline=baseline
    )

    torch.testing.assert_close(
        explanation.path_average_coefficients,
        explanation.local_coefficients,
    )
    torch.testing.assert_close(
        explanation.integrated_gradients,
        torch.zeros_like(explanation.integrated_gradients),
    )


def test_path_explanation_rejects_noncanonical_kan() -> None:
    dtype = torch.float64
    kan = mlp_to_kan(
        nn.Sequential(
            nn.Linear(2, 3, dtype=dtype),
            nn.ReLU(),
            nn.Linear(3, 1, dtype=dtype),
        )
    )
    with torch.no_grad():
        kan.layers[1].breakpoints[0, 0, 0] = 0.1

    with pytest.raises(ValueError, match="hinges must be at zero"):
        explain_two_layer_relu_paths_exact(
            kan, torch.zeros(2, 2, dtype=dtype), [0]
        )


def test_deep_exact_path_finds_repeated_crossings_of_one_hidden_unit() -> None:
    model = _deep_crossing_fixture()
    baseline = torch.zeros(2, dtype=torch.float64)
    inputs = torch.ones(1, 2, dtype=torch.float64)

    explanation = explain_relu_mlp_paths_exact(
        model, inputs, [0, 1], baseline=baseline
    )

    expected_breakpoints = tuple(value / 8 for value in range(1, 8))
    assert explanation.path_breakpoints == (expected_breakpoints,)
    torch.testing.assert_close(
        explanation.path_average_coefficients,
        torch.tensor(
            [[[1.0, 1.0], [-3.0, 3.5]]], dtype=torch.float64
        ),
        rtol=0,
        atol=1e-14,
    )
    torch.testing.assert_close(
        explanation.integrated_gradients.sum(dim=-1),
        torch.tensor([[2.0, 0.5]], dtype=torch.float64),
    )
    assert explanation.interval_counts.tolist() == [8]
    assert explanation.layer_unique_breakpoint_counts.tolist() == [[3, 4]]
    assert explanation.layer_crossing_event_counts.tolist() == [[3, 4]]
    assert explanation.max_path_completeness_error < 1e-14


def test_deep_exact_path_deduplicates_coincident_crossings() -> None:
    dtype = torch.float64
    first = nn.Linear(1, 2, dtype=dtype)
    second = nn.Linear(2, 2, dtype=dtype)
    third = nn.Linear(2, 1, dtype=dtype)
    with torch.no_grad():
        first.weight.copy_(torch.tensor([[1.0], [-1.0]], dtype=dtype))
        first.bias.copy_(torch.tensor([-0.5, 0.5], dtype=dtype))
        second.weight.copy_(
            torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=dtype)
        )
        second.bias.zero_()
        third.weight.copy_(torch.tensor([[1.0, 1.0]], dtype=dtype))
        third.bias.zero_()
    model = nn.Sequential(
        first, nn.ReLU(), second, nn.ReLU(), third
    )

    explanation = explain_relu_mlp_paths_exact(
        model,
        torch.ones(1, 1, dtype=dtype),
        [0],
        baseline=torch.zeros(1, dtype=dtype),
    )

    assert explanation.path_breakpoints == ((0.5,),)
    assert explanation.interval_counts.tolist() == [2]
    assert explanation.layer_crossing_event_counts.tolist() == [[2, 0]]
    assert explanation.layer_coincident_event_counts.tolist() == [[1, 0]]
    torch.testing.assert_close(
        explanation.integrated_gradients,
        torch.tensor([[[0.5]]], dtype=dtype),
    )


def test_deep_exact_path_keeps_close_but_distinct_roots() -> None:
    dtype = torch.float64
    first = nn.Linear(1, 2, dtype=dtype)
    last = nn.Linear(2, 1, dtype=dtype)
    second_root = 0.5 + 1e-12
    with torch.no_grad():
        first.weight.fill_(1.0)
        first.bias.copy_(
            torch.tensor([-0.5, -second_root], dtype=dtype)
        )
        last.weight.fill_(1.0)
        last.bias.zero_()
    model = nn.Sequential(first, nn.ReLU(), last)

    explanation = explain_relu_mlp_paths_exact(
        model,
        torch.ones(1, 1, dtype=dtype),
        [0],
        baseline=torch.zeros(1, dtype=dtype),
    )

    assert len(explanation.path_breakpoints[0]) == 2
    assert explanation.path_breakpoints[0][0] == 0.5
    assert explanation.path_breakpoints[0][1] == second_root


def test_deep_exact_path_matches_independent_two_layer_closed_form() -> None:
    dtype = torch.float64
    torch.manual_seed(79)
    model = nn.Sequential(
        nn.Linear(4, 7, dtype=dtype),
        nn.ReLU(),
        nn.Linear(7, 3, dtype=dtype),
    )
    kan = mlp_to_kan(model)
    baseline = torch.tensor([0.2, -0.1, 0.4, -0.3], dtype=dtype)
    inputs = torch.randn(6, 4, dtype=dtype)

    closed_form = explain_two_layer_relu_paths_exact(
        kan, inputs, [0, 2], baseline=baseline
    )
    deep = explain_relu_kan_paths_exact(
        kan, inputs, [0, 2], baseline=baseline
    )

    torch.testing.assert_close(
        deep.path_average_coefficients,
        closed_form.path_average_coefficients,
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        deep.integrated_gradients,
        closed_form.integrated_gradients,
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(deep.output_values, closed_form.output_values)


def test_deep_exact_path_agrees_between_mlp_and_converted_kan() -> None:
    model = _deep_crossing_fixture()
    kan = mlp_to_kan(model)
    baseline = torch.zeros(2, dtype=torch.float64)
    inputs = torch.tensor(
        [[1.0, 1.0], [0.9, 1.2], [-0.3, 0.7]], dtype=torch.float64
    )

    mlp_result = explain_relu_mlp_paths_exact(
        model, inputs, [0, 1], baseline=baseline
    )
    kan_result = explain_relu_kan_paths_exact(
        kan, inputs, [0, 1], baseline=baseline
    )

    torch.testing.assert_close(
        mlp_result.path_average_coefficients,
        kan_result.path_average_coefficients,
    )
    torch.testing.assert_close(
        mlp_result.integrated_gradients,
        kan_result.integrated_gradients,
    )
    assert mlp_result.path_breakpoints == kan_result.path_breakpoints


def test_deep_exact_path_handles_linear_and_reversed_endpoint_paths() -> None:
    dtype = torch.float64
    linear = nn.Linear(2, 2, dtype=dtype)
    with torch.no_grad():
        linear.weight.copy_(
            torch.tensor([[2.0, -1.0], [0.5, 3.0]], dtype=dtype)
        )
        linear.bias.copy_(torch.tensor([0.1, -0.2], dtype=dtype))
    linear_result = explain_relu_mlp_paths_exact(
        nn.Sequential(linear),
        torch.tensor([[1.0, 2.0]], dtype=dtype),
        [1],
        baseline=torch.zeros(2, dtype=dtype),
    )
    torch.testing.assert_close(
        linear_result.path_average_coefficients,
        torch.tensor([[[0.5, 3.0]]], dtype=dtype),
    )
    assert linear_result.path_breakpoints == ((),)

    first = nn.Linear(1, 1, dtype=dtype)
    last = nn.Linear(1, 1, dtype=dtype)
    with torch.no_grad():
        first.weight.fill_(1.0)
        first.bias.zero_()
        last.weight.fill_(3.0)
        last.bias.zero_()
    relu_model = nn.Sequential(first, nn.ReLU(), last)
    forward = explain_relu_mlp_paths_exact(
        relu_model,
        torch.ones(1, 1, dtype=dtype),
        [0],
        baseline=torch.zeros(1, dtype=dtype),
    )
    reverse = explain_relu_mlp_paths_exact(
        relu_model,
        torch.zeros(1, 1, dtype=dtype),
        [0],
        baseline=torch.ones(1, dtype=dtype),
    )
    torch.testing.assert_close(
        forward.integrated_gradients,
        -reverse.integrated_gradients,
    )
    torch.testing.assert_close(
        forward.path_average_coefficients,
        reverse.path_average_coefficients,
    )


def test_deep_exact_path_reports_positive_measure_relu_boundary() -> None:
    dtype = torch.float64
    first = nn.Linear(2, 1, dtype=dtype)
    last = nn.Linear(1, 1, dtype=dtype)
    with torch.no_grad():
        first.weight.copy_(torch.tensor([[1.0, -1.0]], dtype=dtype))
        first.bias.zero_()
        last.weight.fill_(2.0)
        last.bias.zero_()
    model = nn.Sequential(first, nn.ReLU(), last)
    inputs = torch.tensor([[1.0, 1.0]], dtype=dtype)
    baseline = torch.zeros(2, dtype=dtype)

    with pytest.raises(PathBoundaryAmbiguityError, match="ReLU boundary"):
        explain_relu_mlp_paths_exact(
            model, inputs, [0], baseline=baseline
        )

    explanation = explain_relu_mlp_paths_exact(
        model,
        inputs,
        [0],
        baseline=baseline,
        boundary_policy="zero",
    )
    assert explanation.has_boundary_segments
    assert explanation.boundary_hidden_unit_segments.tolist() == [[1]]
    torch.testing.assert_close(
        explanation.integrated_gradients,
        torch.zeros_like(explanation.integrated_gradients),
    )
    assert explanation.max_path_completeness_error == 0


def test_deep_exact_path_zero_length_path_is_finite_at_a_kink() -> None:
    dtype = torch.float64
    model = nn.Sequential(
        nn.Linear(1, 1, dtype=dtype),
        nn.ReLU(),
        nn.Linear(1, 1, dtype=dtype),
    )
    with torch.no_grad():
        model[0].weight.fill_(1.0)
        model[0].bias.zero_()
        model[2].weight.fill_(2.0)
        model[2].bias.zero_()

    result = explain_relu_mlp_paths_exact(
        model,
        torch.zeros(1, 1, dtype=dtype),
        [0],
        baseline=torch.zeros(1, dtype=dtype),
    )

    assert result.has_boundary_segments
    assert torch.isfinite(result.path_average_coefficients).all()
    assert torch.equal(
        result.integrated_gradients,
        torch.zeros_like(result.integrated_gradients),
    )


def test_deep_exact_path_matches_dense_independent_autograd_quadrature() -> None:
    model = _deep_crossing_fixture()
    dtype = torch.float64
    baseline = torch.zeros(2, dtype=dtype)
    input_row = torch.ones(1, 2, dtype=dtype)
    exact = explain_relu_mlp_paths_exact(
        model, input_row, [0, 1], baseline=baseline
    )
    steps = 8192
    parameters = (
        torch.arange(steps, dtype=dtype) + 0.5
    ) / steps
    points = (
        baseline.unsqueeze(0)
        + parameters.unsqueeze(1) * (input_row[0] - baseline)
    ).requires_grad_(True)
    output = model(points)
    gradients = []
    for output_index in range(2):
        gradient = torch.autograd.grad(
            output[:, output_index].sum(),
            points,
            retain_graph=output_index == 0,
        )[0]
        gradients.append(gradient.mean(dim=0))
    numerical = torch.stack(gradients).unsqueeze(0)

    torch.testing.assert_close(
        exact.path_average_coefficients,
        numerical,
        rtol=0,
        atol=1e-13,
    )
