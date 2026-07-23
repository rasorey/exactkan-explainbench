from __future__ import annotations

import pytest
import torch
from torch import nn

from exact_kan import mlp_to_kan
from exact_kan.path_explain import explain_two_layer_relu_paths_exact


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
