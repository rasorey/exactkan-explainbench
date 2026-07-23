from __future__ import annotations

import io

import pytest
import torch
from torch import nn

from exact_kan import (
    PiecewiseLinearKAN,
    PiecewiseLinearKANLayer,
    compare_models,
    kan_to_mlp,
    mlp_to_kan,
)


def _random_mlp(
    widths: tuple[int, ...],
    *,
    bias: bool = True,
    dtype: torch.dtype = torch.float64,
) -> nn.Sequential:
    modules: list[nn.Module] = []
    for index, (in_features, out_features) in enumerate(
        zip(widths, widths[1:])
    ):
        if index:
            modules.append(nn.ReLU())
        modules.append(
            nn.Linear(
                in_features, out_features, bias=bias, dtype=dtype
            )
        )
    return nn.Sequential(*modules)


@pytest.mark.parametrize(
    "widths",
    [
        (3, 2),
        (1, 4, 1),
        (3, 5, 4, 2),
        (4, 7, 6, 5, 2),
    ],
)
def test_mlp_to_kan_matches_outputs_and_vjp(
    widths: tuple[int, ...],
) -> None:
    torch.manual_seed(7)
    mlp = _random_mlp(widths)
    kan = mlp_to_kan(mlp)
    inputs = torch.randn(19, widths[0], dtype=torch.float64)

    report = compare_models(mlp, kan, inputs)

    assert report.output_max_abs_error < 1e-12
    assert report.input_vjp_max_abs_error < 1e-12


@pytest.mark.parametrize(
    ("dtype", "atol"),
    [
        (torch.float32, 1e-6),
        (torch.float64, 1e-12),
    ],
)
def test_conversion_tolerances_by_dtype(
    dtype: torch.dtype, atol: float
) -> None:
    torch.manual_seed(19)
    mlp = _random_mlp((4, 8, 5, 3), dtype=dtype)
    kan = mlp_to_kan(mlp)
    inputs = torch.randn(32, 4, dtype=dtype)

    report = compare_models(mlp, kan, inputs)

    assert report.output_max_abs_error < atol
    assert report.input_vjp_max_abs_error < atol


@pytest.mark.parametrize("bias", [True, False])
def test_canonical_round_trip_recovers_state_dict(bias: bool) -> None:
    torch.manual_seed(11)
    mlp = _random_mlp((3, 5, 4, 2), bias=bias)

    reconstructed = kan_to_mlp(mlp_to_kan(mlp))

    assert list(mlp.state_dict()) == list(reconstructed.state_dict())
    for key, value in mlp.state_dict().items():
        assert torch.equal(value, reconstructed.state_dict()[key])


def test_single_linear_layer_round_trip() -> None:
    torch.manual_seed(3)
    mlp = _random_mlp((4, 3), bias=False)
    kan = mlp_to_kan(mlp)
    reconstructed = kan_to_mlp(kan)
    inputs = torch.randn(8, 4, dtype=torch.float64)

    assert kan.widths == (4, 3)
    torch.testing.assert_close(mlp(inputs), kan(inputs))
    torch.testing.assert_close(mlp(inputs), reconstructed(inputs))


def test_arbitrary_leading_dimensions_are_supported() -> None:
    torch.manual_seed(13)
    mlp = _random_mlp((3, 4, 2))
    kan = mlp_to_kan(mlp)
    inputs = torch.randn(2, 5, 7, 3, dtype=torch.float64)

    torch.testing.assert_close(kan(inputs), mlp(inputs))
    assert kan.layers[0].edge_values(inputs).shape == (2, 5, 7, 4, 3)


def test_relu_threshold_and_neighbors() -> None:
    dtype = torch.float64
    first = nn.Linear(1, 1, dtype=dtype)
    second = nn.Linear(1, 1, dtype=dtype)
    with torch.no_grad():
        first.weight.fill_(1.0)
        first.bias.zero_()
        second.weight.fill_(-2.0)
        second.bias.fill_(0.3)
    mlp = nn.Sequential(first, nn.ReLU(), second)
    kan = mlp_to_kan(mlp)
    reconstructed = kan_to_mlp(kan)
    zero = torch.tensor(0.0, dtype=dtype)
    inputs = torch.stack(
        [
            torch.nextafter(zero, torch.tensor(-1.0, dtype=dtype)),
            zero,
            torch.nextafter(zero, torch.tensor(1.0, dtype=dtype)),
        ]
    ).unsqueeze(-1)

    torch.testing.assert_close(kan(inputs), mlp(inputs), rtol=0, atol=0)
    torch.testing.assert_close(
        reconstructed(inputs), mlp(inputs), rtol=0, atol=0
    )


def test_general_edited_kan_compiles_to_expanded_mlp() -> None:
    dtype = torch.float64
    layer_one = PiecewiseLinearKANLayer.from_components(
        base_slopes=torch.tensor(
            [[1.2, -0.7], [0.0, 0.5]], dtype=dtype
        ),
        bias=torch.tensor([0.3, -0.1], dtype=dtype),
        breakpoints=torch.tensor(
            [
                [[-0.4, 0.8], [0.2, 0.2]],
                [[0.0, 1.1], [-0.4, 0.7]],
            ],
            dtype=dtype,
        ),
        hinge_coefficients=torch.tensor(
            [
                [[0.5, -0.2], [0.4, 0.1]],
                [[0.0, 0.3], [-0.6, 0.2]],
            ],
            dtype=dtype,
        ),
    )
    layer_two = PiecewiseLinearKANLayer.from_components(
        base_slopes=torch.tensor([[0.2, -0.3]], dtype=dtype),
        bias=torch.tensor([0.15], dtype=dtype),
        breakpoints=torch.tensor(
            [[[-0.25, 0.9], [0.1, 0.6]]], dtype=dtype
        ),
        hinge_coefficients=torch.tensor(
            [[[0.7, -0.4], [0.8, 0.2]]], dtype=dtype
        ),
    )
    kan = PiecewiseLinearKAN([layer_one, layer_two])
    mlp = kan_to_mlp(kan)
    inputs = torch.tensor(
        [
            [-1.3, -0.9],
            [-0.2, 0.35],
            [0.55, 1.4],
            [1.7, -1.1],
        ],
        dtype=dtype,
    )

    report = compare_models(kan, mlp, inputs)

    assert report.output_max_abs_error < 1e-12
    assert report.input_vjp_max_abs_error < 1e-12
    assert any(isinstance(module, nn.ReLU) for module in mlp)


def test_editing_a_breakpoint_uses_general_compiler() -> None:
    torch.manual_seed(29)
    kan = mlp_to_kan(_random_mlp((2, 3, 1)))
    with torch.no_grad():
        kan.layers[1].breakpoints[0, 0, 0] = 0.25
    compiled = kan_to_mlp(kan)
    inputs = torch.tensor(
        [[-1.0, 0.2], [0.1, -0.4], [0.8, 1.2]],
        dtype=torch.float64,
    )

    report = compare_models(kan, compiled, inputs)

    assert report.output_max_abs_error < 1e-12
    assert report.input_vjp_max_abs_error < 1e-12
    assert len(compiled) > len(kan.layers)


def test_general_compiler_can_choose_a_different_subgradient_at_zero() -> None:
    dtype = torch.float64
    layer = PiecewiseLinearKANLayer.from_components(
        base_slopes=torch.tensor([[2.0]], dtype=dtype),
        bias=torch.tensor([0.0], dtype=dtype),
        breakpoints=torch.tensor([[[1.0]]], dtype=dtype),
        hinge_coefficients=torch.tensor([[[0.5]]], dtype=dtype),
    )
    kan = PiecewiseLinearKAN([layer])
    compiled = kan_to_mlp(kan, prefer_canonical=False)
    inputs = torch.tensor([[0.0]], dtype=dtype)

    report = compare_models(
        kan, compiled, inputs, probe=torch.ones(1, 1, dtype=dtype)
    )

    assert report.output_max_abs_error == 0.0
    assert report.input_vjp_max_abs_error == 2.0


def test_edge_values_sum_to_layer_output_minus_bias() -> None:
    torch.manual_seed(5)
    layer = PiecewiseLinearKANLayer(3, 2, num_hinges=2).double()
    inputs = torch.randn(4, 3, dtype=torch.float64)

    reconstructed = layer.edge_values(inputs).sum(dim=-1) + layer.bias

    torch.testing.assert_close(reconstructed, layer(inputs))


def test_metadata_survives_state_dict_round_trip() -> None:
    mlp = _random_mlp((2, 3, 1), bias=False)
    kan = mlp_to_kan(mlp)
    buffer = io.BytesIO()
    torch.save(kan.state_dict(), buffer)
    buffer.seek(0)

    restored = mlp_to_kan(_random_mlp((2, 3, 1), bias=True))
    restored.load_state_dict(torch.load(buffer, weights_only=True))

    assert restored.source_bias_flags == (False, False)


@pytest.mark.parametrize(
    "invalid",
    [
        nn.Sequential(),
        nn.Sequential(nn.ReLU()),
        nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1)),
        nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 1)),
        nn.Sequential(nn.Linear(2, 3), nn.ReLU()),
    ],
)
def test_invalid_mlp_patterns_are_rejected(invalid: nn.Sequential) -> None:
    with pytest.raises((TypeError, ValueError)):
        mlp_to_kan(invalid)


def test_non_sequential_model_is_rejected() -> None:
    with pytest.raises(TypeError):
        mlp_to_kan(nn.Linear(2, 1))  # type: ignore[arg-type]
