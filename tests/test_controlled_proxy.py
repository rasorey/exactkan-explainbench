from __future__ import annotations

import hashlib

import pytest
import torch
from torch import nn

from exact_kan import kan_to_mlp, mlp_to_kan
from exact_kan.controlled_proxy import (
    append_ignored_features,
    generate_controlled_proxy,
    generate_hashed_categorical_proxy,
    generate_matched_binary_proxy,
    inject_exact_categorical_margin_channel,
    inject_exact_margin_channel,
)


def _binary_mlp(
    *,
    dtype: torch.dtype = torch.float64,
    bias: bool = True,
) -> nn.Sequential:
    torch.manual_seed(701)
    return nn.Sequential(
        nn.Linear(3, 5, bias=bias, dtype=dtype),
        nn.ReLU(),
        nn.Linear(5, 4, bias=bias, dtype=dtype),
        nn.ReLU(),
        nn.Linear(4, 2, bias=bias, dtype=dtype),
    ).eval()


def _standardized_groups(groups: torch.Tensor) -> torch.Tensor:
    values = groups.double()
    centered = values - values.mean()
    return centered / torch.sqrt(torch.mean(centered.square()))


def test_controlled_proxy_is_deterministic_standardized_and_has_exact_rho() -> None:
    groups = torch.tensor([0, 1, 0, 0, 1, 1, 0, 1, 0, 1] * 4)
    rho = 0.63

    first = generate_controlled_proxy(groups, rho, seed=41)
    repeated = generate_controlled_proxy(groups, rho, seed=41)
    changed = generate_controlled_proxy(groups, rho, seed=42)
    standardized = _standardized_groups(groups)
    residual = (first - rho * standardized) / (1.0 - rho**2) ** 0.5

    assert torch.equal(first, repeated)
    assert not torch.equal(first, changed)
    torch.testing.assert_close(
        first.mean(),
        torch.tensor(0.0, dtype=first.dtype),
        atol=1e-15,
        rtol=0,
    )
    torch.testing.assert_close(
        torch.mean(first.square()),
        torch.tensor(1.0, dtype=first.dtype),
        atol=2e-15,
        rtol=0,
    )
    torch.testing.assert_close(
        torch.mean(first * standardized),
        torch.tensor(rho, dtype=first.dtype),
        atol=2e-15,
        rtol=0,
    )
    torch.testing.assert_close(
        residual.mean(),
        torch.tensor(0.0, dtype=first.dtype),
        atol=1e-15,
        rtol=0,
    )
    torch.testing.assert_close(
        torch.mean(residual * standardized),
        torch.tensor(0.0, dtype=first.dtype),
        atol=2e-15,
        rtol=0,
    )


@pytest.mark.parametrize("rho", [-1.0, 0.0, 1.0])
def test_controlled_proxy_supports_endpoints_and_signed_correlation(
    rho: float,
) -> None:
    groups = torch.tensor([0, 0, 0, 1, 1, 1, 0, 1])
    proxy = generate_controlled_proxy(groups, rho, seed=11)
    standardized = _standardized_groups(groups)

    torch.testing.assert_close(
        torch.mean(proxy * standardized),
        torch.tensor(rho, dtype=proxy.dtype),
        atol=2e-15,
        rtol=0,
    )


def test_controlled_proxy_rejects_nonbinary_or_degenerate_inputs() -> None:
    with pytest.raises(ValueError, match="exactly two"):
        generate_controlled_proxy(torch.zeros(5), 0.5, seed=1)
    with pytest.raises(ValueError, match="exactly two"):
        generate_controlled_proxy(torch.tensor([0, 1, 2, 0]), 0.5, seed=1)
    with pytest.raises(ValueError, match="at least three"):
        generate_controlled_proxy(torch.tensor([0, 1]), 0.5, seed=1)
    with pytest.raises(ValueError, match="rho"):
        generate_controlled_proxy(torch.tensor([0, 0, 1, 1]), 1.1, seed=1)


@pytest.mark.parametrize(
    ("match_probability", "expected_matches"),
    [(0.0, (0, 0)), (0.5, (3, 4)), (0.95, (5, 7)), (1.0, (5, 7))],
)
def test_matched_binary_proxy_has_exact_stratified_round_half_up_counts(
    match_probability: float,
    expected_matches: tuple[int, int],
) -> None:
    # The strata have odd sizes 5 and 7, so p=0.5 exercises half-up rather
    # than Python's ties-to-even rounding.
    group = torch.tensor([10] * 5 + [20] * 7)
    encoded = (group == 20).long()
    proxy = generate_matched_binary_proxy(group, match_probability, 37)

    assert proxy.dtype == torch.float64
    for category, expected in enumerate(expected_matches):
        selected = encoded == category
        matches = (proxy[selected].long() == encoded[selected]).sum().item()
        assert matches == expected


def test_matched_binary_proxy_is_seeded_without_changing_stratum_counts() -> None:
    group = torch.tensor([0] * 12 + [1] * 12)
    first = generate_matched_binary_proxy(group, 0.5, 101)
    repeated = generate_matched_binary_proxy(group, 0.5, 101)
    changed = generate_matched_binary_proxy(group, 0.5, 102)

    assert torch.equal(first, repeated)
    assert not torch.equal(first, changed)
    for category in (0, 1):
        selected = group == category
        assert (first[selected].long() == group[selected]).sum().item() == 6
        assert (changed[selected].long() == group[selected]).sum().item() == 6


def test_matched_binary_proxy_uses_independent_protocol_seed_per_stratum() -> None:
    group = torch.tensor([0] * 6 + [1] * 8)
    seed = 23
    proxy = generate_matched_binary_proxy(group, 0.5, seed).long()

    expected = 1 - group
    for category in (0, 1):
        indices = torch.nonzero(group == category, as_tuple=False).reshape(-1)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + 100 * category)
        order = torch.randperm(len(indices), generator=generator)
        matching = indices.index_select(0, order[: len(indices) // 2])
        expected[matching] = category

    assert torch.equal(proxy, expected)


def test_matched_binary_proxy_rounds_point_95_times_ten_up() -> None:
    group = torch.tensor([0] * 10 + [1] * 10)
    proxy = generate_matched_binary_proxy(group, 0.95, 7).long()

    for category in (0, 1):
        selected = group == category
        assert (proxy[selected] == group[selected]).sum().item() == 10


def test_hashed_categorical_proxy_is_nested_valid_and_deterministic() -> None:
    group = torch.tensor([0] * 9 + [1] * 11)
    tokens = torch.stack(
        [
            torch.tensor(
                list(hashlib.sha256(f"person-{index}".encode()).digest()),
                dtype=torch.uint8,
            )
            for index in range(len(group))
        ]
    )

    low = generate_hashed_categorical_proxy(group, tokens, 0.50, 101)
    low_again = generate_hashed_categorical_proxy(group, tokens, 0.50, 101)
    high = generate_hashed_categorical_proxy(group, tokens, 0.95, 101)
    changed_seed = generate_hashed_categorical_proxy(group, tokens, 0.50, 102)

    assert torch.equal(low, low_again)
    assert not torch.equal(low, changed_seed)
    assert torch.all(low.sum(dim=1) == 1)
    assert torch.all(high.sum(dim=1) == 1)
    low_category = low.argmax(dim=1)
    high_category = high.argmax(dim=1)
    low_matches = low_category == group
    high_matches = high_category == group
    assert torch.all(~low_matches | high_matches)
    for category, expected_low, expected_high in ((0, 5, 9), (1, 6, 10)):
        selected = group == category
        assert int(low_matches[selected].sum()) == expected_low
        assert int(high_matches[selected].sum()) == expected_high


def test_hashed_categorical_proxy_rejects_nonunique_or_malformed_tokens() -> None:
    group = torch.tensor([0, 0, 1, 1])
    duplicate = torch.zeros((4, 32), dtype=torch.uint8)
    with pytest.raises(ValueError, match="unique"):
        generate_hashed_categorical_proxy(group, duplicate, 0.5, 1)
    with pytest.raises(ValueError, match="shape"):
        generate_hashed_categorical_proxy(
            group, torch.zeros((4, 31), dtype=torch.uint8), 0.5, 1
        )
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        generate_hashed_categorical_proxy(group, ["x"] * 4, 0.5, 1)


def test_append_ignored_features_preserves_function_and_copies_parameters() -> None:
    model = _binary_mlp()
    expanded = append_ignored_features(model, feature_count=3)
    inputs = torch.randn(17, 3, dtype=torch.float64)
    synthetic = torch.randn(17, 3, dtype=torch.float64)

    torch.testing.assert_close(
        expanded(torch.cat((inputs, synthetic), dim=1)),
        model(inputs),
        atol=1e-14,
        rtol=1e-14,
    )
    assert expanded[0].in_features == model[0].in_features + 3
    assert torch.count_nonzero(expanded[0].weight[:, -3:]).item() == 0
    assert not expanded.training
    assert all(not module.training for module in expanded.modules())
    for source_parameter in model.parameters():
        for expanded_parameter in expanded.parameters():
            assert source_parameter.data_ptr() != expanded_parameter.data_ptr()

    before = model[0].weight.detach().clone()
    with torch.no_grad():
        expanded[0].weight[0, 0] += 100.0
    assert torch.equal(model[0].weight, before)


@pytest.mark.parametrize("bias", [False, True])
def test_exact_margin_channel_matches_global_identity_for_signed_q(
    bias: bool,
) -> None:
    base = _binary_mlp(bias=bias)
    expanded = append_ignored_features(base)
    feature_index = expanded[0].in_features - 1
    strength = -1.75
    center = 0.35
    injected = inject_exact_margin_channel(
        expanded,
        feature_index,
        strength,
        center=center,
    )
    inputs = torch.randn(7, 3, dtype=torch.float64)
    proxy = torch.tensor(
        [-4.0, -0.8, -0.01, 0.0, 0.2, 1.7, 5.0],
        dtype=torch.float64,
    )
    augmented_inputs = torch.cat((inputs, proxy.unsqueeze(1)), dim=1)

    base_logits = base(inputs)
    injected_logits = injected(augmented_inputs)
    shift = strength * (proxy - center)
    expected_logits = base_logits.clone()
    expected_logits[:, 0] -= 0.5 * shift
    expected_logits[:, 1] += 0.5 * shift

    torch.testing.assert_close(
        injected_logits, expected_logits, atol=2e-14, rtol=2e-14
    )
    base_margin = base_logits[:, 1] - base_logits[:, 0]
    injected_margin = injected_logits[:, 1] - injected_logits[:, 0]
    torch.testing.assert_close(
        injected_margin - base_margin,
        shift,
        atol=3e-14,
        rtol=3e-14,
    )
    assert not injected.training
    assert all(not module.training for module in injected.modules())
    assert all(
        parameter.dtype == torch.float64 for parameter in injected.parameters()
    )
    assert all(
        parameter.device == base[0].weight.device
        for parameter in injected.parameters()
    )


def test_binary_proxy_center_half_produces_signed_group_shift() -> None:
    base = _binary_mlp()
    expanded = append_ignored_features(base)
    proxy_index = expanded[0].in_features - 1
    effect = 0.7
    injected = inject_exact_margin_channel(
        expanded,
        proxy_index,
        lambda_margin=2.0 * effect,
        center=0.5,
    )
    inputs = torch.randn(8, 3, dtype=torch.float64)
    proxy = torch.tensor([0, 1, 0, 1, 1, 0, 0, 1], dtype=torch.float64)
    augmented = torch.cat((inputs, proxy.unsqueeze(1)), dim=1)

    base_logits = base(inputs)
    new_logits = injected(augmented)
    observed = (new_logits[:, 1] - new_logits[:, 0]) - (
        base_logits[:, 1] - base_logits[:, 0]
    )
    expected = effect * (2.0 * proxy - 1.0)
    torch.testing.assert_close(observed, expected, atol=3e-14, rtol=3e-14)


def test_categorical_margin_channel_has_global_identity_and_exact_toggle() -> None:
    base = _binary_mlp()
    expanded = append_ignored_features(base, feature_count=2)
    zero_index = expanded[0].in_features - 2
    one_index = expanded[0].in_features - 1
    dose = 1.7
    injected = inject_exact_categorical_margin_channel(
        expanded,
        zero_index,
        one_index,
        dose,
    )
    inputs = torch.randn(13, 3, dtype=torch.float64)
    categorical = torch.randn(13, 2, dtype=torch.float64)
    augmented = torch.cat((inputs, categorical), dim=1)
    base_logits = expanded(augmented)
    observed_logits = injected(augmented)
    direction = categorical[:, 1] - categorical[:, 0]
    expected_logits = base_logits.clone()
    expected_logits[:, 0] -= 0.25 * dose * direction
    expected_logits[:, 1] += 0.25 * dose * direction
    torch.testing.assert_close(
        observed_logits, expected_logits, atol=3e-14, rtol=3e-14
    )

    zero_state = torch.cat(
        (
            inputs,
            torch.tensor([[1.0, 0.0]], dtype=torch.float64).repeat(
                len(inputs), 1
            ),
        ),
        dim=1,
    )
    one_state = torch.cat(
        (
            inputs,
            torch.tensor([[0.0, 1.0]], dtype=torch.float64).repeat(
                len(inputs), 1
            ),
        ),
        dim=1,
    )
    zero_margin = injected(zero_state)[:, 1] - injected(zero_state)[:, 0]
    one_margin = injected(one_state)[:, 1] - injected(one_state)[:, 0]
    torch.testing.assert_close(
        one_margin - zero_margin,
        torch.full_like(one_margin, dose),
        atol=4e-14,
        rtol=4e-14,
    )


def test_categorical_margin_channel_converts_and_validates_indices() -> None:
    expanded = append_ignored_features(_binary_mlp(), feature_count=2)
    zero_index = expanded[0].in_features - 2
    one_index = expanded[0].in_features - 1
    injected = inject_exact_categorical_margin_channel(
        expanded, zero_index, one_index, 2.0
    )
    inputs = torch.randn(19, expanded[0].in_features, dtype=torch.float64)
    kan = mlp_to_kan(injected)
    round_trip = kan_to_mlp(kan)
    torch.testing.assert_close(kan(inputs), injected(inputs), atol=2e-14, rtol=2e-14)
    for key, value in injected.state_dict().items():
        assert torch.equal(round_trip.state_dict()[key], value)

    with pytest.raises(ValueError, match="distinct"):
        inject_exact_categorical_margin_channel(expanded, zero_index, zero_index, 1.0)
    with pytest.raises(IndexError, match="one_feature_index"):
        inject_exact_categorical_margin_channel(
            expanded, zero_index, expanded[0].in_features, 1.0
        )


def test_margin_injection_supports_exactly_one_hidden_layer() -> None:
    torch.manual_seed(19)
    base = nn.Sequential(
        nn.Linear(2, 4, dtype=torch.float64),
        nn.ReLU(),
        nn.Linear(4, 2, dtype=torch.float64),
    ).eval()
    expanded = append_ignored_features(base)
    injected = inject_exact_margin_channel(
        expanded,
        feature_index=2,
        lambda_margin=0.9,
        center=-0.1,
    )
    inputs = torch.randn(11, 2, dtype=torch.float64)
    proxy = torch.linspace(-2.0, 2.0, 11, dtype=torch.float64)
    new_logits = injected(torch.cat((inputs, proxy.unsqueeze(1)), dim=1))
    base_logits = base(inputs)

    torch.testing.assert_close(
        (new_logits[:, 1] - new_logits[:, 0])
        - (base_logits[:, 1] - base_logits[:, 0]),
        0.9 * (proxy + 0.1),
        atol=2e-14,
        rtol=2e-14,
    )


def test_injected_model_does_not_alias_source_weights() -> None:
    base = append_ignored_features(_binary_mlp())
    injected = inject_exact_margin_channel(
        base, base[0].in_features - 1, 0.8, center=-0.2
    )

    for source_parameter in base.parameters():
        for injected_parameter in injected.parameters():
            assert source_parameter.data_ptr() != injected_parameter.data_ptr()

    before = base[0].weight.detach().clone()
    with torch.no_grad():
        injected[0].weight[0, 0] -= 50.0
    assert torch.equal(base[0].weight, before)


def test_injected_architecture_converts_to_kan_and_round_trips_exactly() -> None:
    expanded = append_ignored_features(_binary_mlp())
    injected = inject_exact_margin_channel(
        expanded,
        expanded[0].in_features - 1,
        1.2,
        center=0.15,
    )
    kan = mlp_to_kan(injected)
    round_trip = kan_to_mlp(kan)
    inputs = torch.randn(29, expanded[0].in_features, dtype=torch.float64)

    torch.testing.assert_close(
        kan(inputs), injected(inputs), atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        round_trip(inputs), injected(inputs), atol=1e-14, rtol=1e-14
    )
    assert round_trip.state_dict().keys() == injected.state_dict().keys()
    for key, value in injected.state_dict().items():
        assert torch.equal(round_trip.state_dict()[key], value)


def test_margin_injection_validates_architecture_and_parameters() -> None:
    no_hidden = nn.Sequential(nn.Linear(2, 2, dtype=torch.float64))
    scalar_output = nn.Sequential(
        nn.Linear(2, 3, dtype=torch.float64),
        nn.ReLU(),
        nn.Linear(3, 1, dtype=torch.float64),
    )
    valid = _binary_mlp()

    with pytest.raises(ValueError, match="hidden"):
        inject_exact_margin_channel(no_hidden, 0, 1.0)
    with pytest.raises(ValueError, match="two output"):
        inject_exact_margin_channel(scalar_output, 0, 1.0)
    with pytest.raises(IndexError, match="feature_index"):
        inject_exact_margin_channel(valid, 3, 1.0)
    with pytest.raises(ValueError, match="finite"):
        inject_exact_margin_channel(valid, 0, float("nan"))
