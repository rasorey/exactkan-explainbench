from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import exact_kan.openxai_pilot as pilot
from exact_kan import mlp_to_kan


def _deep_scalar_mlp() -> nn.Sequential:
    torch.manual_seed(71)
    return nn.Sequential(
        nn.Linear(3, 5, dtype=torch.float64),
        nn.ReLU(),
        nn.Linear(5, 4, dtype=torch.float64),
        nn.ReLU(),
        nn.Linear(4, 1, dtype=torch.float64),
    ).eval()


def test_stable_topk_breaks_ties_by_feature_index() -> None:
    scores = np.asarray(
        [[1.0, 2.0, 2.0, 0.5], [3.0, 3.0, 2.0, 3.0]]
    )

    observed = pilot._stable_topk(scores, 2)

    np.testing.assert_array_equal(observed, [[1, 2], [0, 1]])


def test_hash_partition_is_deterministic_and_disjoint() -> None:
    inputs = torch.arange(240, dtype=torch.float64).reshape(40, 6)
    first = pilot._training_partition(
        inputs, dataset_id="fixture:v1:train"
    )
    second = pilot._training_partition(
        inputs, dataset_id="fixture:v1:train"
    )

    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])
    assert first[2] == second[2]
    assert not (set(first[0].tolist()) & set(first[1].tolist()))
    assert sorted(first[0].tolist() + first[1].tolist()) == list(range(40))


def test_row_selection_is_independent_of_targets() -> None:
    inputs = torch.arange(180, dtype=torch.float64).reshape(30, 6)

    first = pilot._row_hash_order(
        inputs, dataset_id="fixture:v1:test"
    )
    second = pilot._row_hash_order(
        inputs, dataset_id="fixture:v1:test"
    )

    assert torch.equal(first, second)


@pytest.mark.parametrize(
    "transform_name",
    ["_permute_hidden_units", "_rescale_hidden_units"],
)
def test_metamorphic_transforms_preserve_function_and_input_gradient(
    transform_name: str,
) -> None:
    model = _deep_scalar_mlp()
    inputs = torch.randn(17, 3, dtype=torch.float64)
    transform = getattr(pilot, transform_name)
    transformed, _ = transform(model, np.random.default_rng(19))

    torch.testing.assert_close(
        model(inputs),
        transformed(inputs),
        rtol=1e-13,
        atol=1e-13,
    )
    torch.testing.assert_close(
        pilot._input_gradient(model, inputs),
        pilot._input_gradient(transformed, inputs),
        rtol=1e-12,
        atol=1e-12,
    )


def test_output_weighted_profile_is_rescaling_invariant() -> None:
    model = _deep_scalar_mlp()
    transformed, _ = pilot._rescale_hidden_units(
        model, np.random.default_rng(23)
    )
    inputs = torch.randn(31, 3, dtype=torch.float64)
    source_profiles = pilot._internal_mass_profiles(
        mlp_to_kan(model), inputs, batch_size=9
    )
    transformed_profiles = pilot._internal_mass_profiles(
        mlp_to_kan(transformed), inputs, batch_size=9
    )

    raw = pilot._profile_comparison(
        source_profiles["raw"], transformed_profiles["raw"]
    )
    weighted = pilot._profile_comparison(
        source_profiles["output_weighted"],
        transformed_profiles["output_weighted"],
    )

    assert raw["mean_total_variation"] > 1e-3
    assert weighted["maximum_total_variation"] < 1e-12


def test_permutation_profile_alignment_removes_label_change() -> None:
    model = _deep_scalar_mlp()
    transformed, lineage = pilot._permute_hidden_units(
        model, np.random.default_rng(29)
    )
    inputs = torch.randn(23, 3, dtype=torch.float64)
    source = pilot._internal_mass_profiles(mlp_to_kan(model), inputs)
    changed = pilot._internal_mass_profiles(
        mlp_to_kan(transformed), inputs
    )
    aligned = pilot._align_permuted_profiles(
        changed["raw"], lineage["permutations"]
    )

    unaligned_comparison = pilot._profile_comparison(
        source["raw"], changed["raw"]
    )
    aligned_comparison = pilot._profile_comparison(
        source["raw"], aligned
    )

    assert unaligned_comparison["mean_total_variation"] > 1e-3
    assert aligned_comparison["maximum_total_variation"] < 1e-12


def test_write_report_is_atomic_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "report.json"
    report = {"schema_version": "test", "value": 1.0}

    digest = pilot.write_pilot_report(report, destination)

    assert len(digest) == 64
    assert json.loads(destination.read_text(encoding="utf-8")) == report
    with pytest.raises(FileExistsError, match="refusing"):
        pilot.write_pilot_report(report, destination)


def test_distribution_rejects_nonfinite_observations() -> None:
    with pytest.raises(ValueError, match="finite"):
        pilot._distribution(np.asarray([0.0, np.nan]))


def test_project_root_falls_back_for_external_spec(tmp_path: Path) -> None:
    specification = tmp_path / "spec.json"

    assert pilot._find_project_root(specification) == tmp_path
    assert (
        pilot._relative_path_or_absolute(specification, tmp_path)
        == "spec.json"
    )


def test_gauss_legendre_path_coefficients_are_exact_for_linear_model() -> None:
    dtype = torch.float64
    linear = nn.Linear(3, 1, dtype=dtype)
    with torch.no_grad():
        linear.weight.copy_(
            torch.tensor([[2.0, -3.0, 0.5]], dtype=dtype)
        )
        linear.bias.fill_(0.7)
    inputs = torch.randn(7, 3, dtype=dtype)

    coefficients = pilot._gauss_legendre_path_coefficients(
        nn.Sequential(linear),
        torch.tensor([0.1, 0.2, -0.3], dtype=dtype),
        inputs,
        order=16,
        row_batch_size=3,
    )

    torch.testing.assert_close(
        coefficients,
        linear.weight.expand_as(coefficients),
        rtol=0,
        atol=1e-14,
    )


def test_feature_recovery_reports_exact_path_h3b_contrast() -> None:
    local = torch.tensor(
        [
            [4.0, 3.0, 1.0, 0.0],
            [4.0, 1.0, 3.0, 0.0],
            [1.0, 4.0, 3.0, 0.0],
            [1.0, 3.0, 4.0, 0.0],
        ],
        dtype=torch.float64,
    )
    path = local.clone()
    reference = local.clone()
    relevant = reference != 0
    clusters = torch.tensor([0, 0, 1, 1])

    report = pilot._feature_recovery_analysis(
        local,
        path,
        reference,
        relevant,
        clusters,
        feature_names=("a", "b", "c", "d"),
        k=2,
        bootstrap_replicates=200,
        seed=41,
    )

    assert report["path_average_ig_fa_at_k"]["mean"] == 1.0
    assert report["h3b"]["estimate"] == 0.0
    assert report["h3b"]["pass"]
