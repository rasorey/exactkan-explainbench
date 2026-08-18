"""Exploratory, reproducible pilot for the pinned OpenXAI Gaussian ANN."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor, nn

from .conversion import kan_to_mlp, mlp_to_kan
from .explain import local_affine_explanation, trace_kan
from .openxai_adapter import load_openxai_gaussian
from .path_explain import (
    explain_relu_kan_paths_exact,
    explain_relu_mlp_paths_exact,
)
from .regions import certify_affine_regions


PathLike = Union[str, os.PathLike[str]]
_FRACTIONS = (0.25, 0.50, 0.90, 1.10, 2.00)


def run_openxai_gaussian_pilot(
    spec_path: PathLike,
    *,
    cache_dir: Optional[PathLike] = None,
    local_files_only: bool = False,
    bootstrap_replicates: int = 10_000,
    region_directions: int = 32,
    metamorphic_variants: int = 20,
    profile_samples: int = 256,
    seed: int = 20_260_724,
) -> dict[str, Any]:
    """Run the exploratory OpenXAI Gaussian ANN-to-KAN pilot.

    This routine evaluates the frozen public checkpoint. It does not train or
    modify the model, and it does not write source data or checkpoint weights
    to the returned report.
    """

    _validate_run_parameters(
        bootstrap_replicates=bootstrap_replicates,
        region_directions=region_directions,
        metamorphic_variants=metamorphic_variants,
        profile_samples=profile_samples,
        seed=seed,
    )
    started = time.perf_counter()
    torch.manual_seed(seed)
    specification_path = Path(spec_path).resolve()
    project_root = _find_project_root(specification_path)
    specification = _read_json(specification_path)

    load_started = time.perf_counter()
    bundle = load_openxai_gaussian(
        specification_path,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=torch.float64,
    )
    load_seconds = time.perf_counter() - load_started

    calibration_indices, development_indices, split_manifest_hash = (
        _training_partition(
            bundle.train_raw_inputs,
            dataset_id=(
                f"{bundle.provenance['dataset_doi']}:"
                f"{bundle.provenance.get('dataset_version')}:train"
            ),
        )
    )
    baseline = bundle.train_inputs[calibration_indices].mean(dim=0)
    evaluation_order = _row_hash_order(
        bundle.test_raw_inputs,
        dataset_id=(
            f"{bundle.provenance['dataset_doi']}:"
            f"{bundle.provenance.get('dataset_version')}:test"
        ),
    )

    conversion_started = time.perf_counter()
    logits_kan = mlp_to_kan(bundle.logits_mlp)
    margin_kan = mlp_to_kan(bundle.margin_mlp)
    logits_round_trip = kan_to_mlp(logits_kan)
    conversion_seconds = time.perf_counter() - conversion_started

    evaluation_started = time.perf_counter()
    with torch.no_grad():
        primary_logits = bundle.logits_mlp(bundle.test_inputs)
        primary_kan_logits = logits_kan(bundle.test_inputs)
        round_trip_logits = logits_round_trip(bundle.test_inputs)
        upstream_logits = bundle.logits_mlp(
            bundle.upstream_scaled_test_inputs
        )
        train_logits = bundle.logits_mlp(bundle.train_inputs)
        margin_values = bundle.margin_mlp(bundle.test_inputs).squeeze(-1)
        margin_kan_values = margin_kan(bundle.test_inputs).squeeze(-1)
        margin_baseline_value = bundle.margin_mlp(
            baseline.unsqueeze(0)
        ).squeeze()
        margin_kan_baseline_value = margin_kan(
            baseline.unsqueeze(0)
        ).squeeze()
        margin_from_logits = primary_logits[:, 1] - primary_logits[:, 0]

    local_explanation = local_affine_explanation(
        margin_kan,
        bundle.test_inputs,
        baseline=baseline,
    )
    mlp_gradient = _input_gradient(bundle.margin_mlp, bundle.test_inputs)
    round_trip_equal, round_trip_mismatches = _state_dict_equality(
        bundle.logits_mlp, logits_round_trip
    )

    primary_predictions = primary_logits.argmax(dim=-1)
    upstream_predictions = upstream_logits.argmax(dim=-1)
    train_predictions = train_logits.argmax(dim=-1)
    primary_scores = torch.softmax(primary_logits, dim=-1)[:, 1]
    upstream_scores = torch.softmax(upstream_logits, dim=-1)[:, 1]

    float32_mlp = copy.deepcopy(bundle.logits_mlp).float().eval()
    float32_inputs = bundle.test_inputs.float()
    float32_kan = mlp_to_kan(float32_mlp)
    with torch.no_grad():
        float32_mlp_outputs = float32_mlp(float32_inputs)
        float32_kan_outputs = float32_kan(float32_inputs)
    evaluation_seconds = time.perf_counter() - evaluation_started

    exact_path_started = time.perf_counter()
    exact_mlp_path = explain_relu_mlp_paths_exact(
        bundle.margin_mlp,
        bundle.test_inputs,
        [0],
        baseline=baseline,
        boundary_policy="raise",
    )
    exact_kan_path = explain_relu_kan_paths_exact(
        margin_kan,
        bundle.test_inputs,
        [0],
        baseline=baseline,
        boundary_policy="raise",
    )
    quadrature_count = min(128, len(evaluation_order))
    quadrature_indices = evaluation_order[:quadrature_count]
    numerical_path_coefficients = _gauss_legendre_path_coefficients(
        bundle.margin_mlp,
        baseline,
        bundle.test_inputs[quadrature_indices],
        order=512,
        row_batch_size=16,
    )
    exact_path_seconds = time.perf_counter() - exact_path_started

    region_started = time.perf_counter()
    region = _region_analysis(
        margin_kan,
        bundle.test_inputs,
        batch_size=int(
            specification["pilot"]["batch_size"]
        ),
        directions=region_directions,
        seed=seed + 101,
    )
    region_seconds = time.perf_counter() - region_started

    recovery_started = time.perf_counter()
    feature_recovery = _feature_recovery_analysis(
        local_explanation.coefficients,
        exact_kan_path.path_average_coefficients[:, 0, :],
        bundle.test_ground_truth_coefficients,
        bundle.test_relevant_features,
        bundle.test_cluster_indices,
        feature_names=bundle.feature_names,
        k=int(
            specification["pilot"]["feature_agreement_k"]
        ),
        bootstrap_replicates=bootstrap_replicates,
        seed=seed + 202,
    )
    recovery_seconds = time.perf_counter() - recovery_started

    metamorphic_started = time.perf_counter()
    selected_profile_count = min(profile_samples, len(evaluation_order))
    profile_indices = evaluation_order[:selected_profile_count]
    metamorphic = _metamorphic_analysis(
        bundle.margin_mlp,
        margin_kan,
        bundle.test_inputs,
        bundle.test_inputs[profile_indices],
        variants=metamorphic_variants,
        bootstrap_replicates=bootstrap_replicates,
        seed=seed + 303,
    )
    metamorphic_seconds = time.perf_counter() - metamorphic_started

    spec_hash = _sha256_file(specification_path)
    normalized_logit_error = _tensor_error_stats(
        primary_logits, primary_kan_logits
    )
    normalized_margin_error = _tensor_error_stats(
        margin_values, margin_kan_values
    )
    normalized_gradient_error_all = _tensor_error_stats(
        mlp_gradient, local_explanation.coefficients
    )
    near_breakpoint_indices = region[
        "numerically_near_breakpoint_row_indices"
    ]
    away_from_breakpoint = torch.ones(
        len(bundle.test_inputs), dtype=torch.bool
    )
    away_from_breakpoint[near_breakpoint_indices] = False
    if not away_from_breakpoint.any():
        raise RuntimeError(
            "no evaluation rows remain outside numerical breakpoints"
        )
    normalized_gradient_error = _tensor_error_stats(
        mlp_gradient[away_from_breakpoint],
        local_explanation.coefficients[away_from_breakpoint],
    )
    exact_path_coefficient_error = _tensor_error_stats(
        exact_mlp_path.path_average_coefficients,
        exact_kan_path.path_average_coefficients,
    )
    exact_ig_error = _tensor_error_stats(
        exact_mlp_path.integrated_gradients,
        exact_kan_path.integrated_gradients,
    )
    exact_mlp_completeness = _tensor_error_stats(
        (margin_values - margin_baseline_value).unsqueeze(-1),
        exact_mlp_path.reconstructed_path_deltas,
    )
    exact_kan_completeness = _tensor_error_stats(
        (margin_kan_values - margin_kan_baseline_value).unsqueeze(-1),
        exact_kan_path.reconstructed_path_deltas,
    )
    numerical_exact_coefficients = (
        exact_mlp_path.path_average_coefficients[
            quadrature_indices, 0, :
        ]
    )
    numerical_coefficient_error = _tensor_error_stats(
        numerical_exact_coefficients,
        numerical_path_coefficients,
    )
    quadrature_deltas = (
        bundle.test_inputs[quadrature_indices] - baseline
    )
    numerical_ig_error = _tensor_error_stats(
        exact_mlp_path.integrated_gradients[
            quadrature_indices, 0, :
        ],
        numerical_path_coefficients * quadrature_deltas,
    )
    path_partition_comparison = _compare_path_partitions(
        exact_mlp_path.path_breakpoints,
        exact_kan_path.path_breakpoints,
    )
    exact_path_report = _exact_path_report(
        exact_mlp_path,
        exact_kan_path,
        coefficient_error=exact_path_coefficient_error,
        ig_error=exact_ig_error,
        mlp_completeness=exact_mlp_completeness,
        kan_completeness=exact_kan_completeness,
        partition_comparison=path_partition_comparison,
        quadrature_indices=quadrature_indices,
        numerical_coefficient_error=numerical_coefficient_error,
        numerical_ig_error=numerical_ig_error,
    )
    float32_output_error = _tensor_error_stats(
        float32_mlp_outputs, float32_kan_outputs
    )
    float64_class_agreement = _margin_class_agreement(
        primary_logits[:, 1] - primary_logits[:, 0],
        primary_kan_logits[:, 1] - primary_kan_logits[:, 0],
        tolerance=1e-12,
    )
    float32_class_agreement = _margin_class_agreement(
        float32_mlp_outputs[:, 1] - float32_mlp_outputs[:, 0],
        float32_kan_outputs[:, 1] - float32_kan_outputs[:, 0],
        tolerance=1e-6,
    )

    numerical_gates = {
        "float64_logits_normalized_inf_le_1e-10": (
            normalized_logit_error["normalized_inf"] <= 1e-10
        ),
        "float64_margin_normalized_inf_le_1e-10": (
            normalized_margin_error["normalized_inf"] <= 1e-10
        ),
        "float64_gradient_normalized_inf_le_1e-9": (
            normalized_gradient_error["normalized_inf"] <= 1e-9
        ),
        "float32_logits_normalized_inf_le_1e-5": (
            float32_output_error["normalized_inf"] <= 1e-5
        ),
        "round_trip_tensor_equality": round_trip_equal,
        "class_agreement_float64_100_percent": (
            float64_class_agreement["agreement_fraction"] == 1.0
        ),
        "class_agreement_float32_100_percent": (
            float32_class_agreement["agreement_fraction"] == 1.0
        ),
        "local_reconstruction_normalized_inf_le_1e-10": (
            _tensor_error_stats(
                local_explanation.output_values,
                local_explanation.reconstructed_outputs,
            )["normalized_inf"]
            <= 1e-10
        ),
        "certified_interior_reconstruction": region[
            "strict_interior_gate_pass"
        ],
        "exact_ig_mlp_vs_kan_normalized_inf_le_1e-9": (
            exact_ig_error["normalized_inf"] <= 1e-9
        ),
        "exact_path_coefficients_mlp_vs_kan_normalized_inf_le_1e-9": (
            exact_path_coefficient_error["normalized_inf"] <= 1e-9
        ),
        "exact_ig_mlp_completeness_max_abs_le_1e-10": (
            exact_mlp_completeness["max_abs"] <= 1e-10
        ),
        "exact_ig_kan_completeness_max_abs_le_1e-10": (
            exact_kan_completeness["max_abs"] <= 1e-10
        ),
        "exact_path_partitions_match": (
            path_partition_comparison["all_breakpoints_equal"]
        ),
        "exact_path_has_no_positive_measure_relu_boundaries": (
            not exact_mlp_path.has_boundary_segments
            and not exact_kan_path.has_boundary_segments
        ),
    }

    source_provenance = copy.deepcopy(bundle.provenance)
    for entry in source_provenance["files"].values():
        entry["cached_filename"] = Path(entry.pop("path")).name

    report = {
        "schema_version": "0.2.1-exploratory-pilot",
        "status": "exploratory",
        "confirmatory_use": False,
        "created_utc": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "scientific_scope": {
            "question": (
                "Can a frozen public ReLU ANN be converted exactly to a "
                "piecewise-linear KAN and yield auditable local explanations?"
            ),
            "explained_scalar": "binary logit margin z_1 - z_0",
            "coordinate_system": (
                "train-fitted min-max coordinates; generator coefficients "
                "are transported into the same coordinates"
            ),
            "non_claims": [
                "The generator coefficients are not the true explanation "
                "of the imperfect learned ANN.",
                "Finite evaluation is not the proof of global equivalence; "
                "the proof follows from the compiler construction.",
                "The pilot is not preregistered confirmatory evidence.",
                "The upstream split-fitted test scaler is reproduced only "
                "as a leakage-marked historical ablation.",
            ],
        },
        "configuration": {
            "seed": seed,
            "bootstrap_replicates": bootstrap_replicates,
            "region_directions": region_directions,
            "region_radius_fractions": list(_FRACTIONS),
            "metamorphic_variants_per_family": metamorphic_variants,
            "metamorphic_families_run": [
                "hidden_unit_permutation",
                "positive_hidden_unit_rescaling",
            ],
            "metamorphic_families_deferred": [
                "duplication",
                "dead_units",
                "cancelled_paths",
            ],
            "profile_samples": selected_profile_count,
            "exact_path_quadrature_diagnostic_rows": quadrature_count,
            "exact_path_quadrature_order": 512,
            "dtype_primary": "torch.float64",
            "device_primary": "cpu",
            "spec_path": str(
                _relative_path_or_absolute(
                    specification_path, project_root
                )
            ),
            "spec_sha256": spec_hash,
        },
        "provenance": source_provenance,
        "software": {
            "source_file_sha256": _software_source_manifest(
                project_root
            ),
            "note": (
                "For this exploratory dirty-tree run, these file hashes "
                "identify the executed implementation more precisely than "
                "the base Git commit alone."
            ),
        },
        "partition": {
            "rule": (
                "SHA256(dataset_id || row_index || little-endian float64 "
                "feature row) mod 5; remainder 0 is calibration. Targets "
                "are excluded from split and subsample selection."
            ),
            "calibration_rows": int(calibration_indices.numel()),
            "development_rows": int(development_indices.numel()),
            "evaluation_rows": int(bundle.test_inputs.shape[0]),
            "split_manifest_sha256": split_manifest_hash,
            "baseline": "mean of calibration rows after train-fitted min-max",
            "baseline_sha256": _tensor_sha256(baseline),
        },
        "model": {
            "architecture": [20, 100, 100, 2],
            "checkpoint_parameter_count": sum(
                parameter.numel()
                for parameter in bundle.logits_mlp.parameters()
            ),
            "source_state_sha256": _state_dict_sha256(
                bundle.logits_mlp
            ),
            "logits_kan_state_sha256": _state_dict_sha256(logits_kan),
            "margin_kan_state_sha256": _state_dict_sha256(margin_kan),
            "kan_widths": list(logits_kan.widths),
            "margin_kan_widths": list(margin_kan.widths),
        },
        "predictive_characterization": {
            "primary_train_fitted_scaler": _classification_metrics(
                primary_predictions,
                bundle.test_targets,
                primary_scores,
            ),
            "upstream_test_fitted_scaler_leakage_ablation": (
                _classification_metrics(
                    upstream_predictions,
                    bundle.test_targets,
                    upstream_scores,
                )
            ),
            "train_with_train_fitted_scaler": (
                _classification_metrics(
                    train_predictions,
                    bundle.train_targets,
                    torch.softmax(train_logits, dim=-1)[:, 1],
                )
            ),
        },
        "equivalence": {
            "logits_mlp_vs_kan_float64": normalized_logit_error,
            "logits_mlp_vs_round_trip_float64": _tensor_error_stats(
                primary_logits, round_trip_logits
            ),
            "margin_mlp_vs_kan_float64": normalized_margin_error,
            "margin_direct_vs_logit_difference_float64": (
                _tensor_error_stats(margin_from_logits, margin_values)
            ),
            "jacobian_mlp_vs_kan_local_float64": (
                normalized_gradient_error
            ),
            "jacobian_all_rows_diagnostic_float64": (
                normalized_gradient_error_all
            ),
            "jacobian_rows_excluded_near_breakpoints": len(
                near_breakpoint_indices
            ),
            "local_affine_reconstruction_float64": _tensor_error_stats(
                local_explanation.output_values,
                local_explanation.reconstructed_outputs,
            ),
            "logits_mlp_vs_kan_float32": float32_output_error,
            "class_agreement_float64": float64_class_agreement,
            "class_agreement_float32": float32_class_agreement,
            "round_trip": {
                "all_state_tensors_torch_equal": round_trip_equal,
                "mismatched_keys": round_trip_mismatches,
            },
        },
        "exact_path_integrated_gradients": exact_path_report,
        "affine_region_certificates": region,
        "feature_recovery": feature_recovery,
        "metamorphic_controls": metamorphic,
        "gates": {
            **numerical_gates,
            "all_numerical_gates_pass": all(
                numerical_gates.values()
            ),
            "feature_recovery_exploratory_h3a_pattern": (
                feature_recovery["exploratory_h3a_pattern"]
            ),
            "feature_recovery_exploratory_h3b_noninferiority": (
                feature_recovery["h3b"]["pass"]
            ),
            "pilot_layerwise_representation_dependence_pattern": (
                metamorphic["families"][
                    "positive_hidden_unit_rescaling"
                ]["summary"][
                    "pilot_layerwise_representation_dependence_pattern"
                ]
            ),
        },
        "timings_seconds": {
            "load_and_validate_sources": load_seconds,
            "convert_and_round_trip": conversion_seconds,
            "base_equivalence": evaluation_seconds,
            "exact_path_integrated_gradients": exact_path_seconds,
            "affine_region_certificates": region_seconds,
            "feature_recovery": recovery_seconds,
            "metamorphic_controls": metamorphic_seconds,
            "total": time.perf_counter() - started,
        },
        "environment": _environment_report(project_root),
    }
    _assert_finite_report(report)
    return report


def write_pilot_report(
    report: dict[str, Any],
    output_path: PathLike,
    *,
    overwrite: bool = False,
) -> str:
    """Atomically write a pilot report and return its SHA-256."""

    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"refusing to overwrite existing report: {destination}"
        )
    temporary_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
            json.dump(
                report,
                temporary,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, destination)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    return _sha256_file(destination)


def _validate_run_parameters(
    *,
    bootstrap_replicates: int,
    region_directions: int,
    metamorphic_variants: int,
    profile_samples: int,
    seed: int,
) -> None:
    for name, value in (
        ("bootstrap_replicates", bootstrap_replicates),
        ("region_directions", region_directions),
        ("metamorphic_variants", metamorphic_variants),
        ("profile_samples", profile_samples),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")


def _training_partition(
    raw_inputs: Tensor,
    *,
    dataset_id: str,
) -> tuple[Tensor, Tensor, str]:
    records = _row_hash_records(raw_inputs, dataset_id=dataset_id)
    calibration = [
        index
        for index, digest in enumerate(records)
        if int.from_bytes(bytes.fromhex(digest), "big") % 5 == 0
    ]
    calibration_set = set(calibration)
    development = [
        index for index in range(len(records)) if index not in calibration_set
    ]
    if not calibration or not development:
        raise RuntimeError("hash partition produced an empty split")
    manifest = "\n".join(
        f"{index}\t"
        f"{'calibration' if index in calibration_set else 'development'}"
        f"\t{digest}"
        for index, digest in enumerate(records)
    ).encode("utf-8")
    return (
        torch.tensor(calibration, dtype=torch.long),
        torch.tensor(development, dtype=torch.long),
        hashlib.sha256(manifest).hexdigest(),
    )


def _row_hash_order(
    raw_inputs: Tensor,
    *,
    dataset_id: str,
) -> Tensor:
    records = _row_hash_records(raw_inputs, dataset_id=dataset_id)
    order = sorted(range(len(records)), key=lambda index: records[index])
    return torch.tensor(order, dtype=torch.long)


def _row_hash_records(
    raw_inputs: Tensor,
    *,
    dataset_id: str,
) -> list[str]:
    raw = np.asarray(raw_inputs.detach().cpu(), dtype="<f8")
    if raw.ndim != 2 or raw.shape[0] == 0:
        raise ValueError("row hashing requires a nonempty feature matrix")
    records: list[str] = []
    prefix = dataset_id.encode("utf-8")
    for index, row in enumerate(raw):
        digest = hashlib.sha256()
        digest.update(prefix)
        digest.update(b"\0")
        digest.update(str(index).encode("ascii"))
        digest.update(b"\0")
        digest.update(row.tobytes(order="C"))
        records.append(digest.hexdigest())
    return records


def _input_gradient(model: nn.Module, inputs: Tensor) -> Tensor:
    differentiated = inputs.detach().clone().requires_grad_(True)
    outputs = model(differentiated)
    if outputs.shape != (inputs.shape[0], 1):
        raise ValueError("gradient target must have one scalar per row")
    gradient = torch.autograd.grad(outputs.sum(), differentiated)[0]
    return gradient.detach()


def _gauss_legendre_path_coefficients(
    model: nn.Module,
    baseline: Tensor,
    inputs: Tensor,
    *,
    order: int,
    row_batch_size: int,
) -> Tensor:
    """Numerically integrate input gradients as an independent diagnostic."""

    if (
        isinstance(order, bool)
        or not isinstance(order, int)
        or order <= 0
        or isinstance(row_batch_size, bool)
        or not isinstance(row_batch_size, int)
        or row_batch_size <= 0
    ):
        raise ValueError("quadrature order and row_batch_size must be positive")
    nodes_numpy, weights_numpy = np.polynomial.legendre.leggauss(order)
    nodes = torch.as_tensor(
        (nodes_numpy + 1.0) / 2.0,
        device=inputs.device,
        dtype=inputs.dtype,
    )
    quadrature_weights = torch.as_tensor(
        weights_numpy / 2.0,
        device=inputs.device,
        dtype=inputs.dtype,
    )
    results: list[Tensor] = []
    for start in range(0, len(inputs), row_batch_size):
        rows = inputs[start : start + row_batch_size]
        directions = rows - baseline
        points = (
            baseline.view(1, 1, -1)
            + nodes.view(1, -1, 1) * directions.unsqueeze(1)
        )
        flat_points = points.reshape(-1, inputs.shape[1]).requires_grad_(
            True
        )
        outputs = model(flat_points)
        if outputs.shape != (flat_points.shape[0], 1):
            raise ValueError(
                "quadrature target must have one scalar per path point"
            )
        gradients = torch.autograd.grad(outputs.sum(), flat_points)[0]
        gradients = gradients.reshape(
            len(rows), order, inputs.shape[1]
        )
        results.append(
            torch.sum(
                gradients * quadrature_weights.view(1, -1, 1),
                dim=1,
            ).detach()
        )
    return torch.cat(results)


def _compare_path_partitions(
    first: Sequence[Sequence[float]],
    second: Sequence[Sequence[float]],
) -> dict[str, Any]:
    if len(first) != len(second):
        raise ValueError("path partition batches have different lengths")
    mismatched_lengths = 0
    mismatched_values = 0
    maximum_difference = 0.0
    for first_row, second_row in zip(first, second):
        if len(first_row) != len(second_row):
            mismatched_lengths += 1
            continue
        for first_value, second_value in zip(first_row, second_row):
            difference = abs(first_value - second_value)
            maximum_difference = max(maximum_difference, difference)
            if first_value != second_value:
                mismatched_values += 1
    return {
        "sample_count": len(first),
        "mismatched_breakpoint_count_rows": mismatched_lengths,
        "mismatched_breakpoint_values": mismatched_values,
        "maximum_abs_breakpoint_difference": maximum_difference,
        "all_breakpoints_equal": (
            mismatched_lengths == 0 and mismatched_values == 0
        ),
    }


def _integer_frequency(values: Tensor) -> list[dict[str, int]]:
    materialized = values.detach().long().cpu()
    unique, counts = torch.unique(materialized, sorted=True, return_counts=True)
    return [
        {"value": int(value), "count": int(count)}
        for value, count in zip(unique.tolist(), counts.tolist())
    ]


def _exact_path_report(
    mlp_explanation: Any,
    kan_explanation: Any,
    *,
    coefficient_error: dict[str, Any],
    ig_error: dict[str, Any],
    mlp_completeness: dict[str, Any],
    kan_completeness: dict[str, Any],
    partition_comparison: dict[str, Any],
    quadrature_indices: Tensor,
    numerical_coefficient_error: dict[str, Any],
    numerical_ig_error: dict[str, Any],
) -> dict[str, Any]:
    intervals = kan_explanation.interval_counts.detach().cpu()
    unique_breakpoints = (
        kan_explanation.layer_unique_breakpoint_counts.sum(dim=1).cpu()
    )
    crossing_events = (
        kan_explanation.layer_crossing_event_counts.sum(dim=1).cpu()
    )
    coincident_events = (
        kan_explanation.layer_coincident_event_counts.sum(dim=1).cpu()
    )
    hidden_layers = (
        kan_explanation.layer_unique_breakpoint_counts.shape[1]
    )
    per_layer = []
    for layer_index in range(hidden_layers):
        per_layer.append(
            {
                "hidden_layer_index": layer_index,
                "unique_new_breakpoints": _distribution(
                    kan_explanation.layer_unique_breakpoint_counts[
                        :, layer_index
                    ]
                    .double()
                    .cpu()
                    .numpy()
                ),
                "crossing_events": _distribution(
                    kan_explanation.layer_crossing_event_counts[
                        :, layer_index
                    ]
                    .double()
                    .cpu()
                    .numpy()
                ),
                "coincident_events": _distribution(
                    kan_explanation.layer_coincident_event_counts[
                        :, layer_index
                    ]
                    .double()
                    .cpu()
                    .numpy()
                ),
                "boundary_hidden_unit_segments": int(
                    kan_explanation.boundary_hidden_unit_segments[
                        :, layer_index
                    ].sum()
                ),
            }
        )
    representative_index = int(
        torch.argmin(
            (
                intervals.double()
                - torch.median(intervals.double())
            ).abs()
        ).item()
    )
    return {
        "method": (
            "ExactLine-style layerwise linear restriction: enumerate every "
            "positive-length affine interval on x(t)=baseline+t(x-baseline), "
            "then sum each constant input Jacobian times its interval length"
        ),
        "literature_precedent": (
            "Sotoudeh and Thakur, Computing Linear Restrictions of Neural "
            "Networks, NeurIPS 2019"
        ),
        "explained_scalar": "binary logit margin z_1 - z_0",
        "exactness_scope": (
            "analytic integration of the partition computed in float64; "
            "not symbolic real arithmetic"
        ),
        "boundary_policy": "raise",
        "positive_measure_relu_boundary_segments_mlp": int(
            mlp_explanation.boundary_hidden_unit_segments.sum()
        ),
        "positive_measure_relu_boundary_segments_kan": int(
            kan_explanation.boundary_hidden_unit_segments.sum()
        ),
        "implementation_invariance": {
            "path_average_coefficients_mlp_vs_kan": coefficient_error,
            "integrated_gradients_mlp_vs_kan": ig_error,
            "partitions_mlp_vs_kan": partition_comparison,
        },
        "completeness_against_independent_forward_values": {
            "mlp": mlp_completeness,
            "kan": kan_completeness,
        },
        "partition_complexity": {
            "interval_count": _distribution(
                intervals.double().numpy()
            ),
            "interval_count_frequency": _integer_frequency(intervals),
            "unique_interior_breakpoint_count": _distribution(
                unique_breakpoints.double().numpy()
            ),
            "crossing_event_count": _distribution(
                crossing_events.double().numpy()
            ),
            "coincident_crossing_event_count": _distribution(
                coincident_events.double().numpy()
            ),
            "per_hidden_layer": per_layer,
            "representative_median_interval_sample": {
                "row_index": representative_index,
                "interval_count": int(intervals[representative_index]),
                "breakpoints": list(
                    kan_explanation.path_breakpoints[
                        representative_index
                    ]
                ),
            },
        },
        "independent_numerical_quadrature_diagnostic": {
            "method": (
                "512-point Gauss-Legendre integration of autograd input "
                "gradients from the original MLP"
            ),
            "order": 512,
            "row_count": int(quadrature_indices.numel()),
            "row_indices_sha256": _tensor_sha256(quadrature_indices),
            "selection": (
                "first 128 evaluation rows in the target-free SHA256 order"
            ),
            "path_average_coefficients_exact_vs_numerical": (
                numerical_coefficient_error
            ),
            "integrated_gradients_exact_vs_numerical": numerical_ig_error,
            "interpretation": (
                "diagnostic only: fixed quadrature is not used as the exact "
                "result and need not place nodes at ReLU breakpoints"
            ),
        },
        "complexity_note": (
            "the number of affine intervals can grow multiplicatively with "
            "hidden-layer width and depth; max_intervals fails explicitly"
        ),
    }


def _tensor_error_stats(reference: Tensor, candidate: Tensor) -> dict[str, Any]:
    if reference.shape != candidate.shape:
        raise ValueError("error tensors must have identical shapes")
    first = reference.detach().double().cpu().reshape(-1)
    second = candidate.detach().double().cpu().reshape(-1)
    if first.numel() == 0:
        raise ValueError("error tensors must be nonempty")
    difference = (first - second).abs()
    scale = max(
        1.0,
        float(first.abs().max().item()),
        float(second.abs().max().item()),
    )
    relative_denominator = torch.maximum(
        torch.maximum(first.abs(), second.abs()),
        torch.ones_like(first) * torch.finfo(first.dtype).tiny,
    )
    relative = difference / relative_denominator
    quantiles = torch.quantile(
        difference,
        torch.tensor([0.50, 0.95, 0.99, 1.00], dtype=torch.float64),
    )
    return {
        "count": int(first.numel()),
        "max_abs": float(difference.max().item()),
        "normalized_inf": float(difference.max().item() / scale),
        "rmse": float(torch.sqrt(torch.mean((first - second) ** 2)).item()),
        "max_elementwise_relative": float(relative.max().item()),
        "absolute_error_quantiles": {
            "q50": float(quantiles[0].item()),
            "q95": float(quantiles[1].item()),
            "q99": float(quantiles[2].item()),
            "q100": float(quantiles[3].item()),
        },
    }


def _classification_metrics(
    predictions: Tensor,
    targets: Tensor,
    positive_scores: Tensor,
) -> dict[str, float]:
    predicted = predictions.detach().long().cpu()
    expected = targets.detach().long().cpu()
    scores = positive_scores.detach().double().cpu()
    if (
        predicted.shape != expected.shape
        or scores.shape != expected.shape
        or not torch.isin(expected, torch.tensor([0, 1])).all()
    ):
        raise ValueError("classification inputs are invalid")
    true_positive = int(((predicted == 1) & (expected == 1)).sum())
    true_negative = int(((predicted == 0) & (expected == 0)).sum())
    false_positive = int(((predicted == 1) & (expected == 0)).sum())
    false_negative = int(((predicted == 0) & (expected == 1)).sum())
    recall_positive = true_positive / (true_positive + false_negative)
    recall_negative = true_negative / (true_negative + false_positive)
    precision = true_positive / max(1, true_positive + false_positive)
    f1 = (
        0.0
        if precision + recall_positive == 0
        else 2 * precision * recall_positive / (precision + recall_positive)
    )
    positive = scores[expected == 1]
    negative = scores[expected == 0]
    comparisons = positive[:, None] - negative[None, :]
    auroc = (
        (comparisons > 0).double().mean()
        + 0.5 * (comparisons == 0).double().mean()
    )
    return {
        "accuracy": float((predicted == expected).double().mean().item()),
        "balanced_accuracy": float(
            (recall_positive + recall_negative) / 2
        ),
        "f1_positive_class": float(f1),
        "auroc": float(auroc.item()),
    }


def _margin_class_agreement(
    reference_margin: Tensor,
    candidate_margin: Tensor,
    *,
    tolerance: float,
) -> dict[str, Any]:
    reference = reference_margin.detach().double().cpu()
    candidate = candidate_margin.detach().double().cpu()
    if (
        reference.shape != candidate.shape
        or reference.ndim != 1
        or not torch.isfinite(reference).all()
        or not torch.isfinite(candidate).all()
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("margin agreement inputs are invalid")

    def categories(values: Tensor) -> Tensor:
        result = torch.zeros_like(values, dtype=torch.int8)
        result[values > tolerance] = 1
        result[values < -tolerance] = -1
        return result

    reference_categories = categories(reference)
    candidate_categories = categories(candidate)
    agreement = reference_categories == candidate_categories
    return {
        "tolerance": tolerance,
        "agreement_fraction": float(agreement.double().mean().item()),
        "disagreement_count": int((~agreement).sum().item()),
        "reference_tie_count": int(
            (reference_categories == 0).sum().item()
        ),
        "candidate_tie_count": int(
            (candidate_categories == 0).sum().item()
        ),
        "both_tie_count": int(
            (
                (reference_categories == 0)
                & (candidate_categories == 0)
            )
            .sum()
            .item()
        ),
    }


def _state_dict_equality(
    first: nn.Module, second: nn.Module
) -> tuple[bool, list[str]]:
    first_state = first.state_dict()
    second_state = second.state_dict()
    mismatches: list[str] = []
    if list(first_state) != list(second_state):
        mismatches.append("<state-dict-keys-or-order>")
    for key in first_state.keys() & second_state.keys():
        if not torch.equal(first_state[key], second_state[key]):
            mismatches.append(key)
    return not mismatches, sorted(mismatches)


def _region_analysis(
    kan: nn.Module,
    inputs: Tensor,
    *,
    batch_size: int,
    directions: int,
    seed: int,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    radii: dict[str, list[Tensor]] = {
        "l1": [],
        "l2": [],
        "linf": [],
    }
    reconstruction_reference: list[Tensor] = []
    reconstruction_candidate: list[Tensor] = []
    matrix_reference: list[Tensor] = []
    matrix_candidate: list[Tensor] = []
    exact_boundary_counts: list[Tensor] = []
    active_counts: list[Tensor] = []
    near_breakpoint_rows: list[Tensor] = []
    perturbation_reference: dict[float, list[Tensor]] = {
        fraction: [] for fraction in _FRACTIONS
    }
    perturbation_candidate: dict[float, list[Tensor]] = {
        fraction: [] for fraction in _FRACTIONS
    }
    exact_contained: dict[float, int] = {
        fraction: 0 for fraction in _FRACTIONS
    }
    tolerant_contained: dict[float, int] = {
        fraction: 0 for fraction in _FRACTIONS
    }
    total_perturbations = 0
    constraint_count: Optional[int] = None
    adversarial_inside_count = 0
    adversarial_outside_target_violations = 0
    adversarial_total = 0
    adversarial_inside_reference: list[Tensor] = []
    adversarial_inside_candidate: list[Tensor] = []

    for start in range(0, len(inputs), batch_size):
        batch = inputs[start : start + batch_size]
        certificate = certify_affine_regions(kan, batch)
        if constraint_count is None:
            constraint_count = certificate.constraint_normals.shape[1]
        elif constraint_count != certificate.constraint_normals.shape[1]:
            raise RuntimeError("certificate constraint count changed by batch")

        reconstruction_reference.append(certificate.output_values.cpu())
        reconstruction_candidate.append(
            certificate.reconstructed_outputs.cpu()
        )
        matrix_reference.append(
            local_affine_explanation(kan, batch).coefficients.cpu()
        )
        matrix_candidate.append(
            certificate.output_matrices[:, 0, :].cpu()
        )
        exact_boundary_counts.append(
            certificate.boundary_counts(atol=0.0).cpu()
        )
        active_counts.append(
            certificate.active_constraints.sum(dim=-1).cpu()
        )
        source_slacks = certificate.constraint_slacks()
        near = torch.zeros(
            batch.shape[0], device=batch.device, dtype=torch.bool
        )
        boundary_layers = sorted(
            {boundary.layer_index for boundary in certificate.boundaries}
        )
        for layer_index in boundary_layers:
            layer_constraints = torch.tensor(
                [
                    index
                    for index, boundary in enumerate(
                        certificate.boundaries
                    )
                    if boundary.layer_index == layer_index
                ],
                device=batch.device,
                dtype=torch.long,
            )
            layer_slacks = source_slacks[:, layer_constraints]
            threshold = (
                64
                * torch.finfo(batch.dtype).eps
                * layer_slacks.abs().amax(dim=-1).clamp_min(1.0)
            )
            near |= (
                layer_slacks.abs() <= threshold.unsqueeze(-1)
            ).any(dim=-1)
        near_breakpoint_rows.append(near.cpu())
        for norm in radii:
            radii[norm].append(certificate.certified_radius(norm).cpu())

        l2_radius = certificate.certified_radius("l2")
        if not torch.isfinite(l2_radius).all():
            raise RuntimeError(
                "this pilot expects finite OpenXAI certificate radii"
            )
        random_directions = torch.randn(
            (
                batch.shape[0],
                directions,
                batch.shape[1],
            ),
            generator=generator,
            dtype=batch.dtype,
            device=batch.device,
        )
        random_directions = random_directions / torch.linalg.vector_norm(
            random_directions, ord=2, dim=-1, keepdim=True
        )
        total_perturbations += batch.shape[0] * directions

        for fraction in _FRACTIONS:
            points = (
                batch[:, None, :]
                + fraction
                * l2_radius[:, None, None]
                * random_directions
            )
            with torch.no_grad():
                observed = kan(points.reshape(-1, batch.shape[1])).reshape(
                    batch.shape[0], directions, -1
                )
            expected = (
                torch.einsum(
                    "boi,bdi->bdo",
                    certificate.output_matrices,
                    points,
                )
                + certificate.output_intercepts[:, None, :]
            )
            slacks = (
                torch.einsum(
                    "bci,bdi->bdc",
                    certificate.constraint_normals,
                    points,
                )
                + certificate.constraint_offsets[:, None, :]
            )
            tolerance = (
                64
                * torch.finfo(batch.dtype).eps
                * slacks.abs().amax(dim=-1).clamp_min(1.0)
            )
            exact_contained[fraction] += int(
                (slacks >= 0).all(dim=-1).sum().item()
            )
            tolerant_contained[fraction] += int(
                (
                    slacks
                    >= -tolerance.unsqueeze(-1)
                )
                .all(dim=-1)
                .sum()
                .item()
            )
            perturbation_reference[fraction].append(
                observed.detach().cpu()
            )
            perturbation_candidate[fraction].append(
                expected.detach().cpu()
            )

        normal_sizes = torch.linalg.vector_norm(
            certificate.constraint_normals, ord=2, dim=-1
        )
        distances = torch.full_like(source_slacks, float("inf"))
        nonconstant = normal_sizes > 0
        distances[nonconstant] = (
            source_slacks[nonconstant] / normal_sizes[nonconstant]
        )
        closest = distances.argmin(dim=-1)
        row_indices = torch.arange(
            batch.shape[0], device=batch.device
        )
        closest_normals = certificate.constraint_normals[
            row_indices, closest
        ]
        closest_sizes = normal_sizes[row_indices, closest]
        closest_directions = (
            -closest_normals / closest_sizes.unsqueeze(-1)
        )
        inside_points = (
            batch + 0.9 * l2_radius.unsqueeze(-1) * closest_directions
        )
        outside_points = (
            batch + 1.1 * l2_radius.unsqueeze(-1) * closest_directions
        )
        inside_slacks = (
            torch.einsum(
                "bci,bi->bc",
                certificate.constraint_normals,
                inside_points,
            )
            + certificate.constraint_offsets
        )
        outside_slacks = (
            torch.einsum(
                "bci,bi->bc",
                certificate.constraint_normals,
                outside_points,
            )
            + certificate.constraint_offsets
        )
        with torch.no_grad():
            inside_observed = kan(inside_points)
        inside_expected = (
            torch.bmm(
                certificate.output_matrices,
                inside_points.unsqueeze(-1),
            ).squeeze(-1)
            + certificate.output_intercepts
        )
        tolerance = (
            64
            * torch.finfo(batch.dtype).eps
            * inside_slacks.abs().amax(dim=-1).clamp_min(1.0)
        )
        outside_tolerance = (
            64
            * torch.finfo(batch.dtype).eps
            * outside_slacks.abs().amax(dim=-1).clamp_min(1.0)
        )
        adversarial_inside_count += int(
            (
                inside_slacks >= -tolerance.unsqueeze(-1)
            )
            .all(dim=-1)
            .sum()
            .item()
        )
        selected_outside_slacks = outside_slacks[
            row_indices, closest
        ]
        adversarial_outside_target_violations += int(
            (
                selected_outside_slacks < -outside_tolerance
            )
            .sum()
            .item()
        )
        adversarial_total += batch.shape[0]
        adversarial_inside_reference.append(
            inside_observed.detach().cpu()
        )
        adversarial_inside_candidate.append(
            inside_expected.detach().cpu()
        )

    radius_report = {
        norm: _distribution(torch.cat(values).numpy())
        for norm, values in radii.items()
    }
    perturbation_report: dict[str, Any] = {}
    for fraction in _FRACTIONS:
        observed = torch.cat(perturbation_reference[fraction])
        expected = torch.cat(perturbation_candidate[fraction])
        perturbation_report[f"{fraction:.2f}"] = {
            "exact_containment_fraction": (
                exact_contained[fraction] / total_perturbations
            ),
            "tolerance_aware_containment_fraction": (
                tolerant_contained[fraction] / total_perturbations
            ),
            "affine_reconstruction": _tensor_error_stats(
                observed, expected
            ),
        }
    inside_pass = all(
        perturbation_report[f"{fraction:.2f}"][
            "tolerance_aware_containment_fraction"
        ]
        == 1.0
        and perturbation_report[f"{fraction:.2f}"][
            "affine_reconstruction"
        ]["normalized_inf"]
        <= 1e-10
        for fraction in _FRACTIONS
        if fraction < 1.0
    )
    return {
        "definition": (
            "activation-polyhedron certificate; it is safe but need not be "
            "the largest connected functional affine region"
        ),
        "sample_count": int(inputs.shape[0]),
        "constraints_per_sample": int(constraint_count or 0),
        "radius_by_norm": radius_report,
        "exact_boundary_count": _distribution(
            torch.cat(exact_boundary_counts).double().numpy()
        ),
        "active_constraint_count": _distribution(
            torch.cat(active_counts).double().numpy()
        ),
        "numerically_near_breakpoint_rows": int(
            torch.cat(near_breakpoint_rows).sum().item()
        ),
        "numerically_near_breakpoint_row_indices": (
            torch.nonzero(
                torch.cat(near_breakpoint_rows), as_tuple=False
            )
            .flatten()
            .tolist()
        ),
        "near_breakpoint_rule": (
            "per layer: abs(preactivation) <= "
            "64 * dtype_epsilon * max(1, layer_infinity_norm)"
        ),
        "source_point_reconstruction": _tensor_error_stats(
            torch.cat(reconstruction_reference),
            torch.cat(reconstruction_candidate),
        ),
        "certificate_matrix_vs_local_jacobian": _tensor_error_stats(
            torch.cat(matrix_reference),
            torch.cat(matrix_candidate),
        ),
        "random_direction_validation": {
            "directions_per_input": directions,
            "direction_distribution": "normalized Gaussian directions",
            "radius_norm": "l2",
            "fractions": perturbation_report,
            "interpretation": (
                "Failure inside radius invalidates the certificate. "
                "Agreement outside radius is allowed and does not imply a "
                "larger certified ball."
            ),
        },
        "nearest_boundary_direction_validation": {
            "definition": (
                "Move in the negative normalized normal of the constraint "
                "that attains the L2 radius."
            ),
            "inside_at_0.9_radius_fraction": (
                adversarial_inside_count / adversarial_total
            ),
            "selected_constraint_violated_at_1.1_radius_fraction": (
                adversarial_outside_target_violations
                / adversarial_total
            ),
            "inside_affine_reconstruction": _tensor_error_stats(
                torch.cat(adversarial_inside_reference),
                torch.cat(adversarial_inside_candidate),
            ),
        },
        "h4b_radius_instability_association_status": (
            "not_evaluated_in_pilot; it requires an absolute perturbation "
            "scale fixed from calibration rather than a multiple of each "
            "test radius"
        ),
        "strict_interior_gate_pass": inside_pass,
    }


def _feature_recovery_analysis(
    coefficients: Tensor,
    path_average_coefficients: Tensor,
    ground_truth_coefficients: Tensor,
    relevant_features: Tensor,
    cluster_indices: Tensor,
    *,
    feature_names: Sequence[str],
    k: int,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, Any]:
    observed = coefficients.detach().double().cpu().numpy()
    path_observed = (
        path_average_coefficients.detach().double().cpu().numpy()
    )
    reference = (
        ground_truth_coefficients.detach().double().cpu().numpy()
    )
    relevant = relevant_features.detach().bool().cpu().numpy()
    clusters = cluster_indices.detach().long().cpu().numpy()
    if (
        observed.shape != reference.shape
        or path_observed.shape != reference.shape
        or relevant.shape != observed.shape
        or len(feature_names) != observed.shape[1]
        or clusters.shape != (observed.shape[0],)
        or not 0 < k <= observed.shape[1]
    ):
        raise ValueError("feature recovery inputs are inconsistent")

    observed_top = _stable_topk(np.abs(observed), k)
    path_top = _stable_topk(np.abs(path_observed), k)
    reference_top = _stable_topk(np.abs(reference), k)
    random_generator = np.random.default_rng(seed)
    random_control_count = 100
    random_top = np.argsort(
        random_generator.random(
            (random_control_count, *observed.shape)
        ),
        axis=-1,
        kind="stable",
    )[..., :k]
    local_fa = np.asarray(
        [
            len(
                set(observed_top[row].tolist())
                & set(reference_top[row].tolist())
            )
            / k
            for row in range(len(observed))
        ],
        dtype=np.float64,
    )
    path_fa = np.asarray(
        [
            len(
                set(path_top[row].tolist())
                & set(reference_top[row].tolist())
            )
            / k
            for row in range(len(path_observed))
        ],
        dtype=np.float64,
    )
    random_fa = np.empty(len(observed), dtype=np.float64)
    for row in range(len(observed)):
        target = set(reference_top[row].tolist())
        random_fa[row] = np.mean(
            [
                len(set(indices.tolist()) & target) / k
                for indices in random_top[:, row, :]
            ]
        )
    support_precision = np.asarray(
        [
            relevant[row, observed_top[row]].mean()
            for row in range(len(observed))
        ],
        dtype=np.float64,
    )
    topk_jaccard = np.asarray(
        [
            _jaccard_indices(observed_top[row], reference_top[row])
            for row in range(len(observed))
        ]
    )
    cosine = np.asarray(
        [
            _cosine_similarity(observed[row], reference[row])
            for row in range(len(observed))
        ]
    )
    rank_correlation = np.asarray(
        [
            _spearman(np.abs(observed[row]), np.abs(reference[row]))
            for row in range(len(observed))
        ]
    )
    sign_matches: list[float] = []
    signed_rank_agreement: list[float] = []
    exact_rank_agreement: list[float] = []
    for row in range(len(observed)):
        overlap = np.intersect1d(
            observed_top[row], reference_top[row], assume_unique=True
        )
        sign_matches.append(
            float(
                np.sum(
                    np.sign(observed[row, overlap])
                    == np.sign(reference[row, overlap])
                )
                / k
            )
        )
        rank_matches = observed_top[row] == reference_top[row]
        exact_rank_agreement.append(float(np.mean(rank_matches)))
        signed_rank_agreement.append(
            float(
                np.mean(
                    rank_matches
                    & (
                        np.sign(observed[row, observed_top[row]])
                        == np.sign(
                            reference[row, reference_top[row]]
                        )
                    )
                )
            )
        )

    difference = local_fa - random_fa
    interval = _cluster_stratified_bootstrap(
        difference,
        clusters,
        replicates=bootstrap_replicates,
        seed=seed + 1,
    )
    local_interval = _cluster_stratified_bootstrap(
        local_fa,
        clusters,
        replicates=bootstrap_replicates,
        seed=seed + 2,
    )
    path_interval = _cluster_stratified_bootstrap(
        path_fa,
        clusters,
        replicates=bootstrap_replicates,
        seed=seed + 3,
    )
    random_interval = _cluster_stratified_bootstrap(
        random_fa,
        clusters,
        replicates=bootstrap_replicates,
        seed=seed + 4,
    )
    local_minus_path = local_fa - path_fa
    local_minus_path_interval = _cluster_stratified_bootstrap(
        local_minus_path,
        clusters,
        replicates=bootstrap_replicates,
        seed=seed + 5,
    )
    path_minus_random = path_fa - random_fa
    path_minus_random_interval = _cluster_stratified_bootstrap(
        path_minus_random,
        clusters,
        replicates=bootstrap_replicates,
        seed=seed + 6,
    )
    cluster_report: dict[str, Any] = {}
    for cluster in sorted(np.unique(clusters).tolist()):
        selected = clusters == cluster
        cluster_report[str(cluster)] = {
            "sample_count": int(selected.sum()),
            "local_fa_at_k_mean": float(local_fa[selected].mean()),
            "path_average_ig_fa_at_k_mean": float(
                path_fa[selected].mean()
            ),
            "random_fa_at_k_mean": float(random_fa[selected].mean()),
            "paired_difference_mean": float(
                difference[selected].mean()
            ),
            "paired_local_minus_path_average_ig_mean": float(
                local_minus_path[selected].mean()
            ),
        }

    mean_abs_coefficients = np.mean(np.abs(observed), axis=0)
    mean_abs_reference = np.mean(np.abs(reference), axis=0)
    feature_order = np.lexsort(
        (
            np.arange(len(feature_names)),
            -mean_abs_coefficients,
        )
    )
    leave_one_cluster_out = {}
    unique_clusters = sorted(np.unique(clusters).tolist())
    for omitted in unique_clusters:
        retained = clusters != omitted
        retained_clusters = [
            cluster for cluster in unique_clusters if cluster != omitted
        ]
        leave_one_cluster_out[str(omitted)] = float(
            np.mean(
                [
                    difference[
                        retained & (clusters == cluster)
                    ].mean()
                    for cluster in retained_clusters
                ]
            )
        )
    sorted_observed = np.sort(np.abs(observed), axis=1)[:, ::-1]
    topk_separation = (
        sorted_observed[:, k - 1] - sorted_observed[:, k]
        if k < observed.shape[1]
        else sorted_observed[:, -1]
    )
    ground_truth_table_hash = hashlib.sha256()
    ground_truth_table_hash.update(
        np.asarray(clusters, dtype="<i8").tobytes()
    )
    ground_truth_table_hash.update(
        np.asarray(relevant, dtype=np.uint8).tobytes()
    )
    ground_truth_table_hash.update(
        np.asarray(reference, dtype="<f8").tobytes()
    )
    return {
        "ground_truth_status": (
            "generator coefficients and masks reconstructed independently "
            "from the pinned generator and validated against every feature "
            "row and label; not published row-level metadata"
        ),
        "interpretation": (
            "This measures recovery of generator signal, not whether those "
            "coefficients are the true explanation of the learned ANN."
        ),
        "coordinate_transport": (
            "raw generator coefficient multiplied by the train-fitted "
            "feature range to match derivatives in normalized coordinates"
        ),
        "k": k,
        "fa_at_k_definition": (
            "intersection divided by k between the k stably ranked absolute "
            "learned coefficients and the k stably ranked absolute "
            "generator coefficients"
        ),
        "reconstructed_ground_truth_table_sha256": (
            ground_truth_table_hash.hexdigest()
        ),
        "local_fa_at_k": {
            **_distribution(local_fa),
            "hierarchical_cluster_and_row_bootstrap_95_ci_for_macro_mean": (
                local_interval
            ),
        },
        "path_average_ig_fa_at_k": {
            **_distribution(path_fa),
            "hierarchical_cluster_and_row_bootstrap_95_ci_for_macro_mean": (
                path_interval
            ),
        },
        "random_control_fa_at_k": {
            **_distribution(random_fa),
            "hierarchical_cluster_and_row_bootstrap_95_ci_for_macro_mean": (
                random_interval
            ),
        },
        "random_rankings_per_row": random_control_count,
        "random_control_expected_fa_at_k": k / observed.shape[1],
        "support_precision_at_k": _distribution(support_precision),
        "paired_local_minus_random": {
            **_distribution(difference),
            "hierarchical_cluster_and_row_bootstrap_95_ci_for_macro_mean": (
                interval
            ),
            "bootstrap_replicates": bootstrap_replicates,
        },
        "paired_path_average_ig_minus_random": {
            **_distribution(path_minus_random),
            "hierarchical_cluster_and_row_bootstrap_95_ci_for_macro_mean": (
                path_minus_random_interval
            ),
            "bootstrap_replicates": bootstrap_replicates,
        },
        "paired_local_minus_path_average_ig": {
            **_distribution(local_minus_path),
            "hierarchical_cluster_and_row_bootstrap_95_ci_for_macro_mean": (
                local_minus_path_interval
            ),
            "bootstrap_replicates": bootstrap_replicates,
        },
        "ground_truth_coefficient_topk_jaccard": _distribution(
            topk_jaccard
        ),
        "rank_agreement_at_k": _distribution(
            np.asarray(exact_rank_agreement)
        ),
        "signed_feature_agreement_at_k": _distribution(
            np.asarray(sign_matches)
        ),
        "signed_rank_agreement_at_k": _distribution(
            np.asarray(signed_rank_agreement)
        ),
        "signed_coefficient_cosine": _distribution(cosine),
        "absolute_rank_spearman": _distribution(rank_correlation),
        "topk_boundary_separation": _distribution(topk_separation),
        "per_cluster": cluster_report,
        "leave_one_cluster_out_macro_difference": (
            leave_one_cluster_out
        ),
        "feature_summary_ranked_by_learned_sensitivity": [
            {
                "feature": str(feature_names[index]),
                "mean_abs_learned_coefficient": float(
                    mean_abs_coefficients[index]
                ),
                "mean_abs_generator_coefficient": float(
                    mean_abs_reference[index]
                ),
                "generator_relevance_rate": float(
                    relevant[:, index].mean()
                ),
            }
            for index in feature_order
        ],
        "exploratory_h3a_pattern": bool(
            interval["estimate"] >= 0.10 and interval["lower"] > 0.0
        ),
        "h3b": {
            "status": "evaluated_exploratory_not_confirmatory",
            "contrast": (
                "FA@k(KAN local coefficient) - "
                "FA@k(exact path-average IG coefficient)"
            ),
            "noninferiority_margin": -0.05,
            "estimate": local_minus_path_interval["estimate"],
            "lower": local_minus_path_interval["lower"],
            "upper": local_minus_path_interval["upper"],
            "decision_rule": (
                "lower bound of hierarchical 95% CI > -0.05"
            ),
            "pass": bool(local_minus_path_interval["lower"] > -0.05),
        },
    }


def _stable_topk(scores: np.ndarray, k: int) -> np.ndarray:
    if scores.ndim != 2 or not 0 < k <= scores.shape[1]:
        raise ValueError("top-k scores or k are invalid")
    feature_indices = np.arange(scores.shape[1])
    result = np.empty((scores.shape[0], k), dtype=np.int64)
    for row, values in enumerate(scores):
        result[row] = np.lexsort((feature_indices, -values))[:k]
    return result


def _jaccard_indices(first: np.ndarray, second: np.ndarray) -> float:
    first_set = set(int(value) for value in first)
    second_set = set(int(value) for value in second)
    return len(first_set & second_set) / len(first_set | second_set)


def _cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator == 0:
        return 1.0 if np.array_equal(first, second) else 0.0
    return float(np.dot(first, second) / denominator)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks


def _spearman(first: np.ndarray, second: np.ndarray) -> float:
    first_rank = _average_ranks(first)
    second_rank = _average_ranks(second)
    if first_rank.std() == 0 or second_rank.std() == 0:
        return 1.0 if np.array_equal(first, second) else 0.0
    return float(np.corrcoef(first_rank, second_rank)[0, 1])


def _cluster_stratified_bootstrap(
    values: np.ndarray,
    clusters: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> dict[str, float]:
    generator = np.random.default_rng(seed)
    unique_clusters = np.unique(clusters)
    sampled_cluster_positions = generator.integers(
        0,
        len(unique_clusters),
        size=(replicates, len(unique_clusters)),
    )
    resampled_means = np.empty_like(
        sampled_cluster_positions, dtype=np.float64
    )
    for position, cluster in enumerate(unique_clusters):
        locations = np.argwhere(sampled_cluster_positions == position)
        selected = values[clusters == cluster]
        draws = generator.choice(
            selected,
            size=(len(locations), len(selected)),
            replace=True,
        ).mean(axis=1)
        resampled_means[locations[:, 0], locations[:, 1]] = draws
    macro_replicates = resampled_means.mean(axis=1)
    lower, upper = np.quantile(macro_replicates, [0.025, 0.975])
    return {
        "estimate": float(
            np.mean(
                [
                    values[clusters == cluster].mean()
                    for cluster in unique_clusters
                ]
            )
        ),
        "lower": float(lower),
        "upper": float(upper),
    }


def _metamorphic_analysis(
    source_mlp: nn.Sequential,
    source_kan: nn.Module,
    evaluation_inputs: Tensor,
    profile_inputs: Tensor,
    *,
    variants: int,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, Any]:
    with torch.no_grad():
        reference_outputs = source_mlp(evaluation_inputs)
    reference_coefficients = local_affine_explanation(
        source_kan, evaluation_inputs
    ).coefficients
    reference_profiles = _internal_mass_profiles(
        source_kan, profile_inputs
    )

    family_reports: dict[str, Any] = {}
    transformations = (
        ("hidden_unit_permutation", _permute_hidden_units),
        (
            "positive_hidden_unit_rescaling",
            _rescale_hidden_units,
        ),
    )
    for family_offset, (family, transform) in enumerate(transformations):
        records: list[dict[str, Any]] = []
        for variant in range(variants):
            variant_seed = seed + family_offset * 100_000 + variant
            generator = np.random.default_rng(variant_seed)
            transformed, lineage = transform(source_mlp, generator)
            transformed_kan = mlp_to_kan(transformed)
            with torch.no_grad():
                transformed_outputs = transformed(evaluation_inputs)
            transformed_coefficients = local_affine_explanation(
                transformed_kan, evaluation_inputs
            ).coefficients
            transformed_profiles = _internal_mass_profiles(
                transformed_kan, profile_inputs
            )
            if family == "hidden_unit_permutation":
                aligned_profiles = {
                    name: _align_permuted_profiles(
                        profiles,
                        lineage["permutations"],
                    )
                    for name, profiles in transformed_profiles.items()
                }
            else:
                aligned_profiles = transformed_profiles
            output_error = _tensor_error_stats(
                reference_outputs, transformed_outputs
            )
            input_error = _tensor_error_stats(
                reference_coefficients, transformed_coefficients
            )
            raw_profile = _profile_comparison(
                reference_profiles["raw"],
                transformed_profiles["raw"],
            )
            aligned_raw_profile = _profile_comparison(
                reference_profiles["raw"],
                aligned_profiles["raw"],
            )
            output_weighted_profile = _profile_comparison(
                reference_profiles["output_weighted"],
                transformed_profiles["output_weighted"],
            )
            aligned_output_weighted_profile = _profile_comparison(
                reference_profiles["output_weighted"],
                aligned_profiles["output_weighted"],
            )
            records.append(
                {
                    "variant": variant,
                    "seed": variant_seed,
                    "lineage": lineage,
                    "output_error": output_error,
                    "input_coefficient_error": input_error,
                    "raw_internal_mass_profile": raw_profile,
                    "lineage_aligned_raw_internal_mass_profile": (
                        aligned_raw_profile
                    ),
                    "output_weighted_internal_mass_profile": (
                        output_weighted_profile
                    ),
                    "lineage_aligned_output_weighted_profile": (
                        aligned_output_weighted_profile
                    ),
                    "functional_gate_pass": (
                        output_error["normalized_inf"] <= 1e-10
                        and input_error["normalized_inf"] <= 1e-9
                    ),
                    "lineage_alignment_gate_pass": (
                        aligned_raw_profile[
                            "mean_total_variation"
                        ]
                        <= 1e-9
                        if family == "hidden_unit_permutation"
                        else True
                    ),
                    "output_weighted_profile_gate_pass": (
                        aligned_output_weighted_profile[
                            "mean_total_variation"
                        ]
                        <= 1e-9
                    ),
                }
            )
        family_reports[family] = {
            "variants": records,
            "summary": _summarize_metamorphic_records(
                records,
                family=family,
                bootstrap_replicates=bootstrap_replicates,
                seed=seed + family_offset * 100_000 + 50_000,
            ),
        }
    return {
        "status": "exploratory_two_family_pilot",
        "confirmatory_h2b_status": (
            "not_evaluated: this pilot aggregates rows before normalizing "
            "each layer and bootstraps the resulting variant statistics; "
            "the candidate protocol requires per-row layer profiles and a "
            "hierarchical variant-and-row bootstrap"
        ),
        "raw_profile_definition": (
            "For each layer, q_raw(edge) is the mean absolute "
            "data-dependent KAN edge value and q_raw(bias) is the absolute "
            "node bias. Each layer is normalized separately to unit mass."
        ),
        "output_weighted_profile_definition": (
            "For each layer, q_out(edge) is the mean absolute product of "
            "the edge value and the output adjoint at its destination node; "
            "biases are treated analogously. Each layer is normalized "
            "separately."
        ),
        "profile_sample_count": int(profile_inputs.shape[0]),
        "storage_order_warning": (
            "Storage-order TV is label-dependent. Permutations are therefore "
            "also compared after exact lineage alignment. Sorted-mass TV is "
            "only a diagnostic, not the full planned graph canonization."
        ),
        "families": family_reports,
    }


def _linear_module_indices(model: nn.Sequential) -> list[int]:
    modules = list(model.children())
    if (
        len(modules) != 5
        or not all(
            isinstance(modules[index], nn.Linear)
            for index in (0, 2, 4)
        )
        or not all(
            type(modules[index]) is nn.ReLU for index in (1, 3)
        )
    ):
        raise ValueError(
            "metamorphic pilot requires Linear-ReLU-Linear-ReLU-Linear"
        )
    return [0, 2, 4]


def _permute_hidden_units(
    source: nn.Sequential,
    generator: np.random.Generator,
) -> tuple[nn.Sequential, dict[str, Any]]:
    transformed = copy.deepcopy(source).eval()
    indices = _linear_module_indices(transformed)
    lineage: list[dict[str, Any]] = []
    with torch.no_grad():
        for layer_number, (current_index, next_index) in enumerate(
            zip(indices, indices[1:])
        ):
            current = transformed[current_index]
            following = transformed[next_index]
            if not isinstance(current, nn.Linear) or not isinstance(
                following, nn.Linear
            ):
                raise AssertionError("validated above")
            permutation_np = generator.permutation(current.out_features)
            permutation = torch.as_tensor(
                permutation_np,
                device=current.weight.device,
                dtype=torch.long,
            )
            current_weight = current.weight.detach().clone()
            following_weight = following.weight.detach().clone()
            current.weight.copy_(current_weight[permutation])
            if current.bias is not None:
                current_bias = current.bias.detach().clone()
                current.bias.copy_(current_bias[permutation])
            following.weight.copy_(following_weight[:, permutation])
            lineage.append(
                {
                    "hidden_layer": layer_number,
                    "new_index_to_old_index": permutation_np.tolist(),
                }
            )
    return transformed, {"permutations": lineage}


def _rescale_hidden_units(
    source: nn.Sequential,
    generator: np.random.Generator,
) -> tuple[nn.Sequential, dict[str, Any]]:
    transformed = copy.deepcopy(source).eval()
    indices = _linear_module_indices(transformed)
    lineage: list[dict[str, Any]] = []
    with torch.no_grad():
        for layer_number, (current_index, next_index) in enumerate(
            zip(indices, indices[1:])
        ):
            current = transformed[current_index]
            following = transformed[next_index]
            if not isinstance(current, nn.Linear) or not isinstance(
                following, nn.Linear
            ):
                raise AssertionError("validated above")
            scales_np = np.exp(
                generator.uniform(
                    -math.log(4.0),
                    math.log(4.0),
                    current.out_features,
                )
            )
            scales = torch.as_tensor(
                scales_np,
                device=current.weight.device,
                dtype=current.weight.dtype,
            )
            current.weight.mul_(scales[:, None])
            if current.bias is not None:
                current.bias.mul_(scales)
            following.weight.div_(scales[None, :])
            lineage.append(
                {
                    "hidden_layer": layer_number,
                    "positive_scales": scales_np.tolist(),
                    "minimum": float(scales_np.min()),
                    "maximum": float(scales_np.max()),
                }
            )
    return transformed, {"rescalings": lineage}


def _internal_mass_profiles(
    kan: nn.Module, inputs: Tensor, *, batch_size: int = 128
) -> dict[str, list[dict[str, np.ndarray]]]:
    raw_edge_totals: Optional[list[Tensor]] = None
    raw_bias_totals: Optional[list[Tensor]] = None
    weighted_edge_totals: Optional[list[Tensor]] = None
    weighted_bias_totals: Optional[list[Tensor]] = None
    for start in range(0, len(inputs), batch_size):
        traces = trace_kan(kan, inputs[start : start + batch_size])
        raw_edges = [
            trace.edge_values.abs().sum(dim=0).double().cpu()
            for trace in traces
        ]
        raw_biases = [
            trace.bias.detach().abs().double().cpu()
            * trace.inputs.shape[0]
            for trace in traces
        ]
        weighted_edges: list[Optional[Tensor]] = [None] * len(traces)
        weighted_biases: list[Optional[Tensor]] = [None] * len(traces)
        adjoint = torch.ones(
            (
                traces[-1].outputs.shape[0],
                traces[-1].outputs.shape[1],
            ),
            device=inputs.device,
            dtype=inputs.dtype,
        )
        if adjoint.shape[1] != 1:
            raise ValueError(
                "output-weighted profile requires a scalar network output"
            )
        for index in range(len(traces) - 1, -1, -1):
            trace = traces[index]
            weighted_edges[index] = (
                (
                    adjoint.unsqueeze(-1)
                    * trace.edge_values
                )
                .abs()
                .sum(dim=0)
                .double()
                .cpu()
            )
            weighted_biases[index] = (
                (adjoint * trace.bias)
                .abs()
                .sum(dim=0)
                .double()
                .cpu()
            )
            adjoint = torch.einsum(
                "bo,boi->bi", adjoint, trace.edge_slopes
            )

        materialized_weighted_edges = [
            value
            for value in weighted_edges
            if value is not None
        ]
        materialized_weighted_biases = [
            value
            for value in weighted_biases
            if value is not None
        ]
        if raw_edge_totals is None:
            raw_edge_totals = [value.clone() for value in raw_edges]
            raw_bias_totals = [value.clone() for value in raw_biases]
            weighted_edge_totals = [
                value.clone() for value in materialized_weighted_edges
            ]
            weighted_bias_totals = [
                value.clone() for value in materialized_weighted_biases
            ]
        else:
            if (
                raw_bias_totals is None
                or weighted_edge_totals is None
                or weighted_bias_totals is None
            ):
                raise AssertionError("initialized together")
            for total, value in zip(raw_edge_totals, raw_edges):
                total.add_(value)
            for total, value in zip(raw_bias_totals, raw_biases):
                total.add_(value)
            for total, value in zip(
                weighted_edge_totals,
                materialized_weighted_edges,
            ):
                total.add_(value)
            for total, value in zip(
                weighted_bias_totals,
                materialized_weighted_biases,
            ):
                total.add_(value)
    if (
        raw_edge_totals is None
        or raw_bias_totals is None
        or weighted_edge_totals is None
        or weighted_bias_totals is None
    ):
        raise ValueError("profile inputs must be nonempty")

    def normalize_layers(
        edge_totals: list[Tensor],
        bias_totals: list[Tensor],
    ) -> list[dict[str, np.ndarray]]:
        normalized: list[dict[str, np.ndarray]] = []
        for edges, biases in zip(edge_totals, bias_totals):
            total_mass = float(edges.sum().item() + biases.sum().item())
            if not total_mass > 0:
                raise RuntimeError(
                    "an internal profile layer has no mass"
                )
            normalized.append(
                {
                    "edges": edges.numpy() / total_mass,
                    "biases": biases.numpy() / total_mass,
                }
            )
        return normalized

    return {
        "raw": normalize_layers(raw_edge_totals, raw_bias_totals),
        "output_weighted": normalize_layers(
            weighted_edge_totals, weighted_bias_totals
        ),
    }


def _align_permuted_profiles(
    profiles: list[dict[str, np.ndarray]],
    lineage: list[dict[str, Any]],
) -> list[dict[str, np.ndarray]]:
    permutations = [
        np.asarray(
            layer["new_index_to_old_index"], dtype=np.int64
        )
        for layer in lineage
    ]
    aligned: list[dict[str, np.ndarray]] = []
    for layer_index, profile in enumerate(profiles):
        edges = profile["edges"]
        biases = profile["biases"]
        output_permutation = (
            permutations[layer_index]
            if layer_index < len(permutations)
            else np.arange(edges.shape[0])
        )
        input_permutation = (
            np.arange(edges.shape[1])
            if layer_index == 0
            else permutations[layer_index - 1]
        )
        aligned_edges = np.empty_like(edges)
        aligned_biases = np.empty_like(biases)
        aligned_edges[
            np.ix_(output_permutation, input_permutation)
        ] = edges
        aligned_biases[output_permutation] = biases
        aligned.append(
            {"edges": aligned_edges, "biases": aligned_biases}
        )
    return aligned


def _profile_comparison(
    reference: list[dict[str, np.ndarray]],
    candidate: list[dict[str, np.ndarray]],
) -> dict[str, Any]:
    if len(reference) != len(candidate):
        raise ValueError("mass profiles must have the same layer count")
    layers: list[dict[str, Any]] = []
    for layer_index, (first_layer, second_layer) in enumerate(
        zip(reference, candidate)
    ):
        first = np.concatenate(
            (
                first_layer["edges"].reshape(-1),
                first_layer["biases"].reshape(-1),
            )
        )
        second = np.concatenate(
            (
                second_layer["edges"].reshape(-1),
                second_layer["biases"].reshape(-1),
            )
        )
        if first.shape != second.shape:
            raise ValueError("mass profile layer shapes do not match")
        first_sorted = np.sort(first)[::-1]
        second_sorted = np.sort(second)[::-1]
        k = max(1, math.ceil(0.05 * len(first)))
        first_top = np.argsort(-first, kind="stable")[:k]
        second_top = np.argsort(-second, kind="stable")[:k]
        layers.append(
            {
                "layer_index": layer_index,
                "entry_count_including_biases": len(first),
                "total_variation": float(
                    0.5 * np.abs(first - second).sum()
                ),
                "sorted_mass_total_variation": float(
                    0.5
                    * np.abs(first_sorted - second_sorted).sum()
                ),
                "cosine": _cosine_similarity(first, second),
                "top_5_percent_jaccard": _jaccard_indices(
                    first_top, second_top
                ),
                "reference_entropy": _entropy(first),
                "candidate_entropy": _entropy(second),
                "reference_gini": _gini(first),
                "candidate_gini": _gini(second),
                "reference_entries_for_90_percent_mass": (
                    _edges_for_mass(first, 0.90)
                ),
                "candidate_entries_for_90_percent_mass": (
                    _edges_for_mass(second, 0.90)
                ),
            }
        )
    return {
        "mean_total_variation": float(
            np.mean([layer["total_variation"] for layer in layers])
        ),
        "maximum_total_variation": float(
            np.max([layer["total_variation"] for layer in layers])
        ),
        "mean_sorted_mass_total_variation": float(
            np.mean(
                [
                    layer["sorted_mass_total_variation"]
                    for layer in layers
                ]
            )
        ),
        "layers": layers,
    }


def _summarize_metamorphic_records(
    records: list[dict[str, Any]],
    *,
    family: str,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, Any]:
    raw_total_variation = np.asarray(
        [
            record["raw_internal_mass_profile"][
                "mean_total_variation"
            ]
            for record in records
        ]
    )
    raw_interval = _bootstrap_statistic_interval(
        raw_total_variation,
        replicates=bootstrap_replicates,
        seed=seed,
        statistic="median",
    )
    report = {
        "all_functional_gates_pass": all(
            record["functional_gate_pass"] for record in records
        ),
        "all_lineage_alignment_gates_pass": all(
            record["lineage_alignment_gate_pass"]
            for record in records
        ),
        "all_output_weighted_profile_gates_pass": all(
            record["output_weighted_profile_gate_pass"]
            for record in records
        ),
        "output_normalized_inf": _distribution(
            np.asarray(
                [
                    record["output_error"]["normalized_inf"]
                    for record in records
                ]
            )
        ),
        "input_coefficient_normalized_inf": _distribution(
            np.asarray(
                [
                    record["input_coefficient_error"]["normalized_inf"]
                    for record in records
                ]
            )
        ),
        "raw_mean_total_variation": _distribution(raw_total_variation),
        "raw_mean_total_variation_bootstrap_median_95_ci": raw_interval,
        "raw_mean_sorted_mass_total_variation": _distribution(
            np.asarray(
                [
                    record["raw_internal_mass_profile"][
                        "mean_sorted_mass_total_variation"
                    ]
                    for record in records
                ]
            )
        ),
        "lineage_aligned_raw_mean_total_variation": _distribution(
            np.asarray(
                [
                    record[
                        "lineage_aligned_raw_internal_mass_profile"
                    ]["mean_total_variation"]
                    for record in records
                ]
            )
        ),
        "output_weighted_mean_total_variation": _distribution(
            np.asarray(
                [
                    record[
                        "lineage_aligned_output_weighted_profile"
                    ]["mean_total_variation"]
                    for record in records
                ]
            )
        ),
    }
    report["pilot_layerwise_representation_dependence_pattern"] = bool(
        family == "positive_hidden_unit_rescaling"
        and report["all_functional_gates_pass"]
        and float(np.median(raw_total_variation)) >= 0.20
        and raw_interval["lower"] > 0.10
    )
    return report


def _bootstrap_statistic_interval(
    values: np.ndarray,
    *,
    replicates: int,
    seed: int,
    statistic: str,
) -> dict[str, float]:
    materialized = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(materialized) == 0 or not np.isfinite(materialized).all():
        raise ValueError("bootstrap values must be finite and nonempty")
    generator = np.random.default_rng(seed)
    draws = generator.choice(
        materialized,
        size=(replicates, len(materialized)),
        replace=True,
    )
    if statistic == "median":
        estimates = np.median(draws, axis=1)
        point = float(np.median(materialized))
    elif statistic == "mean":
        estimates = np.mean(draws, axis=1)
        point = float(np.mean(materialized))
    else:
        raise ValueError("unsupported bootstrap statistic")
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return {
        "statistic": statistic,
        "estimate": point,
        "lower": float(lower),
        "upper": float(upper),
        "replicates": replicates,
    }


def _entropy(probabilities: np.ndarray) -> float:
    positive = probabilities[probabilities > 0]
    if len(probabilities) <= 1:
        return 0.0
    return float(
        -(positive * np.log(positive)).sum() / math.log(len(probabilities))
    )


def _gini(values: np.ndarray) -> float:
    sorted_values = np.sort(values)
    count = len(sorted_values)
    if count == 0 or sorted_values.sum() == 0:
        return 0.0
    indices = np.arange(1, count + 1)
    return float(
        (
            2 * np.dot(indices, sorted_values) / sorted_values.sum()
            - count
            - 1
        )
        / count
    )


def _edges_for_mass(probabilities: np.ndarray, fraction: float) -> int:
    cumulative = np.cumsum(np.sort(probabilities)[::-1])
    return int(np.searchsorted(cumulative, fraction, side="left") + 1)


def _distribution(values: np.ndarray) -> dict[str, float]:
    materialized = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(materialized) == 0 or not np.isfinite(materialized).all():
        raise ValueError(
            "distribution observations must be finite and nonempty"
        )
    quantiles = np.quantile(
        materialized, [0.0, 0.25, 0.50, 0.75, 0.95, 1.0]
    )
    return {
        "count": int(len(materialized)),
        "finite_count": int(len(materialized)),
        "mean": float(materialized.mean()),
        "standard_deviation": float(materialized.std()),
        "minimum": float(quantiles[0]),
        "q25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "q75": float(quantiles[3]),
        "q95": float(quantiles[4]),
        "maximum": float(quantiles[5]),
    }


def _tensor_sha256(tensor: Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _state_dict_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode("utf-8"))
        if isinstance(value, Tensor):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())
        else:
            digest.update(
                json.dumps(
                    value, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            )
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _find_project_root(specification_path: Path) -> Path:
    for candidate in (
        specification_path.parent,
        *specification_path.parents,
    ):
        if (
            (candidate / "pyproject.toml").is_file()
            and (candidate / "src/exact_kan").is_dir()
        ):
            return candidate
    return specification_path.parent


def _relative_path_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _software_source_manifest(project_root: Path) -> dict[str, str]:
    relative_paths = (
        "pyproject.toml",
        "scripts/run_openxai_gaussian_pilot.py",
        "src/exact_kan/conversion.py",
        "src/exact_kan/explain.py",
        "src/exact_kan/layers.py",
        "src/exact_kan/openxai_adapter.py",
        "src/exact_kan/openxai_pilot.py",
        "src/exact_kan/path_explain.py",
        "src/exact_kan/regions.py",
    )
    manifest = {
        relative_path: _sha256_file(project_root / relative_path)
        for relative_path in relative_paths
        if (project_root / relative_path).is_file()
    }
    if not manifest:
        raise RuntimeError(
            "could not identify any pilot implementation source files"
        )
    return manifest


def _environment_report(project_root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        git = {
            "commit": commit,
            "dirty": bool(status),
            "dirty_path_count": len(status.splitlines()),
        }
    except (OSError, subprocess.CalledProcessError):
        git = {"commit": None, "dirty": None, "dirty_path_count": None}
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "git": git,
    }


def _assert_finite_report(value: Any, path: str = "report") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _assert_finite_report(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_finite_report(child, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f"non-finite value at {path}")


__all__ = [
    "run_openxai_gaussian_pilot",
    "write_pilot_report",
]
