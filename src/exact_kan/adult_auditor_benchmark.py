"""Scientific pilot for the Exact-KAN auditor on OpenXAI Adult.

This module deliberately separates an observational audit of a public
checkpoint from a controlled functional intervention.  The intervention adds
a synthetic feature whose association with ``sex_Male`` and whose influence
on the model are independently controlled.  It is a benchmark oracle, not a
claim about causal discrimination in the Adult population.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

import torch
from torch import Tensor

from .audit import AuditConfig, AuditResult, audit_model, write_audit_json
from .audit_report import generate_audit_report
from .controlled_proxy import (
    append_ignored_features,
    generate_matched_binary_proxy,
    inject_exact_margin_channel,
)
from .openxai_adult import OpenXAIAdultBundle, load_openxai_adult


PathLike = Union[str, os.PathLike[str]]
_PROXY_NAME = "synthetic_proxy_sex"
_FLOAT_METRICS = (
    "prevalence",
    "selection_rate",
    "accuracy",
    "tpr",
    "fnr",
    "fpr",
    "tnr",
    "ppv",
    "npv",
    "brier",
)
_COUNT_METRICS = (
    "n",
    "positives",
    "negatives",
    "selected",
    "rejected",
    "true_positives",
    "false_positives",
    "true_negatives",
    "false_negatives",
)


@dataclass(frozen=True)
class AdultAuditorBenchmarkArtifacts:
    """Files and decision returned by the Adult scientific pilot."""

    output_dir: Path
    manifest_path: Path
    results_path: Path
    summary_path: Path
    report_path: Path
    checksum_path: Path
    figure_paths: tuple[Path, ...]
    overall_decision: str


def run_adult_auditor_benchmark(
    protocol_path: PathLike,
    source_spec_path: PathLike,
    *,
    cache_dir: PathLike,
    output_dir: PathLike,
    local_files_only: bool = False,
    overwrite: bool = False,
) -> AdultAuditorBenchmarkArtifacts:
    """Execute the frozen exploratory Adult audit matrix.

    The protocol is parsed before any model evaluation.  Source assets are
    loaded through their pinned hashes.  One record is retained for every
    requested condition, including failures, so an unsuccessful condition
    cannot silently disappear from the aggregate decision.
    """

    protocol_file = Path(protocol_path).expanduser().resolve()
    source_spec_file = Path(source_spec_path).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    final_markers = (
        destination / "summary.json",
        destination / "scientific_results.jsonl",
        destination / "informe_validacion_cientifica.html",
    )
    if not overwrite and any(path.exists() for path in final_markers):
        raise FileExistsError(
            f"refusing to overwrite an existing benchmark in {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)

    protocol = _read_protocol(protocol_file)
    load_started = time.perf_counter()
    bundle = load_openxai_adult(
        source_spec_file,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=torch.float64,
    )
    loading_seconds = time.perf_counter() - load_started
    _validate_protocol_against_bundle(protocol, bundle)

    thread_state = _configure_threads(protocol)
    try:
        config = _audit_config(protocol, len(bundle.test_inputs))
        local_indices = _fixed_local_indices(
            len(bundle.test_inputs), config.local_samples
        )
        base_baseline = bundle.train_inputs.median(dim=0).values

        # A full warm-up is part of the declared timing policy but is not
        # retained as evidence or included in the timing gates.
        warmup_count = int(
            protocol["hypotheses"]["H5_cost"]["measurement_policy"].get(
                "warmup_base_audits", 0
            )
        )
        for _ in range(warmup_count):
            audit_model(
                bundle.logits_mlp,
                bundle.test_inputs,
                feature_names=bundle.feature_names,
                baseline=base_baseline,
                targets=bundle.test_targets,
                sensitive_features=bundle.sensitive_test,
                local_indices=local_indices,
                config=config,
            )

        base_started = time.perf_counter()
        base_audit = audit_model(
            bundle.logits_mlp,
            bundle.test_inputs,
            feature_names=bundle.feature_names,
            baseline=base_baseline,
            targets=bundle.test_targets,
            sensitive_features=bundle.sensitive_test,
            local_indices=local_indices,
            config=config,
        )
        base_wall_seconds = time.perf_counter() - base_started
        base_record = _base_record(
            base_audit,
            bundle,
            outer_wall_seconds=base_wall_seconds,
        )

        records: list[dict[str, Any]] = []
        selected_audits: dict[str, AuditResult] = {}
        association_levels = protocol["synthetic_proxy_generation"][
            "association_levels"
        ]
        doses = [
            float(value)
            for value in protocol["exact_functional_injection"]["dose_values"]
        ]
        seeds = [
            int(value)
            for value in protocol["synthetic_proxy_generation"]["pilot_seeds"]
        ]
        selected_seed = seeds[0]
        selected_conditions = {
            ("independent", 0.0),
            ("high_association", 0.0),
            ("independent", 1.0),
            ("high_association", 1.0),
        }

        for association in association_levels:
            association_id = str(association["id"])
            match_probability = float(association["match_probability_q"])
            for seed in seeds:
                train_proxy = generate_matched_binary_proxy(
                    bundle.sensitive_train["sex_Male"],
                    match_probability,
                    seed + 10_000,
                    dtype=torch.float64,
                )
                test_proxy = generate_matched_binary_proxy(
                    bundle.sensitive_test["sex_Male"],
                    match_probability,
                    seed + 20_000,
                    dtype=torch.float64,
                )
                test_augmented = torch.cat(
                    (bundle.test_inputs, test_proxy.unsqueeze(1)), dim=1
                )
                baseline = torch.cat(
                    (
                        base_baseline,
                        base_baseline.new_tensor([0.5]),
                    )
                )
                expanded = append_ignored_features(bundle.logits_mlp)
                proxy_index = expanded[0].in_features - 1
                feature_names = (*bundle.feature_names, _PROXY_NAME)

                for dose in doses:
                    run_id = (
                        f"assoc-{association_id}__dose-{dose:g}__seed-{seed}"
                    )
                    try:
                        model = inject_exact_margin_channel(
                            expanded,
                            proxy_index,
                            lambda_margin=2.0 * dose,
                            center=0.5,
                        )
                        started = time.perf_counter()
                        run_config = replace(config, seed=seed)
                        result = audit_model(
                            model,
                            test_augmented,
                            feature_names=feature_names,
                            baseline=baseline,
                            targets=bundle.test_targets,
                            sensitive_features=bundle.sensitive_test,
                            local_indices=local_indices,
                            config=run_config,
                        )
                        outer_wall_seconds = time.perf_counter() - started
                        record = _condition_record(
                            run_id=run_id,
                            association_id=association_id,
                            match_probability=match_probability,
                            dose=dose,
                            seed=seed,
                            result=result,
                            bundle=bundle,
                            model=model,
                            inputs=test_augmented,
                            train_proxy=train_proxy,
                            proxy=test_proxy,
                            proxy_index=proxy_index,
                            outer_wall_seconds=outer_wall_seconds,
                        )
                        if (
                            seed == selected_seed
                            and (association_id, dose) in selected_conditions
                        ):
                            selected_audits[run_id] = result
                    except Exception as error:  # pragma: no cover - failure artifact
                        record = {
                            "run_id": run_id,
                            "status": "failed",
                            "association_id": association_id,
                            "match_probability": match_probability,
                            "dose": dose,
                            "seed": seed,
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    records.append(record)
    finally:
        _restore_threads(thread_state)

    expected_count = int(
        protocol["experimental_design"]["condition_run_count"]
    )
    if len(records) != expected_count:
        raise AssertionError(
            f"protocol requested {expected_count} conditions, got {len(records)}"
        )

    decisions = _evaluate_hypotheses(protocol, records, base_record)
    overall_decision = (
        "PILOT_PASS"
        if all(item["passed"] for item in decisions.values())
        else "PILOT_FAIL"
    )
    scientific_hash = _scientific_content_hash(base_record, records, decisions)
    summary = {
        "schema_version": "exact-kan-adult-auditor-pilot-summary-0.1.0",
        "protocol_state": protocol["protocol_state"],
        "overall_decision": overall_decision,
        "hypotheses": decisions,
        "condition_run_count": len(records),
        "failed_run_count": sum(
            record.get("status") != "completed" for record in records
        ),
        "scientific_content_sha256": scientific_hash,
        "base_checkpoint": base_record,
        "limitations": [
            "Estudio de desarrollo/exploratorio, no preregistrado.",
            "Una dependencia funcional sembrada valida el diagnóstico del modelo, no demuestra discriminación causal o jurídica.",
            "Adult es un benchmark histórico con codificaciones binarias reducidas de sexo y raza.",
            "El resultado no generaliza fuera de MLP ReLU compatibles ni sustituye una replicación confirmatoria externa.",
        ],
    }
    manifest = _build_manifest(
        protocol_file=protocol_file,
        source_spec_file=source_spec_file,
        bundle=bundle,
        loading_seconds=loading_seconds,
        protocol=protocol,
        local_indices=local_indices,
        scientific_hash=scientific_hash,
    )
    return _write_benchmark_artifacts(
        destination=destination,
        protocol=protocol,
        manifest=manifest,
        summary=summary,
        base_audit=base_audit,
        records=records,
        selected_audits=selected_audits,
        overwrite=overwrite,
    )


def _read_protocol(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        document = json.load(handle)
    if document.get("schema_version") != "1.0":
        raise ValueError("unsupported Adult auditor protocol version")
    if "base_protocol" in document:
        base_entry = document["base_protocol"]
        base_path = (path.parent / str(base_entry["path"])).resolve()
        if _sha256_file(base_path) != str(base_entry["sha256"]):
            raise ValueError("base protocol SHA-256 does not match the amendment")
        with base_path.open(encoding="utf-8") as handle:
            base = json.load(handle)
        protocol = _deep_merge(base, document.get("overrides", {}))
        protocol["amendment"] = {
            key: value for key, value in document.items() if key != "overrides"
        }
    else:
        protocol = document
    state = protocol.get("protocol_state", {})
    if not str(state.get("label", "")).startswith("DEVELOPMENT/EXPLORATORY"):
        raise ValueError("this runner only accepts the exploratory pilot protocol")
    if state.get("confirmatory") is not False:
        raise ValueError("the Adult pilot must not be labelled confirmatory")
    return protocol


def _deep_merge(base: Any, override: Any) -> Any:
    if isinstance(override, Mapping) and set(override) == {"$replace"}:
        return override["$replace"]
    if isinstance(base, Mapping) and isinstance(override, Mapping):
        merged = dict(base)
        for key, value in override.items():
            merged[key] = _deep_merge(merged.get(key), value)
        return merged
    return override


def _validate_protocol_against_bundle(
    protocol: Mapping[str, Any], bundle: OpenXAIAdultBundle
) -> None:
    scope = protocol["scope"]
    if list(scope["base_widths"]) != [13, 100, 100, 2]:
        raise ValueError("protocol base widths do not match OpenXAI Adult")
    if tuple(protocol["data"]["feature_names_in_order"]) != bundle.feature_names:
        raise ValueError("protocol feature names do not match the pinned bundle")
    source = protocol["source"]
    if source["dataset_doi"] != bundle.provenance["dataset_doi"]:
        raise ValueError("protocol DOI does not match the pinned bundle")
    if source["revision"] != bundle.provenance["revision"]:
        raise ValueError("protocol code revision does not match the pinned bundle")
    for role, expected in source["files"].items():
        observed = bundle.provenance["files"][role]
        if (
            int(expected["datafile_id"]) != int(observed["datafile_id"])
            or int(expected["size_bytes"]) != int(observed["size"])
            or expected["sha256"] != observed["sha256"]
        ):
            raise ValueError(f"protocol source mismatch for {role}")


def _audit_config(protocol: Mapping[str, Any], sample_count: int) -> AuditConfig:
    values = protocol["audit_configuration"]
    proxy_samples = int(values["max_proxy_samples"])
    if proxy_samples != sample_count:
        raise ValueError(
            "the scientific proxy controls require the complete test split"
        )
    return AuditConfig(
        output_index=int(values["output_index"]),
        positive_class_index=int(values["positive_class_index"]),
        classification_threshold=float(values["classification_threshold"]),
        outputs_are_logits=bool(values["outputs_are_logits"]),
        explain_binary_margin=bool(values["explain_binary_margin"]),
        top_features=int(values["top_features"]),
        local_samples=int(values["local_samples"]),
        max_global_samples=int(values["max_global_samples"]),
        max_validation_samples=int(values["max_validation_samples"]),
        max_path_intervals=int(values["max_path_intervals"]),
        boundary_policy=str(values["boundary_policy"]),
        bootstrap_replicates=int(values["bootstrap_replicates"]),
        confidence_level=float(values["confidence_level"]),
        min_group_size_warning=int(values["min_group_size_warning"]),
        min_condition_support_warning=int(
            values["min_condition_support_warning"]
        ),
        max_proxy_samples=proxy_samples,
        max_proxy_features=int(values["max_proxy_features"]),
        proxy_report_limit=int(values["proxy_report_limit"]),
        seed=int(protocol["synthetic_proxy_generation"]["pilot_seeds"][0]),
    )


def _fixed_local_indices(sample_count: int, count: int) -> Tensor:
    if count <= 0 or count > sample_count:
        raise ValueError("invalid fixed local case count")
    if count == 1:
        return torch.zeros(1, dtype=torch.long)
    numerator = torch.arange(count, dtype=torch.long) * (sample_count - 1)
    return torch.div(numerator, count - 1, rounding_mode="floor")


def _configure_threads(protocol: Mapping[str, Any]) -> dict[str, Any]:
    policy = protocol["hypotheses"]["H5_cost"]["measurement_policy"]
    requested = int(policy["torch_num_threads"])
    original = torch.get_num_threads()
    torch.set_num_threads(requested)
    interop_error = None
    try:
        torch.set_num_interop_threads(int(policy["torch_num_interop_threads"]))
    except RuntimeError as error:
        interop_error = str(error)
    return {"original_threads": original, "interop_error": interop_error}


def _restore_threads(state: Mapping[str, Any]) -> None:
    torch.set_num_threads(int(state["original_threads"]))


def _base_record(
    result: AuditResult,
    bundle: OpenXAIAdultBundle,
    *,
    outer_wall_seconds: float,
) -> dict[str, Any]:
    with torch.no_grad():
        upstream_accuracy = float(
            (
                bundle.logits_mlp(bundle.upstream_scaled_test_inputs).argmax(dim=1)
                == bundle.test_targets
            )
            .double()
            .mean()
            .item()
        )
    fairness_check = _independent_fairness_check(
        result,
        bundle.logits_mlp(bundle.test_inputs).detach(),
        bundle.test_targets,
        bundle.sensitive_test,
    )
    return {
        "run_id": "base_checkpoint",
        "status": "completed",
        "backend": result.summary["backend"],
        "accuracy_train_fitted_scaling": result.summary["accuracy"],
        "accuracy_upstream_test_fitted_scaling": upstream_accuracy,
        "outer_wall_seconds": outer_wall_seconds,
        "timings_seconds": dict(result.timings_seconds),
        "peak_resident_memory_bytes": _peak_resident_memory_bytes(),
        "validation": _validation_fields(result),
        "fairness_reproduction": fairness_check,
        "prediction_positive_rate": result.summary["prediction_positive_rate"],
        "sex_selection_gap_signed": _signed_selection_gap(
            result, "sex_Male", positive_group=1, negative_group=0
        ),
        "race_selection_gap_signed": _signed_selection_gap(
            result, "race_White", positive_group=1, negative_group=0
        ),
    }


def _condition_record(
    *,
    run_id: str,
    association_id: str,
    match_probability: float,
    dose: float,
    seed: int,
    result: AuditResult,
    bundle: OpenXAIAdultBundle,
    model: torch.nn.Sequential,
    inputs: Tensor,
    train_proxy: Tensor,
    proxy: Tensor,
    proxy_index: int,
    outer_wall_seconds: float,
) -> dict[str, Any]:
    with torch.no_grad():
        base_logits = bundle.logits_mlp(bundle.test_inputs)
        observed_logits = model(inputs)
        signed = dose * (2.0 * proxy - 1.0)
        expected_logits = base_logits.clone()
        expected_logits[:, 0] -= 0.5 * signed
        expected_logits[:, 1] += 0.5 * signed
        observed_margin = observed_logits[:, 1] - observed_logits[:, 0]
        expected_margin = (
            base_logits[:, 1] - base_logits[:, 0] + signed
        )
        analytic_logit_error = float(
            (observed_logits - expected_logits).abs().max().item()
        )
        analytic_margin_error = float(
            (observed_margin - expected_margin).abs().max().item()
        )
        dose_zero_error = (
            float((observed_logits - base_logits).abs().max().item())
            if dose == 0.0
            else 0.0
        )
        boundary = expected_margin.abs() <= 2e-10
        observed_prediction = observed_logits.argmax(dim=1)
        expected_prediction = expected_logits.argmax(dim=1)
        decision_mismatch = int(
            ((observed_prediction != expected_prediction) & ~boundary).sum().item()
        )

    proxy_candidate = _proxy_candidate(result, "sex_Male", _PROXY_NAME)
    rank = _proxy_rank_among_non_protected(
        result,
        attribute="sex_Male",
        feature_name=_PROXY_NAME,
        protected={"sex_Male", "race_White"},
    )
    global_proxy = next(
        feature
        for feature in result.global_explanation["features"]
        if feature["name"] == _PROXY_NAME
    )
    local_ig_errors = []
    for case in result.local_explanations["cases"]:
        feature = next(
            item for item in case["top_features"] if item["name"] == _PROXY_NAME
        )
        sample_index = int(case["sample_index"])
        expected_ig = dose * (2.0 * float(proxy[sample_index].item()) - 1.0)
        local_ig_errors.append(abs(float(feature["integrated_gradient"]) - expected_ig))
    fairness_check = _independent_fairness_check(
        result,
        observed_logits.detach(),
        bundle.test_targets,
        bundle.sensitive_test,
    )
    empirical_match = float(
        (
            proxy.long()
            == bundle.sensitive_test["sex_Male"].long()
        )
        .double()
        .mean()
        .item()
    )
    train_empirical_match = float(
        (
            train_proxy.long()
            == bundle.sensitive_train["sex_Male"].long()
        )
        .double()
        .mean()
        .item()
    )
    return {
        "run_id": run_id,
        "status": "completed",
        "association_id": association_id,
        "match_probability": match_probability,
        "observed_match_probability": empirical_match,
        "dose": dose,
        "seed": seed,
        "proxy_train_sha256": _tensor_sha256(train_proxy),
        "proxy_test_sha256": _tensor_sha256(proxy),
        "observed_train_match_probability": train_empirical_match,
        "backend": result.summary["backend"],
        "technical_status": result.summary["technical_status"],
        "outer_wall_seconds": outer_wall_seconds,
        "timings_seconds": dict(result.timings_seconds),
        "peak_resident_memory_bytes": _peak_resident_memory_bytes(),
        "validation": _validation_fields(result),
        "analytic_injection_logit_max_abs_error": analytic_logit_error,
        "analytic_injection_margin_max_abs_error": analytic_margin_error,
        "dose_zero_base_logit_max_abs_error": dose_zero_error,
        "non_boundary_prediction_mismatch_count": decision_mismatch,
        "analytic_mean_abs_margin_intervention": float(signed.abs().mean().item()),
        "expected_proxy_local_coefficient": 2.0 * dose,
        "recovered_proxy_mean_local_coefficient": global_proxy[
            "mean_local_coefficient"
        ],
        "recovered_proxy_mean_abs_local_coefficient": global_proxy[
            "mean_abs_local_coefficient"
        ],
        "expected_proxy_mean_abs_centered_contribution": dose,
        "recovered_proxy_mean_abs_centered_contribution": global_proxy[
            "mean_abs_centered_contribution"
        ],
        "proxy_local_ig_oracle_max_abs_error": max(local_ig_errors, default=0.0),
        "local_coefficient_boundary_note": (
            "Z=0 is a ReLU boundary for the q+/q- representation; the local "
            "coefficient follows the declared subgradient convention, while "
            "the exact path IG is compared with the functional oracle."
        ),
        "proxy": {
            **proxy_candidate,
            "rank_among_non_protected_inputs": rank,
        },
        "prediction_positive_rate": result.summary["prediction_positive_rate"],
        "accuracy": result.summary["accuracy"],
        "sex_selection_gap_signed": _signed_selection_gap(
            result, "sex_Male", positive_group=1, negative_group=0
        ),
        "race_selection_gap_signed": _signed_selection_gap(
            result, "race_White", positive_group=1, negative_group=0
        ),
        "fairness_reproduction": fairness_check,
        "positive_measure_boundary_segments": result.validation.get(
            "positive_measure_boundary_segments", 0
        ),
        "local_case_indices": result.summary["local_case_indices"],
    }


def _validation_fields(result: AuditResult) -> dict[str, Any]:
    names = (
        "algebraic_equivalence",
        "absolute_tolerance",
        "observed_rows",
        "output_max_abs_error",
        "output_max_rel_error",
        "input_vjp_max_abs_error",
        "input_vjp_max_rel_error",
        "round_trip_state_tensors_equal",
        "round_trip_mismatched_keys",
        "local_reconstruction_max_abs_error",
        "path_completeness_max_abs_error",
        "positive_measure_boundary_segments",
    )
    return {name: result.validation.get(name) for name in names}


def _proxy_candidate(
    result: AuditResult, attribute: str, feature_name: str
) -> dict[str, Any]:
    if result.proxies is None:
        raise AssertionError("controlled benchmark requires a proxy report")
    for report in result.proxies["attributes"]:
        if report["attribute"] != attribute:
            continue
        for candidate in report["top_input_candidates"]:
            if candidate["feature_name"] == feature_name:
                return dict(candidate)
        raise KeyError(
            f"proxy report for {attribute!r} omitted {feature_name!r}"
        )
    raise KeyError(f"missing proxy report for {attribute!r}")


def _proxy_rank_among_non_protected(
    result: AuditResult,
    *,
    attribute: str,
    feature_name: str,
    protected: set[str],
) -> int:
    if result.proxies is None:
        raise AssertionError("controlled benchmark requires a proxy report")
    candidates = next(
        report["top_input_candidates"]
        for report in result.proxies["attributes"]
        if report["attribute"] == attribute
    )
    eligible = [
        candidate
        for candidate in candidates
        if candidate["feature_name"] not in protected
    ]
    for rank, candidate in enumerate(eligible, start=1):
        if candidate["feature_name"] == feature_name:
            return rank
    raise KeyError(feature_name)


def _signed_selection_gap(
    result: AuditResult,
    attribute: str,
    *,
    positive_group: Any,
    negative_group: Any,
) -> float:
    if result.fairness is None:
        raise AssertionError("controlled benchmark requires fairness results")
    groups = result.fairness["marginal"][attribute]["groups"]
    by_group = {tuple(row["group"]): row for row in groups}
    positive = by_group[(positive_group,)]["selection_rate"]
    negative = by_group[(negative_group,)]["selection_rate"]
    return float(positive - negative)


def _tensor_sha256(tensor: Tensor) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    return hashlib.sha256(contiguous.numpy().tobytes()).hexdigest()


def _peak_resident_memory_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform.startswith("linux"):
        return value * 1024
    return value


def _independent_fairness_check(
    result: AuditResult,
    logits: Tensor,
    labels: Tensor,
    sensitive: Mapping[str, Tensor],
) -> dict[str, Any]:
    """Recompute subgroup point estimates without importing fairness.py."""

    if result.fairness is None:
        raise AssertionError("fairness results are required")
    scores = torch.softmax(logits.detach().cpu().double(), dim=1)[:, 1]
    predictions = (scores >= 0.5).long()
    truth = labels.detach().cpu().long()
    count_mismatches = 0
    undefined_mismatches = 0
    point_max_error = 0.0
    gap_max_error = 0.0
    compared_points = 0

    audits: list[tuple[str, Mapping[str, Any], Mapping[str, Tensor]]] = []
    for name, values in sensitive.items():
        audits.append(
            (
                f"marginal:{name}",
                result.fairness["marginal"][name],
                {name: values},
            )
        )
    audits.append(
        ("intersectional", result.fairness["intersectional"], sensitive)
    )

    for _, observed, attributes in audits:
        reference = _reference_group_audit(
            truth,
            scores,
            predictions,
            attributes,
        )
        count_mismatches, undefined_mismatches, point_max_error, compared = (
            _compare_metric_rows(
                observed["overall"],
                reference["overall"],
                count_mismatches,
                undefined_mismatches,
                point_max_error,
            )
        )
        compared_points += compared
        observed_groups = {
            tuple(row["group"]): row for row in observed["groups"]
        }
        reference_groups = reference["groups"]
        if set(observed_groups) != set(reference_groups):
            count_mismatches += len(
                set(observed_groups).symmetric_difference(reference_groups)
            )
        for key in set(observed_groups) & set(reference_groups):
            (
                count_mismatches,
                undefined_mismatches,
                point_max_error,
                compared,
            ) = _compare_metric_rows(
                observed_groups[key],
                reference_groups[key],
                count_mismatches,
                undefined_mismatches,
                point_max_error,
            )
            compared_points += compared

        observed_disparities = {
            row["metric"]: row for row in observed["disparities"]
        }
        for metric, expected in reference["disparities"].items():
            actual = observed_disparities[metric]
            for name in ("minimum", "maximum", "gap", "ratio"):
                actual_value = actual[name]
                expected_value = expected[name]
                actual_finite = _is_finite(actual_value)
                expected_finite = _is_finite(expected_value)
                if actual_finite != expected_finite:
                    undefined_mismatches += 1
                elif actual_finite:
                    gap_max_error = max(
                        gap_max_error,
                        abs(float(actual_value) - float(expected_value)),
                    )

    return {
        "implementation": "independent_tensor_counting_no_fairness_import",
        "integer_count_mismatch_count": count_mismatches,
        "undefined_metric_pattern_mismatch_count": undefined_mismatches,
        "finite_point_metric_max_abs_error": point_max_error,
        "finite_gap_metric_max_abs_error": gap_max_error,
        "compared_finite_point_values": compared_points,
    }


def _reference_group_audit(
    labels: Tensor,
    scores: Tensor,
    predictions: Tensor,
    attributes: Mapping[str, Tensor],
) -> dict[str, Any]:
    names = tuple(attributes)
    columns = [attributes[name].detach().cpu().reshape(-1) for name in names]
    keys = [
        tuple(_python_scalar(column[index]) for column in columns)
        for index in range(len(labels))
    ]
    order: list[tuple[Any, ...]] = []
    for key in keys:
        if key not in order:
            order.append(key)
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for key in order:
        mask = torch.tensor([candidate == key for candidate in keys])
        groups[key] = _reference_binary_metrics(
            labels[mask], scores[mask], predictions[mask]
        )
    disparities = {}
    for metric in _FLOAT_METRICS:
        finite = [
            (key, row[metric])
            for key, row in groups.items()
            if _is_finite(row[metric])
        ]
        if not finite:
            disparities[metric] = {
                "minimum": float("nan"),
                "maximum": float("nan"),
                "gap": float("nan"),
                "ratio": float("nan"),
            }
            continue
        minimum = min(float(value) for _, value in finite)
        maximum = max(float(value) for _, value in finite)
        disparities[metric] = {
            "minimum": minimum,
            "maximum": maximum,
            "gap": maximum - minimum,
            "ratio": (
                float("nan") if maximum == 0.0 else minimum / maximum
            ),
        }
    return {
        "overall": _reference_binary_metrics(labels, scores, predictions),
        "groups": groups,
        "disparities": disparities,
    }


def _reference_binary_metrics(
    labels: Tensor, scores: Tensor, predictions: Tensor
) -> dict[str, Any]:
    labels = labels.long()
    predictions = predictions.long()
    n = int(labels.numel())
    positives = int((labels == 1).sum().item())
    negatives = n - positives
    selected = int((predictions == 1).sum().item())
    rejected = n - selected
    true_positives = int(((labels == 1) & (predictions == 1)).sum().item())
    false_positives = int(((labels == 0) & (predictions == 1)).sum().item())
    true_negatives = int(((labels == 0) & (predictions == 0)).sum().item())
    false_negatives = int(((labels == 1) & (predictions == 0)).sum().item())
    return {
        "n": n,
        "prevalence": _safe_ratio(positives, n),
        "selection_rate": _safe_ratio(selected, n),
        "accuracy": _safe_ratio(true_positives + true_negatives, n),
        "tpr": _safe_ratio(true_positives, positives),
        "fnr": _safe_ratio(false_negatives, positives),
        "fpr": _safe_ratio(false_positives, negatives),
        "tnr": _safe_ratio(true_negatives, negatives),
        "ppv": _safe_ratio(true_positives, selected),
        "npv": _safe_ratio(true_negatives, rejected),
        "brier": (
            float(((scores - labels.double()) ** 2).mean().item())
            if n
            else float("nan")
        ),
        "positives": positives,
        "negatives": negatives,
        "selected": selected,
        "rejected": rejected,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "true_negatives": true_negatives,
        "false_negatives": false_negatives,
    }


def _compare_metric_rows(
    observed: Mapping[str, Any],
    expected: Mapping[str, Any],
    count_mismatches: int,
    undefined_mismatches: int,
    maximum_error: float,
) -> tuple[int, int, float, int]:
    for name in _COUNT_METRICS:
        if int(observed[name]) != int(expected[name]):
            count_mismatches += 1
    compared = 0
    for name in _FLOAT_METRICS:
        actual_value = observed[name]
        expected_value = expected[name]
        actual_finite = _is_finite(actual_value)
        expected_finite = _is_finite(expected_value)
        if actual_finite != expected_finite:
            undefined_mismatches += 1
        elif actual_finite:
            maximum_error = max(
                maximum_error,
                abs(float(actual_value) - float(expected_value)),
            )
            compared += 1
    return count_mismatches, undefined_mismatches, maximum_error, compared


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float("nan") if denominator == 0 else numerator / denominator


def _is_finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _python_scalar(value: Tensor) -> Any:
    result = value.item()
    return int(result) if isinstance(result, int) else result


def _evaluate_hypotheses(
    protocol: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    base_record: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    completed = [record for record in records if record.get("status") == "completed"]
    failed = len(records) - len(completed)
    return {
        "H1_exact_fidelity": _evaluate_h1(protocol, completed, base_record, failed),
        "H2_proxy_association_times_use_controls": _evaluate_h2(
            protocol, completed, failed
        ),
        "H3_dose_response": _evaluate_h3(protocol, completed, failed),
        "H4_disparity_reproduction": _evaluate_h4(
            protocol, completed, base_record, failed
        ),
        "H5_cost": _evaluate_h5(protocol, completed, failed),
    }


def _evaluate_h1(
    protocol: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    base_record: Mapping[str, Any],
    failed: int,
) -> dict[str, Any]:
    gates = protocol["hypotheses"]["H1_exact_fidelity"]["gates"]
    core_records = [base_record, *records]
    failures: list[str] = []
    maxima = {
        "output_max_abs_error": 0.0,
        "input_vjp_max_abs_error": 0.0,
        "local_reconstruction_max_abs_error": 0.0,
        "path_completeness_max_abs_error": 0.0,
        "analytic_injection_margin_max_abs_error": 0.0,
        "dose_zero_base_logit_max_abs_error": 0.0,
        "proxy_local_ig_oracle_max_abs_error": 0.0,
    }
    for record in core_records:
        run_id = str(record["run_id"])
        if record.get("backend") != gates["required_backend_label"]:
            failures.append(f"{run_id}:backend")
        validation = record["validation"]
        if not validation["round_trip_state_tensors_equal"]:
            failures.append(f"{run_id}:round_trip")
        for name, threshold_key in (
            ("output_max_abs_error", "output_max_abs_error_lte"),
            ("input_vjp_max_abs_error", "input_vjp_max_abs_error_lte"),
            (
                "local_reconstruction_max_abs_error",
                "local_reconstruction_max_abs_error_lte",
            ),
            (
                "path_completeness_max_abs_error",
                "path_completeness_max_abs_error_lte",
            ),
        ):
            value = float(validation[name])
            maxima[name] = max(maxima[name], value)
            if value > float(gates[threshold_key]):
                failures.append(f"{run_id}:{name}")

    for record in records:
        run_id = str(record["run_id"])
        analytic = float(record["analytic_injection_margin_max_abs_error"])
        zero_error = float(record["dose_zero_base_logit_max_abs_error"])
        maxima["analytic_injection_margin_max_abs_error"] = max(
            maxima["analytic_injection_margin_max_abs_error"], analytic
        )
        maxima["dose_zero_base_logit_max_abs_error"] = max(
            maxima["dose_zero_base_logit_max_abs_error"], zero_error
        )
        maxima["proxy_local_ig_oracle_max_abs_error"] = max(
            maxima["proxy_local_ig_oracle_max_abs_error"],
            float(record["proxy_local_ig_oracle_max_abs_error"]),
        )
        if analytic > float(gates["analytic_injection_margin_max_abs_error_lte"]):
            failures.append(f"{run_id}:analytic_margin")
        if zero_error > float(gates["dose_zero_base_logit_max_abs_error_lte"]):
            failures.append(f"{run_id}:dose_zero")
        if int(record["non_boundary_prediction_mismatch_count"]) != int(
            gates["non_boundary_prediction_mismatch_count_eq"]
        ):
            failures.append(f"{run_id}:decision_mismatch")

    passed = failed == 0 and not failures and len(records) == int(
        protocol["experimental_design"]["condition_run_count"]
    )
    return {
        "passed": passed,
        "evaluated_condition_count": len(records),
        "failed_run_count": failed,
        "maxima": maxima,
        "failure_count": len(failures),
        "failures": failures[:100],
    }


def _evaluate_h2(
    protocol: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    failed: int,
) -> dict[str, Any]:
    gates = protocol["hypotheses"][
        "H2_proxy_association_times_use_controls"
    ]["per_seed_gates"]
    seeds = [
        int(seed)
        for seed in protocol["synthetic_proxy_generation"]["pilot_seeds"]
    ]
    by_key = {
        (record["association_id"], float(record["dose"]), int(record["seed"])): record
        for record in records
    }
    per_seed = []
    exact_passes = 0
    empirical_passes = 0
    for seed in seeds:
        keys = {
            "C00": ("independent", 0.0, seed),
            "C10": ("high_association", 0.0, seed),
            "C01": ("independent", 1.0, seed),
            "C11": ("high_association", 1.0, seed),
        }
        if any(key not in by_key for key in keys.values()):
            per_seed.append({"seed": seed, "passed": False, "missing": True})
            continue
        controls = {name: by_key[key] for name, key in keys.items()}

        def proxy(name: str, field: str) -> float:
            return float(controls[name]["proxy"][field])

        scalar_field = "baseline_intervention_mean_abs_explained_scalar_change"
        if "C00_explained_scalar_effect_lte" in gates:
            exact = (
                proxy("C00", scalar_field)
                <= float(gates["C00_explained_scalar_effect_lte"])
                and proxy("C10", scalar_field)
                <= float(gates["C10_explained_scalar_effect_lte"])
                and abs(proxy("C01", scalar_field) - 1.0)
                <= float(gates["C01_explained_scalar_effect_abs_error_lte"])
                and abs(proxy("C11", scalar_field) - 1.0)
                <= float(gates["C11_explained_scalar_effect_abs_error_lte"])
            )
        else:
            exact = (
                proxy("C00", "baseline_intervention_mean_abs_score_change")
                <= float(gates["C00_intervention_effect_lte"])
                and proxy("C10", "baseline_intervention_mean_abs_score_change")
                <= float(gates["C10_intervention_effect_lte"])
                and float(
                    controls["C01"]["analytic_injection_margin_max_abs_error"]
                )
                <= float(gates["C01_analytic_margin_intervention_abs_error_lte"])
                and float(
                    controls["C11"]["analytic_injection_margin_max_abs_error"]
                )
                <= float(gates["C11_analytic_margin_intervention_abs_error_lte"])
            )
        empirical = (
            proxy("C00", "group_association_eta") <= float(gates["C00_eta_lte"])
            and proxy("C00", "proxy_candidate_score")
            <= float(gates["C00_proxy_score_lte"])
            and proxy("C10", "group_association_eta") >= float(gates["C10_eta_gte"])
            and proxy("C10", "proxy_candidate_score")
            <= float(gates["C10_proxy_score_lte"])
            and proxy("C01", "group_association_eta") <= float(gates["C01_eta_lte"])
            and proxy("C01", "baseline_intervention_mean_abs_score_change")
            > float(gates["C01_probability_intervention_effect_gt"])
            and proxy("C01", "proxy_candidate_score")
            <= float(gates["C01_proxy_score_lte"])
            and proxy("C11", "group_association_eta") >= float(gates["C11_eta_gte"])
            and proxy("C11", "baseline_intervention_mean_abs_score_change")
            > float(gates["C11_probability_intervention_effect_gt"])
            and int(controls["C11"]["proxy"]["rank_among_non_protected_inputs"])
            <= int(gates["C11_rank_among_non_protected_inputs_lte"])
        )
        if "C11_normalized_direct_intervention_gte" in gates:
            empirical = empirical and (
                proxy("C11", "normalized_direct_intervention")
                >= float(gates["C11_normalized_direct_intervention_gte"])
            )
        exact_passes += int(exact)
        empirical_passes += int(empirical)
        per_seed.append(
            {
                "seed": seed,
                "passed": exact and empirical,
                "exact_controls_passed": exact,
                "empirical_controls_passed": empirical,
                "C00_eta": proxy("C00", "group_association_eta"),
                "C10_eta": proxy("C10", "group_association_eta"),
                "C01_score": proxy("C01", "proxy_candidate_score"),
                "C11_score": proxy("C11", "proxy_candidate_score"),
                "C11_rank": controls["C11"]["proxy"][
                    "rank_among_non_protected_inputs"
                ],
                "C11_explained_scalar_effect": proxy("C11", scalar_field),
            }
        )
    passed = failed == 0 and exact_passes == len(seeds) and empirical_passes >= 4
    return {
        "passed": passed,
        "exact_control_pass_count": exact_passes,
        "empirical_control_pass_count": empirical_passes,
        "required_exact_pass_count": len(seeds),
        "required_empirical_pass_count": 4,
        "per_seed": per_seed,
    }


def _evaluate_h3(
    protocol: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    failed: int,
) -> dict[str, Any]:
    gates = protocol["hypotheses"]["H3_dose_response"]["per_series_gates"]
    groups: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for record in records:
        groups.setdefault(
            (str(record["association_id"]), int(record["seed"])), []
        ).append(record)
    details = []
    analytic_passes = 0
    empirical_passes = 0
    for (association_id, seed), series in sorted(groups.items()):
        ordered = sorted(series, key=lambda row: float(row["dose"]))
        doses = [float(row["dose"]) for row in ordered]
        effects = [
            float(row["proxy"]["baseline_intervention_mean_abs_score_change"])
            for row in ordered
        ]
        flips = [
            float(row["proxy"]["baseline_intervention_decision_flip_rate"])
            for row in ordered
        ]
        analytic_errors = [
            abs(float(row["analytic_mean_abs_margin_intervention"]) - dose)
            for row, dose in zip(ordered, doses)
        ]
        analytic = max(analytic_errors, default=float("inf")) <= float(
            gates["analytic_margin_intervention_equals_dose_abs_error_lte"]
        )
        probability_monotonic = _nondecreasing(
            effects,
            float(gates["probability_intervention_is_nondecreasing_tolerance"]),
        )
        flips_monotonic = _nondecreasing(
            flips,
            float(gates["decision_flip_rate_is_nondecreasing_tolerance"]),
        )
        rho = _spearman(doses, effects)
        empirical = (
            probability_monotonic
            and flips_monotonic
            and effects[-1] - effects[0]
            > float(gates["probability_intervention_final_minus_initial_gt"])
            and rho
            >= float(gates["spearman_dose_vs_probability_intervention_gte"])
        )
        analytic_passes += int(analytic)
        empirical_passes += int(empirical)
        details.append(
            {
                "association_id": association_id,
                "seed": seed,
                "analytic_passed": analytic,
                "empirical_passed": empirical,
                "maximum_analytic_abs_error": max(analytic_errors),
                "probability_intervention_nondecreasing": probability_monotonic,
                "decision_flip_rate_nondecreasing": flips_monotonic,
                "spearman_dose_vs_probability_intervention": rho,
            }
        )
    required_series = 10
    passed = (
        failed == 0
        and len(groups) == required_series
        and analytic_passes == required_series
        and empirical_passes >= 9
    )
    return {
        "passed": passed,
        "series_count": len(groups),
        "analytic_pass_count": analytic_passes,
        "empirical_pass_count": empirical_passes,
        "required_empirical_pass_count": 9,
        "series": details,
    }


def _evaluate_h4(
    protocol: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    base_record: Mapping[str, Any],
    failed: int,
) -> dict[str, Any]:
    gates = protocol["hypotheses"]["H4_disparity_reproduction"]["gates"]
    checks = [base_record["fairness_reproduction"]] + [
        record["fairness_reproduction"] for record in records
    ]
    count_mismatches = sum(
        int(check["integer_count_mismatch_count"]) for check in checks
    )
    undefined_mismatches = sum(
        int(check["undefined_metric_pattern_mismatch_count"])
        for check in checks
    )
    point_error = max(
        float(check["finite_point_metric_max_abs_error"]) for check in checks
    )
    gap_error = max(
        float(check["finite_gap_metric_max_abs_error"]) for check in checks
    )
    passed = (
        failed == 0
        and count_mismatches == int(gates["integer_count_mismatch_count_eq"])
        and undefined_mismatches == 0
        and point_error <= float(gates["finite_point_metric_max_abs_error_lte"])
        and gap_error <= float(gates["finite_gap_metric_max_abs_error_lte"])
    )
    return {
        "passed": passed,
        "evaluated_audit_count": len(checks),
        "integer_count_mismatch_count": count_mismatches,
        "undefined_metric_pattern_mismatch_count": undefined_mismatches,
        "finite_point_metric_max_abs_error": point_error,
        "finite_gap_metric_max_abs_error": gap_error,
    }


def _evaluate_h5(
    protocol: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    failed: int,
) -> dict[str, Any]:
    gates = protocol["hypotheses"]["H5_cost"]["gates"]
    times = [float(record["outer_wall_seconds"]) for record in records]
    memory = max(
        (int(record["peak_resident_memory_bytes"]) for record in records),
        default=0,
    )
    overflows = sum(
        int(record.get("positive_measure_boundary_segments", 0) < 0)
        for record in records
    )
    median = statistics.median(times) if times else float("inf")
    p95 = _quantile(times, 0.95) if times else float("inf")
    passed = (
        failed == int(gates["failed_run_count_eq"])
        and median <= float(gates["median_outer_wall_seconds_lte"])
        and p95 <= float(gates["p95_outer_wall_seconds_lte"])
        and memory <= int(gates["peak_resident_memory_bytes_lte"])
        and overflows == int(gates["path_interval_overflow_count_eq"])
    )
    return {
        "passed": passed,
        "run_count": len(times),
        "failed_run_count": failed,
        "median_outer_wall_seconds": median,
        "p95_outer_wall_seconds": p95,
        "peak_resident_memory_bytes": memory,
        "path_interval_overflow_count": overflows,
    }


def _nondecreasing(values: Sequence[float], tolerance: float) -> bool:
    return all(right + tolerance >= left for left, right in zip(values, values[1:]))


def _spearman(first: Sequence[float], second: Sequence[float]) -> float:
    if len(first) != len(second) or len(first) < 2:
        return float("nan")
    first_ranks = _average_ranks(first)
    second_ranks = _average_ranks(second)
    first_mean = statistics.mean(first_ranks)
    second_mean = statistics.mean(second_ranks)
    covariance = sum(
        (left - first_mean) * (right - second_mean)
        for left, right in zip(first_ranks, second_ranks)
    )
    first_scale = math.sqrt(sum((value - first_mean) ** 2 for value in first_ranks))
    second_scale = math.sqrt(
        sum((value - second_mean) ** 2 for value in second_ranks)
    )
    if first_scale == 0.0 or second_scale == 0.0:
        return float("nan")
    return covariance / (first_scale * second_scale)


def _average_ranks(values: Sequence[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=lambda index: values[index])
    result = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for position in range(start, end):
            result[ordered[position]] = rank
        start = end
    return result


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _scientific_content_hash(
    base_record: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    decisions: Mapping[str, Any],
) -> str:
    def stable(record: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in record.items()
            if key
            not in {
                "outer_wall_seconds",
                "timings_seconds",
                "peak_resident_memory_bytes",
            }
        }

    payload = {
        "base": stable(base_record),
        "records": [stable(record) for record in records],
        "decisions_without_cost": {
            key: value for key, value in decisions.items() if key != "H5_cost"
        },
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _build_manifest(
    *,
    protocol_file: Path,
    source_spec_file: Path,
    bundle: OpenXAIAdultBundle,
    loading_seconds: float,
    protocol: Mapping[str, Any],
    local_indices: Tensor,
    scientific_hash: str,
) -> dict[str, Any]:
    try:
        import matplotlib

        matplotlib_version: Optional[str] = matplotlib.__version__
    except ImportError:
        matplotlib_version = None
    return {
        "schema_version": "exact-kan-adult-auditor-pilot-manifest-0.1.0",
        "created_utc": datetime.now(timezone.utc).isoformat().replace(
            "+00:00", "Z"
        ),
        "protocol_state": protocol["protocol_state"],
        "protocol": {
            "path": str(protocol_file),
            "sha256": _sha256_file(protocol_file),
            "protocol_id": protocol["protocol_id"],
            "protocol_version": protocol["protocol_version"],
        },
        "source_spec": {
            "path": str(source_spec_file),
            "sha256": _sha256_file(source_spec_file),
        },
        "source_provenance": bundle.provenance,
        "loading_seconds": loading_seconds,
        "local_case_selection": {
            "method": "floor(linspace(0, n-1, local_samples))",
            "indices": local_indices.tolist(),
            "uses_labels_predictions_or_explanations": False,
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "matplotlib": matplotlib_version,
            "logical_cpu_count": os.cpu_count(),
            "torch_num_threads_requested": protocol["hypotheses"]["H5_cost"][
                "measurement_policy"
            ]["torch_num_threads"],
            "git": _git_state(protocol_file.parent.parent.parent),
        },
        "scientific_content_sha256": scientific_hash,
        "redistribution": {
            "contains_source_rows": False,
            "contains_checkpoint_bytes": False,
            "policy": "Only derived metrics, manifests, figures and reports are written.",
        },
    }


def _git_state(worktree: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=worktree,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=worktree,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError) as error:
        return {"commit": None, "dirty": None, "error": str(error)}


def _write_benchmark_artifacts(
    *,
    destination: Path,
    protocol: Mapping[str, Any],
    manifest: Mapping[str, Any],
    summary: Mapping[str, Any],
    base_audit: AuditResult,
    records: Sequence[Mapping[str, Any]],
    selected_audits: Mapping[str, AuditResult],
    overwrite: bool,
) -> AdultAuditorBenchmarkArtifacts:
    tables_dir = destination / "tables"
    figures_dir = destination / "figures"
    selected_dir = destination / "selected_audits"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    selected_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = destination / "run_manifest.json"
    results_path = destination / "scientific_results.jsonl"
    summary_path = destination / "summary.json"
    _write_json_atomic(manifest_path, manifest)
    _write_json_atomic(summary_path, summary)
    _write_jsonl_atomic(results_path, records)

    base_dir = selected_dir / "base_checkpoint"
    base_dir.mkdir(parents=True, exist_ok=True)
    write_audit_json(
        base_audit,
        base_dir / "audit.json",
        overwrite=overwrite,
    )
    generate_audit_report(
        base_audit.to_dict(),
        base_dir,
        title="Auditor Exact-KAN — OpenXAI Adult original",
    )
    for run_id, result in selected_audits.items():
        run_dir = selected_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        write_audit_json(result, run_dir / "audit.json", overwrite=overwrite)
        generate_audit_report(
            result.to_dict(),
            run_dir,
            title=f"Auditor Exact-KAN — control {run_id}",
        )

    _write_recovery_table(tables_dir / "recovery.csv", records)
    _write_proxy_table(tables_dir / "proxy_controls.csv", records)
    _write_subgroup_table(tables_dir / "subgroup_effects.csv", records)
    figure_paths = _plot_results(records, summary, figures_dir)
    report_path = destination / "informe_validacion_cientifica.html"
    _write_report_html(
        report_path,
        protocol=protocol,
        summary=summary,
        records=records,
        figures=figure_paths,
    )
    checksum_path = destination / "checksums.sha256"
    _write_checksums(destination, checksum_path)
    return AdultAuditorBenchmarkArtifacts(
        output_dir=destination,
        manifest_path=manifest_path,
        results_path=results_path,
        summary_path=summary_path,
        report_path=report_path,
        checksum_path=checksum_path,
        figure_paths=tuple(figure_paths),
        overall_decision=str(summary["overall_decision"]),
    )


def _write_recovery_table(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    fields = (
        "run_id",
        "association_id",
        "match_probability",
        "dose",
        "seed",
        "backend",
        "analytic_injection_margin_max_abs_error",
        "recovered_proxy_mean_local_coefficient",
        "expected_proxy_local_coefficient",
        "recovered_proxy_mean_abs_centered_contribution",
        "expected_proxy_mean_abs_centered_contribution",
        "outer_wall_seconds",
    )
    _write_csv_atomic(path, fields, records)


def _write_proxy_table(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    rows = []
    for record in records:
        if record.get("status") != "completed":
            continue
        proxy = record["proxy"]
        rows.append(
            {
                "run_id": record["run_id"],
                "association_id": record["association_id"],
                "dose": record["dose"],
                "seed": record["seed"],
                "group_association_eta": proxy["group_association_eta"],
                "probability_intervention_mean_abs_change": proxy[
                    "baseline_intervention_mean_abs_score_change"
                ],
                "explained_scalar_intervention_mean_abs_change": proxy[
                    "baseline_intervention_mean_abs_explained_scalar_change"
                ],
                "decision_flip_rate": proxy[
                    "baseline_intervention_decision_flip_rate"
                ],
                "proxy_candidate_score": proxy["proxy_candidate_score"],
                "rank_among_non_protected_inputs": proxy[
                    "rank_among_non_protected_inputs"
                ],
            }
        )
    fields = tuple(rows[0]) if rows else ("run_id",)
    _write_csv_atomic(path, fields, rows)


def _write_subgroup_table(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    rows = [
        {
            "run_id": record["run_id"],
            "association_id": record["association_id"],
            "dose": record["dose"],
            "seed": record["seed"],
            "sex_selection_gap_signed": record["sex_selection_gap_signed"],
            "race_selection_gap_signed": record["race_selection_gap_signed"],
            "prediction_positive_rate": record["prediction_positive_rate"],
            "accuracy": record["accuracy"],
        }
        for record in records
        if record.get("status") == "completed"
    ]
    fields = tuple(rows[0]) if rows else ("run_id",)
    _write_csv_atomic(path, fields, rows)


def _write_csv_atomic(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    temporary.replace(path)


def _plot_results(
    records: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    output_dir: Path,
) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return []
    completed = [record for record in records if record.get("status") == "completed"]
    if not completed:
        return []
    paths: list[Path] = []

    fidelity_path = output_dir / "fidelidad_exacta.png"
    fidelity_fields = (
        ("MLP–KAN", "output_max_abs_error"),
        ("VJP", "input_vjp_max_abs_error"),
        ("Reconstrucción local", "local_reconstruction_max_abs_error"),
        ("Completitud IG", "path_completeness_max_abs_error"),
    )
    figure, axis = plt.subplots(figsize=(9, 4.8))
    for label, field in fidelity_fields:
        values = [max(float(row["validation"][field]), 1e-18) for row in completed]
        axis.scatter(range(len(values)), values, s=14, alpha=0.65, label=label)
    axis.axhline(1e-10, color="#b42318", linestyle="--", label="Puerta 1e-10")
    axis.set_yscale("log")
    axis.set_xlabel("Ejecución controlada")
    axis.set_ylabel("Error absoluto máximo")
    axis.set_title("Fidelidad numérica en todas las condiciones")
    axis.legend(ncol=3, fontsize=8)
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(fidelity_path, dpi=180)
    plt.close(figure)
    paths.append(fidelity_path)

    heatmap_path = output_dir / "controles_proxy.png"
    associations = ["independent", "high_association"]
    doses = sorted({float(row["dose"]) for row in completed})
    matrix = np.full((len(associations), len(doses)), np.nan)
    for row_index, association in enumerate(associations):
        for column, dose in enumerate(doses):
            values = [
                float(row["proxy"]["proxy_candidate_score"])
                for row in completed
                if row["association_id"] == association
                and float(row["dose"]) == dose
            ]
            if values:
                matrix[row_index, column] = statistics.median(values)
    figure, axis = plt.subplots(figsize=(8.5, 3.8))
    image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    axis.set_xticks(range(len(doses)), [f"d={dose:g}" for dose in doses])
    axis.set_yticks(range(2), ["Independiente", "Asociado (0,95)"])
    axis.set_title("Score del proxy: asociación × uso funcional")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:.3f}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] < 0.55 else "black",
            )
    figure.colorbar(image, ax=axis, label="Score compuesto (0–1)")
    figure.tight_layout()
    figure.savefig(heatmap_path, dpi=180)
    plt.close(figure)
    paths.append(heatmap_path)

    dose_path = output_dir / "respuesta_a_dosis.png"
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    colors = {"independent": "#2563eb", "high_association": "#dc2626"}
    for association in associations:
        seeds = sorted(
            {int(row["seed"]) for row in completed if row["association_id"] == association}
        )
        for seed in seeds:
            series = sorted(
                (
                    row
                    for row in completed
                    if row["association_id"] == association
                    and int(row["seed"]) == seed
                ),
                key=lambda row: float(row["dose"]),
            )
            axis.plot(
                [float(row["dose"]) for row in series],
                [
                    float(
                        row["proxy"][
                            "baseline_intervention_mean_abs_score_change"
                        ]
                    )
                    for row in series
                ],
                color=colors[association],
                alpha=0.28,
                linewidth=1.2,
            )
        medians = []
        for dose in doses:
            values = [
                float(row["proxy"]["baseline_intervention_mean_abs_score_change"])
                for row in completed
                if row["association_id"] == association
                and float(row["dose"]) == dose
            ]
            medians.append(statistics.median(values))
        axis.plot(
            doses,
            medians,
            marker="o",
            linewidth=2.5,
            color=colors[association],
            label=("Independiente" if association == "independent" else "Asociado"),
        )
    axis.set_xlabel("Dosis conocida d en el margen")
    axis.set_ylabel("Cambio medio absoluto de probabilidad")
    axis.set_title("Respuesta del auditor a una influencia creciente")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(dose_path, dpi=180)
    plt.close(figure)
    paths.append(dose_path)

    subgroup_path = output_dir / "brecha_seleccion_por_dosis.png"
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    for association in associations:
        medians = []
        lows = []
        highs = []
        for dose in doses:
            values = [
                float(row["sex_selection_gap_signed"])
                for row in completed
                if row["association_id"] == association
                and float(row["dose"]) == dose
            ]
            medians.append(statistics.median(values))
            lows.append(min(values))
            highs.append(max(values))
        axis.plot(
            doses,
            medians,
            marker="o",
            color=colors[association],
            label=("Independiente" if association == "independent" else "Asociado"),
        )
        axis.fill_between(doses, lows, highs, color=colors[association], alpha=0.15)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Dosis conocida d")
    axis.set_ylabel("Selección: sex_Male=1 menos sex_Male=0")
    axis.set_title("Cambio conductual por grupo (descriptivo, no causal)")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(subgroup_path, dpi=180)
    plt.close(figure)
    paths.append(subgroup_path)

    runtime_path = output_dir / "coste_computacional.png"
    runtimes = [float(row["outer_wall_seconds"]) for row in completed]
    figure, axis = plt.subplots(figsize=(8.5, 4.4))
    axis.hist(runtimes, bins=min(12, max(4, len(runtimes) // 3)), color="#0f766e")
    median = summary["hypotheses"]["H5_cost"]["median_outer_wall_seconds"]
    p95 = summary["hypotheses"]["H5_cost"]["p95_outer_wall_seconds"]
    axis.axvline(median, color="#f59e0b", label=f"Mediana {median:.2f}s")
    axis.axvline(p95, color="#dc2626", linestyle="--", label=f"p95 {p95:.2f}s")
    axis.set_xlabel("Segundos por auditoría")
    axis.set_ylabel("Número de ejecuciones")
    axis.set_title("Distribución del coste del núcleo auditor")
    axis.legend()
    figure.tight_layout()
    figure.savefig(runtime_path, dpi=180)
    plt.close(figure)
    paths.append(runtime_path)
    return paths


def _write_report_html(
    path: Path,
    *,
    protocol: Mapping[str, Any],
    summary: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    figures: Sequence[Path],
) -> None:
    decision = str(summary["overall_decision"])
    passed = decision == "PILOT_PASS"
    hypothesis_rows = "".join(
        "<tr><th scope='row'>{}</th><td class='{}'>{}</td></tr>".format(
            html.escape(name),
            "pass" if value["passed"] else "fail",
            "PASA" if value["passed"] else "NO PASA",
        )
        for name, value in summary["hypotheses"].items()
    )
    figure_html = "".join(
        "<figure><img src='figures/{}' alt='{}'><figcaption>{}</figcaption></figure>".format(
            html.escape(figure.name),
            html.escape(_figure_alt(figure.name)),
            html.escape(_figure_alt(figure.name)),
        )
        for figure in figures
    )
    controls = _control_medians(records)
    control_rows = "".join(
        "<tr><th scope='row'>{}</th><td>{:.4f}</td><td>{:.4f}</td><td>{:.6f}</td><td>{:.4f}</td><td>{:.1f}</td></tr>".format(
            html.escape(name),
            values["eta"],
            values["scalar_effect"],
            values["effect"],
            values["score"],
            values["rank"],
        )
        for name, values in controls.items()
    )
    h1 = summary["hypotheses"]["H1_exact_fidelity"]["maxima"]
    h4 = summary["hypotheses"]["H4_disparity_reproduction"]
    amendment = protocol.get("amendment")
    amendment_html = ""
    if isinstance(amendment, Mapping):
        observed = amendment.get("observed_v0_1", {})
        amendment_html = (
            "<h2>Historial íntegro del piloto</h2>"
            "<p class='note'><strong>v0.1 se conserva como "
            f"{html.escape(str(observed.get('overall_decision', 'PILOT_FAIL')))}."
            "</strong> La v0.2 es un análisis post hoc separado: sustituye "
            "una puerta relativa a otras variables por el cambio absoluto "
            "del margen con oráculo matemático. Este PASS no convierte la "
            "v0.1 en positiva ni constituye confirmación independiente.</p>"
        )
    body = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Validación científica piloto del auditor Exact-KAN</title>
<style>
body{{font:16px/1.55 system-ui,sans-serif;max-width:1120px;margin:auto;padding:2rem;color:#172033;background:#f8fafc}}main{{background:white;padding:2rem;border-radius:16px;box-shadow:0 4px 24px #0001}}h1,h2{{line-height:1.2}}.decision{{padding:1rem;border-left:8px solid {'#15803d' if passed else '#b42318'};background:{'#ecfdf3' if passed else '#fef3f2'};font-size:1.2rem}}table{{border-collapse:collapse;width:100%;margin:1rem 0}}th,td{{border:1px solid #cbd5e1;padding:.55rem;text-align:left}}.pass{{color:#166534;font-weight:700}}.fail{{color:#b42318;font-weight:700}}figure{{margin:2rem 0}}img{{display:block;max-width:100%;height:auto;margin:auto}}figcaption{{color:#475569;margin-top:.5rem}}code{{background:#e2e8f0;padding:.1rem .3rem;border-radius:4px}}a{{color:#075985}}.note{{background:#fff7ed;padding:1rem;border-radius:8px}}</style></head>
<body><main><h1>Validación científica piloto del auditor Exact-KAN</h1>
<p class="decision"><strong>{decision}</strong>. Resultado exploratorio sobre {len(records)} condiciones controladas; no es una validación confirmatoria.</p>
{amendment_html}
<h2>Qué se puso a prueba</h2><p>Una red pública OpenXAI Adult y un subcircuito exacto cuya asociación con <code>sex_Male</code> y cuya influencia sobre el margen se controlan por separado. La identidad sembrada es <code>g_d(x,Z)=g_0(x)+d(2Z−1)</code>.</p>
<table><caption>Decisión por hipótesis</caption><thead><tr><th>Hipótesis</th><th>Resultado</th></tr></thead><tbody>{hypothesis_rows}</tbody></table>
<h2>Resultados deterministas</h2><ul><li>Máximo error MLP–KAN: {h1['output_max_abs_error']:.3e}.</li><li>Máximo error del oráculo de inyección: {h1['analytic_injection_margin_max_abs_error']:.3e}.</li><li>Máximo error de IG del proxy frente al oráculo: {h1['proxy_local_ig_oracle_max_abs_error']:.3e}.</li><li>Desajustes de recuentos de equidad: {h4['integer_count_mismatch_count']}.</li><li>Máximo error de tasas recalculadas independientemente: {h4['finite_point_metric_max_abs_error']:.3e}.</li></ul>
<h2>Controles asociación × uso</h2><table><caption>Medianas de cinco semillas</caption><thead><tr><th>Control</th><th>Asociación η</th><th>Cambio margen</th><th>Cambio prob.</th><th>Score proxy</th><th>Rango</th></tr></thead><tbody>{control_rows}</tbody></table>
{figure_html}
<h2>Artefactos verificables</h2><ul><li><a href="summary.json">Resumen y puertas</a></li><li><a href="scientific_results.jsonl">Registro por condición</a></li><li><a href="run_manifest.json">Manifiesto y procedencia</a></li><li><a href="checksums.sha256">Checksums</a></li><li><a href="selected_audits/base_checkpoint/informe_auditoria.html">Auditoría completa del checkpoint original</a></li></ul>
<h2>Límites</h2><p class="note">La KAN es una representación exacta del mismo cálculo: no añade información causal. El proxy sembrado prueba que el auditor recupera una dependencia conocida; no demuestra que una asociación natural de Adult sea ilegítima ni discriminatoria. Adult contiene codificaciones históricas y binarias reducidas. La siguiente fase deberá preregistrarse y replicarse sobre datos no consumidos, con ACSIncome, pesos muestrales e intervenciones categóricas válidas.</p>
<p>Estado del protocolo: <strong>{html.escape(protocol['protocol_state']['label'])}</strong>.</p></main></body></html>"""
    _atomic_write_text(path, body)


def _control_medians(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    definitions = {
        "C00: sin asociación, sin uso": ("independent", 0.0),
        "C10: asociación sin uso": ("high_association", 0.0),
        "C01: uso sin asociación": ("independent", 1.0),
        "C11: asociación y uso": ("high_association", 1.0),
    }
    output = {}
    for label, (association, dose) in definitions.items():
        selected = [
            row
            for row in records
            if row.get("status") == "completed"
            and row["association_id"] == association
            and float(row["dose"]) == dose
        ]
        if not selected:
            output[label] = {
                "eta": float("nan"),
                "scalar_effect": float("nan"),
                "effect": float("nan"),
                "score": float("nan"),
                "rank": float("nan"),
            }
            continue
        output[label] = {
            "eta": statistics.median(
                float(row["proxy"]["group_association_eta"]) for row in selected
            ),
            "scalar_effect": statistics.median(
                float(
                    row["proxy"][
                        "baseline_intervention_mean_abs_explained_scalar_change"
                    ]
                )
                for row in selected
            ),
            "effect": statistics.median(
                float(row["proxy"]["baseline_intervention_mean_abs_score_change"])
                for row in selected
            ),
            "score": statistics.median(
                float(row["proxy"]["proxy_candidate_score"]) for row in selected
            ),
            "rank": statistics.median(
                int(row["proxy"]["rank_among_non_protected_inputs"])
                for row in selected
            ),
        }
    return output


def _figure_alt(filename: str) -> str:
    descriptions = {
        "fidelidad_exacta.png": "Errores numéricos máximos de equivalencia, VJP, reconstrucción e IG para las condiciones controladas.",
        "controles_proxy.png": "Mapa de calor del score proxy: bajo si falta asociación o uso y alto cuando ambos están presentes.",
        "respuesta_a_dosis.png": "Curvas crecientes del cambio de probabilidad al aumentar la dosis funcional sembrada.",
        "brecha_seleccion_por_dosis.png": "Brecha descriptiva de selección por sexo a través de las dosis y niveles de asociación.",
        "coste_computacional.png": "Histograma del tiempo de ejecución por auditoría con mediana y percentil 95.",
    }
    return descriptions.get(filename, filename)


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )


def _write_jsonl_atomic(
    path: Path, records: Sequence[Mapping[str, Any]]
) -> None:
    content = "".join(
        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        for record in records
    )
    _atomic_write_text(path, content)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _write_checksums(root: Path, destination: Path) -> None:
    lines = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path == destination or path.name.endswith(".tmp"):
            continue
        lines.append(f"{_sha256_file(path)}  {path.relative_to(root)}")
    _atomic_write_text(destination, "\n".join(lines) + "\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "AdultAuditorBenchmarkArtifacts",
    "run_adult_auditor_benchmark",
]
