"""Privacy-preserving public release builder for the ACSIncome study.

The builder consumes only a small allowlist of aggregate artifacts produced by
``acs_confirmatory``.  It never opens checkpoints, NPZ files, release tokens,
or row-level arrays.  Every output path is fixed in advance, subgroup values
are suppressed again at publication time, and the completed tree is audited
before a public checksum manifest is written.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import math
import os
import re
import stat
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

import numpy as np


PathLike = Union[str, os.PathLike[str]]

_INPUT_ALLOWLIST = (
    "SHA256SUMS",
    "summary.json",
    "gate_results.json",
    "practical_gates.json",
    "timing_report.json",
    "frozen_protocol.json",
    "source_manifest.json",
    "environment_manifest.json",
    "deviation_log.ndjson",
    "records/MANIFEST.json",
    "records/base.jsonl",
    "records/controlled.jsonl",
    "records/fairness_reproduction.jsonl",
)
_CONFIRMATORY_SEAL_INPUTS = (
    "acs_initial_seal_manifest.json",
    "acs_initial_zenodo_evidence.json",
    "acs_initial_zenodo_record.json",
    "acs_preunlock_seal_manifest.json",
    "preunlock_evidence/acs_preunlock_zenodo_evidence.json",
    "preunlock_evidence/acs_preunlock_zenodo_record.json",
    "test_release_token.json",
)
_TABLE_NAMES = (
    "hypotheses",
    "gate_evidence",
    "controlled_metrics",
    "natural_predictive_metrics",
    "natural_subgroup_metrics",
    "fidelity_metrics",
    "runtime_metrics",
    "practical_evidence",
    "explanation_summaries",
    "proxy_ranking",
)
_FIGURE_NAMES = (
    "hypotheses",
    "proxy_dose",
    "natural_performance",
    "runtime",
)
_PUBLIC_ALLOWLIST = frozenset(
    {
        "index.html",
        "release_summary.json",
        "release_manifest.json",
        "gate_details.json",
        "provenance.json",
        "deviation_summary.json",
        "PUBLIC_SHA256SUMS",
        *(f"tables/{name}.csv" for name in _TABLE_NAMES),
        *(f"tables/{name}.parquet" for name in _TABLE_NAMES),
        *(f"figures/{name}.png" for name in _FIGURE_NAMES),
        *(f"figures/{name}_source.csv" for name in _FIGURE_NAMES),
    }
)
_FORBIDDEN_KEYS = frozenset(
    {
        "serialno",
        "sporder",
        "person_key",
        "household_key",
        "person_tokens",
        "household_tokens",
        "inputs_raw",
        "targets",
        "predictions",
        "explanations",
        "assignment_sha256",
        "table_a_by_z",
        "oracle_table_a_by_z",
        "release_token_sha256",
        "checkpoint",
        "checkpoint_path",
    }
)
_FORBIDDEN_FILENAMES = re.compile(
    r"(?:checkpoint|token|\.npz$|\.pt$|records?$)", re.IGNORECASE
)
_METRIC_COLUMNS = (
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
_REGISTERED_GROUPS = {
    "SEX": {(1,), (2,)},
    "RAC1P": {(value,) for value in range(1, 10)},
    "SEX_x_RAC1P": {
        (sex, race) for sex in (1, 2) for race in range(1, 10)
    },
}
_SPLIT_LABELS_ES = {
    "CA_test": "California (prueba)",
    "TX": "Texas",
    "IN": "Indiana",
    "NY": "Nueva York",
}
_TIER_LABELS_ES = {
    "lightweight": "Auditoría ligera",
    "full_audit_sentinel": "Auditoría completa (centinela)",
}
_CSV_NUMERIC_LITERAL = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z"
)
_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "hypotheses": (
        "hypothesis",
        "passed",
        "scope_es",
        "required_value",
    ),
    "gate_evidence": (
        "hypothesis",
        "evidence",
        "statistic",
        "value",
        "threshold",
        "operator",
        "records_complete",
        "passed",
    ),
    "controlled_metrics": (
        "q",
        "d",
        "metric",
        "mean",
        "ci95_low",
        "ci95_high",
        "oracle",
        "absolute_error_threshold",
        "repetitions_complete",
        "repetitions_expected",
    ),
    "natural_predictive_metrics": (
        "split",
        "metric",
        "mean",
        "ci95_low",
        "ci95_high",
        "repetitions_complete",
        "repetitions_expected",
        "observational_only",
    ),
    "natural_subgroup_metrics": (
        "split",
        "axis",
        "group",
        "n",
        "repetitions_complete",
        "repetitions_expected",
        "suppressed",
        "suppression_reason",
        "weight_sum",
        *_METRIC_COLUMNS,
    ),
    "fidelity_metrics": (
        "scope",
        "split",
        "metric",
        "maximum_observed",
        "threshold",
        "records_complete",
        "minimum_rows_covered",
    ),
    "runtime_metrics": (
        "tier",
        "count",
        "median_seconds",
        "p95_seconds",
        "median_threshold_seconds",
        "p95_threshold_seconds",
        "passed",
    ),
    "practical_evidence": (
        "metric",
        "value",
        "threshold",
        "unit",
        "operator",
        "passed",
    ),
    "explanation_summaries": (
        "scope",
        "split",
        "q",
        "d",
        "level",
        "name",
        "metric",
        "mean",
        "median",
        "ci95_low",
        "ci95_high",
        "records_complete",
    ),
    "proxy_ranking": (
        "protected_attribute",
        "feature",
        "mean_rank",
        "median_rank",
        "top3_fraction",
        "mean_unweighted_association_times_weighted_use_score",
        "mean_group_association",
        "score_method",
        "forced_evaluation",
        "repetitions_complete",
    ),
}
_FIGURE_SOURCE_TABLE = {
    "hypotheses": "hypotheses",
    "proxy_dose": "controlled_metrics",
    "natural_performance": "natural_predictive_metrics",
    "runtime": "runtime_metrics",
}
_INVALIDATION_TABLE_COLUMNS = {
    "base_expected_grid": (
        "repetition",
        "training_seed",
        "split",
        "status",
        "cross_entropy",
        "roc_auc",
        "brier",
        "accuracy",
        "selection_rate",
    ),
    "controlled_expected_grid": (
        "repetition",
        "training_seed",
        "proxy_seed",
        "q",
        "d",
        "status",
        "auditor_abs_phi",
        "auditor_valid_binary_toggle",
        "unweighted_association_times_weighted_use_score",
    ),
}
_INVALIDATION_PUBLIC_ALLOWLIST = frozenset(
    {
        "index.html",
        "release_summary.json",
        "protocol_invalidation.json",
        "provenance.json",
        "release_manifest.json",
        "tables/base_expected_grid.csv",
        "tables/base_expected_grid.parquet",
        "tables/controlled_expected_grid.csv",
        "tables/controlled_expected_grid.parquet",
        "PUBLIC_SHA256SUMS",
    }
)


class ReleaseValidationError(RuntimeError):
    """Raised when a private run or proposed public package is unsafe."""


@dataclass(frozen=True)
class PublicReleaseResult:
    """Paths and status of one aggregate public package."""

    output_dir: Path
    artifact_count: int
    release_artifacts_complete: bool
    pending_artifacts: tuple[str, ...]
    public_sha256s: Path


def build_public_release(
    private_run_dir: PathLike,
    output_dir: PathLike,
) -> PublicReleaseResult:
    """Build and validate an allowlisted aggregate release without raw data."""

    source = Path(private_run_dir).resolve()
    destination = Path(output_dir).resolve()
    _validate_directory_relationship(source, destination)
    inputs = {
        name: _require_regular_file(source / name, label=f"private input {name}")
        for name in _INPUT_ALLOWLIST
    }
    # Decide which immutable provenance set is required from the protocol
    # state, not from the mutable run summary.  All bytes are checksum-verified
    # immediately below before they are trusted for any scientific output.
    preliminary_protocol = _read_json(inputs["frozen_protocol.json"])
    protocol_state = preliminary_protocol.get("protocol_state")
    confirmatory = (
        isinstance(protocol_state, Mapping)
        and protocol_state.get("confirmatory") is True
    )
    if confirmatory:
        inputs.update(
            {
                name: _require_regular_file(
                    source / name, label=f"private seal input {name}"
                )
                for name in _CONFIRMATORY_SEAL_INPUTS
            }
        )
    _verify_private_checksums(source, inputs)
    summary = _read_json(inputs["summary.json"])
    gates = _read_json(inputs["gate_results.json"])
    practical = _read_json(inputs["practical_gates.json"])
    timing = _read_json(inputs["timing_report.json"])
    protocol = _read_json(inputs["frozen_protocol.json"])
    source_manifest = _read_json(inputs["source_manifest.json"])
    environment_manifest = _read_json(inputs["environment_manifest.json"])
    records_manifest = _read_json(inputs["records/MANIFEST.json"])
    if records_manifest.get("classification") != (
        "PRIVATE_INTERNAL_NOT_FOR_PUBLICATION"
    ):
        raise ReleaseValidationError(
            "private records must be explicitly marked not for publication"
        )
    base = _read_jsonl(inputs["records/base.jsonl"])
    controlled = _read_jsonl(inputs["records/controlled.jsonl"])
    fairness = _read_jsonl(inputs["records/fairness_reproduction.jsonl"])
    deviations = _read_jsonl(inputs["deviation_log.ndjson"])
    _validate_private_run(
        summary,
        gates,
        practical,
        protocol,
        base,
        controlled,
        protocol_sha256=_sha256_file(inputs["frozen_protocol.json"]),
    )
    if bool(summary.get("synthetic_smoke")) == confirmatory:
        raise ReleaseValidationError(
            "run mode disagrees with the frozen protocol state"
        )
    _validate_provenance_inputs(source_manifest, environment_manifest)

    minimum_group_n = int(protocol["artifacts"]["aggregate_release_minimum_cell_n"])
    if minimum_group_n != 100:
        raise ReleaseValidationError(
            "the public builder implements the frozen minimum subgroup n=100"
        )
    _prepare_empty_destination(destination)
    (destination / "tables").mkdir(mode=0o755)
    (destination / "figures").mkdir(mode=0o755)

    hypothesis_rows = _hypothesis_rows(gates)
    gate_evidence_rows = _gate_evidence_rows(
        base, controlled, fairness, gates, protocol
    )
    controlled_rows = _controlled_metric_rows(controlled, protocol)
    expected_splits = _registered_splits(summary, protocol)
    predictive_rows = _predictive_metric_rows(base, expected_splits)
    subgroup_rows = _subgroup_metric_rows(
        base,
        minimum_group_n,
        expected_splits=expected_splits,
        repetitions_expected=len(protocol["model_training"]["training_seeds"]),
    )
    fidelity_rows = _fidelity_metric_rows(base, controlled, protocol)
    runtime_rows = _runtime_metric_rows(practical, timing, protocol)
    practical_rows = _practical_evidence_rows(practical, timing, protocol)
    explanation_rows = _explanation_summary_rows(base, controlled)
    proxy_ranking_rows = _proxy_ranking_rows(controlled)
    tables = {
        "hypotheses": hypothesis_rows,
        "gate_evidence": gate_evidence_rows,
        "controlled_metrics": controlled_rows,
        "natural_predictive_metrics": predictive_rows,
        "natural_subgroup_metrics": subgroup_rows,
        "fidelity_metrics": fidelity_rows,
        "runtime_metrics": runtime_rows,
        "practical_evidence": practical_rows,
        "explanation_summaries": explanation_rows,
        "proxy_ranking": proxy_ranking_rows,
    }
    for name in _TABLE_NAMES:
        _write_csv(
            destination / "tables" / f"{name}.csv",
            tables[name],
            _TABLE_COLUMNS[name],
        )
        _write_parquet(
            destination / "tables" / f"{name}.parquet",
            tables[name],
            _TABLE_COLUMNS[name],
        )

    figure_sources = {
        "hypotheses": hypothesis_rows,
        "proxy_dose": [
            row
            for row in controlled_rows
            if row["metric"]
            == "unweighted_association_times_weighted_use_score"
        ],
        "natural_performance": [
            row
            for row in predictive_rows
            if row["metric"] == "weighted_accuracy"
        ],
        "runtime": runtime_rows,
    }
    for name in _FIGURE_NAMES:
        _write_csv(
            destination / "figures" / f"{name}_source.csv",
            figure_sources[name],
            _TABLE_COLUMNS[_FIGURE_SOURCE_TABLE[name]],
        )
    _plot_hypotheses(destination / "figures" / "hypotheses.png", hypothesis_rows)
    _plot_proxy_dose(destination / "figures" / "proxy_dose.png", figure_sources["proxy_dose"])
    _plot_natural_performance(
        destination / "figures" / "natural_performance.png",
        figure_sources["natural_performance"],
    )
    _plot_runtime(destination / "figures" / "runtime.png", runtime_rows)

    release_summary = {
        "schema_version": "1.0",
        "package_kind": "aggregate_public_release_without_pdf",
        "synthetic_smoke": bool(summary.get("synthetic_smoke")),
        "scientific_decision": str(gates["decision"]),
        "practical_decision": str(practical["decision"]),
        "hypotheses": {
            name: bool(gates["hypotheses"][name])
            for name in ("H1", "H2", "H3", "H4")
        },
        "protocol_raw_sha256": str(summary["protocol_raw_sha256"]),
        "release_artifacts_complete": False,
        "release_artifacts_pending": ["PDF report"],
        "completed_components": [
            "CSV tables",
            "Parquet tables",
            "PNG figures",
            "machine-readable figure sources",
            "accessible Spanish HTML report",
            "public checksums",
            "detailed H1-H4 gate evidence",
            "aggregate explanation and proxy-rank evidence",
            "runtime and memory evidence",
            "source and environment provenance",
            "aggregate deviation summary",
        ],
        "minimum_public_subgroup_n": minimum_group_n,
    }
    _write_json(destination / "release_summary.json", release_summary)
    _write_json(
        destination / "gate_details.json",
        _public_gate_details(gates),
    )
    _write_json(
        destination / "provenance.json",
        _public_provenance(
            source_manifest,
            environment_manifest,
            inputs,
            protocol=protocol,
            synthetic_smoke=bool(summary.get("synthetic_smoke")),
        ),
    )
    _write_json(
        destination / "deviation_summary.json",
        _deviation_summary(deviations),
    )
    _write_html(
        destination / "index.html",
        summary=release_summary,
        protocol=protocol,
        gates=gates,
        practical=practical,
        predictive_rows=predictive_rows,
        subgroup_rows=subgroup_rows,
    )
    release_manifest = {
        "schema_version": "1.0",
        "package_kind": "strict_allowlist_aggregate_release",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "allowed_relative_paths": sorted(_PUBLIC_ALLOWLIST),
        "registered_splits": list(expected_splits),
        "registered_association_levels_q": [
            float(value)
            for value in protocol["controlled_proxy_oracle"][
                "association_levels_q"
            ]
        ],
        "registered_use_levels_d": [
            float(value)
            for value in protocol["controlled_proxy_oracle"][
                "use_levels_margin_toggle_d"
            ]
        ],
        "privacy_review": {
            "only_aggregate_outputs": True,
            "minimum_subgroup_n": minimum_group_n,
            "subgroup_values_suppressed_below_minimum": True,
            "marginal_subgroup_values_suppressed_for_hierarchical_control": True,
            "public_package_contains_model_files": False,
            "public_package_contains_row_level_files": False,
        },
        "release_artifacts_complete": False,
        "release_artifacts_pending": ["PDF report"],
    }
    _write_json(destination / "release_manifest.json", release_manifest)
    _validate_public_tree(destination, require_checksums=False)
    _write_public_sha256s(destination)
    validate_public_release(destination)
    return PublicReleaseResult(
        output_dir=destination,
        artifact_count=len(_PUBLIC_ALLOWLIST),
        release_artifacts_complete=False,
        pending_artifacts=("PDF report",),
        public_sha256s=destination / "PUBLIC_SHA256SUMS",
    )


def build_public_invalidation_release(
    private_run_dir: PathLike,
    output_dir: PathLike,
) -> PublicReleaseResult:
    """Publish a closed-code protocol failure with an explicit access state."""

    source = Path(private_run_dir).resolve()
    destination = Path(output_dir).resolve()
    _validate_directory_relationship(source, destination)
    invalidation_name = (
        "protocol_invalidation.json"
        if (source / "protocol_invalidation.json").is_file()
        else "protocol_terminal_failure.json"
    )
    required_names = ("SHA256SUMS", invalidation_name, "frozen_protocol.json")
    inputs = {
        name: _require_regular_file(source / name, label=f"private input {name}")
        for name in required_names
    }
    optional_names = (
        "source_manifest.json",
        "environment_manifest.json",
        "checkpoint_manifest.json",
        "acs_initial_seal_manifest.json",
        "acs_initial_zenodo_evidence.json",
        "acs_initial_zenodo_record.json",
        "acs_preunlock_seal_manifest.json",
        "preunlock_evidence/acs_preunlock_zenodo_evidence.json",
        "preunlock_evidence/acs_preunlock_zenodo_record.json",
        "test_release_token.json",
    )
    for name in optional_names:
        candidate = source / name
        if candidate.exists():
            inputs[name] = _require_regular_file(
                candidate, label=f"optional invalidation input {name}"
            )
    _verify_private_checksums(source, inputs)
    invalidation = _read_json(inputs[invalidation_name])
    protocol = _read_json(inputs["frozen_protocol.json"])
    _validate_invalidation_record(invalidation, protocol, inputs)
    if (
        invalidation["held_out_evaluation_opened"] is True
        and "test_release_token.json" not in inputs
    ):
        raise ReleaseValidationError(
            "post-unlock terminal release lacks its evaluation release receipt"
        )

    design = invalidation["registered_design"]
    training_seeds = tuple(int(value) for value in design["training_seeds"])
    proxy_seeds = tuple(int(value) for value in design["proxy_seeds"])
    splits = tuple(str(value) for value in design["splits"])
    q_values = tuple(float(value) for value in design["association_levels_q"])
    d_values = tuple(float(value) for value in design["use_levels_margin_toggle_d"])
    completed_base = {
        (int(item["repetition"]), int(item["seed"]), str(item["split"]))
        for item in invalidation["completed_base_identities"]
    }
    completed_controlled = {
        (
            int(item["repetition"]),
            int(item["training_seed"]),
            int(item["proxy_seed"]),
            float(item["q"]),
            float(item["d"]),
        )
        for item in invalidation["completed_controlled_identities"]
    }
    base_rows = [
        {
            "repetition": repetition,
            "training_seed": seed,
            "split": split,
            "status": (
                "COMPLETED_BEFORE_TERMINAL_FAILURE"
                if (repetition, seed, split) in completed_base
                else "FAILED_OR_NOT_EVALUATED_PROTOCOL_INVALIDATED"
            ),
            "cross_entropy": None,
            "roc_auc": None,
            "brier": None,
            "accuracy": None,
            "selection_rate": None,
        }
        for repetition, seed in enumerate(training_seeds)
        for split in splits
    ]
    controlled_rows = [
        {
            "repetition": repetition,
            "training_seed": training_seed,
            "proxy_seed": proxy_seed,
            "q": q,
            "d": d,
            "status": (
                "COMPLETED_BEFORE_TERMINAL_FAILURE"
                if (repetition, training_seed, proxy_seed, q, d)
                in completed_controlled
                else "FAILED_OR_NOT_EVALUATED_PROTOCOL_INVALIDATED"
            ),
            "auditor_abs_phi": None,
            "auditor_valid_binary_toggle": None,
            "unweighted_association_times_weighted_use_score": None,
        }
        for repetition, (training_seed, proxy_seed) in enumerate(
            zip(training_seeds, proxy_seeds)
        )
        for q in q_values
        for d in d_values
    ]

    _prepare_empty_destination(destination)
    (destination / "tables").mkdir(mode=0o755)
    for name, rows in (
        ("base_expected_grid", base_rows),
        ("controlled_expected_grid", controlled_rows),
    ):
        columns = _INVALIDATION_TABLE_COLUMNS[name]
        _write_csv(destination / "tables" / f"{name}.csv", rows, columns)
        _write_parquet(destination / "tables" / f"{name}.parquet", rows, columns)

    public_invalidation = {
        key: invalidation[key]
        for key in (
            "schema_version",
            "kind",
            "decision",
            "stage",
            "reason_code",
            "created_utc",
            "synthetic_smoke",
            "protocol_raw_sha256",
            "held_out_evaluation_opened",
            "public_diagnostic_contains_free_text",
            "failed_training_seeds",
            "completed_base_identities",
            "completed_controlled_identities",
            "failure_counts",
            "observed_before_terminal_failure",
            "registered_design",
        )
    }
    _write_json(destination / "protocol_invalidation.json", public_invalidation)
    _write_json(
        destination / "release_summary.json",
        {
            "schema_version": "1.0",
            "package_kind": "aggregate_protocol_invalidation_release",
            "decision": "PROTOCOL_INVALIDATED",
            "stage": invalidation["stage"],
            "reason_code": invalidation["reason_code"],
            "held_out_evaluation_opened": bool(
                invalidation["held_out_evaluation_opened"]
            ),
            "scientific_hypotheses_evaluated": False,
            "expected_base_rows_materialized": len(base_rows),
            "expected_controlled_rows_materialized": len(controlled_rows),
            "release_artifacts_complete": True,
            "release_artifacts_pending": [],
        },
    )
    _write_json(
        destination / "provenance.json",
        _invalidation_provenance(inputs, protocol, invalidation),
    )
    _write_json(
        destination / "release_manifest.json",
        {
            "schema_version": "1.0",
            "package_kind": "strict_allowlist_invalidation_release",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "allowed_relative_paths": sorted(_INVALIDATION_PUBLIC_ALLOWLIST),
            "registered_splits": list(splits),
            "registered_association_levels_q": list(q_values),
            "registered_use_levels_d": list(d_values),
            "expected_base_identities": len(base_rows),
            "expected_controlled_identities": len(controlled_rows),
            "all_scientific_metrics_are_na": True,
        },
    )
    _write_invalidation_html(destination / "index.html", invalidation)
    _validate_invalidation_public_tree(destination, require_checksums=False)
    _write_public_sha256s(destination)
    validate_public_invalidation_release(destination)
    return PublicReleaseResult(
        output_dir=destination,
        artifact_count=len(_INVALIDATION_PUBLIC_ALLOWLIST),
        release_artifacts_complete=True,
        pending_artifacts=(),
        public_sha256s=destination / "PUBLIC_SHA256SUMS",
    )


def validate_public_invalidation_release(output_dir: PathLike) -> None:
    """Validate the fixed, NA-only package for a pre-evaluation failure."""

    root = Path(output_dir).resolve()
    _validate_invalidation_public_tree(root, require_checksums=True)
    summary = _read_json(root / "release_summary.json")
    invalidation = _read_json(root / "protocol_invalidation.json")
    provenance = _read_json(root / "provenance.json")
    manifest = _read_json(root / "release_manifest.json")
    for payload in (summary, invalidation, provenance, manifest):
        _reject_forbidden_keys(payload)
    if set(summary) != {
        "schema_version",
        "package_kind",
        "decision",
        "stage",
        "reason_code",
        "held_out_evaluation_opened",
        "scientific_hypotheses_evaluated",
        "expected_base_rows_materialized",
        "expected_controlled_rows_materialized",
        "release_artifacts_complete",
        "release_artifacts_pending",
    } or (
        summary.get("decision") != "PROTOCOL_INVALIDATED"
        or summary.get("package_kind")
        != "aggregate_protocol_invalidation_release"
        or summary.get("held_out_evaluation_opened")
        is not bool(invalidation.get("held_out_evaluation_opened"))
        or summary.get("scientific_hypotheses_evaluated") is not False
        or summary.get("release_artifacts_complete") is not True
        or summary.get("release_artifacts_pending") != []
    ):
        raise ReleaseValidationError("public invalidation summary is invalid")
    _validate_public_invalidation_record(invalidation)
    if (
        summary.get("stage") != invalidation.get("stage")
        or summary.get("reason_code") != invalidation.get("reason_code")
    ):
        raise ReleaseValidationError("public invalidation records disagree")
    if set(manifest.get("allowed_relative_paths", ())) != (
        _INVALIDATION_PUBLIC_ALLOWLIST
    ) or manifest.get("all_scientific_metrics_are_na") is not True:
        raise ReleaseValidationError("public invalidation allowlist is invalid")
    design = invalidation["registered_design"]
    _validate_invalidation_table_pair(
        root,
        "base_expected_grid",
        expected_count=int(design["expected_base_records"]),
    )
    _validate_invalidation_table_pair(
        root,
        "controlled_expected_grid",
        expected_count=int(design["expected_controlled_records"]),
    )
    _validate_invalidation_grid_identities(root, invalidation)
    _validate_invalidation_provenance(provenance, invalidation)
    _validate_invalidation_html(root / "index.html")
    _scan_public_text(root)
    _verify_public_sha256s(root, allowlist=_INVALIDATION_PUBLIC_ALLOWLIST)


def validate_public_release(output_dir: PathLike) -> None:
    """Fail closed if an aggregate release violates its allowlist or privacy gates."""

    root = Path(output_dir).resolve()
    _validate_public_tree(root, require_checksums=True)
    summary = _read_json(root / "release_summary.json")
    manifest = _read_json(root / "release_manifest.json")
    _reject_forbidden_keys(summary)
    _reject_forbidden_keys(manifest)
    if summary.get("release_artifacts_complete") is not False:
        raise ReleaseValidationError("release cannot be complete before the PDF exists")
    if summary.get("release_artifacts_pending") != ["PDF report"]:
        raise ReleaseValidationError("PDF must be the only pending release artifact")
    if set(manifest.get("allowed_relative_paths", ())) != _PUBLIC_ALLOWLIST:
        raise ReleaseValidationError("release manifest allowlist differs from code")
    _validate_release_manifest_axes(manifest)
    _validate_table_pairs(root, manifest)
    _validate_subgroup_outputs(root)
    _validate_json_files(root)
    _validate_html_report(root / "index.html")
    _validate_png_files(root)
    _scan_public_text(root)
    _verify_public_sha256s(root)


def _validate_private_run(
    summary: Mapping[str, Any],
    gates: Mapping[str, Any],
    practical: Mapping[str, Any],
    protocol: Mapping[str, Any],
    base: Sequence[Mapping[str, Any]],
    controlled: Sequence[Mapping[str, Any]],
    *,
    protocol_sha256: str,
) -> None:
    if summary.get("scientific_decision") != gates.get("decision"):
        raise ReleaseValidationError("summary and scientific gates disagree")
    if summary.get("practical_decision") != practical.get("decision"):
        raise ReleaseValidationError("summary and practical gates disagree")
    hypotheses = gates.get("hypotheses")
    if not isinstance(hypotheses, Mapping) or set(hypotheses) != {
        "H1",
        "H2",
        "H3",
        "H4",
    }:
        raise ReleaseValidationError("scientific gate set is incomplete")
    if protocol.get("protocol_id") != "exactkan-auditor-acs-income-confirmatory":
        raise ReleaseValidationError("private run uses an unexpected protocol")
    if summary.get("protocol_raw_sha256") != protocol_sha256:
        raise ReleaseValidationError(
            "summary protocol hash does not bind the frozen protocol bytes"
        )
    if int(summary.get("expected_base_records", -1)) != len(base):
        raise ReleaseValidationError("base expected count differs from records")
    if int(summary.get("expected_controlled_records", -1)) != len(controlled):
        raise ReleaseValidationError("controlled expected count differs from records")
    if len(base) != int(summary.get("observed_base_records", -1)):
        raise ReleaseValidationError("base record count differs from summary")
    if len(controlled) != int(summary.get("observed_controlled_records", -1)):
        raise ReleaseValidationError("controlled record count differs from summary")
    try:
        training_seeds = tuple(
            int(value) for value in protocol["model_training"]["training_seeds"]
        )
        proxy_seeds = tuple(
            int(value)
            for value in protocol["controlled_proxy_oracle"]["proxy_seeds"]
        )
        q_values = tuple(
            float(value)
            for value in protocol["controlled_proxy_oracle"][
                "association_levels_q"
            ]
        )
        d_values = tuple(
            float(value)
            for value in protocol["controlled_proxy_oracle"][
                "use_levels_margin_toggle_d"
            ]
        )
        expected_splits = (
            tuple(
                str(value)
                for value in protocol["smoke_test"][
                    "expected_evaluation_splits"
                ]
            )
            if summary.get("synthetic_smoke") is True
            else ("CA_test", "TX", "IN", "NY")
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ReleaseValidationError(
            "protocol lacks a valid registered release grid"
        ) from error
    if not training_seeds or len(training_seeds) != len(proxy_seeds):
        raise ReleaseValidationError("training/proxy seed pairing is invalid")
    if not expected_splits or not q_values or not d_values:
        raise ReleaseValidationError("registered release axes cannot be empty")
    if not all(math.isfinite(value) for value in (*q_values, *d_values)):
        raise ReleaseValidationError("registered release axes must be finite")

    expected_base = {
        ("base", repetition, seed, split)
        for repetition, seed in enumerate(training_seeds)
        for split in expected_splits
    }
    try:
        observed_base = [
            (
                str(record["kind"]),
                int(record["repetition"]),
                int(record["seed"]),
                str(record["split"]),
            )
            for record in base
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise ReleaseValidationError("base record identity is malformed") from error
    if len(observed_base) != len(expected_base) or set(observed_base) != expected_base:
        raise ReleaseValidationError(
            "base records do not match the exact registered identities"
        )

    expected_controlled = {
        ("controlled", repetition, training_seed, proxy_seed, q, d)
        for repetition, (training_seed, proxy_seed) in enumerate(
            zip(training_seeds, proxy_seeds)
        )
        for q in q_values
        for d in d_values
    }
    try:
        observed_controlled = [
            (
                str(record["kind"]),
                int(record["repetition"]),
                int(record["training_seed"]),
                int(record["proxy_seed"]),
                float(record["q"]),
                float(record["d"]),
            )
            for record in controlled
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise ReleaseValidationError(
            "controlled record identity is malformed"
        ) from error
    if (
        len(observed_controlled) != len(expected_controlled)
        or set(observed_controlled) != expected_controlled
    ):
        raise ReleaseValidationError(
            "controlled records do not match the exact registered identities"
        )
    if any(
        record.get("status") != "complete" for record in (*base, *controlled)
    ) and all(bool(value) for value in gates["hypotheses"].values()):
        raise ReleaseValidationError(
            "a failed registered cell cannot accompany an all-PASS decision"
        )


def _registered_splits(
    summary: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> tuple[str, ...]:
    if summary.get("synthetic_smoke") is True:
        splits = tuple(
            str(value)
            for value in protocol.get("smoke_test", {}).get(
                "expected_evaluation_splits", ()
            )
        )
    else:
        splits = ("CA_test", "TX", "IN", "NY")
    if not splits or len(set(splits)) != len(splits):
        raise ReleaseValidationError("registered split list is invalid")
    return splits


def _validate_provenance_inputs(
    source: Mapping[str, Any],
    environment: Mapping[str, Any],
) -> None:
    _reject_forbidden_keys(source)
    _reject_forbidden_keys(environment)
    source_kind = source.get("kind")
    if source_kind == "synthetic":
        if set(source) != {
            "schema_version",
            "kind",
            "network_access",
            "contains_acs_rows",
            "generator",
        }:
            raise ReleaseValidationError("synthetic source provenance schema is invalid")
        if source.get("network_access") is not False or source.get(
            "contains_acs_rows"
        ) is not False:
            raise ReleaseValidationError("synthetic source provenance is inconsistent")
    elif source_kind == "exactkan_acs_canonical_ingestion_manifest":
        required = {
            "schema_version",
            "kind",
            "protocol_sha256",
            "category_dictionary_sha256",
            "category_dictionary_source",
            "category_codes_sha256",
            "split_test_vectors",
            "sources",
            "artifacts",
            "state_receipts",
            "artifact_set_sha256",
        }
        if set(source) != required:
            raise ReleaseValidationError("ACS source provenance schema is invalid")
        if not isinstance(source.get("sources"), list) or {
            item.get("state") for item in source["sources"]
        } != {"CA", "TX", "IN", "NY"}:
            raise ReleaseValidationError("ACS source provenance state set is invalid")
        dictionary_source = source.get("category_dictionary_source")
        if not isinstance(dictionary_source, Mapping) or set(dictionary_source) != {
            "filename",
            "sha256",
            "size",
            "registered_url_sha256",
            "last_modified",
        }:
            raise ReleaseValidationError(
                "ACS category-dictionary provenance schema is invalid"
            )
    else:
        raise ReleaseValidationError("source provenance kind is not registered")

    if environment.get("kind") == "synthetic_smoke_environment":
        if set(environment) != {
            "kind",
            "network_access",
            "numpy",
            "platform",
            "python",
            "torch",
        }:
            raise ReleaseValidationError("synthetic environment schema is invalid")
    else:
        if set(environment) != {
            "schema_version",
            "artifact",
            "captured_utc_date",
            "registered_machine",
            "runtime",
            "dependency_lock",
            "packages",
            "torch_runtime",
            "determinism",
            "data_boundary",
        }:
            raise ReleaseValidationError("confirmatory environment schema is invalid")


def _public_gate_details(gates: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "decision": str(gates["decision"]),
        "all_primary_hypotheses_required": bool(
            gates["all_primary_hypotheses_required"]
        ),
        "hypotheses": {
            name: bool(gates["hypotheses"][name])
            for name in ("H1", "H2", "H3", "H4")
        },
        "coverage": dict(gates["coverage"]),
        "H2_rank_successes": int(gates["H2_rank_successes"]),
        "H3_successes_by_q": {
            str(key): int(value)
            for key, value in gates["H3_successes_by_q"].items()
        },
        "required_empirical_successes": int(
            gates["required_empirical_successes"]
        ),
        "repetitions": [
            {
                "repetition": int(item["repetition"]),
                "grid_complete": bool(item["grid_complete"]),
                "H2_exact": bool(item["H2_exact"]),
                "rank_top3": bool(item["rank_top3"]),
                "H3": {
                    str(q): {
                        "success": bool(details["success"]),
                        "spearman": _finite_float_or_none(details["spearman"]),
                    }
                    for q, details in item["H3"].items()
                },
            }
            for item in gates["repetitions"]
        ],
    }


def _public_provenance(
    source: Mapping[str, Any],
    environment: Mapping[str, Any],
    inputs: Mapping[str, Path],
    *,
    protocol: Mapping[str, Any],
    synthetic_smoke: bool,
) -> dict[str, Any]:
    if source.get("kind") == "synthetic":
        public_source: dict[str, Any] = dict(source)
    else:
        public_source = {
            "schema_version": source["schema_version"],
            "kind": source["kind"],
            "protocol_sha256": source["protocol_sha256"],
            "category_dictionary_sha256": source[
                "category_dictionary_sha256"
            ],
            "category_dictionary_source": {
                "filename": source["category_dictionary_source"]["filename"],
                "sha256": source["category_dictionary_source"]["sha256"],
                "size": int(source["category_dictionary_source"]["size"]),
                "registered_url_sha256": source["category_dictionary_source"][
                    "registered_url_sha256"
                ],
                "last_modified": source["category_dictionary_source"].get(
                    "last_modified"
                ),
            },
            "category_codes_sha256": source["category_codes_sha256"],
            "split_test_vectors": dict(source["split_test_vectors"]),
            "artifact_set_sha256": source["artifact_set_sha256"],
            "sources": [
                {
                    "state": item["state"],
                    "archive_sha256": item["archive_sha256"],
                    "archive_size": int(item["archive_size"]),
                    "registered_url_sha256": item["registered_url_sha256"],
                    "registered_member": item["registered_member"],
                }
                for item in source["sources"]
            ],
        }
    logical_hashes = {
        "protocol": _sha256_file(inputs["frozen_protocol.json"]),
        "source_provenance": _sha256_file(inputs["source_manifest.json"]),
        "environment": _sha256_file(inputs["environment_manifest.json"]),
        "scientific_summary": _sha256_file(inputs["summary.json"]),
        "scientific_gates": _sha256_file(inputs["gate_results.json"]),
        "practical_gates": _sha256_file(inputs["practical_gates.json"]),
        "timing": _sha256_file(inputs["timing_report.json"]),
        "base_aggregate_evidence": _sha256_file(inputs["records/base.jsonl"]),
        "controlled_aggregate_evidence": _sha256_file(
            inputs["records/controlled.jsonl"]
        ),
        "fairness_reproduction_evidence": _sha256_file(
            inputs["records/fairness_reproduction.jsonl"]
        ),
        "deviation_log": _sha256_file(inputs["deviation_log.ndjson"]),
    }
    if not synthetic_smoke:
        logical_hashes.update(
            {
                "initial_seal_manifest": _sha256_file(
                    inputs["acs_initial_seal_manifest.json"]
                ),
                "initial_seal_evidence": _sha256_file(
                    inputs["acs_initial_zenodo_evidence.json"]
                ),
                "initial_seal_api_snapshot": _sha256_file(
                    inputs["acs_initial_zenodo_record.json"]
                ),
                "preunlock_seal_manifest": _sha256_file(
                    inputs["acs_preunlock_seal_manifest.json"]
                ),
                "preunlock_seal_evidence": _sha256_file(
                    inputs[
                        "preunlock_evidence/acs_preunlock_zenodo_evidence.json"
                    ]
                ),
                "preunlock_seal_api_snapshot": _sha256_file(
                    inputs[
                        "preunlock_evidence/acs_preunlock_zenodo_record.json"
                    ]
                ),
            }
        )
    timeline = (
        {"status": "not_applicable_synthetic_smoke"}
        if synthetic_smoke
        else _validated_public_seal_timeline(inputs, protocol)
    )
    return {
        "schema_version": "1.0",
        "private_run_hash_binding_verified": True,
        "private_input_sha256": logical_hashes,
        "source": public_source,
        "environment": dict(environment),
        "seal_timeline": timeline,
    }


def _validated_public_seal_timeline(
    inputs: Mapping[str, Path],
    protocol: Mapping[str, Any],
    *,
    require_release_receipt: bool = True,
) -> dict[str, Any]:
    """Validate both public timestamps and return only safe review metadata."""

    initial_seal_path = inputs["acs_initial_seal_manifest.json"]
    initial_evidence_path = inputs["acs_initial_zenodo_evidence.json"]
    initial_api_path = inputs["acs_initial_zenodo_record.json"]
    preunlock_manifest_path = inputs["acs_preunlock_seal_manifest.json"]
    preunlock_evidence_path = inputs[
        "preunlock_evidence/acs_preunlock_zenodo_evidence.json"
    ]
    preunlock_api_path = inputs[
        "preunlock_evidence/acs_preunlock_zenodo_record.json"
    ]
    initial_seal = _read_json(initial_seal_path)
    initial_evidence = _read_json(initial_evidence_path)
    initial_api = _read_json(initial_api_path)
    preunlock_manifest = _read_json(preunlock_manifest_path)
    preunlock_evidence = _read_json(preunlock_evidence_path)
    preunlock_api = _read_json(preunlock_api_path)

    initial_seal_fields = {
        "protocol_sha256",
        "code_commit",
        "code_tag",
        "dependency_lock_sha256",
        "container_or_environment_sha256",
        "trusted_timestamp_utc",
        "timestamp_record_url_or_doi",
        "author_data_access_attestation",
        "protocol_id",
        "protocol_version",
        "publication_verification_transport",
    }
    if set(initial_seal) != initial_seal_fields:
        raise ReleaseValidationError("initial public seal schema is invalid")
    initial_evidence_fields = {
        "schema_version",
        "kind",
        "provider",
        "zenodo_record_id",
        "zenodo_doi",
        "published_utc",
        "api_snapshot_filename",
        "api_response_sha256",
        "api_response_size",
        "attachments",
        "creator_name",
        "creator_orcid",
        "relation_is_supplement_to",
        "license",
        "access",
        "verification_transport",
    }
    if set(initial_evidence) != initial_evidence_fields:
        raise ReleaseValidationError("initial public evidence schema is invalid")
    preunlock_evidence_fields = {
        "schema_version",
        "kind",
        "provider",
        "zenodo_record_id",
        "zenodo_doi",
        "record_api_url",
        "published_utc",
        "publication_date",
        "preunlock_manifest_sha256",
        "attached_manifest_sha256",
        "attached_manifest_size",
        "attachment_filename",
        "attachment_url_sha256",
        "attachment_provider_checksum",
        "api_snapshot_filename",
        "api_response_sha256",
        "api_response_size",
        "creator_name",
        "creator_orcid",
        "relation_is_supplement_to",
        "license",
        "access",
        "verification_transport",
    }
    if set(preunlock_evidence) != preunlock_evidence_fields:
        raise ReleaseValidationError("pre-unlock public evidence schema is invalid")
    preunlock_manifest_fields = {
        "schema_version",
        "kind",
        "protocol",
        "initial_seal_manifest",
        "code",
        "dependency_lock",
        "environment_manifest",
        "ingestion_manifest",
        "source_manifest",
        "preprocessor_manifest",
        "checkpoint_manifest",
        "checkpoints",
        "split_test_vectors",
        "access_ledger",
    }
    if set(preunlock_manifest) != preunlock_manifest_fields:
        raise ReleaseValidationError("pre-unlock manifest schema is invalid")

    protocol_hash = _sha256_file(inputs["frozen_protocol.json"])
    initial_manifest_hash = _sha256_file(initial_seal_path)
    preunlock_manifest_hash = _sha256_file(preunlock_manifest_path)
    initial_evidence_hash = _sha256_file(initial_evidence_path)
    preunlock_evidence_hash = _sha256_file(preunlock_evidence_path)
    if (
        initial_seal.get("protocol_sha256") != protocol_hash
        or initial_seal.get("protocol_id") != protocol.get("protocol_id")
        or initial_seal.get("protocol_version") != protocol.get("protocol_version")
        or initial_seal.get("publication_verification_transport")
        != "official_network"
    ):
        raise ReleaseValidationError("initial public seal does not bind the protocol")
    initial_record = _positive_record_id(
        initial_evidence.get("zenodo_record_id"), "initial Zenodo record id"
    )
    initial_doi = f"10.5281/zenodo.{initial_record}"
    if (
        initial_evidence.get("kind")
        != "exactkan_acs_initial_zenodo_evidence"
        or initial_evidence.get("provider") != "Zenodo"
        or initial_evidence.get("zenodo_doi") != initial_doi
        or initial_evidence.get("published_utc")
        != initial_seal.get("trusted_timestamp_utc")
        or initial_evidence.get("verification_transport") != "official_network"
        or initial_evidence.get("license") != "CC0-1.0"
        or initial_evidence.get("access") != "public"
        or initial_seal.get("timestamp_record_url_or_doi")
        not in {initial_doi, f"https://doi.org/{initial_doi}"}
    ):
        raise ReleaseValidationError("initial public timestamp binding is invalid")
    _validate_api_snapshot_binding(
        initial_evidence,
        initial_api,
        initial_api_path,
        record_id=initial_record,
        doi=initial_doi,
    )
    initial_attachments = _validate_complete_initial_publication_components(
        protocol,
        initial_evidence,
        initial_api,
    )
    protocol_matches = [
        item
        for item in initial_attachments.values()
        if item.get("filename") == "acs_income_confirmatory_v1.json"
        and item.get("sha256") == protocol_hash
    ]
    if len(protocol_matches) != 1:
        raise ReleaseValidationError("initial record does not bind protocol bytes")

    manifest_protocol = preunlock_manifest.get("protocol")
    manifest_initial = preunlock_manifest.get("initial_seal_manifest")
    manifest_code = preunlock_manifest.get("code")
    manifest_checkpoints = preunlock_manifest.get("checkpoint_manifest")
    if not all(
        isinstance(value, Mapping)
        for value in (
            manifest_protocol,
            manifest_initial,
            manifest_code,
            manifest_checkpoints,
        )
    ):
        raise ReleaseValidationError("pre-unlock manifest bindings are malformed")
    if (
        manifest_protocol.get("sha256") != protocol_hash
        or manifest_initial.get("sha256") != initial_manifest_hash
        or manifest_code.get("commit") != initial_seal.get("code_commit")
        or manifest_code.get("tag") != initial_seal.get("code_tag")
    ):
        raise ReleaseValidationError("pre-unlock manifest breaks the seal chain")

    preunlock_record = _positive_record_id(
        preunlock_evidence.get("zenodo_record_id"),
        "pre-unlock Zenodo record id",
    )
    preunlock_doi = f"10.5281/zenodo.{preunlock_record}"
    if (
        preunlock_evidence.get("kind")
        != "exactkan_acs_preunlock_zenodo_evidence"
        or preunlock_evidence.get("provider") != "Zenodo"
        or preunlock_evidence.get("zenodo_doi") != preunlock_doi
        or preunlock_evidence.get("preunlock_manifest_sha256")
        != preunlock_manifest_hash
        or preunlock_evidence.get("attached_manifest_sha256")
        != preunlock_manifest_hash
        or preunlock_evidence.get("attachment_filename")
        != "acs_preunlock_seal_manifest.json"
        or preunlock_evidence.get("attached_manifest_size")
        != preunlock_manifest_path.stat().st_size
        or preunlock_evidence.get("verification_transport") != "official_network"
        or preunlock_evidence.get("license") != "CC0-1.0"
        or preunlock_evidence.get("access") != "public"
    ):
        raise ReleaseValidationError("pre-unlock public timestamp binding is invalid")
    _validate_api_snapshot_binding(
        preunlock_evidence,
        preunlock_api,
        preunlock_api_path,
        record_id=preunlock_record,
        doi=preunlock_doi,
    )
    _validate_preunlock_publication_components(
        protocol,
        preunlock_evidence,
        preunlock_api,
    )
    initial_time = _public_timestamp(
        initial_evidence.get("published_utc"), "initial publication timestamp"
    )
    preunlock_time = _public_timestamp(
        preunlock_evidence.get("published_utc"),
        "pre-unlock publication timestamp",
    )
    if preunlock_time < initial_time:
        raise ReleaseValidationError(
            "pre-unlock publication predates the initial public seal"
        )

    checkpoint_hash = manifest_checkpoints.get("sha256")
    checkpoint_set_hash = manifest_checkpoints.get("checkpoint_set_sha256")
    for value, label in (
        (protocol_hash, "protocol hash"),
        (initial_manifest_hash, "initial manifest hash"),
        (initial_evidence_hash, "initial evidence hash"),
        (preunlock_manifest_hash, "pre-unlock manifest hash"),
        (preunlock_evidence_hash, "pre-unlock evidence hash"),
        (checkpoint_hash, "checkpoint manifest hash"),
        (checkpoint_set_hash, "checkpoint set hash"),
    ):
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ReleaseValidationError(f"{label} is invalid")
    release_receipt = inputs.get("test_release_token.json")
    if require_release_receipt and release_receipt is None:
        raise ReleaseValidationError(
            "confirmatory result lacks its evaluation release receipt"
        )
    if release_receipt is not None:
        _validate_release_receipt_binding(
            release_receipt,
            protocol_hash=protocol_hash,
            preunlock_manifest_hash=preunlock_manifest_hash,
            preunlock_evidence_hash=preunlock_evidence_hash,
            checkpoint_manifest_hash=str(checkpoint_hash),
            checkpoint_set_hash=str(checkpoint_set_hash),
        )
    return {
        "status": "verified_public_sequence",
        "ordering_verified": True,
        "initial_seal": {
            "zenodo_record_id": initial_record,
            "zenodo_doi": initial_doi,
            "record_url": f"https://zenodo.org/records/{initial_record}",
            "published_utc": str(initial_evidence["published_utc"]),
            "external_seal_manifest_sha256": initial_manifest_hash,
            "public_evidence_sha256": initial_evidence_hash,
            "api_response_sha256": str(initial_evidence["api_response_sha256"]),
            "protocol_sha256": protocol_hash,
            "code_commit": str(initial_seal["code_commit"]),
            "code_tag": str(initial_seal["code_tag"]),
        },
        "preunlock_seal": {
            "zenodo_record_id": preunlock_record,
            "zenodo_doi": preunlock_doi,
            "record_url": f"https://zenodo.org/records/{preunlock_record}",
            "published_utc": str(preunlock_evidence["published_utc"]),
            "preunlock_manifest_sha256": preunlock_manifest_hash,
            "attached_manifest_sha256": str(
                preunlock_evidence["attached_manifest_sha256"]
            ),
            "public_evidence_sha256": preunlock_evidence_hash,
            "api_response_sha256": str(preunlock_evidence["api_response_sha256"]),
            "protocol_sha256": protocol_hash,
            "checkpoint_manifest_sha256": str(checkpoint_hash),
            "checkpoint_set_sha256": str(checkpoint_set_hash),
            "code_commit": str(manifest_code["commit"]),
            "code_tag": str(manifest_code["tag"]),
        },
    }


def _validate_api_snapshot_binding(
    evidence: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    snapshot_path: Path,
    *,
    record_id: int,
    doi: str,
) -> None:
    if (
        evidence.get("api_response_sha256") != _sha256_file(snapshot_path)
        or evidence.get("api_response_size") != snapshot_path.stat().st_size
        or str(snapshot.get("id")) != str(record_id)
        or str(snapshot.get("doi", "")).casefold() != doi.casefold()
        or snapshot.get("status") != "published"
        or snapshot.get("state") != "done"
        or snapshot.get("submitted") is not True
        or _public_timestamp(snapshot.get("created"), "Zenodo API timestamp")
        != _public_timestamp(evidence.get("published_utc"), "evidence timestamp")
    ):
        raise ReleaseValidationError("Zenodo API snapshot binding is invalid")


def _validate_complete_initial_publication_components(
    protocol: Mapping[str, Any],
    evidence: Mapping[str, Any],
    snapshot: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    try:
        policy = protocol["protocol_state"]["initial_publication_verification"]
        author_orcid = protocol["responsibility_and_funding"]["author"]["orcid"]
        allowlist = policy["attachment_allowlist"]
        relation = policy["required_relation"]
        required_license = policy["required_license"]
    except (KeyError, TypeError) as error:
        raise ReleaseValidationError(
            "protocol lacks complete initial publication policy"
        ) from error
    if not isinstance(allowlist, list) or len(allowlist) != 7 or len(
        set(allowlist)
    ) != 7:
        raise ReleaseValidationError("initial attachment allowlist is invalid")
    expected_orcid = _release_normalized_orcid(author_orcid)
    if (
        _release_normalized_orcid(evidence.get("creator_orcid"))
        != expected_orcid
        or not isinstance(relation, Mapping)
        or relation.get("relation") != "IsSupplementTo"
        or evidence.get("relation_is_supplement_to")
        != relation.get("identifier")
        or evidence.get("license") != required_license
        or evidence.get("access") != "public"
    ):
        raise ReleaseValidationError("initial publication identity/policy differs")
    raw_attachments = evidence.get("attachments")
    if not isinstance(raw_attachments, list) or len(raw_attachments) != 7:
        raise ReleaseValidationError("initial attachment evidence is incomplete")
    keyed: dict[str, Mapping[str, Any]] = {}
    for item in raw_attachments:
        if not isinstance(item, Mapping) or set(item) != {
            "filename",
            "sha256",
            "size",
            "provider_checksum",
            "download_url_sha256",
        }:
            raise ReleaseValidationError("initial attachment evidence schema is invalid")
        filename = item.get("filename")
        if (
            not isinstance(filename, str)
            or filename in keyed
            or re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256"))) is None
            or isinstance(item.get("size"), bool)
            or not isinstance(item.get("size"), int)
            or int(item["size"]) <= 0
            or re.fullmatch(
                r"[0-9a-f]{64}", str(item.get("download_url_sha256"))
            )
            is None
        ):
            raise ReleaseValidationError("initial attachment binding is invalid")
        keyed[filename] = item
    if set(keyed) != set(allowlist):
        raise ReleaseValidationError("initial attachment evidence allowlist differs")
    try:
        from .acs_confirmatory import _validate_initial_snapshot_metadata

        _validate_initial_snapshot_metadata(
            snapshot,
            evidence,
            keyed,
            allowlist=allowlist,
            expected_orcid=expected_orcid,
            relation_identifier=str(relation["identifier"]),
        )
    except Exception as error:
        raise ReleaseValidationError(
            "initial Zenodo API snapshot does not reproduce the evidence"
        ) from error
    return keyed


def _release_normalized_orcid(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().removeprefix("https://orcid.org/").upper()


def _validate_preunlock_publication_components(
    protocol: Mapping[str, Any],
    evidence: Mapping[str, Any],
    snapshot: Mapping[str, Any],
) -> None:
    try:
        policy = protocol["evaluation_lock"]["preunlock_public_seal"]
        author_orcid = protocol["responsibility_and_funding"]["author"]["orcid"]
        relation = policy["required_relation"]
    except (KeyError, TypeError) as error:
        raise ReleaseValidationError(
            "protocol lacks complete pre-unlock publication policy"
        ) from error
    expected_orcid = _release_normalized_orcid(author_orcid)
    if (
        _release_normalized_orcid(evidence.get("creator_orcid"))
        != expected_orcid
        or not isinstance(relation, Mapping)
        or relation.get("relation") != "IsSupplementTo"
        or evidence.get("relation_is_supplement_to")
        != relation.get("identifier")
        or evidence.get("license") != policy.get("required_license")
        or evidence.get("access") != "public"
    ):
        raise ReleaseValidationError("pre-unlock publication identity/policy differs")
    metadata = snapshot.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ReleaseValidationError("pre-unlock Zenodo API metadata is missing")
    creators = metadata.get("creators")
    if not isinstance(creators, list) or not any(
        isinstance(item, Mapping)
        and _release_normalized_orcid(item.get("orcid")) == expected_orcid
        for item in creators
    ):
        raise ReleaseValidationError("pre-unlock Zenodo API creator ORCID differs")
    related = metadata.get("related_identifiers")
    if not isinstance(related, list) or not any(
        isinstance(item, Mapping)
        and re.sub(
            r"[^a-z]", "", str(item.get("relation", "")).casefold()
        )
        == "issupplementto"
        and _release_normalized_doi(item.get("identifier"))
        == _release_normalized_doi(relation.get("identifier"))
        for item in related
    ):
        raise ReleaseValidationError("pre-unlock Zenodo API relation is missing")
    license_value = metadata.get("license")
    if isinstance(license_value, Mapping):
        license_value = license_value.get("id") or license_value.get("title")
    access = snapshot.get("access")
    access_status = access.get("status") if isinstance(access, Mapping) else None
    if str(license_value).casefold() not in {"cc-zero", "cc0-1.0"} or not (
        str(snapshot.get("access_right", "")).casefold() == "open"
        or str(metadata.get("access_right", "")).casefold() == "open"
        or str(access_status).casefold() == "open"
    ):
        raise ReleaseValidationError("pre-unlock Zenodo API access/license differs")
    files = snapshot.get("files")
    if not isinstance(files, list) or len(files) != 1 or not isinstance(
        files[0], Mapping
    ):
        raise ReleaseValidationError("pre-unlock Zenodo API file list is invalid")
    item = files[0]
    filename = item.get("key") or item.get("filename")
    links = item.get("links")
    url = (
        links.get("self") or links.get("content") or links.get("download")
        if isinstance(links, Mapping)
        else None
    )
    if (
        filename != evidence.get("attachment_filename")
        or item.get("size") != evidence.get("attached_manifest_size")
        or item.get("checksum")
        != evidence.get("attachment_provider_checksum")
        or not isinstance(url, str)
        or hashlib.sha256(url.encode("utf-8")).hexdigest()
        != evidence.get("attachment_url_sha256")
    ):
        raise ReleaseValidationError("pre-unlock Zenodo API file binding differs")


def _release_normalized_doi(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    candidate = value.strip().casefold()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if candidate.startswith(prefix):
            candidate = candidate[len(prefix) :]
    return candidate


def _validate_release_receipt_binding(
    path: Path,
    *,
    protocol_hash: str,
    preunlock_manifest_hash: str,
    preunlock_evidence_hash: str,
    checkpoint_manifest_hash: str,
    checkpoint_set_hash: str,
) -> None:
    token = _read_json(path)
    unsigned = dict(token)
    observed_token_hash = unsigned.pop("token_sha256", None)
    calculated = hashlib.sha256(
        json.dumps(
            unsigned,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    binding = token.get("published_preunlock_seal")
    if (
        token.get("kind") != "one_way_test_release"
        or token.get("synthetic_smoke") is not False
        or token.get("protocol_raw_sha256") != protocol_hash
        or observed_token_hash != calculated
        or not isinstance(binding, Mapping)
        or binding.get("manifest_sha256") != preunlock_manifest_hash
        or binding.get("public_evidence_sha256") != preunlock_evidence_hash
        or binding.get("checkpoint_manifest_sha256") != checkpoint_manifest_hash
        or binding.get("checkpoint_set_sha256") != checkpoint_set_hash
    ):
        raise ReleaseValidationError(
            "evaluation release receipt does not bind the verified pre-unlock seal"
        )


def _positive_record_id(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ReleaseValidationError(f"{label} is invalid")
    return value


def _public_timestamp(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise ReleaseValidationError(f"{label} is invalid")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ReleaseValidationError(f"{label} is invalid") from error
    if parsed.tzinfo is None:
        raise ReleaseValidationError(f"{label} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _deviation_summary(
    deviations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    counts: dict[str, int] = defaultdict(int)
    for item in deviations:
        kind = str(item.get("kind", "unclassified"))
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", kind):
            kind = "unclassified"
        counts[kind] += 1
    return {
        "schema_version": "1.0",
        "contains_row_level_records": False,
        "deviation_count": len(deviations),
        "counts_by_kind": dict(sorted(counts.items())),
        "status": "none_recorded" if not deviations else "deviations_recorded",
    }


def _hypothesis_rows(gates: Mapping[str, Any]) -> list[dict[str, Any]]:
    descriptions = {
        "H1": (
            "Equivalencia funcional exacta y derivadas casi en todas partes; "
            "los puntos de ruptura se registran por separado."
        ),
        "H2": (
            "Separación cuantitativa entre asociación estadística y uso funcional "
            "del canal controlado."
        ),
        "H3": "Respuesta monótona a la dosis funcional inyectada.",
        "H4": (
            "Reproducción por una ruta de cálculo separadamente codificada; "
            "no constituye validación externa."
        ),
    }
    return [
        {
            "hypothesis": name,
            "passed": bool(gates["hypotheses"][name]),
            "scope_es": descriptions[name],
            "required_value": "PASS",
        }
        for name in ("H1", "H2", "H3", "H4")
    ]


def _gate_evidence_rows(
    base: Sequence[Mapping[str, Any]],
    controlled: Sequence[Mapping[str, Any]],
    fairness: Sequence[Mapping[str, Any]],
    gates: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(
        hypothesis: str,
        evidence: str,
        statistic: str,
        values: Iterable[Any],
        threshold: Optional[float],
        operator: str,
        passed: bool,
    ) -> None:
        finite = _finite_values(values)
        rows.append(
            {
                "hypothesis": hypothesis,
                "evidence": evidence,
                "statistic": statistic,
                "value": max(finite) if finite else None,
                "threshold": threshold,
                "operator": operator,
                "records_complete": len(finite),
                "passed": bool(passed),
            }
        )

    h1 = protocol["confirmatory_hypotheses"]["H1_exact_fidelity"]["gates"]
    complete_records = [
        item for item in (*base, *controlled) if item.get("status") == "complete"
    ]
    audits = [
        audit
        for item in base
        if isinstance((audit := item.get("audit")), Mapping)
    ] + [
        audit
        for item in controlled
        if isinstance((audit := item.get("full_audit")), Mapping)
    ]
    add(
        "H1",
        "salida MLP↔KAN",
        "máximo",
        (item.get("fidelity", {}).get("normalized_output_error") for item in complete_records),
        float(h1["normalized_output_error_lte"]),
        "≤",
        bool(gates["hypotheses"]["H1"]),
    )
    add(
        "H1",
        "round-trip KAN↔MLP",
        "máximo",
        (
            item.get("fidelity", {}).get("normalized_round_trip_output_error")
            for item in complete_records
        ),
        float(h1["normalized_output_error_lte"]),
        "≤",
        bool(gates["hypotheses"]["H1"]),
    )
    for evidence, field, threshold_key in (
        (
            "reconstrucción afín local",
            "local_reconstruction_max_abs_error",
            "max_abs_local_affine_reconstruction_error_lte",
        ),
        (
            "completitud IG",
            "path_completeness_max_abs_error",
            "max_abs_IG_completeness_error_lte",
        ),
        (
            "VJP de entrada",
            "input_vjp_max_abs_error",
            "max_abs_input_VJP_error_lte",
        ),
    ):
        add(
            "H1",
            evidence,
            "máximo absoluto",
            (audit.get("validation", {}).get(field) for audit in audits),
            float(h1[threshold_key]),
            "≤",
            bool(gates["hypotheses"]["H1"]),
        )
    region_values = [
        item.get("inside_region", {}).get("max_abs_affine_error")
        for item in base
        if item.get("status") == "complete"
    ] + [
        item.get("full_audit", {}).get("inside_region", {}).get(
            "max_abs_affine_error"
        )
        for item in controlled
        if isinstance(item.get("full_audit"), Mapping)
    ]
    add(
        "H1",
        "verificación dentro de región",
        "máximo absoluto",
        region_values,
        float(h1["inside_region_affine_error_lte"]),
        "≤",
        bool(gates["hypotheses"]["H1"]),
    )

    h2 = protocol["confirmatory_hypotheses"]["H2_association_times_use"][
        "per_repetition_gates"
    ]
    for evidence, field, threshold_key in (
        (
            "asociación del auditor frente al oráculo",
            "phi_abs_error",
            "auditor_abs_phi_vs_analytic_phi_abs_error_lte",
        ),
        (
            "toggle funcional frente a dosis",
            "auditor_toggle_margin_oracle_abs_error",
            "all_d_positive_oracle_abs_error_lte",
        ),
        (
            "producto asociación×uso frente al oráculo",
            "S_abs_error",
            "S_abs_vs_abs_phi_oracle_times_d_abs_error_lte",
        ),
    ):
        add(
            "H2",
            evidence,
            "máximo absoluto",
            (item.get(field) for item in controlled if item.get("status") == "complete"),
            float(h2[threshold_key]),
            "≤",
            bool(gates["hypotheses"]["H2"]),
        )
    rows.append(
        {
            "hypothesis": "H2",
            "evidence": "ranking del proxy sintético",
            "statistic": "repeticiones top-3",
            "value": float(gates.get("H2_rank_successes", 0)),
            "threshold": float(gates.get("required_empirical_successes", 0)),
            "operator": "≥",
            "records_complete": len(gates.get("repetitions", ())),
            "passed": bool(gates["hypotheses"]["H2"]),
        }
    )
    for q, successes in sorted(gates.get("H3_successes_by_q", {}).items()):
        rows.append(
            {
                "hypothesis": "H3",
                "evidence": f"monotonía de dosis q={q}",
                "statistic": "repeticiones válidas",
                "value": float(successes),
                "threshold": float(gates.get("required_empirical_successes", 0)),
                "operator": "≥",
                "records_complete": len(gates.get("repetitions", ())),
                "passed": bool(gates["hypotheses"]["H3"]),
            }
        )
    add(
        "H4",
        "ruta independiente: tasas y brechas",
        "máximo absoluto",
        (item.get("max_finite_rate_or_gap_abs_error") for item in fairness),
        1e-10,
        "≤",
        bool(gates["hypotheses"]["H4"]),
    )
    add(
        "H4",
        "ruta independiente: sumas ponderadas",
        "máximo normalizado",
        (item.get("max_weighted_sum_normalized_error") for item in fairness),
        1e-10,
        "≤",
        bool(gates["hypotheses"]["H4"]),
    )
    rows.append(
        {
            "hypothesis": "H4",
            "evidence": "conteos y máscaras indefinidas",
            "statistic": "registros que coinciden",
            "value": float(
                sum(
                    item.get("counts_equal") is True
                    and item.get("undefined_masks_equal") is True
                    for item in fairness
                )
            ),
            "threshold": float(gates.get("coverage", {}).get("fairness_expected", 0)),
            "operator": "igual",
            "records_complete": len(fairness),
            "passed": bool(gates["hypotheses"]["H4"]),
        }
    )
    return rows


def _controlled_metric_rows(
    records: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(float(record["q"]), float(record["d"]))].append(record)
    h2 = protocol["confirmatory_hypotheses"]["H2_association_times_use"][
        "per_repetition_gates"
    ]
    definitions = (
        (
            "auditor_abs_phi",
            "auditor_abs_phi",
            "abs_phi_oracle",
            float(h2["auditor_abs_phi_vs_analytic_phi_abs_error_lte"]),
        ),
        (
            "weighted_margin_toggle",
            "weighted_valid_binary_toggle_mean_abs_explained_scalar_change",
            None,
            float(h2["all_d_positive_oracle_abs_error_lte"]),
        ),
        (
            "weighted_probability_toggle",
            "weighted_valid_binary_toggle_mean_abs_score_change",
            None,
            None,
        ),
        (
            "weighted_decision_flip_rate",
            "weighted_valid_binary_toggle_decision_flip_rate",
            None,
            None,
        ),
        (
            "unweighted_association_times_weighted_use_score",
            "S_abs",
            "S_abs_oracle",
            float(h2["S_abs_vs_abs_phi_oracle_times_d_abs_error_lte"]),
        ),
    )
    rows = []
    for (q, d), items in sorted(grouped.items()):
        complete = [item for item in items if item.get("status") == "complete"]
        for label, field, oracle_field, threshold in definitions:
            values = _finite_values(item.get(field) for item in complete)
            mean, low, high = _mean_ci(values)
            if oracle_field is None:
                oracle = abs(d) if label == "weighted_margin_toggle" else None
            else:
                oracle_values = _finite_values(
                    item.get(oracle_field) for item in complete
                )
                oracle = float(np.mean(oracle_values)) if oracle_values else None
            rows.append(
                {
                    "q": q,
                    "d": d,
                    "metric": label,
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "oracle": oracle,
                    "absolute_error_threshold": threshold,
                    "repetitions_complete": len(values),
                    "repetitions_expected": len(items),
                }
            )
    return rows


def _predictive_metric_rows(
    records: Sequence[Mapping[str, Any]],
    expected_splits: Sequence[str],
) -> list[dict[str, Any]]:
    metrics = (
        "weighted_cross_entropy",
        "weighted_roc_auc",
        "weighted_brier_score",
        "weighted_accuracy",
        "weighted_selection_rate",
    )
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for record in records:
        if record.get("status") != "complete":
            continue
        point = record.get("natural_observational_metrics", {}).get(
            "point_estimates", {}
        )
        for metric in metrics:
            value = _finite_float_or_none(point.get(metric))
            if value is not None:
                grouped[(str(record["split"]), metric)].append(value)
    rows = []
    repetitions_expected = len(
        {int(record["repetition"]) for record in records}
    )
    for split in expected_splits:
        for metric in metrics:
            values = grouped.get((split, metric), [])
            mean, low, high = _mean_ci(values)
            rows.append(
                {
                    "split": split,
                    "metric": metric,
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "repetitions_complete": len(values),
                    "repetitions_expected": repetitions_expected,
                    "observational_only": True,
                }
            )
    return rows


def _subgroup_metric_rows(
    records: Sequence[Mapping[str, Any]],
    minimum_group_n: int,
    *,
    expected_splits: Sequence[str],
    repetitions_expected: int,
) -> list[dict[str, Any]]:
    grouped: dict[
        tuple[str, str, tuple[int, ...]], list[Mapping[str, Any]]
    ] = defaultdict(list)
    for record in records:
        if record.get("status") != "complete":
            continue
        axes = record.get("natural_observational_metrics", {}).get(
            "group_axes", {}
        )
        if not isinstance(axes, Mapping) or set(axes) != set(_REGISTERED_GROUPS):
            raise ReleaseValidationError(
                "natural subgroup axes differ from the registered axes"
            )
        for axis, report in axes.items():
            try:
                items = report["groups"]
                observed_groups = [
                    tuple(int(value) for value in item["group"])
                    for item in items
                ]
            except (KeyError, TypeError, ValueError) as error:
                raise ReleaseValidationError(
                    f"natural subgroup axis {axis} is malformed"
                ) from error
            if (
                len(observed_groups) != len(_REGISTERED_GROUPS[str(axis)])
                or set(observed_groups) != _REGISTERED_GROUPS[str(axis)]
            ):
                raise ReleaseValidationError(
                    f"natural subgroup cells for {axis} are not exact"
                )
            for item, group in zip(items, observed_groups):
                grouped[(str(record["split"]), str(axis), group)].append(item)
    rows = []
    registered_cells = [
        (split, axis, group)
        for split in expected_splits
        for axis in ("SEX", "RAC1P", "SEX_x_RAC1P")
        for group in sorted(_REGISTERED_GROUPS[axis])
    ]
    for split, axis, group in registered_cells:
        items = grouped.get((split, axis, group), [])
        if not items:
            rows.append(
                {
                    "split": split,
                    "axis": axis,
                    "group": " × ".join(str(value) for value in group),
                    "n": None,
                    "repetitions_complete": 0,
                    "repetitions_expected": repetitions_expected,
                    "suppressed": True,
                    "suppression_reason": (
                        "hierarchical_disclosure_control"
                        if axis in {"SEX", "RAC1P"}
                        else "unavailable_failed_run"
                    ),
                    "weight_sum": None,
                    **{metric: None for metric in _METRIC_COLUMNS},
                }
            )
            continue
        counts = {int(item["n"]) for item in items}
        if len(counts) != 1:
            raise ReleaseValidationError(
                "subgroup row count changes across model repetitions"
            )
        n = next(iter(counts))
        hierarchical = axis in {"SEX", "RAC1P"}
        suppressed = hierarchical or n < minimum_group_n
        row: dict[str, Any] = {
            "split": split,
            "axis": axis,
            "group": " × ".join(str(value) for value in group),
            "n": n,
            "repetitions_complete": len(items),
            "repetitions_expected": repetitions_expected,
            "suppressed": suppressed,
            "suppression_reason": (
                "hierarchical_disclosure_control"
                if hierarchical
                else (f"n<{minimum_group_n}" if suppressed else None)
            ),
            "weight_sum": None,
        }
        if not suppressed:
            weight_values = _finite_values(item.get("weight_sum") for item in items)
            row["weight_sum"] = (
                float(np.mean(weight_values)) if weight_values else None
            )
        for metric in _METRIC_COLUMNS:
            row[metric] = None
            if not suppressed:
                values = _finite_values(
                    item.get("reported_metrics", {}).get(metric) for item in items
                )
                if values:
                    row[metric] = float(np.mean(values))
        rows.append(row)
    for split in expected_splits:
        intersection_rows = [
            row
            for row in rows
            if row["split"] == split and row["axis"] == "SEX_x_RAC1P"
        ]
        primary = [row for row in intersection_rows if row["suppressed"]]
        if len(primary) == 1:
            candidates = sorted(
                (row for row in intersection_rows if not row["suppressed"]),
                key=lambda row: (int(row["n"]), str(row["group"])),
            )
            if not candidates:
                raise ReleaseValidationError(
                    "complementary subgroup suppression cannot be completed"
                )
            complement = candidates[0]
            complement["suppressed"] = True
            complement["suppression_reason"] = (
                "complementary_disclosure_control"
            )
            complement["weight_sum"] = None
            for metric in _METRIC_COLUMNS:
                complement[metric] = None
    return rows


def _fidelity_metric_rows(
    base: Sequence[Mapping[str, Any]],
    controlled: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    thresholds = protocol["confirmatory_hypotheses"]["H1_exact_fidelity"]["gates"]
    definitions = (
        (
            "normalized_output_error",
            "normalized_output_error",
            float(thresholds["normalized_output_error_lte"]),
        ),
        (
            "normalized_round_trip_output_error",
            "normalized_round_trip_output_error",
            float(thresholds["normalized_output_error_lte"]),
        ),
    )
    rows = []
    collections = (("base", base), ("controlled", controlled))
    for scope, records in collections:
        by_split: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for record in records:
            split = str(record.get("split", "CA_test"))
            by_split[split].append(record)
        for split, items in sorted(by_split.items()):
            complete = [item for item in items if item.get("status") == "complete"]
            for label, field, threshold in definitions:
                values = _finite_values(
                    item.get("fidelity", {}).get(field) for item in complete
                )
                rows.append(
                    {
                        "scope": scope,
                        "split": split,
                        "metric": label,
                        "maximum_observed": max(values) if values else None,
                        "threshold": threshold,
                        "records_complete": len(complete),
                        "minimum_rows_covered": min(
                            (
                                int(item.get("fidelity", {}).get("rows_covered", 0))
                                for item in complete
                            ),
                            default=0,
                        ),
                    }
                )
    return rows


def _runtime_metric_rows(
    practical: Mapping[str, Any],
    timing: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    limits = protocol["audit_sampling_and_cost"]["runtime_thresholds"]
    definitions = (
        (
            "lightweight",
            practical["lightweight"],
            float(limits["median_seconds_per_lightweight_injected_model_lte"]),
            float(limits["p95_seconds_per_lightweight_injected_model_lte"]),
            practical["checks"]["light_median"]
            and practical["checks"]["light_p95"],
        ),
        (
            "full_audit_sentinel",
            practical["full_audit"],
            float(limits["median_seconds_per_full_sentinel_audit_lte"]),
            float(limits["p95_seconds_per_full_sentinel_audit_lte"]),
            practical["checks"]["full_median"]
            and practical["checks"]["full_p95"],
        ),
    )
    rows = []
    for tier, values, median_limit, p95_limit, passed in definitions:
        rows.append(
            {
                "tier": tier,
                "count": int(values["count"]),
                "median_seconds": float(values["median_seconds"]),
                "p95_seconds": float(values["p95_seconds"]),
                "median_threshold_seconds": median_limit,
                "p95_threshold_seconds": p95_limit,
                "passed": bool(passed),
            }
        )
    if timing.get("total_evaluation_seconds") is None:
        raise ReleaseValidationError("timing report lacks total evaluation duration")
    return rows


def _practical_evidence_rows(
    practical: Mapping[str, Any],
    timing: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    limits = protocol["audit_sampling_and_cost"]["runtime_thresholds"]
    definitions = (
        (
            "tiempo total de evaluación",
            float(practical["total_wall_clock_hours"]),
            float(limits["total_audit_wall_clock_hours_excluding_training_and_download_lte"]),
            "horas",
            practical["checks"]["total_wall_clock"],
        ),
        (
            "memoria residente máxima",
            float(practical["peak_resident_memory_gib"]),
            float(limits["peak_resident_memory_gib_lte"]),
            "GiB",
            practical["checks"]["peak_resident_memory"],
        ),
        (
            "ejecuciones fallidas o desbordadas",
            float(practical["failed_runs"]),
            float(limits["failed_or_overflowed_runs"]),
            "conteo",
            practical["checks"]["failed_or_overflowed_runs"],
        ),
    )
    rows = [
        {
            "metric": metric,
            "value": value,
            "threshold": threshold,
            "unit": unit,
            "operator": "igual" if "fallidas" in metric else "≤",
            "passed": bool(passed),
        }
        for metric, value, threshold, unit, passed in definitions
    ]
    base_full = timing.get("base_full_audit", {})
    for statistic in ("median_seconds", "p95_seconds"):
        rows.append(
            {
                "metric": f"auditoría base {statistic}",
                "value": _finite_float_or_none(base_full.get(statistic)),
                "threshold": None,
                "unit": "segundos",
                "operator": "descriptivo",
                "passed": True,
            }
        )
    return rows


def _explanation_summary_rows(
    base: Sequence[Mapping[str, Any]],
    controlled: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[
        tuple[str, str, Optional[float], Optional[float], str, str, str],
        list[float],
    ] = defaultdict(list)

    def collect(
        audit: Mapping[str, Any],
        *,
        scope: str,
        split: str,
        q: Optional[float],
        d: Optional[float],
    ) -> None:
        sources = (
            (
                "global_feature",
                audit.get("global_feature_summary", {}).get("features", ()),
                (
                    "mean_abs_centered_contribution",
                    "mean_centered_contribution",
                    "mean_abs_local_coefficient",
                    "mean_local_coefficient",
                ),
            ),
            (
                "global_grouped",
                audit.get("grouped_global_summary", {}).get("groups", ()),
                (
                    "mean_abs_centered_contribution",
                    "mean_centered_contribution",
                ),
            ),
            (
                "local_grouped",
                audit.get("grouped_local_summary", {}).get("groups", ()),
                (
                    "mean_abs_centered_contribution",
                    "median_abs_centered_contribution",
                    "mean_abs_integrated_gradient",
                    "median_abs_integrated_gradient",
                ),
            ),
        )
        for level, items, metrics in sources:
            if not isinstance(items, Sequence):
                raise ReleaseValidationError("explanation summary is malformed")
            for item in items:
                name = str(item.get("name", ""))
                if not name:
                    raise ReleaseValidationError("explanation name is missing")
                for metric in metrics:
                    value = _finite_float_or_none(item.get(metric))
                    if value is not None:
                        grouped[(scope, split, q, d, level, name, metric)].append(
                            value
                        )

    for record in base:
        audit = record.get("audit")
        if record.get("status") == "complete" and isinstance(audit, Mapping):
            collect(
                audit,
                scope="base",
                split=str(record["split"]),
                q=None,
                d=None,
            )
    for record in controlled:
        audit = record.get("full_audit")
        if record.get("status") == "complete" and isinstance(audit, Mapping):
            collect(
                audit,
                scope="controlled_sentinel",
                split="CA_test",
                q=float(record["q"]),
                d=float(record["d"]),
            )
    rows = []
    for key, values in sorted(
        grouped.items(),
        key=lambda item: tuple("" if value is None else str(value) for value in item[0]),
    ):
        scope, split, q, d, level, name, metric = key
        mean, low, high = _mean_ci(values)
        rows.append(
            {
                "scope": scope,
                "split": split,
                "q": q,
                "d": d,
                "level": level,
                "name": name,
                "metric": metric,
                "mean": mean,
                "median": float(np.median(values)),
                "ci95_low": low,
                "ci95_high": high,
                "records_complete": len(values),
            }
        )
    return rows


def _proxy_ranking_rows(
    controlled: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in controlled:
        if record.get("status") != "complete" or record.get(
            "auditor_proxy_rank_nonprotected"
        ) is None:
            continue
        audit = record.get("full_audit", {})
        for attribute in audit.get("proxy_candidates", ()):
            protected = str(attribute.get("attribute", ""))
            candidates = attribute.get("candidates", ())
            if not protected or not isinstance(candidates, Sequence):
                raise ReleaseValidationError("proxy candidate summary is malformed")
            for rank, candidate in enumerate(candidates, start=1):
                feature = str(candidate.get("feature_name", ""))
                if not feature:
                    raise ReleaseValidationError("proxy candidate name is missing")
                if candidate.get(
                    "weighted_absolute_margin_proxy_score_association_basis"
                ) != "unweighted_group_association":
                    raise ReleaseValidationError(
                        "proxy score association basis is not registered"
                    )
                grouped[(protected, feature)].append(
                    {
                        "rank": rank,
                        "score": candidate.get(
                            "weighted_absolute_margin_proxy_score"
                        ),
                        "association": candidate.get("group_association"),
                        "method": candidate.get(
                            "absolute_margin_proxy_score_method"
                        ),
                        "forced": candidate.get("forced_evaluation") is True,
                    }
                )
    rows = []
    for (protected, feature), items in sorted(grouped.items()):
        ranks = [float(item["rank"]) for item in items]
        scores = _finite_values(item["score"] for item in items)
        associations = _finite_values(item["association"] for item in items)
        methods = {str(item["method"]) for item in items}
        rows.append(
            {
                "protected_attribute": protected,
                "feature": feature,
                "mean_rank": float(np.mean(ranks)),
                "median_rank": float(np.median(ranks)),
                "top3_fraction": sum(rank <= 3 for rank in ranks) / len(ranks),
                    "mean_unweighted_association_times_weighted_use_score": (
                    float(np.mean(scores)) if scores else None
                ),
                "mean_group_association": (
                    float(np.mean(associations)) if associations else None
                ),
                "score_method": next(iter(methods)) if len(methods) == 1 else "mixed",
                "forced_evaluation": all(item["forced"] for item in items),
                "repetitions_complete": len(items),
            }
        )
    return rows


def _plot_hypotheses(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    pyplot = _pyplot()
    labels = [str(row["hypothesis"]) for row in rows]
    values = [1.0 if row["passed"] else 0.0 for row in rows]
    figure, axis = pyplot.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    axis.bar(labels, values, color=["#15803d" if value else "#b42318" for value in values])
    axis.axhline(0.5, color="#111827", linestyle="--", label="Umbral: PASS obligatorio")
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Resultado binario (0=FAIL, 1=PASS)")
    axis.set_xlabel("Hipótesis prerregistrada")
    axis.set_title("Resultado de H1–H4")
    axis.legend(loc="lower right")
    _save_figure(figure, pyplot, path)


def _plot_proxy_dose(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    pyplot = _pyplot()
    figure, axis = pyplot.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    for q in sorted({float(row["q"]) for row in rows}):
        selected = sorted(
            (row for row in rows if float(row["q"]) == q),
            key=lambda row: float(row["d"]),
        )
        complete = [
            row
            for row in selected
            if all(
                _finite_float_or_none(row.get(field)) is not None
                for field in ("mean", "ci95_low", "ci95_high")
            )
        ]
        if complete:
            x = np.asarray([float(row["d"]) for row in complete])
            y = np.asarray([float(row["mean"]) for row in complete])
            low = np.asarray([float(row["ci95_low"]) for row in complete])
            high = np.asarray([float(row["ci95_high"]) for row in complete])
            axis.errorbar(
                x,
                y,
                yerr=np.vstack((y - low, high - y)),
                marker="o",
                capsize=4,
                label=f"Auditor q={q:g} (IC 95%)",
            )
        oracle_rows = [
            row
            for row in selected
            if _finite_float_or_none(row.get("oracle")) is not None
        ]
        if oracle_rows:
            axis.plot(
                [float(row["d"]) for row in oracle_rows],
                [float(row["oracle"]) for row in oracle_rows],
                linestyle="--",
                alpha=0.8,
                label=f"Oráculo q={q:g}",
            )
        missing = [row for row in selected if row not in complete]
        if missing:
            axis.scatter(
                [float(row["d"]) for row in missing],
                [0.0] * len(missing),
                marker="x",
                s=65,
                color="#b42318",
                label=f"Celda no disponible q={q:g}",
            )
    axis.set_xlabel("Dosis funcional inyectada d (margen logit)")
    axis.set_ylabel("Asociación no ponderada × uso ponderado del margen")
    axis.set_title("Asociación por uso funcional: auditor frente al oráculo")
    axis.legend(fontsize=8, ncol=2)
    _save_figure(figure, pyplot, path)


def _plot_natural_performance(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    pyplot = _pyplot()
    figure, axis = pyplot.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    complete = [
        row
        for row in rows
        if all(
            _finite_float_or_none(row.get(field)) is not None
            for field in ("mean", "ci95_low", "ci95_high")
        )
    ]
    if complete:
        labels = [_split_label_es(str(row["split"])) for row in complete]
        y = np.asarray([float(row["mean"]) for row in complete])
        low = np.asarray([float(row["ci95_low"]) for row in complete])
        high = np.asarray([float(row["ci95_high"]) for row in complete])
        axis.errorbar(
            labels,
            y,
            yerr=np.vstack((y - low, high - y)),
            fmt="o",
            capsize=5,
            color="#075985",
            label="Disponible",
        )
    missing = [row for row in rows if row not in complete]
    if missing:
        axis.scatter(
            [_split_label_es(str(row["split"])) for row in missing],
            [0.02] * len(missing),
            marker="x",
            s=65,
            color="#b42318",
            label="No disponible",
        )
    axis.set_ylim(0, 1)
    axis.set_xlabel("Partición geográfica")
    axis.set_ylabel("Exactitud ponderada (media e IC 95% entre semillas)")
    axis.set_title("Rendimiento natural descriptivo; sin umbral confirmatorio")
    if complete or missing:
        axis.legend(fontsize=8)
    _save_figure(figure, pyplot, path)


def _plot_runtime(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    pyplot = _pyplot()
    figure, axes = pyplot.subplots(1, 2, figsize=(9.2, 4.2), constrained_layout=True)
    labels = [
        _TIER_LABELS_ES.get(str(row["tier"]), str(row["tier"])) for row in rows
    ]
    for axis, statistic, threshold, title in (
        (axes[0], "median_seconds", "median_threshold_seconds", "Mediana"),
        (axes[1], "p95_seconds", "p95_threshold_seconds", "Percentil 95"),
    ):
        values = [float(row[statistic]) for row in rows]
        limits = [float(row[threshold]) for row in rows]
        if any(value < 0.0 for value in values) or any(limit <= 0.0 for limit in limits):
            raise ReleaseValidationError("runtime values and thresholds must be positive")
        ratios = [
            max(value / limit, 1e-6) for value, limit in zip(values, limits)
        ]
        positions = np.arange(len(rows))
        axis.scatter(
            positions,
            ratios,
            s=75,
            color="#0369a1",
            zorder=3,
            label="Observado / umbral",
        )
        axis.axhline(
            1.0,
            color="#b45309",
            linestyle="--",
            label="Umbral máximo (=1)",
        )
        for position, ratio, value, limit in zip(
            positions, ratios, values, limits
        ):
            axis.annotate(
                f"{value:.3g} s / {limit:g} s",
                (position, ratio),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        axis.set_xticks(positions, labels, rotation=15, ha="right")
        axis.set_yscale("log")
        axis.set_ylim(max(min(ratios) / 5.0, 1e-7), max(2.5, max(ratios) * 5.0))
        axis.set_ylabel("Razón observado / umbral (escala logarítmica)")
        axis.set_title(title)
        axis.legend(fontsize=8)
    figure.suptitle("Coste práctico frente a umbrales registrados")
    _save_figure(figure, pyplot, path)


def _write_html(
    path: Path,
    *,
    summary: Mapping[str, Any],
    protocol: Mapping[str, Any],
    gates: Mapping[str, Any],
    practical: Mapping[str, Any],
    predictive_rows: Sequence[Mapping[str, Any]],
    subgroup_rows: Sequence[Mapping[str, Any]],
) -> None:
    passed = all(bool(value) for value in gates["hypotheses"].values())
    mode = (
        "PRUEBA SINTÉTICA — no es un resultado ACS confirmatorio"
        if summary.get("synthetic_smoke")
        else "EJECUCIÓN CONFIRMATORIA"
    )
    hypothesis_items = "".join(
        "<li><strong>{}</strong>: <span class='{}'>{}</span></li>".format(
            html.escape(name),
            "pass" if value else "fail",
            "PASS" if value else "FAIL",
        )
        for name, value in gates["hypotheses"].items()
    )
    predictive_table = _html_predictive_table(predictive_rows)
    suppressed = sum(bool(row["suppressed"]) for row in subgroup_rows)
    total_groups = len(subgroup_rows)
    responsibility = protocol.get("responsibility_and_funding", {})
    author = responsibility.get("author", {}).get(
        "display_name", "Rafael Asorey Cacheda"
    )
    acknowledgement = responsibility.get("acknowledgement_exact_text", "")
    content = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Resultados agregados del estudio ACSIncome Exact-KAN</title>
<style>
:root{{--ink:#172033;--muted:#475569;--line:#cbd5e1;--ok:#166534;--bad:#b42318;--bg:#f8fafc}}
body{{font:16px/1.58 system-ui,sans-serif;max-width:1120px;margin:auto;padding:1.5rem;color:var(--ink);background:var(--bg)}}
main{{background:#fff;padding:clamp(1rem,3vw,2.5rem);border-radius:14px;box-shadow:0 4px 22px #0001}}
.skip{{position:absolute;left:-9999px}}.skip:focus{{left:1rem;top:1rem;background:white;padding:.7rem;z-index:2}}
h1,h2{{line-height:1.2}}.banner{{font-weight:750;padding:.8rem;border:2px solid #7c3aed;background:#f5f3ff}}
.decision{{border-left:8px solid {'#15803d' if passed else '#b42318'};padding:1rem;background:{'#ecfdf3' if passed else '#fef3f2'}}}
.pass{{color:var(--ok);font-weight:750}}.fail{{color:var(--bad);font-weight:750}}
.note{{background:#fff7ed;border-left:5px solid #c2410c;padding:1rem}}
figure{{margin:2rem 0}}img{{display:block;max-width:100%;height:auto;border:1px solid var(--line)}}figcaption{{color:var(--muted);margin-top:.5rem}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}}caption{{font-weight:700;text-align:left;margin-bottom:.5rem}}th,td{{border:1px solid var(--line);padding:.5rem;text-align:left}}th{{background:#e2e8f0}}
a{{color:#075985}}code{{background:#e2e8f0;padding:.1rem .3rem}}
</style>
</head>
<body><a class="skip" href="#contenido">Saltar al contenido principal</a><main id="contenido">
<p class="banner">{html.escape(mode)}</p>
<h1>Resultados públicos agregados del auditor Exact-KAN en ACSIncome</h1>
<section aria-labelledby="conclusiones"><h2 id="conclusiones">Conclusiones principales</h2>
<div class="decision"><p><strong>Decisión científica:</strong> {html.escape(str(summary['scientific_decision']))}.</p>
<p><strong>Decisión práctica independiente:</strong> {html.escape(str(practical['decision']))}.</p></div>
<ul>{hypothesis_items}</ul>
<p><strong>Equivalencia:</strong> H1 evalúa la conservación funcional exacta de la MLP ReLU y las derivadas casi en todas partes. Los puntos de ruptura se tratan explícitamente; H1 no demuestra por sí sola H2–H4.</p>
<p><strong>Interpretación controlada:</strong> H2 cuantifica por separado asociación y uso funcional; H3 comprueba la respuesta a una dosis conocida. El nivel q=0,5 es un nulo nominal cuya asociación finita se compara con su oráculo, no una independencia exacta asumida.</p>
<p><strong>Reproducción:</strong> H4 usa una ruta separadamente codificada para reproducir métricas y casos indefinidos. Es una comprobación interna fuerte, no una validación externa independiente.</p>
<p><strong>Hallazgos naturales:</strong> son observacionales y descriptivos. No prueban causalidad, discriminación ni contrafactuales reales, y no alteran la decisión confirmatoria.</p>
</section>
<section aria-labelledby="figuras"><h2 id="figuras">Evidencia visual</h2>
<figure><img src="figures/hypotheses.png" alt="Barras de H1 a H4; cada barra indica PASS o FAIL frente al requisito de que todas pasen."><figcaption>Las cuatro hipótesis son obligatorias; no se selecciona un subconjunto favorable.</figcaption></figure>
<figure><img src="figures/proxy_dose.png" alt="Curvas del producto entre asociación no ponderada y uso funcional ponderado frente a la dosis d para cada nivel q, con intervalos del 95 por ciento entre semillas y líneas discontinuas del oráculo."><figcaption>Media e IC descriptivo normal del 95 % entre semillas. La asociación es deliberadamente no ponderada y el efecto de uso sí usa PWGTP. Con una sola semilla, el intervalo degenera en el valor observado. Las líneas discontinuas son los oráculos registrados.</figcaption></figure>
<figure><img src="figures/natural_performance.png" alt="Exactitud ponderada por partición geográfica con intervalos del 95 por ciento entre semillas."><figcaption>Rendimiento natural observacional. No existe umbral confirmatorio para su dirección o magnitud.</figcaption></figure>
<figure><img src="figures/runtime.png" alt="Razón en escala logarítmica entre la mediana o el percentil 95 del tiempo por auditoría y su umbral máximo registrado; cada punto anota ambos tiempos."><figcaption>La línea de razón 1 representa el umbral máximo. La practicidad se decide separadamente de H1–H4.</figcaption></figure>
</section>
<section aria-labelledby="natural"><h2 id="natural">Resultados naturales observacionales</h2>
{predictive_table}
<p>Se publican {total_groups} celdas preespecificadas por partición. Hay {suppressed} filas con valores protegidos: las intersecciones con n&lt;100 se suprimen y los dos ejes marginales conservan n pero nunca publican métricas ni suma de pesos. Este control jerárquico evita reconstruir una celda pequeña restando padres y hermanas.</p>
<p class="note">Los intervalos entre semillas describen variación del entrenamiento y su cálculo normal aproximado presupone repeticiones independientes. Como todas las redes comparten datos, no representan incertidumbre poblacional ni sustituyen los pesos replicados de Census.</p>
</section>
<section aria-labelledby="descargas"><h2 id="descargas">Tablas y trazabilidad</h2>
<p>Cada tabla está disponible en <a href="tables/hypotheses.csv">CSV</a> y Parquet. Las tablas adicionales documentan las puertas H1–H4, explicaciones agregadas, ranking de proxies y coste práctico. Las fuentes numéricas de cada figura están junto a los PNG. <a href="gate_details.json">gate_details.json</a>, <a href="provenance.json">provenance.json</a>, <a href="deviation_summary.json">deviation_summary.json</a> y <a href="PUBLIC_SHA256SUMS">PUBLIC_SHA256SUMS</a> aportan trazabilidad.</p>
<p>Este paquete usa una lista cerrada: no contiene microdatos, vectores por persona, asignaciones sintéticas por fila ni modelos entrenados.</p>
</section>
<section aria-labelledby="estado"><h2 id="estado">Estado del paquete</h2>
<p><strong>Falta únicamente el informe PDF.</strong> Por ello <code>release_artifacts_complete</code> permanece en falso. CSV, Parquet, figuras, fuentes, HTML y checksums ya están presentes.</p>
</section>
<footer><p>Autor: {html.escape(str(author))}. {html.escape(str(acknowledgement))}</p></footer>
</main></body></html>"""
    _write_text_new(path, content)


def _html_predictive_table(rows: Sequence[Mapping[str, Any]]) -> str:
    selected = [row for row in rows if row["metric"] == "weighted_accuracy"]
    body = "".join(
        "<tr><th scope='row'>{}</th><td>{}</td><td>{}–{}</td><td>{}</td></tr>".format(
            html.escape(_split_label_es(str(row["split"]))),
            _format_number(row["mean"]),
            _format_number(row["ci95_low"]),
            _format_number(row["ci95_high"]),
            int(row["repetitions_complete"]),
        )
        for row in selected
    )
    return (
        "<table><caption>Exactitud ponderada agregada por partición</caption>"
        "<thead><tr><th scope='col'>Partición</th><th scope='col'>Media</th>"
        "<th scope='col'>IC 95 % entre semillas</th><th scope='col'>Repeticiones</th>"
        f"</tr></thead><tbody>{body}</tbody></table>"
    )


def _validate_subgroup_outputs(root: Path) -> None:
    manifest = _read_json(root / "release_manifest.json")
    expected_splits = tuple(str(value) for value in manifest["registered_splits"])
    observed_cells: list[tuple[str, str, tuple[int, ...]]] = []
    intersection_status: dict[str, list[tuple[Optional[int], bool, str]]] = defaultdict(list)
    csv_path = root / "tables" / "natural_subgroup_metrics.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            split = row["split"]
            axis = row["axis"]
            try:
                group = tuple(int(value.strip()) for value in row["group"].split("×"))
            except ValueError as error:
                raise ReleaseValidationError("public subgroup label is invalid") from error
            if split not in expected_splits or axis not in _REGISTERED_GROUPS:
                raise ReleaseValidationError("public subgroup axis is not registered")
            if group not in _REGISTERED_GROUPS[axis]:
                raise ReleaseValidationError("public subgroup cell is not registered")
            observed_cells.append((split, axis, group))
            n = int(row["n"]) if row["n"] else None
            marginal = axis in {"SEX", "RAC1P"}
            if marginal:
                if row["suppressed"].lower() != "true" or row[
                    "suppression_reason"
                ] != "hierarchical_disclosure_control":
                    raise ReleaseValidationError(
                        "marginal subgroup lacks hierarchical suppression"
                    )
            suppressed = row["suppressed"].lower() == "true"
            if axis == "SEX_x_RAC1P":
                intersection_status[split].append(
                    (n, suppressed, row["suppression_reason"])
                )
            if n is None or n < 100 or marginal or suppressed:
                if not suppressed:
                    raise ReleaseValidationError("small subgroup is not marked suppressed")
                for name in ("weight_sum", *_METRIC_COLUMNS):
                    if row[name] not in {"", None}:
                        raise ReleaseValidationError(
                            f"small subgroup leaks public value {name}"
                        )
    expected_cells = {
        (split, axis, group)
        for split in expected_splits
        for axis, groups in _REGISTERED_GROUPS.items()
        for group in groups
    }
    if len(observed_cells) != len(expected_cells) or set(observed_cells) != expected_cells:
        raise ReleaseValidationError("public subgroup grid is not exact")
    for split, statuses in intersection_status.items():
        primary = [value for value in statuses if value[0] is None or value[0] < 100]
        suppressed_count = sum(value[1] for value in statuses)
        if primary and suppressed_count < 2:
            raise ReleaseValidationError(
                f"intersectional complementary suppression is incomplete for {split}"
            )
        complements = [
            value
            for value in statuses
            if value[2] == "complementary_disclosure_control"
        ]
        if len(primary) == 1 and len(complements) != 1:
            raise ReleaseValidationError(
                f"intersectional complementary suppression is not exact for {split}"
            )
    try:
        import pandas as pd
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("pandas and pyarrow are required for release validation") from error
    frame = pd.read_parquet(root / "tables" / "natural_subgroup_metrics.parquet")
    small = frame[
        frame["n"].isna()
        | (frame["n"] < 100)
        | frame["axis"].isin(("SEX", "RAC1P"))
    ]
    for name in ("weight_sum", *_METRIC_COLUMNS):
        if not small[name].isna().all():
            raise ReleaseValidationError(
                f"Parquet small subgroup leaks public value {name}"
            )


def _validate_json_files(root: Path) -> None:
    for path in root.rglob("*.json"):
        payload = _read_json(path)
        _reject_forbidden_keys(payload)
        text = path.read_text(encoding="utf-8")
        if re.search(r"(?:^|[\s:,\[])NaN(?:$|[\s,}\]])", text):
            raise ReleaseValidationError(f"JSON NaN appears in {path.name}")
    summary = _read_json(root / "release_summary.json")
    if set(summary) != {
        "schema_version",
        "package_kind",
        "synthetic_smoke",
        "scientific_decision",
        "practical_decision",
        "hypotheses",
        "protocol_raw_sha256",
        "release_artifacts_complete",
        "release_artifacts_pending",
        "completed_components",
        "minimum_public_subgroup_n",
    }:
        raise ReleaseValidationError("release summary schema is not exact")
    if set(summary.get("hypotheses", {})) != {"H1", "H2", "H3", "H4"}:
        raise ReleaseValidationError("release hypothesis schema is not exact")
    gates = _read_json(root / "gate_details.json")
    if gates.get("decision") != summary.get("scientific_decision") or gates.get(
        "hypotheses"
    ) != summary.get("hypotheses"):
        raise ReleaseValidationError("public gate details disagree with summary")
    if set(gates.get("coverage", {})) != {
        "base_expected",
        "base_observed",
        "base_identities_exact",
        "controlled_expected",
        "controlled_observed",
        "controlled_identities_exact",
        "fairness_expected",
        "fairness_observed",
        "fairness_identities_exact",
    }:
        raise ReleaseValidationError("public gate coverage schema is not exact")
    provenance = _read_json(root / "provenance.json")
    if set(provenance) != {
        "schema_version",
        "private_run_hash_binding_verified",
        "private_input_sha256",
        "source",
        "environment",
        "seal_timeline",
    } or provenance.get("private_run_hash_binding_verified") is not True:
        raise ReleaseValidationError("public provenance schema is not exact")
    common_hashes = {
        "protocol",
        "source_provenance",
        "environment",
        "scientific_summary",
        "scientific_gates",
        "practical_gates",
        "timing",
        "base_aggregate_evidence",
        "controlled_aggregate_evidence",
        "fairness_reproduction_evidence",
        "deviation_log",
    }
    seal_timeline = provenance.get("seal_timeline")
    if not isinstance(seal_timeline, Mapping):
        raise ReleaseValidationError("public seal timeline is missing")
    if seal_timeline == {"status": "not_applicable_synthetic_smoke"}:
        expected_hashes = common_hashes
    else:
        expected_hashes = common_hashes | {
            "initial_seal_manifest",
            "initial_seal_evidence",
            "initial_seal_api_snapshot",
            "preunlock_seal_manifest",
            "preunlock_seal_evidence",
            "preunlock_seal_api_snapshot",
        }
        _validate_public_seal_timeline_schema(seal_timeline)
    if set(provenance.get("private_input_sha256", {})) != expected_hashes:
        raise ReleaseValidationError("public provenance hash binding is incomplete")
    if any(
        re.fullmatch(r"[0-9a-f]{64}", str(value)) is None
        for value in provenance["private_input_sha256"].values()
    ):
        raise ReleaseValidationError("public provenance contains an invalid hash")
    deviations = _read_json(root / "deviation_summary.json")
    if set(deviations) != {
        "schema_version",
        "contains_row_level_records",
        "deviation_count",
        "counts_by_kind",
        "status",
    }:
        raise ReleaseValidationError("deviation summary schema is not exact")
    if deviations.get("contains_row_level_records") is not False:
        raise ReleaseValidationError("deviation summary claims row-level content")


def _validate_public_seal_timeline_schema(timeline: Mapping[str, Any]) -> None:
    if set(timeline) != {
        "status",
        "ordering_verified",
        "initial_seal",
        "preunlock_seal",
    } or timeline.get("status") != "verified_public_sequence" or timeline.get(
        "ordering_verified"
    ) is not True:
        raise ReleaseValidationError("public seal timeline schema is invalid")
    initial = timeline.get("initial_seal")
    preunlock = timeline.get("preunlock_seal")
    if not isinstance(initial, Mapping) or set(initial) != {
        "zenodo_record_id",
        "zenodo_doi",
        "record_url",
        "published_utc",
        "external_seal_manifest_sha256",
        "public_evidence_sha256",
        "api_response_sha256",
        "protocol_sha256",
        "code_commit",
        "code_tag",
    }:
        raise ReleaseValidationError("public initial-seal projection is invalid")
    if not isinstance(preunlock, Mapping) or set(preunlock) != {
        "zenodo_record_id",
        "zenodo_doi",
        "record_url",
        "published_utc",
        "preunlock_manifest_sha256",
        "attached_manifest_sha256",
        "public_evidence_sha256",
        "api_response_sha256",
        "protocol_sha256",
        "checkpoint_manifest_sha256",
        "checkpoint_set_sha256",
        "code_commit",
        "code_tag",
    }:
        raise ReleaseValidationError("public pre-unlock projection is invalid")
    if (
        initial.get("protocol_sha256") != preunlock.get("protocol_sha256")
        or initial.get("code_commit") != preunlock.get("code_commit")
        or initial.get("code_tag") != preunlock.get("code_tag")
        or preunlock.get("preunlock_manifest_sha256")
        != preunlock.get("attached_manifest_sha256")
        or _public_timestamp(initial.get("published_utc"), "initial public timestamp")
        > _public_timestamp(
            preunlock.get("published_utc"), "pre-unlock public timestamp"
        )
    ):
        raise ReleaseValidationError("public seal timeline bindings disagree")
    for item, record_label in (
        (initial, "initial"),
        (preunlock, "pre-unlock"),
    ):
        record_id = _positive_record_id(
            item.get("zenodo_record_id"), f"{record_label} record id"
        )
        doi = f"10.5281/zenodo.{record_id}"
        if item.get("zenodo_doi") != doi or item.get(
            "record_url"
        ) != f"https://zenodo.org/records/{record_id}":
            raise ReleaseValidationError(
                f"public {record_label} record projection is invalid"
            )
    hash_keys = {
        "external_seal_manifest_sha256",
        "public_evidence_sha256",
        "api_response_sha256",
        "protocol_sha256",
        "preunlock_manifest_sha256",
        "attached_manifest_sha256",
        "checkpoint_manifest_sha256",
        "checkpoint_set_sha256",
    }
    for item in (initial, preunlock):
        for key in hash_keys & set(item):
            if re.fullmatch(r"[0-9a-f]{64}", str(item[key])) is None:
                raise ReleaseValidationError(
                    f"public seal timeline hash {key} is invalid"
                )


def _validate_release_manifest_axes(manifest: Mapping[str, Any]) -> None:
    splits = manifest.get("registered_splits")
    if not isinstance(splits, list) or splits != ["CA_test", "TX", "IN", "NY"]:
        raise ReleaseValidationError("public registered split list is invalid")
    for key in ("registered_association_levels_q", "registered_use_levels_d"):
        values = manifest.get(key)
        if (
            not isinstance(values, list)
            or not values
            or len(set(values)) != len(values)
            or not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                for value in values
            )
        ):
            raise ReleaseValidationError(f"public registered axis {key} is invalid")


def _validate_table_pairs(root: Path, manifest: Mapping[str, Any]) -> None:
    try:
        import pandas as pd
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("pandas and pyarrow are required for release validation") from error
    table_rows: dict[str, list[dict[str, str]]] = {}
    for name, columns in _TABLE_COLUMNS.items():
        csv_path = root / "tables" / f"{name}.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != columns:
                raise ReleaseValidationError(f"CSV schema mismatch for {name}")
            csv_rows = list(reader)
        frame = pd.read_parquet(root / "tables" / f"{name}.parquet")
        if tuple(str(value) for value in frame.columns) != columns:
            raise ReleaseValidationError(f"Parquet schema mismatch for {name}")
        if len(frame) != len(csv_rows):
            raise ReleaseValidationError(f"CSV/Parquet row count mismatch for {name}")
        for index, csv_row in enumerate(csv_rows):
            for column in columns:
                if not _csv_parquet_cells_equal(
                    csv_row[column], frame.iloc[index][column]
                ):
                    raise ReleaseValidationError(
                        f"CSV/Parquet value mismatch for {name}.{column}"
                    )
        table_rows[name] = csv_rows

    splits = set(str(value) for value in manifest["registered_splits"])
    q_values = {
        float(value) for value in manifest["registered_association_levels_q"]
    }
    d_values = {float(value) for value in manifest["registered_use_levels_d"]}
    predictive = table_rows["natural_predictive_metrics"]
    expected_predictive = {
        (split, metric)
        for split in splits
        for metric in (
            "weighted_cross_entropy",
            "weighted_roc_auc",
            "weighted_brier_score",
            "weighted_accuracy",
            "weighted_selection_rate",
        )
    }
    observed_predictive = [(row["split"], row["metric"]) for row in predictive]
    if (
        len(observed_predictive) != len(expected_predictive)
        or set(observed_predictive) != expected_predictive
    ):
        raise ReleaseValidationError("predictive table grid is not exact")
    controlled = table_rows["controlled_metrics"]
    metric_names = {
        "auditor_abs_phi",
        "weighted_margin_toggle",
        "weighted_probability_toggle",
        "weighted_decision_flip_rate",
        "unweighted_association_times_weighted_use_score",
    }
    expected_controlled = {
        (q, d, metric) for q in q_values for d in d_values for metric in metric_names
    }
    observed_controlled = [
        (float(row["q"]), float(row["d"]), row["metric"])
        for row in controlled
    ]
    if (
        len(observed_controlled) != len(expected_controlled)
        or set(observed_controlled) != expected_controlled
    ):
        raise ReleaseValidationError("controlled public table grid is not exact")
    if any(row["split"] not in splits for row in table_rows["fidelity_metrics"]):
        raise ReleaseValidationError("fidelity table contains an unregistered split")
    if any(
        row["split"] not in splits
        for row in table_rows["explanation_summaries"]
    ):
        raise ReleaseValidationError("explanation table contains an unregistered split")

    for figure, table_name in _FIGURE_SOURCE_TABLE.items():
        source_path = root / "figures" / f"{figure}_source.csv"
        with source_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != _TABLE_COLUMNS[table_name]:
                raise ReleaseValidationError(
                    f"figure source schema mismatch for {figure}"
                )
            rows = list(reader)
        if figure == "hypotheses" and rows != table_rows["hypotheses"]:
            raise ReleaseValidationError("hypothesis figure source differs from table")
        if figure == "runtime" and rows != table_rows["runtime_metrics"]:
            raise ReleaseValidationError("runtime figure source differs from table")
        if figure == "proxy_dose":
            expected = [
                row
                for row in table_rows["controlled_metrics"]
                if row["metric"]
                == "unweighted_association_times_weighted_use_score"
            ]
            if rows != expected:
                raise ReleaseValidationError("proxy figure source differs from table")
        if figure == "natural_performance":
            expected = [
                row
                for row in table_rows["natural_predictive_metrics"]
                if row["metric"] == "weighted_accuracy"
            ]
            if rows != expected:
                raise ReleaseValidationError("performance figure source differs from table")


def _csv_parquet_cells_equal(csv_value: str, parquet_value: Any) -> bool:
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover
        return False
    if pd.isna(parquet_value):
        return csv_value == ""
    if isinstance(parquet_value, (bool, np.bool_)):
        return csv_value.lower() == str(bool(parquet_value)).lower()
    if isinstance(parquet_value, (int, float, np.integer, np.floating)):
        try:
            converted = float(csv_value)
        except ValueError:
            return False
        return math.isfinite(converted) and math.isclose(
            converted,
            float(parquet_value),
            rel_tol=1e-12,
            abs_tol=1e-15,
        )
    return csv_value == str(parquet_value)


def _validate_html_report(path: Path) -> None:
    payload = path.read_text(encoding="utf-8")
    required = (
        '<html lang="es">',
        "Conclusiones principales",
        "Equivalencia",
        "Decisión práctica independiente",
        "Hallazgos naturales",
        "control jerárquico",
        "gate_details.json",
        "provenance.json",
        "deviation_summary.json",
    )
    if any(value not in payload for value in required):
        raise ReleaseValidationError("HTML report omits required public content")
    if payload.index("Conclusiones principales") > payload.index("Evidencia visual"):
        raise ReleaseValidationError("HTML conclusions do not appear first")
    if re.search(r"<(?:script|iframe|object|embed)\b", payload, re.IGNORECASE):
        raise ReleaseValidationError("HTML report contains active embedded content")
    sources = re.findall(r'<img\s+src="([^"]+)"[^>]*\salt="([^"]*)"', payload)
    expected = {(f"figures/{name}.png") for name in _FIGURE_NAMES}
    if {source for source, _ in sources} != expected or any(
        not alternative.strip() for _, alternative in sources
    ):
        raise ReleaseValidationError("HTML image references or alternatives are invalid")


def _validate_png_files(root: Path) -> None:
    try:
        from PIL import Image
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("Pillow is required for PNG validation") from error
    for name in _FIGURE_NAMES:
        path = root / "figures" / f"{name}.png"
        with Image.open(path) as opened:
            opened.verify()
        with Image.open(path) as opened:
            opened.load()
            if opened.format != "PNG" or opened.width < 1_000 or opened.height < 500:
                raise ReleaseValidationError(f"PNG figure {name} is invalid")
            if opened.info:
                raise ReleaseValidationError(f"PNG figure {name} contains metadata")


def _validate_invalidation_record(
    invalidation: Mapping[str, Any],
    protocol: Mapping[str, Any],
    inputs: Mapping[str, Path],
) -> None:
    _validate_public_invalidation_record(invalidation)
    if invalidation.get("protocol_raw_sha256") != _sha256_file(
        inputs["frozen_protocol.json"]
    ):
        raise ReleaseValidationError("invalidation does not bind protocol bytes")
    design = invalidation["registered_design"]
    state = protocol.get("protocol_state")
    smoke = isinstance(state, Mapping) and state.get("smoke_test") is True
    splits = (
        list(protocol.get("smoke_test", {}).get("expected_evaluation_splits", ()))
        if smoke
        else ["CA_test", "TX", "IN", "NY"]
    )
    expected_design = {
        "training_seeds": list(protocol["model_training"]["training_seeds"]),
        "proxy_seeds": list(protocol["controlled_proxy_oracle"]["proxy_seeds"]),
        "splits": splits,
        "association_levels_q": list(
            protocol["controlled_proxy_oracle"]["association_levels_q"]
        ),
        "use_levels_margin_toggle_d": list(
            protocol["controlled_proxy_oracle"]["use_levels_margin_toggle_d"]
        ),
        "expected_base_records": len(
            protocol["model_training"]["training_seeds"]
        )
        * len(splits),
        "expected_controlled_records": len(
            protocol["model_training"]["training_seeds"]
        )
        * len(protocol["controlled_proxy_oracle"]["association_levels_q"])
        * len(protocol["controlled_proxy_oracle"]["use_levels_margin_toggle_d"]),
    }
    if design != expected_design or invalidation.get("synthetic_smoke") is not smoke:
        raise ReleaseValidationError(
            "invalidation identities differ from the frozen protocol"
        )
    if invalidation.get("reason_code") == "CHECKPOINT_INCOMPLETE":
        checkpoint_path = inputs.get("checkpoint_manifest.json")
        if checkpoint_path is None:
            raise ReleaseValidationError(
                "checkpoint invalidation lacks its aggregate manifest"
            )
        checkpoint = _read_json(checkpoint_path)
        entries = checkpoint.get("entries")
        if not isinstance(entries, list):
            raise ReleaseValidationError("checkpoint manifest entries are invalid")
        observed_failed = sorted(
            int(item["seed"])
            for item in entries
            if isinstance(item, Mapping) and item.get("status") != "complete"
        )
        if observed_failed != sorted(invalidation["failed_training_seeds"]):
            raise ReleaseValidationError(
                "checkpoint failure count/seeds differ from invalidation"
            )


def _validate_public_invalidation_record(
    invalidation: Mapping[str, Any],
) -> None:
    expected_fields = {
        "schema_version",
        "kind",
        "decision",
        "stage",
        "reason_code",
        "created_utc",
        "synthetic_smoke",
        "protocol_raw_sha256",
        "held_out_evaluation_opened",
        "public_diagnostic_contains_free_text",
        "failed_training_seeds",
        "completed_base_identities",
        "completed_controlled_identities",
        "failure_counts",
        "observed_before_terminal_failure",
        "registered_design",
    }
    if set(invalidation) != expected_fields:
        raise ReleaseValidationError("invalidation record schema is not exact")
    stage_reasons = {
        "protocol_verification": {"PROTOCOL_INTEGRITY_FAILURE"},
        "initial_seal_verification": {"INITIAL_PUBLIC_SEAL_DENIED"},
        "source_prerequisites": {"SOURCE_PREREQUISITE_FAILURE"},
        "training": {"CHECKPOINT_INCOMPLETE"},
        "preunlock_manifest": {"PREUNLOCK_MANIFEST_FAILURE"},
        "preunlock_verification": {"PUBLIC_PREUNLOCK_SEAL_DENIED"},
        "unlock_integrity": {"UNLOCK_INTEGRITY_FAILURE"},
        "evaluation": {"POST_UNLOCK_EVALUATION_FAILURE"},
    }
    terminal = invalidation.get("kind") == (
        "exactkan_acs_post_unlock_terminal_failure"
    )
    if (
        invalidation.get("kind")
        not in {
            "exactkan_acs_pre_evaluation_invalidation",
            "exactkan_acs_post_unlock_terminal_failure",
        }
        or invalidation.get("decision") != "PROTOCOL_INVALIDATED"
        or invalidation.get("reason_code")
        not in stage_reasons.get(str(invalidation.get("stage")), set())
        or invalidation.get("held_out_evaluation_opened") is not terminal
        or invalidation.get("public_diagnostic_contains_free_text") is not False
        or re.fullmatch(
            r"[0-9a-f]{64}", str(invalidation.get("protocol_raw_sha256"))
        )
        is None
    ):
        raise ReleaseValidationError("invalidation record contains invalid values")
    _public_timestamp(invalidation.get("created_utc"), "invalidation timestamp")
    failed = invalidation.get("failed_training_seeds")
    completed_base = invalidation.get("completed_base_identities")
    completed_controlled = invalidation.get("completed_controlled_identities")
    counts = invalidation.get("failure_counts")
    observed = invalidation.get("observed_before_terminal_failure")
    design = invalidation.get("registered_design")
    if (
        not isinstance(failed, list)
        or any(isinstance(value, bool) or not isinstance(value, int) for value in failed)
        or len(set(failed)) != len(failed)
        or not isinstance(counts, Mapping)
        or set(counts) != {"failed_training_seeds"}
        or counts.get("failed_training_seeds") != len(failed)
        or not isinstance(completed_base, list)
        or not isinstance(completed_controlled, list)
        or not isinstance(observed, Mapping)
        or set(observed)
        != {"base_records", "controlled_records", "fairness_records"}
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in observed.values()
        )
        or not isinstance(design, Mapping)
        or set(design)
        != {
            "training_seeds",
            "proxy_seeds",
            "splits",
            "association_levels_q",
            "use_levels_margin_toggle_d",
            "expected_base_records",
            "expected_controlled_records",
        }
    ):
        raise ReleaseValidationError("invalidation aggregate counts are invalid")
    training = design["training_seeds"]
    proxy = design["proxy_seeds"]
    splits = design["splits"]
    q_values = design["association_levels_q"]
    d_values = design["use_levels_margin_toggle_d"]
    if (
        not isinstance(training, list)
        or not isinstance(proxy, list)
        or len(training) == 0
        or len(training) != len(proxy)
        or len(set(training)) != len(training)
        or len(set(proxy)) != len(proxy)
        or not isinstance(splits, list)
        or not splits
        or len(set(splits)) != len(splits)
        or any(split not in _SPLIT_LABELS_ES for split in splits)
        or not isinstance(q_values, list)
        or not isinstance(d_values, list)
        or not q_values
        or not d_values
        or len(set(q_values)) != len(q_values)
        or len(set(d_values)) != len(d_values)
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in (*q_values, *d_values)
        )
        or design["expected_base_records"] != len(training) * len(splits)
        or design["expected_controlled_records"]
        != len(training) * len(q_values) * len(d_values)
        or not set(failed).issubset(set(training))
    ):
        raise ReleaseValidationError("invalidation registered design is invalid")
    if invalidation.get("reason_code") == "CHECKPOINT_INCOMPLETE" and not failed:
        raise ReleaseValidationError("checkpoint invalidation lacks a failed seed")
    expected_base_identities = {
        (rep, int(seed), str(split))
        for rep, seed in enumerate(training)
        for split in splits
    }
    expected_controlled_identities = {
        (rep, int(seed), int(proxy_seed), float(q), float(d))
        for rep, (seed, proxy_seed) in enumerate(zip(training, proxy))
        for q in q_values
        for d in d_values
    }
    try:
        observed_completed_base = [
            (int(item["repetition"]), int(item["seed"]), str(item["split"]))
            for item in completed_base
        ]
        observed_completed_controlled = [
            (
                int(item["repetition"]),
                int(item["training_seed"]),
                int(item["proxy_seed"]),
                float(item["q"]),
                float(item["d"]),
            )
            for item in completed_controlled
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise ReleaseValidationError(
            "terminal completed identities are malformed"
        ) from error
    if (
        len(observed_completed_base) != len(set(observed_completed_base))
        or not set(observed_completed_base).issubset(expected_base_identities)
        or len(observed_completed_controlled)
        != len(set(observed_completed_controlled))
        or not set(observed_completed_controlled).issubset(
            expected_controlled_identities
        )
        or len(observed_completed_base) > observed["base_records"]
        or len(observed_completed_controlled) > observed["controlled_records"]
    ):
        raise ReleaseValidationError("terminal completed identity set is invalid")
    if not terminal and (
        completed_base
        or completed_controlled
        or any(int(value) != 0 for value in observed.values())
    ):
        raise ReleaseValidationError(
            "pre-evaluation invalidation cannot claim observed evaluation rows"
        )


def _invalidation_provenance(
    inputs: Mapping[str, Path],
    protocol: Mapping[str, Any],
    invalidation: Mapping[str, Any],
) -> dict[str, Any]:
    hashes = {
        (
            "evaluation_release_receipt"
            if name == "test_release_token.json"
            else name
        ): _sha256_file(path)
        for name, path in inputs.items()
        if name != "SHA256SUMS"
    }
    synthetic = bool(invalidation["synthetic_smoke"])
    initial_names = {
        "acs_initial_seal_manifest.json",
        "acs_initial_zenodo_evidence.json",
        "acs_initial_zenodo_record.json",
    }
    if synthetic:
        initial: dict[str, Any] = {
            "status": "not_applicable_synthetic_smoke"
        }
    elif initial_names.issubset(inputs):
        initial = _validated_initial_invalidation_projection(inputs, protocol)
    else:
        initial = {"status": "unavailable_before_failure"}
    preunlock_manifest = inputs.get("acs_preunlock_seal_manifest.json")
    preunlock_evidence_names = {
        "preunlock_evidence/acs_preunlock_zenodo_evidence.json",
        "preunlock_evidence/acs_preunlock_zenodo_record.json",
    }
    if synthetic:
        preunlock: dict[str, Any] = {
            "status": "not_applicable_synthetic_smoke"
        }
    elif preunlock_manifest is None:
        preunlock = {"status": "not_created_before_failure"}
    elif preunlock_evidence_names.issubset(inputs) and initial_names.issubset(inputs):
        timeline = _validated_public_seal_timeline(
            inputs,
            protocol,
            require_release_receipt=bool(
                invalidation["held_out_evaluation_opened"]
            ),
        )
        preunlock = {"status": "verified", **timeline["preunlock_seal"]}
    else:
        preunlock = {
            "status": "manifest_created_public_verification_failed",
            "preunlock_manifest_sha256": _sha256_file(preunlock_manifest),
        }
    return {
        "schema_version": "1.0",
        "private_run_hash_binding_verified": True,
        "private_input_sha256": dict(sorted(hashes.items())),
        "protocol_sha256": invalidation["protocol_raw_sha256"],
        "source_provenance": (
            {
                "status": "available",
                "sha256": hashes["source_manifest.json"],
            }
            if "source_manifest.json" in hashes
            else {"status": "unavailable_before_failure"}
        ),
        "environment_provenance": (
            {
                "status": "available",
                "sha256": hashes["environment_manifest.json"],
            }
            if "environment_manifest.json" in hashes
            else {"status": "unavailable_before_failure"}
        ),
        "initial_public_seal": initial,
        "preunlock_public_seal": preunlock,
    }


def _validated_initial_invalidation_projection(
    inputs: Mapping[str, Path],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    seal_path = inputs["acs_initial_seal_manifest.json"]
    evidence_path = inputs["acs_initial_zenodo_evidence.json"]
    api_path = inputs["acs_initial_zenodo_record.json"]
    seal = _read_json(seal_path)
    evidence = _read_json(evidence_path)
    api = _read_json(api_path)
    protocol_hash = _sha256_file(inputs["frozen_protocol.json"])
    record_id = _positive_record_id(
        evidence.get("zenodo_record_id"), "initial Zenodo record id"
    )
    doi = f"10.5281/zenodo.{record_id}"
    if (
        seal.get("protocol_sha256") != protocol_hash
        or seal.get("protocol_id") != protocol.get("protocol_id")
        or seal.get("publication_verification_transport") != "official_network"
        or evidence.get("kind") != "exactkan_acs_initial_zenodo_evidence"
        or evidence.get("zenodo_doi") != doi
        or evidence.get("published_utc") != seal.get("trusted_timestamp_utc")
        or evidence.get("verification_transport") != "official_network"
        or seal.get("timestamp_record_url_or_doi")
        not in {doi, f"https://doi.org/{doi}"}
    ):
        raise ReleaseValidationError("initial invalidation provenance is invalid")
    _validate_api_snapshot_binding(
        evidence,
        api,
        api_path,
        record_id=record_id,
        doi=doi,
    )
    _validate_complete_initial_publication_components(protocol, evidence, api)
    return {
        "status": "verified",
        "zenodo_record_id": record_id,
        "zenodo_doi": doi,
        "record_url": f"https://zenodo.org/records/{record_id}",
        "published_utc": str(evidence["published_utc"]),
        "external_seal_manifest_sha256": _sha256_file(seal_path),
        "public_evidence_sha256": _sha256_file(evidence_path),
        "api_response_sha256": str(evidence["api_response_sha256"]),
        "protocol_sha256": protocol_hash,
        "code_commit": str(seal["code_commit"]),
        "code_tag": str(seal["code_tag"]),
    }


def _validate_invalidation_provenance(
    provenance: Mapping[str, Any],
    invalidation: Mapping[str, Any],
) -> None:
    if set(provenance) != {
        "schema_version",
        "private_run_hash_binding_verified",
        "private_input_sha256",
        "protocol_sha256",
        "source_provenance",
        "environment_provenance",
        "initial_public_seal",
        "preunlock_public_seal",
    } or (
        provenance.get("private_run_hash_binding_verified") is not True
        or provenance.get("protocol_sha256")
        != invalidation.get("protocol_raw_sha256")
    ):
        raise ReleaseValidationError("invalidation provenance schema is invalid")
    hashes = provenance.get("private_input_sha256")
    if not isinstance(hashes, Mapping) or any(
        not isinstance(key, str)
        or re.fullmatch(r"[0-9a-f]{64}", str(value)) is None
        for key, value in hashes.items()
    ):
        raise ReleaseValidationError("invalidation provenance hashes are invalid")
    for key in ("source_provenance", "environment_provenance"):
        value = provenance.get(key)
        if not isinstance(value, Mapping) or value.get("status") not in {
            "available",
            "unavailable_before_failure",
        }:
            raise ReleaseValidationError("invalidation provenance status is invalid")
        if value.get("status") == "available" and (
            set(value) != {"status", "sha256"}
            or re.fullmatch(r"[0-9a-f]{64}", str(value.get("sha256"))) is None
        ):
            raise ReleaseValidationError("available provenance hash is invalid")
        if value.get("status") != "available" and set(value) != {"status"}:
            raise ReleaseValidationError("unavailable provenance schema is invalid")
    initial = provenance.get("initial_public_seal")
    preunlock = provenance.get("preunlock_public_seal")
    if not isinstance(initial, Mapping) or not isinstance(preunlock, Mapping):
        raise ReleaseValidationError("invalidation seal provenance is missing")
    allowed_initial_status = {
        "not_applicable_synthetic_smoke",
        "unavailable_before_failure",
        "verified",
    }
    allowed_preunlock_status = {
        "not_applicable_synthetic_smoke",
        "not_created_before_failure",
        "manifest_created_public_verification_failed",
        "verified",
    }
    if initial.get("status") not in allowed_initial_status or preunlock.get(
        "status"
    ) not in allowed_preunlock_status:
        raise ReleaseValidationError("invalidation seal status is invalid")
    if initial.get("status") == "verified":
        projection = dict(initial)
        projection.pop("status")
        _validate_public_seal_timeline_schema(
            {
                "status": "verified_public_sequence",
                "ordering_verified": True,
                "initial_seal": projection,
                # Reuse the exact initial projection check only when the
                # second seal is also verified; otherwise validate fields here.
                "preunlock_seal": (
                    {key: value for key, value in preunlock.items() if key != "status"}
                    if preunlock.get("status") == "verified"
                    else {
                        "zenodo_record_id": 1,
                        "zenodo_doi": "10.5281/zenodo.1",
                        "record_url": "https://zenodo.org/records/1",
                        "published_utc": projection["published_utc"],
                        "preunlock_manifest_sha256": "0" * 64,
                        "attached_manifest_sha256": "0" * 64,
                        "public_evidence_sha256": "0" * 64,
                        "api_response_sha256": "0" * 64,
                        "protocol_sha256": projection["protocol_sha256"],
                        "checkpoint_manifest_sha256": "0" * 64,
                        "checkpoint_set_sha256": "0" * 64,
                        "code_commit": projection["code_commit"],
                        "code_tag": projection["code_tag"],
                    }
                ),
            }
        )
    elif set(initial) != {"status"}:
        raise ReleaseValidationError("unavailable initial seal schema is invalid")
    if preunlock.get("status") == "manifest_created_public_verification_failed":
        if set(preunlock) != {"status", "preunlock_manifest_sha256"} or re.fullmatch(
            r"[0-9a-f]{64}", str(preunlock.get("preunlock_manifest_sha256"))
        ) is None:
            raise ReleaseValidationError("failed pre-unlock projection is invalid")
    elif preunlock.get("status") not in {"verified"} and set(preunlock) != {"status"}:
        raise ReleaseValidationError("unavailable pre-unlock schema is invalid")


def _validate_invalidation_table_pair(
    root: Path,
    name: str,
    *,
    expected_count: int,
) -> None:
    try:
        import pandas as pd
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("pandas and pyarrow are required") from error
    columns = _INVALIDATION_TABLE_COLUMNS[name]
    with (root / "tables" / f"{name}.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != columns:
            raise ReleaseValidationError("invalidation CSV schema is invalid")
        csv_rows = list(reader)
    frame = pd.read_parquet(root / "tables" / f"{name}.parquet")
    if tuple(str(value) for value in frame.columns) != columns or len(frame) != len(
        csv_rows
    ) or len(frame) != expected_count:
        raise ReleaseValidationError("invalidation table shape is invalid")
    for index, csv_row in enumerate(csv_rows):
        for column in columns:
            if not _csv_parquet_cells_equal(csv_row[column], frame.iloc[index][column]):
                raise ReleaseValidationError(
                    f"invalidation CSV/Parquet mismatch for {name}.{column}"
                )
    metric_columns = columns[4:] if name == "base_expected_grid" else columns[6:]
    if any(csv_row[column] != "" for csv_row in csv_rows for column in metric_columns):
        raise ReleaseValidationError("invalidation scientific metrics must all be NA")
    allowed_statuses = {
        "COMPLETED_BEFORE_TERMINAL_FAILURE",
        "FAILED_OR_NOT_EVALUATED_PROTOCOL_INVALIDATED",
    }
    if any(csv_row["status"] not in allowed_statuses for csv_row in csv_rows):
        raise ReleaseValidationError("invalidation grid status is invalid")


def _validate_invalidation_grid_identities(
    root: Path,
    invalidation: Mapping[str, Any],
) -> None:
    design = invalidation["registered_design"]
    with (root / "tables/base_expected_grid.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        base = list(csv.DictReader(handle))
    expected_base = {
        (str(rep), str(seed), split)
        for rep, seed in enumerate(design["training_seeds"])
        for split in design["splits"]
    }
    observed_base = [
        (row["repetition"], row["training_seed"], row["split"]) for row in base
    ]
    if len(observed_base) != len(expected_base) or set(observed_base) != expected_base:
        raise ReleaseValidationError("invalidation base identities are not exact")
    completed_base = {
        (str(item["repetition"]), str(item["seed"]), str(item["split"]))
        for item in invalidation["completed_base_identities"]
    }
    if any(
        row["status"]
        != (
            "COMPLETED_BEFORE_TERMINAL_FAILURE"
            if (row["repetition"], row["training_seed"], row["split"])
            in completed_base
            else "FAILED_OR_NOT_EVALUATED_PROTOCOL_INVALIDATED"
        )
        for row in base
    ):
        raise ReleaseValidationError("invalidation base status mapping is invalid")
    with (root / "tables/controlled_expected_grid.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        controlled = list(csv.DictReader(handle))
    expected_controlled = {
        (str(rep), str(seed), str(proxy), float(q), float(d))
        for rep, (seed, proxy) in enumerate(
            zip(design["training_seeds"], design["proxy_seeds"])
        )
        for q in design["association_levels_q"]
        for d in design["use_levels_margin_toggle_d"]
    }
    observed_controlled = [
        (
            row["repetition"],
            row["training_seed"],
            row["proxy_seed"],
            float(row["q"]),
            float(row["d"]),
        )
        for row in controlled
    ]
    if len(observed_controlled) != len(expected_controlled) or set(
        observed_controlled
    ) != expected_controlled:
        raise ReleaseValidationError("invalidation controlled identities are not exact")
    completed_controlled = {
        (
            str(item["repetition"]),
            str(item["training_seed"]),
            str(item["proxy_seed"]),
            float(item["q"]),
            float(item["d"]),
        )
        for item in invalidation["completed_controlled_identities"]
    }
    if any(
        row["status"]
        != (
            "COMPLETED_BEFORE_TERMINAL_FAILURE"
            if (
                row["repetition"],
                row["training_seed"],
                row["proxy_seed"],
                float(row["q"]),
                float(row["d"]),
            )
            in completed_controlled
            else "FAILED_OR_NOT_EVALUATED_PROTOCOL_INVALIDATED"
        )
        for row in controlled
    ):
        raise ReleaseValidationError(
            "invalidation controlled status mapping is invalid"
        )


def _write_invalidation_html(
    path: Path,
    invalidation: Mapping[str, Any],
) -> None:
    stage = html.escape(str(invalidation["stage"]))
    reason = html.escape(str(invalidation["reason_code"]))
    access_sentence = (
        "La evaluación reservada se abrió, pero la ejecución terminó con un "
        "fallo terminal; las hipótesis H1–H4 no se consideran evaluadas."
        if invalidation.get("held_out_evaluation_opened") is True
        else "La evaluación reservada no se abrió y las hipótesis H1–H4 no fueron evaluadas."
    )
    content = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ejecución ACSIncome invalidada</title>
<style>body{{font:17px/1.6 system-ui,sans-serif;max-width:900px;margin:auto;padding:2rem;color:#172033}}main{{border:2px solid #b42318;padding:2rem;border-radius:12px}}code{{background:#fee2e2;padding:.15rem .3rem}}a{{color:#075985}}</style></head>
<body><main><h1>Conclusión principal: protocolo invalidado</h1>
<p><strong>Decisión:</strong> <code>PROTOCOL_INVALIDATED</code>.</p>
<p>{html.escape(access_sentence)}</p>
<p><strong>Fase:</strong> <code>{stage}</code>. <strong>Código agregado:</strong> <code>{reason}</code>.</p>
<p>No se publica el mensaje de excepción, ninguna ruta local ni datos por persona. Las tablas <a href="tables/base_expected_grid.csv">base</a> y <a href="tables/controlled_expected_grid.csv">controlada</a> materializan todas las identidades registradas con métricas NA.</p>
<p>La <a href="provenance.json">procedencia</a>, el <a href="protocol_invalidation.json">registro de invalidación</a> y <a href="PUBLIC_SHA256SUMS">los checksums públicos</a> permiten auditar el resultado negativo.</p>
</main></body></html>"""
    _write_text_new(path, content)


def _validate_invalidation_public_tree(
    root: Path,
    *,
    require_checksums: bool,
) -> None:
    if not root.is_dir():
        raise ReleaseValidationError("public invalidation directory is missing")
    observed: set[str] = set()
    for path in root.rglob("*"):
        details = path.lstat()
        if stat.S_ISLNK(details.st_mode):
            raise ReleaseValidationError("public invalidation cannot contain symlinks")
        if path.is_dir():
            continue
        if not stat.S_ISREG(details.st_mode):
            raise ReleaseValidationError("public invalidation has a special file")
        observed.add(path.relative_to(root).as_posix())
    expected = set(_INVALIDATION_PUBLIC_ALLOWLIST)
    if not require_checksums:
        expected.remove("PUBLIC_SHA256SUMS")
    if observed != expected:
        raise ReleaseValidationError("public invalidation allowlist mismatch")
    for path in root.rglob("*.csv"):
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                for value in row:
                    _reject_csv_formula(value, context=path.name)


def _validate_invalidation_html(path: Path) -> None:
    payload = path.read_text(encoding="utf-8")
    required = (
        '<html lang="es">',
        "Conclusión principal",
        "PROTOCOL_INVALIDATED",
        "H1–H4 no",
        "provenance.json",
        "PUBLIC_SHA256SUMS",
    )
    if any(value not in payload for value in required):
        raise ReleaseValidationError("invalidation HTML omits required content")
    if re.search(r"<(?:script|iframe|object|embed)\b", payload, re.IGNORECASE):
        raise ReleaseValidationError("invalidation HTML contains active content")


def _scan_public_text(root: Path) -> None:
    forbidden = (
        "person_tokens",
        "household_tokens",
        "inputs_raw",
        "serialno",
        "sporder",
        "assignment_sha256",
        "table_a_by_z",
        "test_release_token",
        "checkpoints/",
        "records/",
    )
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() in {".png", ".parquet"}:
            continue
        payload = path.read_text(encoding="utf-8", errors="strict").lower()
        if any(value in payload for value in forbidden):
            raise ReleaseValidationError(
                f"forbidden private text appears in {path.name}"
            )


def _validate_public_tree(root: Path, *, require_checksums: bool) -> None:
    if not root.is_dir():
        raise ReleaseValidationError("public output directory is missing")
    observed: set[str] = set()
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        details = path.lstat()
        if stat.S_ISLNK(details.st_mode):
            raise ReleaseValidationError("public release cannot contain symlinks")
        if path.is_dir():
            continue
        if not stat.S_ISREG(details.st_mode):
            raise ReleaseValidationError("public release contains a special file")
        observed.add(relative)
        if _FORBIDDEN_FILENAMES.search(path.name):
            raise ReleaseValidationError(f"forbidden public filename: {relative}")
    expected = set(_PUBLIC_ALLOWLIST)
    if not require_checksums:
        expected.remove("PUBLIC_SHA256SUMS")
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ReleaseValidationError(
            f"public allowlist mismatch; missing={missing}, extra={extra}"
        )
    for path in root.rglob("*.csv"):
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
            for key in header:
                if key.lower() in _FORBIDDEN_KEYS:
                    raise ReleaseValidationError(f"forbidden CSV field: {key}")
                _reject_csv_formula(key, context=path.name)
            for row in reader:
                for value in row:
                    _reject_csv_formula(value, context=path.name)


def _write_public_sha256s(root: Path) -> None:
    destination = root / "PUBLIC_SHA256SUMS"
    rows = [
        f"{_sha256_file(path)}  {path.relative_to(root).as_posix()}"
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != destination
    ]
    _write_text_new(destination, "\n".join(rows) + "\n")


def _verify_public_sha256s(
    root: Path,
    *,
    allowlist: frozenset[str] = _PUBLIC_ALLOWLIST,
) -> None:
    checksum_path = root / "PUBLIC_SHA256SUMS"
    lines = checksum_path.read_text(encoding="ascii").splitlines()
    expected_paths = set(allowlist) - {"PUBLIC_SHA256SUMS"}
    observed: set[str] = set()
    for line in lines:
        fields = line.split("  ", 1)
        if len(fields) != 2 or not re.fullmatch(r"[0-9a-f]{64}", fields[0]):
            raise ReleaseValidationError("PUBLIC_SHA256SUMS has an invalid line")
        relative = fields[1]
        if relative in observed or relative not in expected_paths:
            raise ReleaseValidationError("PUBLIC_SHA256SUMS path set is invalid")
        observed.add(relative)
        path = _bounded_public_path(root, relative)
        if _sha256_file(path) != fields[0]:
            raise ReleaseValidationError(f"public checksum mismatch: {relative}")
    if observed != expected_paths:
        raise ReleaseValidationError("PUBLIC_SHA256SUMS does not cover the allowlist")


def _reject_forbidden_keys(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in _FORBIDDEN_KEYS:
                raise ReleaseValidationError(f"forbidden public key: {key}")
            _reject_forbidden_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_forbidden_keys(item)


def _prepare_empty_destination(destination: Path) -> None:
    if destination.exists():
        if not destination.is_dir() or any(destination.iterdir()):
            raise FileExistsError("public output directory must be absent or empty")
    else:
        destination.mkdir(parents=True, mode=0o755)


def _validate_directory_relationship(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(f"private run directory does not exist: {source}")
    if source == destination:
        raise ReleaseValidationError("public output cannot replace the private run")
    try:
        destination.relative_to(source)
    except ValueError:
        pass
    else:
        raise ReleaseValidationError("public output cannot be nested in the private run")


def _require_regular_file(path: Path, *, label: str) -> Path:
    try:
        details = path.lstat()
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{label} is missing: {path}") from error
    if stat.S_ISLNK(details.st_mode) or not stat.S_ISREG(details.st_mode):
        raise ReleaseValidationError(f"{label} must be a regular non-symlink file")
    if details.st_size > 2_000_000_000:
        raise ReleaseValidationError(f"{label} is unreasonably large")
    return path


def _verify_private_checksums(
    root: Path,
    inputs: Mapping[str, Path],
) -> None:
    lines = inputs["SHA256SUMS"].read_text(encoding="ascii").splitlines()
    registered: dict[str, str] = {}
    for line in lines:
        fields = line.split("  ", 1)
        if len(fields) != 2 or re.fullmatch(r"[0-9a-f]{64}", fields[0]) is None:
            raise ReleaseValidationError("private SHA256SUMS has an invalid line")
        relative = fields[1]
        if relative in registered:
            raise ReleaseValidationError("private SHA256SUMS repeats a path")
        registered[relative] = fields[0]
    for relative, path in inputs.items():
        if relative == "SHA256SUMS":
            continue
        if registered.get(relative) != _sha256_file(path):
            raise ReleaseValidationError(
                f"private checksum binding failed for {relative}"
            )
        try:
            path.resolve().relative_to(root.resolve())
        except ValueError as error:
            raise ReleaseValidationError("private input escapes the run") from error


def _read_json(path: Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ReleaseValidationError(f"non-finite JSON constant {value} in {path.name}")

    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ReleaseValidationError(f"{path.name} must contain a JSON object")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    result = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if len(line) > 50_000_000:
                raise ReleaseValidationError(f"{path.name} line {number} is too large")
            try:
                value = json.loads(
                    line,
                    parse_constant=lambda constant: (_ for _ in ()).throw(
                        ReleaseValidationError(
                            f"non-finite JSON constant {constant} in {path.name}"
                        )
                    ),
                )
            except json.JSONDecodeError as error:
                raise ReleaseValidationError(
                    f"invalid JSONL in {path.name} line {number}"
                ) from error
            if not isinstance(value, dict):
                raise ReleaseValidationError(f"{path.name} line {number} is not an object")
            result.append(value)
    return result


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    name: _safe_csv_value(row.get(name), context=path.name)
                    for name in columns
                }
            )


def _write_parquet(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
) -> None:
    try:
        import pandas as pd
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("pandas and pyarrow are required for Parquet output") from error
    frame = pd.DataFrame.from_records(rows, columns=list(columns))
    frame.to_parquet(path, index=False, engine="pyarrow")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _reject_forbidden_keys(payload)
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    _write_text_new(path, serialized)


def _write_text_new(path: Path, payload: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(payload)


def _bounded_public_path(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise ReleaseValidationError("public checksum path escapes package") from error
    return _require_regular_file(candidate, label="checksummed public artifact")


def _finite_float_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    converted = float(value)
    return converted if math.isfinite(converted) else None


def _finite_values(values: Iterable[Any]) -> list[float]:
    return [
        converted
        for value in values
        if (converted := _finite_float_or_none(value)) is not None
    ]


def _mean_ci(values: Sequence[float]) -> tuple[Optional[float], Optional[float], Optional[float]]:
    if not values:
        return None, None, None
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    if len(array) < 2:
        return mean, mean, mean
    half_width = 1.96 * float(array.std(ddof=1)) / math.sqrt(len(array))
    return mean, mean - half_width, mean + half_width


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    return pyplot


def _save_figure(figure: Any, pyplot: Any, path: Path) -> None:
    try:
        from PIL import Image
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("Pillow is required for metadata-free PNG output") from error
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=180, metadata={"Software": None})
    pyplot.close(figure)
    buffer.seek(0)
    with Image.open(buffer) as opened:
        clean = opened.convert("RGB").copy()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "wb") as handle:
        clean.save(handle, format="PNG", optimize=True)


def _format_number(value: Any) -> str:
    converted = _finite_float_or_none(value)
    return "NA" if converted is None else f"{converted:.4f}"


def _split_label_es(split: str) -> str:
    label = _SPLIT_LABELS_ES.get(split)
    return f"{label} ({split})" if label is not None else split


def _safe_csv_value(value: Any, *, context: str) -> Any:
    if value is None:
        return ""
    if isinstance(value, str):
        _reject_csv_formula(value, context=context)
    return value


def _reject_csv_formula(value: str, *, context: str) -> None:
    candidate = value.lstrip()
    if (
        candidate
        and candidate[0] in "=+-@"
        and _CSV_NUMERIC_LITERAL.fullmatch(candidate) is None
    ):
        raise ReleaseValidationError(
            f"spreadsheet formula-like text is forbidden in {context}"
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "PublicReleaseResult",
    "ReleaseValidationError",
    "build_public_invalidation_release",
    "build_public_release",
    "validate_public_invalidation_release",
    "validate_public_release",
]
