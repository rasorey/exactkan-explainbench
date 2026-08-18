"""Locked, phase-separated orchestration for the ACSIncome confirmation study.

The orchestrator is intentionally data-source agnostic.  A provider exposes
development rows in :meth:`development` and is not asked for evaluation rows
until a release token has been verified.  This makes it possible to connect a
filesystem access guard without importing it here, while synthetic tests can
exercise the complete state machine without contacting Census or Folktables.

Only aggregate records are written.  Raw rows, identifiers, labels,
predictions, explanations, and proxy assignments are never serialized by this
module.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence, Union

import numpy as np
import torch
from torch import Tensor, nn

from . import audit as _audit_api
from .acs_income import (
    ACSIncomeBatch,
    ACSIncomePreprocessor,
    build_acs_income_mlp,
    household_hash_bucket,
    load_acs_income_model,
    save_acs_income_model,
    train_relu_mlp,
)
from .audit import (
    AuditConfig,
    AuditResult,
    audit_model,
)
from .controlled_proxy import (
    append_ignored_features,
    generate_hashed_categorical_proxy,
    inject_exact_categorical_margin_channel,
)
from .conversion import kan_to_mlp, mlp_to_kan
from .regions import certify_affine_regions


PathLike = Union[str, os.PathLike[str]]
_HEX_64 = re.compile(r"^[0-9a-f]{64}$")
_STATE_TO_SPLIT = {
    "CA": "CA_test",
    "TX": "TX",
    "IN": "IN",
    "NY": "NY",
}
_COUNT_FIELDS = (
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
_WEIGHT_FIELDS = (
    "weight_sum",
    "positive_weight",
    "negative_weight",
    "selected_weight",
    "rejected_weight",
    "true_positive_weight",
    "false_positive_weight",
    "true_negative_weight",
    "false_negative_weight",
)
_RATE_FIELDS = (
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


class ProtocolIntegrityError(RuntimeError):
    """Raised when the frozen protocol or one of its seals is inconsistent."""


class PhaseOrderError(RuntimeError):
    """Raised when train, unlock, and evaluate are attempted out of order."""


@dataclass(frozen=True)
class DevelopmentFrames:
    """The only row-level objects exposed during the training phase."""

    train: Any
    validation: Any
    valid_category_codes: Optional[Mapping[str, Sequence[int]]] = None


@dataclass(frozen=True)
class EvaluationFrame:
    """One locked evaluation frame and its non-publishable opaque tokens."""

    state: str
    frame: Any
    person_tokens: Sequence[bytes]
    household_tokens: Sequence[bytes]


class ConfirmatoryDataProvider(Protocol):
    """Minimal adapter boundary for a guarded ACS or synthetic data source."""

    def source_manifest(self) -> Mapping[str, Any]:
        """Return hashes/provenance only; this must not open evaluation rows."""

    def development(self) -> DevelopmentFrames:
        """Return CA-train and CA-validation, never an evaluation split."""

    def evaluation(
        self,
        release_token: Mapping[str, Any],
        *,
        preunlock_seal: Optional[Any] = None,
    ) -> Mapping[str, EvaluationFrame]:
        """Return evaluation rows only after validating the supplied token."""


class GuardedACSArrayProvider:
    """Adapter from :mod:`acs_access` private bundles to the runner boundary.

    The access layer's process-local token is deliberately minted again when
    evaluation starts.  The public JSON release receipt is not treated as the
    authority to read NPZ files; it only proves the runner's prior phase was
    completed.  No identifier is reconstructed from an opaque token.
    """

    def __init__(
        self,
        protocol_path: PathLike,
        seal_manifest_path: PathLike,
        private_partition_dir: PathLike,
        ingestion_manifest_path: PathLike,
        checkpoint_manifest_path: PathLike,
        ledger_path: PathLike,
        category_dictionary_path: PathLike,
    ) -> None:
        from .acs_access import HashChainLedger, load_frozen_protocol

        self._protocol = load_frozen_protocol(protocol_path, seal_manifest_path)
        self._partitions = Path(private_partition_dir)
        self._ingestion_manifest_path = Path(ingestion_manifest_path)
        self._checkpoint_manifest_path = Path(checkpoint_manifest_path)
        self._category_dictionary_path = Path(category_dictionary_path)
        self._ledger = HashChainLedger(
            ledger_path,
            code_commit=self._protocol.code_commit,
        )

    def create_preunlock_manifest(self, output_dir: PathLike) -> Path:
        """Create the local post-training manifest that must be published."""

        from .acs_preunlock_seal import create_preunlock_seal_manifest

        root = Path(output_dir).resolve()
        self._require_run_root(root)
        result = create_preunlock_seal_manifest(
            self._protocol,
            root / "acs_preunlock_seal_manifest.json",
            dependency_lock_path=_registered_dependency_lock_path(root),
            environment_manifest_path=root / "environment_manifest.json",
            ingestion_manifest_path=self._ingestion_manifest_path,
            source_manifest_path=root / "source_manifest.json",
            preprocessor_manifest_path=root / "preprocessor_manifest.json",
            checkpoint_manifest_path=self._checkpoint_manifest_path,
            split_test_vectors_path=root / "split_algorithm_test_vectors.json",
            ledger=self._ledger,
        )
        return result.path

    def verify_published_preunlock_seal(
        self,
        output_dir: PathLike,
        *,
        zenodo_record_id: int,
        evidence_directory: PathLike,
        opener: Optional[Any] = None,
    ) -> Any:
        """Fetch and verify Zenodo evidence, returning a process-local proof."""

        from .acs_preunlock_seal import verify_published_preunlock_seal

        root = Path(output_dir).resolve()
        self._require_run_root(root)
        return verify_published_preunlock_seal(
            self._protocol,
            root / "acs_preunlock_seal_manifest.json",
            zenodo_record_id=zenodo_record_id,
            evidence_directory=evidence_directory,
            dependency_lock_path=_registered_dependency_lock_path(root),
            environment_manifest_path=root / "environment_manifest.json",
            ingestion_manifest_path=self._ingestion_manifest_path,
            source_manifest_path=root / "source_manifest.json",
            preprocessor_manifest_path=root / "preprocessor_manifest.json",
            checkpoint_manifest_path=self._checkpoint_manifest_path,
            split_test_vectors_path=root / "split_algorithm_test_vectors.json",
            ledger=self._ledger,
            opener=opener,
        )

    def _require_run_root(self, root: Path) -> None:
        if self._checkpoint_manifest_path.resolve() != (
            root / "checkpoint_manifest.json"
        ).resolve():
            raise ProtocolIntegrityError(
                "guarded provider checkpoint manifest belongs to another run"
            )
        if self._ledger.path.resolve() != (root / "access_log.ndjson").resolve():
            raise ProtocolIntegrityError(
                "guarded provider access ledger belongs to another run"
            )

    def source_manifest(self) -> Mapping[str, Any]:
        from .acs_access import verify_access_prerequisites

        verify_access_prerequisites(
            self._protocol,
            self._ingestion_manifest_path,
            ledger=self._ledger,
        )
        manifest = _read_json(self._ingestion_manifest_path)
        if manifest.get("kind") != "exactkan_acs_canonical_ingestion_manifest":
            raise ProtocolIntegrityError(
                "guarded ACS execution requires the canonical ingestion manifest"
            )
        expected_dictionary_hash = manifest.get("category_dictionary_sha256")
        if not _is_sha256(expected_dictionary_hash):
            raise ProtocolIntegrityError(
                "ingestion manifest lacks a category-dictionary SHA-256"
            )
        if _sha256_file(self._category_dictionary_path) != expected_dictionary_hash:
            raise ProtocolIntegrityError(
                "category dictionary differs from the canonical ingestion manifest"
            )
        return manifest

    def access_ledger(self) -> Any:
        """Return the sole access-authority ledger used by every phase."""

        return self._ledger

    def development(self) -> DevelopmentFrames:
        from .acs_access import load_development_partition
        from .acs_income import load_acs_2018_category_codes

        train = load_development_partition(
            self._partitions / "ca_train.npz",
            protocol=self._protocol,
            ingestion_manifest_path=self._ingestion_manifest_path,
            ledger=self._ledger,
        )
        validation = load_development_partition(
            self._partitions / "ca_validation.npz",
            protocol=self._protocol,
            ingestion_manifest_path=self._ingestion_manifest_path,
            ledger=self._ledger,
        )
        return DevelopmentFrames(
            train=train,
            validation=validation,
            valid_category_codes=load_acs_2018_category_codes(
                self._category_dictionary_path
            ),
        )

    def evaluation(
        self,
        release_token: Mapping[str, Any],
        *,
        preunlock_seal: Optional[Any] = None,
    ) -> Mapping[str, EvaluationFrame]:
        from .acs_access import create_evaluation_token, load_evaluation_partition

        if release_token.get("protocol_raw_sha256") != self._protocol.sha256:
            raise ProtocolIntegrityError("release receipt does not match ACS protocol")
        process_token = create_evaluation_token(
            self._protocol,
            self._checkpoint_manifest_path,
            self._ingestion_manifest_path,
            ledger=self._ledger,
            preunlock_seal=preunlock_seal,
        )
        definitions = {
            "CA_test": ("CA", "ca_test.npz"),
            "TX": ("TX", "tx_ood.npz"),
            "IN": ("IN", "in_ood.npz"),
            "NY": ("NY", "ny_ood.npz"),
        }
        result: dict[str, EvaluationFrame] = {}
        for split, (state, filename) in definitions.items():
            bundle = load_evaluation_partition(
                self._partitions / filename,
                process_token,
                protocol=self._protocol,
                ingestion_manifest_path=self._ingestion_manifest_path,
                ledger=self._ledger,
            )
            result[split] = EvaluationFrame(
                state=state,
                frame=bundle,
                person_tokens=tuple(bytes(row) for row in bundle.person_tokens),
                household_tokens=tuple(bytes(row) for row in bundle.household_tokens),
            )
        return result


class SyntheticSmokeProvider:
    """Deterministic in-memory provider with no URLs or network operations."""

    def __init__(self, *, households: int = 96, members: int = 2) -> None:
        if households < 40 or members < 1:
            raise ValueError("synthetic smoke requires at least 40 households")
        self._households = households
        self._members = members
        self.calls: list[str] = []
        self._ca = self._frame(6, households, members)

    def source_manifest(self) -> Mapping[str, Any]:
        self.calls.append("source_manifest")
        return {
            "schema_version": "synthetic-smoke-1",
            "kind": "synthetic",
            "network_access": False,
            "contains_acs_rows": False,
            "generator": "exact_kan.acs_confirmatory.SyntheticSmokeProvider",
        }

    def development(self) -> DevelopmentFrames:
        from .acs_income import ACS_INCOME_CATEGORICAL_FEATURES, household_hash_split

        self.calls.append("development")
        split = household_hash_split(self._ca)
        train = self._ca.iloc[list(split.train_indices)].copy()
        validation = self._ca.iloc[list(split.validation_indices)].copy()
        valid_codes = {
            name: tuple(sorted(int(value) for value in self._ca[name].unique()))
            for name in ACS_INCOME_CATEGORICAL_FEATURES
        }
        return DevelopmentFrames(
            train=train,
            validation=validation,
            valid_category_codes=valid_codes,
        )

    def evaluation(
        self,
        release_token: Mapping[str, Any],
        *,
        preunlock_seal: Optional[Any] = None,
    ) -> Mapping[str, EvaluationFrame]:
        if preunlock_seal is not None:
            raise ProtocolIntegrityError(
                "synthetic smoke does not accept a production pre-unlock proof"
            )
        if release_token.get("kind") != "one_way_test_release":
            raise PhaseOrderError("synthetic evaluation requires a valid release token")
        from .acs_income import household_hash_split

        self.calls.append("evaluation")
        ca_split = household_hash_split(self._ca)
        frames = {
            "CA_test": ("CA", self._ca.iloc[list(ca_split.test_indices)].copy()),
            "TX": ("TX", self._frame(48, max(40, self._households // 2), self._members)),
            "IN": ("IN", self._frame(18, max(40, self._households // 2), self._members)),
            "NY": ("NY", self._frame(36, max(40, self._households // 2), self._members)),
        }
        return {
            name: EvaluationFrame(
                state=state,
                frame=frame,
                person_tokens=_synthetic_tokens(frame, person=True),
                household_tokens=_synthetic_tokens(frame, person=False),
            )
            for name, (state, frame) in frames.items()
        }

    @staticmethod
    def _frame(state: int, households: int, members: int) -> Any:
        try:
            import pandas as pd
        except ImportError as error:  # pragma: no cover
            raise RuntimeError("pandas is required for the synthetic smoke") from error
        rows = []
        for household in range(households):
            serial = f"2018HU{household:07d}"
            for member in range(members):
                value = household * members + member + state * 13
                rows.append({
                    "ST": state,
                    "SERIALNO": serial,
                    "SPORDER": member + 1,
                    "AGEP": float(18 + value % 63),
                    "COW": 1 + value % 4,
                    "SCHL": 16 + value % 8,
                    "MAR": 1 + value % 5,
                    "OCCP": 100 + 10 * (value % 12),
                    "POBP": 1 + value % 9,
                    "RELP": value % 6,
                    "WKHP": float(1 + value % 60),
                    "SEX": 1 + value % 2,
                    "RAC1P": 1 + value % 4,
                    "PINCP": 20_000.0 + 45_000.0 * ((value + value // 7) % 3 == 0),
                    "PWGTP": float(1 + value % 7),
                })
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class ProtocolBundle:
    """Validated protocol plus both raw and self-reference-safe hashes."""

    path: Path
    payload: dict[str, Any]
    raw_sha256: str
    canonical_seal_sha256: str
    smoke: bool
    external_seal: Optional[dict[str, Any]] = None


@dataclass(frozen=True)
class TrainSummary:
    output_dir: Path
    expected_models: int
    completed_models: int
    failed_models: int
    checkpoint_manifest_sha256: str


@dataclass(frozen=True)
class EvaluationSummary:
    output_dir: Path
    decision: str
    practical_decision: str
    base_records: int
    controlled_records: int
    full_audits: int


_INVALIDATION_STAGE_REASONS = {
    "protocol_verification": frozenset({"PROTOCOL_INTEGRITY_FAILURE"}),
    "initial_seal_verification": frozenset({"INITIAL_PUBLIC_SEAL_DENIED"}),
    "source_prerequisites": frozenset({"SOURCE_PREREQUISITE_FAILURE"}),
    "training": frozenset({"CHECKPOINT_INCOMPLETE"}),
    "preunlock_manifest": frozenset({"PREUNLOCK_MANIFEST_FAILURE"}),
    "preunlock_verification": frozenset({"PUBLIC_PREUNLOCK_SEAL_DENIED"}),
    "unlock_integrity": frozenset({"UNLOCK_INTEGRITY_FAILURE"}),
}
_TERMINAL_STAGE_REASONS = {
    "evaluation": frozenset({"POST_UNLOCK_EVALUATION_FAILURE"}),
}


def record_pre_evaluation_invalidation(
    protocol_path: PathLike,
    output_dir: PathLike,
    *,
    stage: str,
    reason_code: str,
    failed_training_seeds: Sequence[int] = (),
) -> Path:
    """Write a safe, aggregate failure record without opening evaluation data.

    The public reason is deliberately a closed code.  Exception messages and
    filesystem paths remain private and are never copied into this artifact.
    """

    if reason_code not in _INVALIDATION_STAGE_REASONS.get(stage, frozenset()):
        raise ValueError("invalidation stage/reason combination is not registered")
    protocol_file = Path(protocol_path)
    raw = protocol_file.read_bytes()
    try:
        protocol = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ProtocolIntegrityError(
            "cannot materialize expected identities from invalid JSON"
        ) from error
    if not isinstance(protocol, Mapping) or protocol.get("protocol_id") != (
        "exactkan-auditor-acs-income-confirmatory"
    ):
        raise ProtocolIntegrityError(
            "cannot materialize expected identities from an unknown protocol"
        )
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
        state = protocol["protocol_state"]
    except (KeyError, TypeError, ValueError) as error:
        raise ProtocolIntegrityError(
            "cannot materialize registered invalidation axes"
        ) from error
    if len(training_seeds) != len(proxy_seeds) or not training_seeds:
        raise ProtocolIntegrityError("registered seed pairing is invalid")
    synthetic_smoke = state.get("smoke_test") is True
    splits = (
        tuple(str(value) for value in protocol["smoke_test"][
            "expected_evaluation_splits"
        ])
        if synthetic_smoke
        else ("CA_test", "TX", "IN", "NY")
    )
    failed = tuple(int(value) for value in failed_training_seeds)
    if len(set(failed)) != len(failed) or not set(failed).issubset(training_seeds):
        raise ValueError("failed training seeds must be a unique registered subset")
    if reason_code == "CHECKPOINT_INCOMPLETE" and not failed:
        raise ValueError("checkpoint invalidation requires at least one failed seed")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    forbidden_existing = (
        "test_release_token.json",
        "test_release_token.sha256",
        "gate_results.json",
        "summary.json",
        "protocol_terminal_failure.json",
    )
    if any((root / name).exists() for name in forbidden_existing):
        raise PhaseOrderError(
            "pre-evaluation invalidation is forbidden after unlock or results"
        )
    ledger_path = root / "access_log.ndjson"
    if ledger_path.exists():
        from .acs_access import verify_ledger

        verify_ledger(ledger_path)
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("phase") in {"phase_4_test_unlock", "phase_5_results"}:
                raise PhaseOrderError(
                    "pre-evaluation invalidation cannot follow phase 4 or phase 5"
                )
    destination = root / "protocol_invalidation.json"
    payload = {
        "schema_version": "1.0",
        "kind": "exactkan_acs_pre_evaluation_invalidation",
        "decision": "PROTOCOL_INVALIDATED",
        "stage": stage,
        "reason_code": reason_code,
        "created_utc": _utc_now(),
        "synthetic_smoke": synthetic_smoke,
        "protocol_raw_sha256": _sha256_bytes(raw),
        "held_out_evaluation_opened": False,
        "public_diagnostic_contains_free_text": False,
        "failed_training_seeds": list(failed),
        "completed_base_identities": [],
        "completed_controlled_identities": [],
        "failure_counts": {
            "failed_training_seeds": len(failed),
        },
        "observed_before_terminal_failure": {
            "base_records": 0,
            "controlled_records": 0,
            "fairness_records": 0,
        },
        "registered_design": {
            "training_seeds": list(training_seeds),
            "proxy_seeds": list(proxy_seeds),
            "splits": list(splits),
            "association_levels_q": list(q_values),
            "use_levels_margin_toggle_d": list(d_values),
            "expected_base_records": len(training_seeds) * len(splits),
            "expected_controlled_records": (
                len(training_seeds) * len(q_values) * len(d_values)
            ),
        },
    }
    _atomic_json_new(destination, payload)
    _write_sha256s(root)
    return destination


def record_post_unlock_terminal_failure(
    protocol_path: PathLike,
    output_dir: PathLike,
) -> Path:
    """Persist a closed-code terminal result after held-out rows were opened."""

    root = Path(output_dir)
    if not (root / "test_release_token.json").is_file():
        raise PhaseOrderError("terminal evaluation failure requires an unlock token")
    if (root / "gate_results.json").exists() or (root / "summary.json").exists():
        raise PhaseOrderError("completed results cannot be replaced by a failure")
    ledger_path = root / "access_log.ndjson"
    if not _ledger_contains_phase(ledger_path, "phase_4_test_unlock") or not (
        _ledger_contains_phase(ledger_path, "phase_5_results")
    ):
        raise PhaseOrderError(
            "terminal evaluation failure requires verified phase 4 and phase 5 access"
        )
    raw = Path(protocol_path).read_bytes()
    try:
        protocol = json.loads(raw)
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
        smoke = protocol["protocol_state"].get("smoke_test") is True
        splits = (
            tuple(str(value) for value in protocol["smoke_test"][
                "expected_evaluation_splits"
            ])
            if smoke
            else ("CA_test", "TX", "IN", "NY")
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ProtocolIntegrityError(
            "cannot materialize terminal failure identities"
        ) from error
    base_records = _read_existing_jsonl(root / "records/base.jsonl")
    controlled_records = _read_existing_jsonl(root / "records/controlled.jsonl")
    fairness_records = _read_existing_jsonl(
        root / "records/fairness_reproduction.jsonl"
    )
    completed_base = [
        {
            "repetition": int(item["repetition"]),
            "seed": int(item["seed"]),
            "split": str(item["split"]),
        }
        for item in base_records
        if item.get("kind") == "base" and item.get("status") == "complete"
    ]
    completed_controlled = [
        {
            "repetition": int(item["repetition"]),
            "training_seed": int(item["training_seed"]),
            "proxy_seed": int(item["proxy_seed"]),
            "q": float(item["q"]),
            "d": float(item["d"]),
        }
        for item in controlled_records
        if item.get("kind") == "controlled" and item.get("status") == "complete"
    ]
    destination = root / "protocol_terminal_failure.json"
    payload = {
        "schema_version": "1.0",
        "kind": "exactkan_acs_post_unlock_terminal_failure",
        "decision": "PROTOCOL_INVALIDATED",
        "stage": "evaluation",
        "reason_code": "POST_UNLOCK_EVALUATION_FAILURE",
        "created_utc": _utc_now(),
        "synthetic_smoke": smoke,
        "protocol_raw_sha256": _sha256_bytes(raw),
        "held_out_evaluation_opened": True,
        "public_diagnostic_contains_free_text": False,
        "failed_training_seeds": [],
        "completed_base_identities": completed_base,
        "completed_controlled_identities": completed_controlled,
        "failure_counts": {"failed_training_seeds": 0},
        "observed_before_terminal_failure": {
            "base_records": len(base_records),
            "controlled_records": len(controlled_records),
            "fairness_records": len(fairness_records),
        },
        "registered_design": {
            "training_seeds": list(training_seeds),
            "proxy_seeds": list(proxy_seeds),
            "splits": list(splits),
            "association_levels_q": list(q_values),
            "use_levels_margin_toggle_d": list(d_values),
            "expected_base_records": len(training_seeds) * len(splits),
            "expected_controlled_records": (
                len(training_seeds) * len(q_values) * len(d_values)
            ),
        },
    }
    _atomic_json_new(destination, payload)
    _write_sha256s(root)
    return destination


def _ledger_contains_phase(path: Path, phase: str) -> bool:
    if not path.is_file():
        return False
    from .acs_access import verify_ledger

    verify_ledger(path)
    return any(
        json.loads(line).get("phase") == phase
        for line in path.read_text(encoding="utf-8").splitlines()
    )


def _read_existing_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    result: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ProtocolIntegrityError(f"{path.name} contains a non-object record")
        result.append(value)
    return result


def load_and_validate_protocol(
    protocol_path: PathLike,
    *,
    synthetic_smoke: bool = False,
    seal_manifest_path: Optional[PathLike] = None,
) -> ProtocolBundle:
    """Enforce an external byte-level seal or explicit smoke semantics.

    Confirmatory mode delegates the byte hash, timestamp and embedded-marker
    checks to :func:`exact_kan.acs_access.load_frozen_protocol`.  Smoke mode is
    never presented as sealed and uses a canonical content hash only as a
    local tamper diagnostic.
    """

    path = Path(protocol_path)
    raw = path.read_bytes()
    if len(raw) > 5_000_000:
        raise ProtocolIntegrityError("protocol file is unreasonably large")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ProtocolIntegrityError("protocol is not valid JSON") from error
    if not isinstance(payload, dict):
        raise ProtocolIntegrityError("protocol root must be a JSON object")
    if payload.get("protocol_id") != "exactkan-auditor-acs-income-confirmatory":
        raise ProtocolIntegrityError("unexpected protocol_id")
    state = payload.get("protocol_state")
    if not isinstance(state, dict):
        raise ProtocolIntegrityError("protocol_state is missing")
    canonical_hash = _canonical_protocol_seal_hash(payload)
    raw_hash = _sha256_bytes(raw)

    if synthetic_smoke:
        if state.get("confirmatory") is not False:
            raise ProtocolIntegrityError("a smoke protocol must set confirmatory=false")
        if state.get("smoke_test") is not True:
            raise ProtocolIntegrityError("a smoke protocol must set smoke_test=true")
        if state.get("frozen") is True or state.get("preregistered") is True:
            raise ProtocolIntegrityError("a smoke protocol cannot claim preregistration")
    else:
        if seal_manifest_path is None:
            raise ProtocolIntegrityError(
                "confirmatory execution requires the external seal manifest"
            )
        # Use the same fail-closed verifier as the private ACS access layer.
        # It compares the external public seal with the exact protocol bytes
        # and supports the non-self-referential RECORDED_IN_SEAL_MANIFEST
        # marker in the embedded protocol.
        from .acs_access import load_frozen_protocol

        try:
            frozen = load_frozen_protocol(path, seal_manifest_path)
        except Exception as error:
            raise ProtocolIntegrityError(str(error)) from error
        required = {
            "label": "FROZEN_PREREGISTERED",
            "frozen": True,
            "preregistered": True,
            "confirmatory": True,
        }
        for key, expected in required.items():
            if state.get(key) != expected:
                raise ProtocolIntegrityError(
                    f"confirmatory protocol requires {key}={expected!r}"
                )
        if payload.get("protocol_version") != "1.0.0":
            raise ProtocolIntegrityError("confirmatory protocol_version must be 1.0.0")
        seal = state.get("seal_required_fields")
        if not isinstance(seal, dict):
            raise ProtocolIntegrityError("seal_required_fields is missing")
        expected_fields = (
            "protocol_sha256",
            "code_commit",
            "code_tag",
            "dependency_lock_sha256",
            "container_or_environment_sha256",
            "trusted_timestamp_utc",
            "timestamp_record_url_or_doi",
            "author_data_access_attestation",
        )
        missing = [key for key in expected_fields if not seal.get(key)]
        if missing:
            raise ProtocolIntegrityError(
                "frozen protocol has unresolved seal fields: " + ", ".join(missing)
            )
        external_seal = dict(frozen.seal)
        if frozen.sha256 != raw_hash:
            raise ProtocolIntegrityError("ACS access verifier returned a different hash")

    _validate_registered_design(payload)
    if not synthetic_smoke:
        _validate_confirmatory_constants(payload)
    return ProtocolBundle(
        path,
        payload,
        raw_hash,
        raw_hash if not synthetic_smoke else canonical_hash,
        synthetic_smoke,
        None if synthetic_smoke else external_seal,
    )


def derive_synthetic_smoke_protocol(
    protocol: Mapping[str, Any],
    *,
    model_seeds: Sequence[int] = (91_001,),
    proxy_seeds: Sequence[int] = (92_001,),
    association_levels: Sequence[float] = (0.5, 0.95),
    dose_levels: Sequence[float] = (0.0, 1.0),
    hidden_widths: Sequence[int] = (8, 4),
    maximum_epochs: int = 2,
) -> dict[str, Any]:
    """Create a visibly non-confirmatory, reduced protocol for offline tests."""

    result = copy.deepcopy(dict(protocol))
    state = result.setdefault("protocol_state", {})
    state.update(
        {
            "label": "SYNTHETIC_SMOKE_NOT_PREREGISTERED",
            "frozen": False,
            "preregistered": False,
            "confirmatory": False,
            "smoke_test": True,
            "seal_required_fields": {},
        }
    )
    result["protocol_version"] = "synthetic-smoke"
    training = result["model_training"]
    training["training_seeds"] = [int(value) for value in model_seeds]
    training["architecture"] = [f"Linear(input_dim,{hidden_widths[0]},bias=True)"]
    for source, target in zip(hidden_widths, hidden_widths[1:]):
        training["architecture"].extend(
            ["ReLU", f"Linear({source},{target},bias=True)"]
        )
    training["architecture"].extend(
        ["ReLU", f"Linear({hidden_widths[-1]},2,bias=True)"]
    )
    training["maximum_epochs"] = int(maximum_epochs)
    training["batch_size"] = 32
    training["early_stopping"]["patience_epochs"] = max(1, maximum_epochs)
    proxy = result["controlled_proxy_oracle"]
    proxy["association_levels_q"] = [float(value) for value in association_levels]
    proxy["use_levels_margin_toggle_d"] = [float(value) for value in dose_levels]
    proxy["proxy_seeds"] = [int(value) for value in proxy_seeds]
    proxy["repetitions_per_cell"] = len(model_seeds)
    proxy["total_cells"] = len(association_levels) * len(dose_levels)
    proxy["total_controlled_runs"] = (
        len(model_seeds) * len(association_levels) * len(dose_levels)
    )
    proxy["pairing"] = "Synthetic smoke pairs model_seeds[r] and proxy_seeds[r]."
    audit = result["audit_sampling_and_cost"]
    audit["local_explanation_cases_per_model_state"] = 2
    audit["global_explanation_households"] = 8
    sentinels = []
    for q, d, role in (
        (
            association_levels[0],
            dose_levels[0],
            "zero_use_at_nominal_association_null",
        ),
        (association_levels[-1], dose_levels[-1], "maximum_registered_signal_and_ranking"),
    ):
        sentinels.append({"q": float(q), "d": float(d), "role": role})
    audit["execution_tiers"]["full_audit_sentinel_cells"] = sentinels
    result["power_and_precision"]["n_per_factorial_cell"] = len(model_seeds)
    result["power_and_precision"]["reliability_gate"] = (
        f"Synthetic smoke requires {len(model_seeds)} of {len(model_seeds)}."
    )
    result["smoke_test"] = {
        "network_access": False,
        "expected_evaluation_splits": ["CA_test", "TX", "IN", "NY"],
        "required_successes": len(model_seeds),
    }
    return result


def run_train_phase(
    protocol_path: PathLike,
    output_dir: PathLike,
    provider: ConfirmatoryDataProvider,
    *,
    synthetic_smoke: bool = False,
    seal_manifest_path: Optional[PathLike] = None,
    environment_manifest_path: Optional[PathLike] = None,
    dependency_lock_path: Optional[PathLike] = None,
    initial_seal_evidence_path: Optional[PathLike] = None,
    initial_seal_api_snapshot_path: Optional[PathLike] = None,
) -> TrainSummary:
    """Fit the train-only preprocessor and every registered model seed."""

    bundle = load_and_validate_protocol(
        protocol_path,
        synthetic_smoke=synthetic_smoke,
        seal_manifest_path=seal_manifest_path,
    )
    _validate_provider_mode(bundle, provider)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    _validate_live_git_seal(bundle)
    access_ledger = _phase_access_ledger(bundle, root, provider)
    _assert_phase_absent(root, "test_release_token.json", "train")
    _stage_runtime_evidence(
        bundle,
        root,
        environment_manifest_path=environment_manifest_path,
        dependency_lock_path=dependency_lock_path,
    )
    _freeze_protocol_copy(bundle, root)
    source_manifest = _strict_json_object(provider.source_manifest(), "source manifest")
    _reject_private_manifest_fields(source_manifest)
    if not synthetic_smoke and source_manifest.get("kind") == "synthetic":
        raise ProtocolIntegrityError("confirmatory execution cannot use synthetic source")
    _atomic_json(root / "source_manifest.json", source_manifest)
    _stage_split_algorithm_test_vectors(bundle, root)
    _stage_initial_publication_evidence(
        bundle,
        root,
        seal_manifest_path=seal_manifest_path,
        evidence_path=initial_seal_evidence_path,
        api_snapshot_path=initial_seal_api_snapshot_path,
    )
    _ensure_environment_evidence(bundle, root)
    _validate_runtime_environment(bundle, root)

    development = provider.development()
    if not isinstance(development, DevelopmentFrames):
        raise TypeError("provider.development() must return DevelopmentFrames")
    _validate_development_isolation(development)
    started = time.perf_counter()
    preprocessor = ACSIncomePreprocessor(
        dtype=torch.float32,
        valid_category_codes=development.valid_category_codes,
    )
    train_batch, validation_batch = _fit_development_batches(
        preprocessor,
        development,
    )
    _stage_category_dictionary_manifest(
        bundle,
        root,
        source_manifest,
        development.valid_category_codes,
    )
    preprocessor_payload = preprocessor.to_manifest()
    _atomic_json(root / "preprocessor_manifest.json", preprocessor_payload)

    training = bundle.payload["model_training"]
    seeds = tuple(int(value) for value in training["training_seeds"])
    hidden_widths = _architecture_hidden_widths(training["architecture"])
    checkpoint_dir = root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for repetition, seed in enumerate(seeds):
        checkpoint = checkpoint_dir / f"model_{repetition:02d}_seed_{seed}.pt"
        manifest_path = checkpoint.with_suffix(".json")
        item_started = time.perf_counter()
        try:
            if checkpoint.exists() or manifest_path.exists():
                raise PhaseOrderError(
                    f"checkpoint destination already exists for seed {seed}"
                )
            model = build_acs_income_mlp(
                preprocessor,
                hidden_widths=hidden_widths,
                seed=seed,
            )
            trace = train_relu_mlp(
                model,
                train_batch,
                validation_batch,
                seed=seed,
                max_epochs=int(training["maximum_epochs"]),
                batch_size=int(training["batch_size"]),
                learning_rate=float(training["optimizer"]["learning_rate"]),
                weight_decay=float(training["optimizer"]["weight_decay"]),
                patience=int(training["early_stopping"]["patience_epochs"]),
                min_delta=float(
                    training["early_stopping"]["minimum_absolute_improvement"]
                ),
            )
            save_acs_income_model(
                model,
                preprocessor,
                checkpoint,
                manifest_path=manifest_path,
                training=trace,
                metadata={
                    "protocol_id": bundle.payload["protocol_id"],
                    "protocol_raw_sha256": bundle.raw_sha256,
                    "repetition": repetition,
                    "development_only": True,
                },
            )
            entry = {
                "repetition": repetition,
                "seed": seed,
                "status": "complete",
                "checkpoint": str(checkpoint.relative_to(root)),
                "checkpoint_sha256": _sha256_file(checkpoint),
                "manifest": str(manifest_path.relative_to(root)),
                "manifest_sha256": _sha256_file(manifest_path),
                "best_epoch": trace.best_epoch,
                "stopped_epoch": trace.stopped_epoch,
                "elapsed_seconds": time.perf_counter() - item_started,
            }
        except Exception as error:  # preserve every registered failure
            entry = {
                "repetition": repetition,
                "seed": seed,
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "elapsed_seconds": time.perf_counter() - item_started,
            }
        entries.append(entry)
        access_ledger.append(
            phase="phase_3_development",
            requested_split="CA_train_CA_validation",
            operation="train_registered_seed",
            outcome="success" if entry["status"] == "complete" else "failure",
            artifact_sha256=entry.get("checkpoint_sha256"),
            details={"seed": seed, "repetition": repetition},
        )

    manifest = {
        "schema_version": "1.0",
        "protocol_raw_sha256": bundle.raw_sha256,
        "synthetic_smoke": synthetic_smoke,
        "expected_count": len(seeds),
        "completed_count": sum(item["status"] == "complete" for item in entries),
        "failed_count": sum(item["status"] != "complete" for item in entries),
        "training_seeds": list(seeds),
        "entries": entries,
        "checkpoints": [
            {
                "seed": item["seed"],
                "checkpoint_path": item.get("checkpoint"),
                "checkpoint_sha256": item.get("checkpoint_sha256"),
                "manifest_path": item.get("manifest"),
                "manifest_sha256": item.get("manifest_sha256"),
            }
            for item in entries
        ],
        "elapsed_seconds": time.perf_counter() - started,
    }
    checkpoint_manifest = root / "checkpoint_manifest.json"
    _atomic_json(checkpoint_manifest, manifest)
    if int(manifest["failed_count"]) > 0:
        record_pre_evaluation_invalidation(
            protocol_path,
            root,
            stage="training",
            reason_code="CHECKPOINT_INCOMPLETE",
            failed_training_seeds=[
                int(item["seed"])
                for item in entries
                if item["status"] != "complete"
            ],
        )
    return TrainSummary(
        root,
        len(seeds),
        int(manifest["completed_count"]),
        int(manifest["failed_count"]),
        _sha256_file(checkpoint_manifest),
    )


def create_unlock_token(
    protocol_path: PathLike,
    output_dir: PathLike,
    *,
    synthetic_smoke: bool = False,
    seal_manifest_path: Optional[PathLike] = None,
    preunlock_seal: Optional[Any] = None,
    ingestion_manifest_path: Optional[PathLike] = None,
) -> Path:
    """Create the one-way evaluation token after all frozen hashes verify."""

    bundle = load_and_validate_protocol(
        protocol_path,
        synthetic_smoke=synthetic_smoke,
        seal_manifest_path=seal_manifest_path,
    )
    root = Path(output_dir)
    _validate_live_git_seal(bundle)
    _validate_runtime_environment(bundle, root)
    access_ledger = _phase_access_ledger(bundle, root)
    token_path = root / "test_release_token.json"
    if token_path.exists():
        raise PhaseOrderError("release token already exists and cannot be replaced")
    _verify_protocol_copy(bundle, root)
    required = (
        "source_manifest.json",
        "split_algorithm_test_vectors.json",
        "category_dictionary_manifest.json",
        "preprocessor_manifest.json",
        "checkpoint_manifest.json",
        "environment_manifest.json",
        "access_log.ndjson",
    )
    for name in required:
        if not (root / name).is_file():
            raise PhaseOrderError(f"cannot unlock before {name} exists")
    _validate_split_algorithm_test_vectors(
        root / "split_algorithm_test_vectors.json"
    )
    _validate_category_dictionary_manifest(root)
    checkpoint_manifest = _read_json(root / "checkpoint_manifest.json")
    seeds = [int(value) for value in bundle.payload["model_training"]["training_seeds"]]
    if checkpoint_manifest.get("expected_count") != len(seeds):
        raise ProtocolIntegrityError("checkpoint manifest expected_count is wrong")
    entries = checkpoint_manifest.get("entries")
    if not isinstance(entries, list) or len(entries) != len(seeds):
        raise ProtocolIntegrityError("checkpoint manifest does not cover every seed")
    if [entry.get("seed") for entry in entries] != seeds:
        raise ProtocolIntegrityError("checkpoint seeds differ from the protocol")
    projected_checkpoints = [
        {
            "seed": entry.get("seed"),
            "checkpoint_path": entry.get("checkpoint"),
            "checkpoint_sha256": entry.get("checkpoint_sha256"),
            "manifest_path": entry.get("manifest"),
            "manifest_sha256": entry.get("manifest_sha256"),
        }
        for entry in entries
    ]
    if checkpoint_manifest.get("checkpoints") != projected_checkpoints:
        raise ProtocolIntegrityError(
            "checkpoint manifest entries and checkpoints projections differ"
        )
    for entry in entries:
        if entry.get("status") != "complete":
            raise PhaseOrderError("all registered checkpoints must complete before unlock")
        for path_key, hash_key in (
            ("checkpoint", "checkpoint_sha256"),
            ("manifest", "manifest_sha256"),
        ):
            artifact = _bounded_artifact_path(root, entry.get(path_key))
            if _sha256_file(artifact) != entry.get(hash_key):
                raise ProtocolIntegrityError(f"checkpoint artifact hash mismatch: {artifact.name}")
    if not synthetic_smoke:
        if bundle.external_seal is None:
            raise ProtocolIntegrityError("validated external seal is unavailable")
        seal = bundle.external_seal
        environment_hash = _sha256_file(root / "environment_manifest.json")
        if environment_hash != seal["container_or_environment_sha256"]:
            raise ProtocolIntegrityError("environment manifest differs from frozen seal")
        code_commit = (root / "code_commit.txt").read_text(encoding="utf-8").strip()
        if code_commit != seal["code_commit"]:
            raise ProtocolIntegrityError("code commit differs from frozen seal")
        dependency_hash = (root / "dependency_lock.sha256").read_text(
            encoding="utf-8"
        ).strip().split()[0]
        if dependency_hash != seal["dependency_lock_sha256"]:
            raise ProtocolIntegrityError("dependency lock differs from frozen seal")
    public_seal_binding = None
    if synthetic_smoke:
        if preunlock_seal is not None or ingestion_manifest_path is not None:
            raise ValueError(
                "synthetic smoke cannot consume production pre-unlock evidence"
            )
    else:
        if (
            preunlock_seal is None
            or ingestion_manifest_path is None
            or seal_manifest_path is None
        ):
            raise PhaseOrderError(
                "confirmatory unlock requires a live published pre-unlock proof"
            )
        from .acs_access import load_frozen_protocol
        from .acs_preunlock_seal import require_verified_preunlock_seal

        access_protocol = load_frozen_protocol(
            protocol_path,
            seal_manifest_path,
        )
        public_seal_binding = require_verified_preunlock_seal(
            preunlock_seal,
            protocol=access_protocol,
            ingestion_manifest_path=ingestion_manifest_path,
            checkpoint_manifest_path=root / "checkpoint_manifest.json",
            ledger=access_ledger,
        )

    # The access ledger remains append-only after release; only immutable
    # prerequisites are committed into the token.
    hashes = {
        name: _sha256_file(root / name)
        for name in required
        if name != "access_log.ndjson"
    }
    token = {
        "schema_version": "1.0",
        "kind": "one_way_test_release",
        "created_utc": _utc_now(),
        "synthetic_smoke": synthetic_smoke,
        "protocol_raw_sha256": bundle.raw_sha256,
        "protocol_canonical_seal_sha256": bundle.canonical_seal_sha256,
        "registered_training_seeds": seeds,
        "artifact_sha256": hashes,
    }
    if public_seal_binding is not None:
        token["published_preunlock_seal"] = {
            "manifest_sha256": public_seal_binding.manifest_sha256,
            "public_evidence_sha256": (
                public_seal_binding.public_evidence_sha256
            ),
            "checkpoint_manifest_sha256": (
                public_seal_binding.checkpoint_manifest_sha256
            ),
            "checkpoint_set_sha256": public_seal_binding.checkpoint_set_sha256,
            "ingestion_manifest_sha256": (
                public_seal_binding.ingestion_manifest_sha256
            ),
            "ledger_snapshot_head_sha256": (
                public_seal_binding.ledger_snapshot_head_sha256
            ),
            "evidence_ledger_entry_sha256": (
                public_seal_binding.evidence_ledger_entry_sha256
            ),
        }
    token["token_sha256"] = _canonical_hash(token)
    _atomic_json_new(token_path, token)
    (root / "test_release_token.sha256").write_text(
        _sha256_file(token_path) + "  test_release_token.json\n",
        encoding="ascii",
    )
    access_ledger.append(
        phase="phase_4_test_unlock",
        requested_split="all_evaluation",
        operation="create_one_way_release_token",
        outcome="success",
        artifact_sha256=_sha256_file(token_path),
    )
    return token_path


def run_evaluate_phase(
    protocol_path: PathLike,
    output_dir: PathLike,
    provider: ConfirmatoryDataProvider,
    *,
    synthetic_smoke: bool = False,
    batch_size: int = 8_192,
    seal_manifest_path: Optional[PathLike] = None,
    preunlock_seal: Optional[Any] = None,
) -> EvaluationSummary:
    """Run evaluation and persist a safe terminal state after held-out access."""

    try:
        return _run_evaluate_phase_impl(
            protocol_path,
            output_dir,
            provider,
            synthetic_smoke=synthetic_smoke,
            batch_size=batch_size,
            seal_manifest_path=seal_manifest_path,
            preunlock_seal=preunlock_seal,
        )
    except Exception:
        root = Path(output_dir)
        if (
            (root / "test_release_token.json").is_file()
            and not (root / "gate_results.json").exists()
            and _ledger_contains_phase(root / "access_log.ndjson", "phase_5_results")
            and not (root / "protocol_terminal_failure.json").exists()
        ):
            record_post_unlock_terminal_failure(protocol_path, root)
        raise


def _run_evaluate_phase_impl(
    protocol_path: PathLike,
    output_dir: PathLike,
    provider: ConfirmatoryDataProvider,
    *,
    synthetic_smoke: bool = False,
    batch_size: int = 8_192,
    seal_manifest_path: Optional[PathLike] = None,
    preunlock_seal: Optional[Any] = None,
) -> EvaluationSummary:
    """Run the frozen base, factorial-control, audit, and decision workflow."""

    bundle = load_and_validate_protocol(
        protocol_path,
        synthetic_smoke=synthetic_smoke,
        seal_manifest_path=seal_manifest_path,
    )
    _validate_provider_mode(bundle, provider)
    root = Path(output_dir)
    _validate_live_git_seal(bundle)
    _validate_runtime_environment(bundle, root)
    access_ledger = _phase_access_ledger(bundle, root, provider)
    token = _verify_unlock_token(bundle, root, synthetic_smoke=synthetic_smoke)
    if synthetic_smoke:
        if preunlock_seal is not None:
            raise ValueError(
                "synthetic smoke cannot consume production pre-unlock evidence"
            )
    else:
        if preunlock_seal is None:
            raise PhaseOrderError(
                "confirmatory evaluation requires a live published pre-unlock proof"
            )
        binding = token.get("published_preunlock_seal")
        if not isinstance(binding, Mapping) or binding.get(
            "manifest_sha256"
        ) != getattr(preunlock_seal, "manifest_sha256", None) or binding.get(
            "public_evidence_sha256"
        ) != getattr(preunlock_seal, "public_evidence_sha256", None):
            raise ProtocolIntegrityError(
                "release receipt and live pre-unlock proof differ"
            )
    _validate_split_algorithm_test_vectors(
        root / "split_algorithm_test_vectors.json"
    )
    _validate_category_dictionary_manifest(root)
    if (root / "gate_results.json").exists():
        raise PhaseOrderError("evaluation results already exist and are immutable")
    checkpoint_manifest = _read_json(root / "checkpoint_manifest.json")
    entries = checkpoint_manifest["entries"]
    preprocessor = ACSIncomePreprocessor.from_manifest(
        _read_json(root / "preprocessor_manifest.json")
    )
    frozen_preprocessing_manifest = preprocessor.to_manifest()
    for entry in entries:
        model_bundle = load_acs_income_model(
            _bounded_artifact_path(root, entry["checkpoint"]),
            manifest_path=_bounded_artifact_path(root, entry["manifest"]),
        )
        if model_bundle.preprocessor.to_manifest() != frozen_preprocessing_manifest:
            raise ProtocolIntegrityError(
                "checkpoint preprocessing differs from the frozen run preprocessor"
            )
    (
        base_path,
        controlled_path,
        audits_path,
        fairness_path,
        deviations_path,
    ) = _initialize_private_phase5_records(root)
    access_ledger.append(
        phase="phase_5_results",
        requested_split="all_evaluation",
        operation="begin_guarded_evaluation_access",
        outcome="success",
        artifact_sha256=_sha256_file(root / "test_release_token.json"),
    )
    evaluation = (
        provider.evaluation(token)
        if synthetic_smoke
        else provider.evaluation(token, preunlock_seal=preunlock_seal)
    )
    access_ledger.append(
        phase="phase_5_results",
        requested_split="all_evaluation",
        operation="evaluation_provider_returned",
        outcome="success",
        artifact_sha256=_sha256_file(root / "test_release_token.json"),
    )
    expected_splits = (
        tuple(bundle.payload.get("smoke_test", {}).get("expected_evaluation_splits", ()))
        if synthetic_smoke
        else ("CA_test", "TX", "IN", "NY")
    )
    if set(evaluation) != set(expected_splits):
        raise ProtocolIntegrityError(
            "provider evaluation splits differ from the registered set"
        )
    access_ledger.append(
        phase="phase_5_results",
        requested_split="all_evaluation",
        operation="open_registered_evaluation_splits",
        outcome="success",
        artifact_sha256=_sha256_file(root / "test_release_token.json"),
        details={"splits": list(expected_splits)},
    )

    prepared = {
        name: _prepare_evaluation_split(value, preprocessor)
        for name, value in evaluation.items()
    }
    timing_start = time.perf_counter()
    base_records: list[dict[str, Any]] = []
    controlled_records: list[dict[str, Any]] = []
    full_records: list[dict[str, Any]] = []
    fairness_records: list[dict[str, Any]] = []
    light_times: list[float] = []
    base_full_times: list[float] = []
    full_times: list[float] = []

    proxy_protocol = bundle.payload["controlled_proxy_oracle"]
    q_levels = tuple(float(value) for value in proxy_protocol["association_levels_q"])
    d_levels = tuple(float(value) for value in proxy_protocol["use_levels_margin_toggle_d"])
    proxy_seeds = tuple(int(value) for value in proxy_protocol["proxy_seeds"])
    sentinels = {
        (float(item["q"]), float(item["d"])): str(item["role"])
        for item in bundle.payload["audit_sampling_and_cost"]["execution_tiers"][
            "full_audit_sentinel_cells"
        ]
    }
    expected_controlled = len(entries) * len(q_levels) * len(d_levels)

    for repetition, entry in enumerate(entries):
        model_bundle = load_acs_income_model(
            _bounded_artifact_path(root, entry["checkpoint"]),
            manifest_path=_bounded_artifact_path(root, entry["manifest"]),
        )
        model = model_bundle.model.to(dtype=torch.float64).eval()
        for split_name in expected_splits:
            split = prepared[split_name]
            try:
                fidelity = _batched_fidelity(model, split.batch.inputs, batch_size=batch_size)
                local_indices = _local_case_indices(
                    split,
                    int(bundle.payload["audit_sampling_and_cost"][
                        "local_explanation_cases_per_model_state"
                    ]),
                )
                global_indices = _global_case_indices(
                    split,
                    _registered_global_row_target(bundle.payload),
                )
                full_started = time.perf_counter()
                audit = _run_full_audit(
                    model,
                    split,
                    preprocessor.feature_names,
                    preprocessor.feature_groups,
                    preprocessor.baseline.double(),
                    local_indices,
                    global_indices,
                    bundle.payload,
                )
                base_full_times.append(time.perf_counter() - full_started)
                compact_audit = _compact_audit(audit)
                compact_audit["expected_coverage"] = _audit_coverage_expectations(
                    split,
                    local_indices,
                    global_indices,
                    bundle.payload,
                )
                region = _inside_region_verification(
                    model,
                    split.batch.inputs.index_select(0, local_indices),
                )
                scores = _positive_scores(model, split.batch.inputs, batch_size)
                independent = independent_fairness_metrics(
                    split.batch.targets,
                    scores,
                    split.batch.sample_weights,
                    split.batch.protected_attributes,
                )
                natural_metrics = _natural_observational_metrics(
                    model,
                    split.batch,
                    scores,
                    independent,
                    bundle.payload["natural_observational_audit"]["minimum_support"],
                    batch_size,
                )
                comparison = compare_independent_fairness(
                    independent,
                    _registered_fairness_view(audit.fairness),
                )
                fairness_record = {
                    "kind": "base",
                    "repetition": repetition,
                    "seed": entry["seed"],
                    "split": split_name,
                    **comparison,
                }
                fairness_records.append(fairness_record)
                _append_jsonl(fairness_path, fairness_record)
                record = {
                    "kind": "base",
                    "repetition": repetition,
                    "seed": entry["seed"],
                    "split": split_name,
                    "row_count": len(split.batch.inputs),
                    "status": "complete",
                    "fidelity": fidelity,
                    "audit": compact_audit,
                    "inside_region": region,
                    "natural_observational_metrics": natural_metrics,
                    "fairness_reproduction": comparison,
                }
            except Exception as error:
                record = _failure_record(
                    "base", error, repetition=repetition, seed=entry["seed"], split=split_name
                )
                _append_jsonl(
                    deviations_path,
                    {
                        "kind": "base_evaluation_failure",
                        "repetition": repetition,
                        "seed": entry["seed"],
                        "split": split_name,
                        "error_type": type(error).__name__,
                    },
                )
            base_records.append(record)
            _append_jsonl(base_path, record)
            if record["status"] == "complete":
                full_records.append(record["audit"])
                _append_jsonl(audits_path, {
                    "kind": "base",
                    "repetition": repetition,
                    "seed": entry["seed"],
                    "split": split_name,
                            **record["audit"],
                })

        ca = prepared["CA_test"]
        anchor = (ca.batch.protected_attributes["SEX"] == 1).long()
        proxy_seed = proxy_seeds[repetition]
        expanded_base = append_ignored_features(model, 2)
        expanded_groups = dict(preprocessor.feature_groups)
        original_width = ca.batch.inputs.shape[1]
        expanded_groups["synthetic_proxy"] = (original_width, original_width + 1)
        expanded_names = (*preprocessor.feature_names, "synthetic_proxy_0", "synthetic_proxy_1")
        expanded_baseline = torch.cat(
            (preprocessor.baseline.double(), torch.tensor([1.0, 0.0], dtype=torch.float64))
        )

        for q in q_levels:
            proxy = generate_hashed_categorical_proxy(
                anchor,
                ca.person_tokens,
                q,
                proxy_seed,
                dtype=torch.float64,
            )
            inputs = torch.cat((ca.batch.inputs, proxy), dim=1)
            table = _binary_table(anchor, proxy[:, 1].long())
            oracle_table = _oracle_binary_table(anchor, q)
            independent_phi = _phi_from_table(table)
            phi_oracle = _phi_from_table(oracle_table)
            auditor_abs_phi = _audit_api.categorical_group_association(proxy, anchor)
            auditor_weighted_abs_phi = _audit_api.categorical_group_association(
                proxy,
                anchor,
                sample_weight=ca.batch.sample_weights,
            )
            independent_weighted_phi = _weighted_phi(
                anchor,
                proxy[:, 1],
                ca.batch.sample_weights,
            )
            assignment_hash = _tensor_sha256(proxy.to(torch.uint8))
            series_records: list[dict[str, Any]] = []
            for d in d_levels:
                cell_started = time.perf_counter()
                sentinel_started: Optional[float] = None
                try:
                    injected = inject_exact_categorical_margin_channel(
                        expanded_base,
                        original_width,
                        original_width + 1,
                        d,
                    ).eval()
                    fidelity = _batched_fidelity(injected, inputs, batch_size=batch_size)
                    analytic_error = _analytic_injection_error(
                        model,
                        injected,
                        ca.batch.inputs,
                        proxy,
                        d,
                        batch_size,
                    )
                    independent_toggle = _toggle_metrics(
                        injected,
                        ca.batch.inputs,
                        ca.batch.sample_weights,
                        d,
                        batch_size,
                    )
                    auditor_toggle = _batched_auditor_toggle_metrics(
                        injected,
                        inputs,
                        (original_width, original_width + 1),
                        ca.batch.sample_weights,
                        batch_size,
                    )
                    auditor_weighted_margin_toggle = float(
                        auditor_toggle[
                            "weighted_valid_binary_toggle_mean_abs_explained_scalar_change"
                        ]
                    )
                    score = auditor_abs_phi * auditor_weighted_margin_toggle
                    oracle_score = abs(phi_oracle) * abs(d)
                    rank = None
                    rank_rows = None
                    if sentinels.get((q, d)) == "maximum_registered_signal_and_ranking":
                        rank, rank_rows = _semantic_proxy_rank(
                            injected,
                            inputs,
                            expanded_groups,
                            expanded_baseline,
                            anchor,
                            ca.batch.sample_weights,
                            batch_size,
                        )
                    record = {
                        "kind": "controlled",
                        "repetition": repetition,
                        "training_seed": entry["seed"],
                        "proxy_seed": proxy_seed,
                        "q": q,
                        "d": d,
                        "status": "complete",
                        "row_count": len(inputs),
                        "assignment_sha256": assignment_hash,
                        "table_A_by_Z": table,
                        "oracle_table_A_by_Z": oracle_table,
                        "auditor_abs_phi": auditor_abs_phi,
                        "independent_abs_phi": abs(independent_phi),
                        "abs_phi_oracle": abs(phi_oracle),
                        "phi_abs_error": abs(auditor_abs_phi - abs(phi_oracle)),
                        "independent_phi_abs_error": abs(
                            abs(independent_phi) - abs(phi_oracle)
                        ),
                        "auditor_weighted_abs_phi_descriptive": (
                            auditor_weighted_abs_phi
                        ),
                        "independent_weighted_phi_descriptive": (
                            independent_weighted_phi
                        ),
                        "fidelity": fidelity,
                        "analytic_injection_normalized_error": analytic_error,
                        "auditor_toggle": auditor_toggle,
                        **auditor_toggle,
                        **independent_toggle,
                        "auditor_toggle_margin_oracle_abs_error": abs(
                            auditor_weighted_margin_toggle - abs(d)
                        ),
                        "S_abs": score,
                        "S_abs_oracle": oracle_score,
                        "S_abs_error": abs(score - oracle_score),
                        "proxy_rank_nonprotected": rank,
                        "nonprotected_ranking": rank_rows,
                    }
                    lightweight_elapsed = time.perf_counter() - cell_started
                    light_times.append(lightweight_elapsed)
                    record["lightweight_elapsed_seconds"] = lightweight_elapsed
                    if (q, d) in sentinels:
                        local_indices = _local_case_indices(
                            ca,
                            int(bundle.payload["audit_sampling_and_cost"][
                                "local_explanation_cases_per_model_state"
                            ]),
                        )
                        global_indices = _global_case_indices(
                            ca,
                            _registered_global_row_target(bundle.payload),
                        )
                        sentinel_started = time.perf_counter()
                        audit = _run_full_audit(
                            injected,
                            _expanded_split(ca, inputs),
                            expanded_names,
                            expanded_groups,
                            expanded_baseline,
                            local_indices,
                            global_indices,
                            bundle.payload,
                            forced_proxy="synthetic_proxy",
                        )
                        region = _inside_region_verification(
                            injected,
                            inputs.index_select(0, local_indices),
                        )
                        compact = _compact_audit(audit)
                        compact["expected_coverage"] = (
                            _audit_coverage_expectations(
                                ca,
                                local_indices,
                                global_indices,
                                bundle.payload,
                            )
                        )
                        compact.update({
                            "role": sentinels[(q, d)],
                            "inside_region": region,
                        })
                        record["full_audit"] = compact
                        full_candidate = _synthetic_proxy_candidate(audit)
                        record["full_auditor_proxy"] = {
                            "group_association": full_candidate.get(
                                "group_association"
                            ),
                            "association_oracle_abs_error": abs(
                                float(full_candidate.get("group_association", math.inf))
                                - abs(phi_oracle)
                            ),
                            "score_method": full_candidate.get(
                                "absolute_margin_proxy_score_method"
                            ),
                            "valid_toggle_margin": full_candidate.get(
                                "valid_binary_toggle_mean_abs_explained_scalar_change"
                            ),
                            "weighted_valid_toggle_margin": full_candidate.get(
                                "weighted_valid_binary_toggle_mean_abs_explained_scalar_change"
                            ),
                            "weighted_group_association": full_candidate.get(
                                "weighted_group_association"
                            ),
                            "weighted_absolute_margin_proxy_score": (
                                full_candidate.get(
                                    "weighted_absolute_margin_proxy_score"
                                )
                            ),
                            "score_association_basis": full_candidate.get(
                                "weighted_absolute_margin_proxy_score_association_basis"
                            ),
                            "weighted_score_oracle_abs_error": abs(
                                float(
                                    full_candidate.get(
                                        "weighted_absolute_margin_proxy_score",
                                        math.inf,
                                    )
                                )
                                - oracle_score
                            ),
                        }
                        if sentinels[(q, d)] == "maximum_registered_signal_and_ranking":
                            auditor_rank = _auditor_proxy_rank(audit)
                            record["auditor_proxy_rank_nonprotected"] = auditor_rank[0]
                            record["auditor_proxy_score_method"] = auditor_rank[1]
                            record["auditor_weighted_absolute_margin_proxy_score"] = auditor_rank[2]
                        full_records.append(compact)
                        _append_jsonl(audits_path, {
                            "kind": "controlled_sentinel",
                            "repetition": repetition,
                            "training_seed": entry["seed"],
                            "proxy_seed": proxy_seed,
                            "q": q,
                            "d": d,
                            **compact,
                        })
                        if math.isclose(q, 0.95) and math.isclose(d, 1.0):
                            independent = independent_fairness_metrics(
                                ca.batch.targets,
                                _positive_scores(injected, inputs, batch_size),
                                ca.batch.sample_weights,
                                ca.batch.protected_attributes,
                            )
                            comparison = compare_independent_fairness(
                                independent,
                                _registered_fairness_view(audit.fairness),
                            )
                            fairness_record = {
                                "kind": "controlled_q0.95_d1",
                                "repetition": repetition,
                                "seed": entry["seed"],
                                "split": "CA_test",
                                **comparison,
                            }
                            fairness_records.append(fairness_record)
                            _append_jsonl(fairness_path, fairness_record)
                        full_times.append(time.perf_counter() - sentinel_started)
                        sentinel_started = None
                    record["elapsed_seconds"] = time.perf_counter() - cell_started
                except Exception as error:
                    if sentinel_started is not None:
                        full_times.append(time.perf_counter() - sentinel_started)
                    record = _failure_record(
                        "controlled",
                        error,
                        repetition=repetition,
                        training_seed=entry["seed"],
                        proxy_seed=proxy_seed,
                        q=q,
                        d=d,
                    )
                    record.update({
                        "assignment_sha256": assignment_hash,
                        "table_A_by_Z": table,
                        "oracle_table_A_by_Z": oracle_table,
                    })
                    _append_jsonl(deviations_path, {
                        "utc": _utc_now(),
                        "kind": "registered_run_failure",
                        **record,
                    })
                controlled_records.append(record)
                series_records.append(record)
                _append_jsonl(controlled_path, record)

    gates = _evaluate_gates(
        bundle.payload,
        base_records,
        controlled_records,
        fairness_records,
        expected_base=len(entries) * len(expected_splits),
        expected_controlled=expected_controlled,
        synthetic_smoke=synthetic_smoke,
    )
    total_elapsed = time.perf_counter() - timing_start
    peak_rss_gib = _peak_resident_memory_gib()
    practical = _practical_gates(
        bundle.payload,
        light_times,
        full_times,
        total_elapsed_seconds=total_elapsed,
        failed_runs=sum(
            record.get("status") != "complete"
            for record in (*base_records, *controlled_records)
        ),
        peak_resident_memory_gib=peak_rss_gib,
    )
    _atomic_json(root / "gate_results.json", gates)
    timing = {
        "total_evaluation_seconds": total_elapsed,
        "peak_resident_memory_gib": peak_rss_gib,
        "lightweight": _timing_summary(light_times),
        "base_full_audit": _timing_summary(base_full_times),
        "full_audit": _timing_summary(full_times),
    }
    _atomic_json(root / "timing_report.json", timing)
    summary = {
        "schema_version": "1.0",
        "synthetic_smoke": synthetic_smoke,
        "scientific_decision": gates["decision"],
        "practical_decision": practical["decision"],
        "expected_base_records": len(entries) * len(expected_splits),
        "observed_base_records": len(base_records),
        "expected_controlled_records": expected_controlled,
        "observed_controlled_records": len(controlled_records),
        "full_audit_records": len(full_records),
        "fairness_reproduction_records": len(fairness_records),
        "protocol_raw_sha256": bundle.raw_sha256,
        "release_token_sha256": _sha256_file(root / "test_release_token.json"),
        "release_artifacts_complete": False,
        "release_artifacts_pending": [
            "suppressed_public_tables",
            "Parquet tables",
            "accessible HTML report",
            "PDF report",
            "figures and machine-readable source tables",
        ],
    }
    _atomic_json(root / "summary.json", summary)
    _write_flat_csv(root / "controlled_results.csv", controlled_records)
    _write_flat_csv(root / "base_results.csv", base_records)
    _atomic_json(root / "practical_gates.json", practical)
    _atomic_json(
        root / "publication_manifest.json",
        {
            "release_artifacts_complete": False,
            "private_internal_paths": ["records/", "base_results.csv", "controlled_results.csv"],
            "safe_claim_now": "Scientific gate computation completed; publication package incomplete.",
            "aggregate_release_minimum_cell_n": int(
                bundle.payload["artifacts"]["aggregate_release_minimum_cell_n"]
            ),
        },
    )
    _write_sha256s(root)
    return EvaluationSummary(
        root,
        str(gates["decision"]),
        str(practical["decision"]),
        len(base_records),
        len(controlled_records),
        len(full_records),
    )


@dataclass(frozen=True)
class _PreparedEvaluation:
    state: str
    batch: ACSIncomeBatch
    person_tokens: tuple[bytes, ...]
    household_tokens: tuple[bytes, ...]


def independent_fairness_metrics(
    targets: Tensor,
    scores: Tensor,
    sample_weight: Tensor,
    sensitive_features: Mapping[str, Tensor],
) -> dict[str, Any]:
    """Reproduce weighted subgroup metrics without importing fairness.py."""

    y = targets.detach().cpu().long().reshape(-1)
    p = scores.detach().cpu().double().reshape(-1)
    w = sample_weight.detach().cpu().double().reshape(-1)
    if not (len(y) == len(p) == len(w)) or len(y) == 0:
        raise ValueError("fairness inputs must have one value per nonempty row")
    if not torch.isfinite(p).all() or not torch.isfinite(w).all() or torch.any(w < 0):
        raise ValueError("fairness scores and weights must be finite and valid")
    pred = (p >= 0.5).long()
    protected = {
        name: values.detach().cpu().reshape(-1)
        for name, values in sensitive_features.items()
    }
    if set(protected) != {"SEX", "RAC1P"}:
        raise ValueError("independent fairness requires SEX and RAC1P")
    sex_values = set(int(value) for value in torch.unique(protected["SEX"]).tolist())
    race_values = set(
        int(value) for value in torch.unique(protected["RAC1P"]).tolist()
    )
    if not sex_values or not sex_values.issubset({1, 2}):
        raise ValueError("SEX must contain only registered codes 1 and 2")
    if not race_values or not race_values.issubset(set(range(1, 10))):
        raise ValueError("RAC1P contains a code outside 1..9")
    axes = {
        "SEX": [(int(value),) for value in protected["SEX"].tolist()],
        "RAC1P": [(int(value),) for value in protected["RAC1P"].tolist()],
        "SEX_x_RAC1P": [
            (int(sex), int(race))
            for sex, race in zip(protected["SEX"].tolist(), protected["RAC1P"].tolist())
        ],
    }
    universes = {
        "SEX": [(value,) for value in (1, 2)],
        "RAC1P": [(value,) for value in range(1, 10)],
        "SEX_x_RAC1P": [
            (sex, race) for sex in (1, 2) for race in range(1, 10)
        ],
    }
    result: dict[str, Any] = {"axes": {}}
    for axis, keys in axes.items():
        order = universes[axis]
        groups = []
        for key in order:
            mask = torch.tensor([item == key for item in keys], dtype=torch.bool)
            groups.append({"group": list(key), **_independent_binary_metrics(y[mask], p[mask], pred[mask], w[mask])})
        disparities = {}
        for metric in _RATE_FIELDS:
            finite = [float(group[metric]) for group in groups if group[metric] is not None]
            disparities[metric] = None if not finite else max(finite) - min(finite)
        result["axes"][axis] = {"groups": groups, "gaps": disparities}
    result["overall"] = _independent_binary_metrics(y, p, pred, w)
    return result


def compare_independent_fairness(
    independent: Mapping[str, Any],
    auditor_fairness: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare independent confusion sums, rates, gaps, and undefined masks."""

    if auditor_fairness is None:
        return {
            "status": "failed",
            "reason": "auditor fairness report missing",
            "counts_equal": False,
            "undefined_masks_equal": False,
            "max_weighted_sum_normalized_error": math.inf,
            "max_finite_rate_or_gap_abs_error": math.inf,
        }
    mappings = {
        "SEX": auditor_fairness["marginal"]["SEX"],
        "RAC1P": auditor_fairness["marginal"]["RAC1P"],
        "SEX_x_RAC1P": auditor_fairness["intersectional"],
    }
    counts_equal = True
    masks_equal = True
    max_sum_error = 0.0
    max_rate_error = 0.0
    comparisons = 0
    for axis, independent_axis in independent["axes"].items():
        auditor_axis = mappings[axis]
        auditor_groups = {
            tuple(int(value) for value in item["group"]): item
            for item in auditor_axis["groups"]
        }
        auditor_gaps = {
            str(item["metric"]): _finite_or_none(item["gap"])
            for item in auditor_axis["disparities"]
        }
        for expected in independent_axis["groups"]:
            key = tuple(expected["group"])
            observed = auditor_groups.get(key)
            if observed is None:
                counts_equal = False
                masks_equal = False
                continue
            comparisons += 1
            for name in _COUNT_FIELDS:
                counts_equal &= int(expected[name]) == int(observed[name])
            for name in _WEIGHT_FIELDS:
                max_sum_error = max(
                    max_sum_error,
                    _normalized_scalar_error(float(expected[name]), float(observed[name])),
                )
            for name in _RATE_FIELDS:
                left = expected[name]
                right = _finite_or_none(observed[name])
                masks_equal &= (left is None) == (right is None)
                if left is not None and right is not None:
                    max_rate_error = max(max_rate_error, abs(float(left) - right))
            # Gap comparison is performed once per axis below.
        for name, expected_gap in independent_axis["gaps"].items():
            observed_gap = auditor_gaps.get(name)
            masks_equal &= (expected_gap is None) == (observed_gap is None)
            if expected_gap is not None and observed_gap is not None:
                max_rate_error = max(max_rate_error, abs(float(expected_gap) - observed_gap))
    passed = (
        comparisons == 29
        and counts_equal
        and masks_equal
        and max_sum_error <= 1e-10
        and max_rate_error <= 1e-10
    )
    return {
        "status": "pass" if passed else "failed",
        "group_comparisons": comparisons,
        "registered_group_comparisons_expected": 29,
        "counts_equal": counts_equal,
        "undefined_masks_equal": masks_equal,
        "max_weighted_sum_normalized_error": max_sum_error,
        "max_finite_rate_or_gap_abs_error": max_rate_error,
    }


def _registered_fairness_view(
    fairness: Optional[Mapping[str, Any]],
) -> Optional[dict[str, Any]]:
    """Materialize the 2+9+18 registered cells, including empty cells."""

    if fairness is None:
        return None
    result = copy.deepcopy(dict(fairness))
    definitions = (
        (result["marginal"]["SEX"], [(value,) for value in (1, 2)]),
        (result["marginal"]["RAC1P"], [(value,) for value in range(1, 10)]),
        (
            result["intersectional"],
            [(sex, race) for sex in (1, 2) for race in range(1, 10)],
        ),
    )
    empty = _independent_binary_metrics(
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.float64),
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.float64),
    )
    for report, universe in definitions:
        observed = {
            tuple(int(value) for value in item["group"]): item
            for item in report["groups"]
        }
        materialized = []
        for key in universe:
            item = observed.get(key)
            if item is None:
                item = {"group": list(key), **copy.deepcopy(empty)}
            materialized.append(item)
        report["groups"] = materialized
        report["registered_empty_cells_materialized"] = True
    result["registered_group_universe"] = {
        "SEX": [1, 2],
        "RAC1P": list(range(1, 10)),
        "intersection_count": 18,
    }
    return result


def _natural_observational_metrics(
    model: nn.Sequential,
    batch: ACSIncomeBatch,
    scores: Tensor,
    independent: Mapping[str, Any],
    minimum_support: Mapping[str, Any],
    batch_size: int,
) -> dict[str, Any]:
    y = batch.targets.detach().cpu().long()
    w = batch.sample_weights.detach().cpu().double()
    p = scores.detach().cpu().double()
    logits = _logits(model, batch.inputs, batch_size)
    log_probabilities = torch.log_softmax(logits, dim=1)
    losses = -log_probabilities[torch.arange(len(y)), y]
    weight_sum = w.sum()
    predictions = (p >= 0.5).long()
    point = {
        "weighted_cross_entropy": float((w * losses).sum() / weight_sum),
        "weighted_roc_auc": _weighted_roc_auc(y, p, w),
        "weighted_brier_score": float((w * (p - y.double()).square()).sum() / weight_sum),
        "weighted_accuracy": float((w * (predictions == y).double()).sum() / weight_sum),
        "weighted_selection_rate": float((w * predictions.double()).sum() / weight_sum),
        "row_count": len(y),
        "weight_sum": float(weight_sum),
        "effective_sample_size": float(weight_sum.square() / w.square().sum()),
    }
    axes: dict[str, Any] = {}
    for axis, report in independent["axes"].items():
        groups = []
        for raw in report["groups"]:
            flags = _minimum_support_flags(raw, minimum_support)
            reported, unsupported = _support_filtered_metrics(raw, minimum_support)
            item = {
                key: copy.deepcopy(raw[key])
                for key in (
                    "group",
                    "n",
                    "effective_sample_size",
                    "weight_sum",
                    "positives",
                    "negatives",
                    "selected",
                    "rejected",
                )
            }
            item["support_flags"] = flags
            item["reported_metrics"] = reported
            item["unsupported_metrics"] = unsupported
            groups.append(item)
        gaps = {}
        for metric in _RATE_FIELDS:
            finite = [
                group["reported_metrics"][metric]
                for group in groups
                if group["reported_metrics"][metric] is not None
            ]
            gaps[metric] = None if not finite else max(finite) - min(finite)
        axes[axis] = {"groups": groups, "gaps": gaps}
    return {
        "status": "observational_model_behavior_not_causal",
        "point_estimates": point,
        "group_axes": axes,
        "minimum_support_rule": dict(minimum_support),
    }


def _minimum_support_flags(
    metrics: Mapping[str, Any],
    minimum: Mapping[str, Any],
) -> list[str]:
    flags = []
    if int(metrics["n"]) < int(minimum["unweighted_rows"]):
        flags.append("unweighted_rows")
    if float(metrics["effective_sample_size"]) < float(minimum["effective_sample_size"]):
        flags.append("effective_sample_size")
    if int(metrics["positives"]) < int(minimum["positive_labels_for_TPR_FNR"]):
        flags.append("positive_labels_for_TPR_FNR")
    if int(metrics["negatives"]) < int(minimum["negative_labels_for_FPR_TNR"]):
        flags.append("negative_labels_for_FPR_TNR")
    if int(metrics["selected"]) < int(minimum["positive_predictions_for_PPV"]):
        flags.append("positive_predictions_for_PPV")
    if int(metrics["rejected"]) < int(minimum["negative_predictions_for_NPV"]):
        flags.append("negative_predictions_for_NPV")
    return flags


def _support_filtered_metrics(
    metrics: Mapping[str, Any],
    minimum: Mapping[str, Any],
) -> tuple[dict[str, Optional[float]], dict[str, str]]:
    base_supported = (
        int(metrics["n"]) >= int(minimum["unweighted_rows"])
        and float(metrics["effective_sample_size"])
        >= float(minimum["effective_sample_size"])
    )
    conditions = {
        "prevalence": base_supported,
        "selection_rate": base_supported,
        "accuracy": base_supported,
        "brier": base_supported,
        "tpr": base_supported
        and int(metrics["positives"])
        >= int(minimum["positive_labels_for_TPR_FNR"]),
        "fnr": base_supported
        and int(metrics["positives"])
        >= int(minimum["positive_labels_for_TPR_FNR"]),
        "fpr": base_supported
        and int(metrics["negatives"])
        >= int(minimum["negative_labels_for_FPR_TNR"]),
        "tnr": base_supported
        and int(metrics["negatives"])
        >= int(minimum["negative_labels_for_FPR_TNR"]),
        "ppv": base_supported
        and int(metrics["selected"])
        >= int(minimum["positive_predictions_for_PPV"]),
        "npv": base_supported
        and int(metrics["rejected"])
        >= int(minimum["negative_predictions_for_NPV"]),
    }
    reported = {
        name: (
            None
            if not conditions[name] or metrics[name] is None
            else float(metrics[name])
        )
        for name in _RATE_FIELDS
    }
    unsupported = {
        name: "prespecified_minimum_support_not_met"
        for name, supported in conditions.items()
        if not supported
    }
    return reported, unsupported


def _weighted_roc_auc(targets: Tensor, scores: Tensor, weights: Tensor) -> Optional[float]:
    positives = targets == 1
    negatives = targets == 0
    positive_weight = float(weights[positives].sum())
    negative_weight = float(weights[negatives].sum())
    if positive_weight == 0.0 or negative_weight == 0.0:
        return None
    order = torch.argsort(scores, stable=True)
    sorted_scores = scores[order]
    sorted_targets = targets[order]
    sorted_weights = weights[order]
    concordant = 0.0
    cumulative_negative = 0.0
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        block_targets = sorted_targets[start:end]
        block_weights = sorted_weights[start:end]
        block_positive = float(block_weights[block_targets == 1].sum())
        block_negative = float(block_weights[block_targets == 0].sum())
        concordant += block_positive * (cumulative_negative + 0.5 * block_negative)
        cumulative_negative += block_negative
        start = end
    return concordant / (positive_weight * negative_weight)


def _validate_registered_design(protocol: Mapping[str, Any]) -> None:
    try:
        training = protocol["model_training"]
        proxy = protocol["controlled_proxy_oracle"]
        seeds = training["training_seeds"]
        proxy_seeds = proxy["proxy_seeds"]
        q = proxy["association_levels_q"]
        d = proxy["use_levels_margin_toggle_d"]
    except (KeyError, TypeError) as error:
        raise ProtocolIntegrityError("protocol lacks registered design fields") from error
    if not seeds or len(seeds) != len(set(seeds)):
        raise ProtocolIntegrityError("training seeds must be nonempty and unique")
    if len(proxy_seeds) != len(seeds) or len(proxy_seeds) != len(set(proxy_seeds)):
        raise ProtocolIntegrityError("proxy seeds must pair one-to-one with training seeds")
    if sorted(float(value) for value in q) != [float(value) for value in q]:
        raise ProtocolIntegrityError("association levels must be ordered")
    if sorted(float(value) for value in d) != [float(value) for value in d]:
        raise ProtocolIntegrityError("dose levels must be ordered")
    expected = len(seeds) * len(q) * len(d)
    if int(proxy["total_controlled_runs"]) != expected:
        raise ProtocolIntegrityError("total_controlled_runs is inconsistent")
    if int(proxy["repetitions_per_cell"]) != len(seeds):
        raise ProtocolIntegrityError("repetitions_per_cell is inconsistent")
    _architecture_hidden_widths(training["architecture"])


def _validate_confirmatory_constants(protocol: Mapping[str, Any]) -> None:
    training = protocol["model_training"]
    proxy = protocol["controlled_proxy_oracle"]
    expected_training = list(range(2_026_090_101, 2_026_090_131))
    expected_proxy = list(range(2_026_091_101, 2_026_091_131))
    if training["training_seeds"] != expected_training:
        raise ProtocolIntegrityError("confirmatory training seeds differ from v1")
    if proxy["proxy_seeds"] != expected_proxy:
        raise ProtocolIntegrityError("confirmatory proxy seeds differ from v1")
    if _architecture_hidden_widths(training["architecture"]) != (128, 64):
        raise ProtocolIntegrityError("confirmatory architecture differs from v1")
    if [float(value) for value in proxy["association_levels_q"]] != [0.5, 0.75, 0.95]:
        raise ProtocolIntegrityError("confirmatory association levels differ from v1")
    if [float(value) for value in proxy["use_levels_margin_toggle_d"]] != [0.0, 0.5, 1.0, 2.0]:
        raise ProtocolIntegrityError("confirmatory dose levels differ from v1")
    sentinels = {
        (float(item["q"]), float(item["d"]), str(item["role"]))
        for item in protocol["audit_sampling_and_cost"]["execution_tiers"][
            "full_audit_sentinel_cells"
        ]
    }
    expected_sentinels = {
        (0.5, 0.0, "zero_use_at_nominal_association_null"),
        (0.95, 0.0, "association_without_use"),
        (0.5, 1.0, "use_at_nominal_association_null"),
        (0.95, 1.0, "association_and_use"),
        (0.95, 2.0, "maximum_registered_signal_and_ranking"),
    }
    if sentinels != expected_sentinels:
        raise ProtocolIntegrityError("confirmatory sentinel cells differ from v1")


def _canonical_protocol_seal_hash(protocol: Mapping[str, Any]) -> str:
    normalized = copy.deepcopy(dict(protocol))
    try:
        normalized["protocol_state"]["seal_required_fields"]["protocol_sha256"] = None
    except (KeyError, TypeError):
        pass
    return _canonical_hash(normalized)


def _architecture_hidden_widths(architecture: Sequence[str]) -> tuple[int, ...]:
    if isinstance(architecture, (str, bytes)) or not architecture:
        raise ProtocolIntegrityError("model architecture is invalid")
    widths: list[int] = []
    for index, item in enumerate(architecture):
        if index % 2:
            if item != "ReLU":
                raise ProtocolIntegrityError("model architecture must alternate ReLU")
            continue
        matches = re.findall(r"(?:input_dim|\d+),(\d+),bias=True", item.replace(" ", ""))
        if len(matches) != 1:
            raise ProtocolIntegrityError(f"cannot parse architecture item {item!r}")
        widths.append(int(matches[0]))
    if len(widths) < 2 or widths[-1] != 2:
        raise ProtocolIntegrityError("registered model must end in two logits")
    return tuple(widths[:-1])


def _validate_development_isolation(data: DevelopmentFrames) -> None:
    try:
        from .acs_access import ACSArrayBundle
    except ImportError:  # pragma: no cover - access module is optional packaging
        ACSArrayBundle = ()  # type: ignore[assignment,misc]
    if isinstance(data.train, ACSArrayBundle) or isinstance(
        data.validation, ACSArrayBundle
    ):
        if not isinstance(data.train, ACSArrayBundle) or not isinstance(
            data.validation, ACSArrayBundle
        ):
            raise TypeError("development inputs must use one representation")
        if data.train.partition != "ca_train" or data.validation.partition != "ca_validation":
            raise ProtocolIntegrityError("guarded development bundles have wrong partitions")
        if tuple(data.train.feature_names) != tuple(data.validation.feature_names):
            raise ProtocolIntegrityError("development bundle feature orders differ")
        return
    for name, frame in (("train", data.train), ("validation", data.validation)):
        if len(frame) == 0:
            raise ValueError(f"development {name} frame is empty")
        states = np.asarray(frame["ST"].to_numpy(), dtype=float)
        if not np.all(states == 6):
            raise ProtocolIntegrityError("development phase may contain California only")
    train_keys = {
        (str(st), str(serial).strip())
        for st, serial in zip(data.train["ST"], data.train["SERIALNO"])
    }
    validation_keys = {
        (str(st), str(serial).strip())
        for st, serial in zip(data.validation["ST"], data.validation["SERIALNO"])
    }
    if train_keys & validation_keys:
        raise ProtocolIntegrityError("households overlap train and validation")


def _fit_development_batches(
    preprocessor: ACSIncomePreprocessor,
    data: DevelopmentFrames,
) -> tuple[ACSIncomeBatch, ACSIncomeBatch]:
    try:
        from .acs_access import ACSArrayBundle
    except ImportError:  # pragma: no cover
        ACSArrayBundle = ()  # type: ignore[assignment,misc]
    if isinstance(data.train, ACSArrayBundle):
        fit_arrays = getattr(preprocessor, "fit_from_arrays", None)
        transform_arrays = getattr(preprocessor, "transform_batch_from_arrays", None)
        if not callable(fit_arrays) or not callable(transform_arrays):
            raise RuntimeError(
                "ACSIncomePreprocessor array adapter is unavailable; refusing "
                "to reconstruct discarded identifiers"
            )
        fit_arrays(
            data.train.inputs_raw,
            data.train.targets,
            data.train.sample_weights,
            data.train.person_tokens,
            data.train.household_tokens,
            feature_names=data.train.feature_names,
            partition=data.train.partition,
        )
        train = transform_arrays(
            data.train.inputs_raw,
            data.train.targets,
            data.train.sample_weights,
            data.train.person_tokens,
            data.train.household_tokens,
            feature_names=data.train.feature_names,
        )
        validation = transform_arrays(
            data.validation.inputs_raw,
            data.validation.targets,
            data.validation.sample_weights,
            data.validation.person_tokens,
            data.validation.household_tokens,
            feature_names=data.validation.feature_names,
        )
        return train, validation
    preprocessor.fit(data.train, split_name="train")
    return (
        preprocessor.transform_batch(data.train),
        preprocessor.transform_batch(data.validation),
    )


def _prepare_evaluation_split(
    value: EvaluationFrame,
    preprocessor: ACSIncomePreprocessor,
) -> _PreparedEvaluation:
    if not isinstance(value, EvaluationFrame):
        raise TypeError("evaluation mapping values must be EvaluationFrame")
    try:
        from .acs_access import ACSArrayBundle
    except ImportError:  # pragma: no cover
        ACSArrayBundle = ()  # type: ignore[assignment,misc]
    if isinstance(value.frame, ACSArrayBundle):
        transform_arrays = getattr(preprocessor, "transform_batch_from_arrays", None)
        if not callable(transform_arrays):
            raise RuntimeError(
                "ACSIncomePreprocessor array adapter is unavailable; refusing "
                "to reconstruct discarded identifiers"
            )
        bundle = value.frame
        batch = transform_arrays(
            bundle.inputs_raw,
            bundle.targets,
            bundle.sample_weights,
            bundle.person_tokens,
            bundle.household_tokens,
            feature_names=bundle.feature_names,
        )
    else:
        batch = preprocessor.transform_batch(value.frame)
    count = len(batch.inputs)
    persons = tuple(_validate_token(token, "person") for token in value.person_tokens)
    households = tuple(_validate_token(token, "household") for token in value.household_tokens)
    if len(persons) != count or len(households) != count:
        raise ProtocolIntegrityError("opaque tokens must contain one value per row")
    if len(set(persons)) != count:
        raise ProtocolIntegrityError("person tokens must be unique within a split")
    batch_persons = tuple(bytes(row.tolist()) for row in batch.person_tokens.cpu())
    batch_households = tuple(bytes(row.tolist()) for row in batch.household_tokens.cpu())
    if batch_persons != persons or batch_households != households:
        raise ProtocolIntegrityError(
            "provider tokens differ from the preprocessing batch; tokens may "
            "not be reconstructed or rehashed"
        )
    sex_codes = set(
        int(value)
        for value in torch.unique(batch.protected_attributes["SEX"]).tolist()
    )
    race_codes = set(
        int(value)
        for value in torch.unique(batch.protected_attributes["RAC1P"]).tolist()
    )
    if not sex_codes or not sex_codes.issubset({1, 2}):
        raise ProtocolIntegrityError(
            "each evaluation split may contain only SEX codes 1 and 2"
        )
    if not race_codes or not race_codes.issubset(set(range(1, 10))):
        raise ProtocolIntegrityError("RAC1P contains missing or invalid codes")
    if any(
        bool(mask.any()) for mask in batch.protected_missing_masks.values()
    ):
        raise ProtocolIntegrityError(
            "missing SEX or RAC1P is a hard protocol failure"
        )
    return _PreparedEvaluation(
        state=value.state,
        batch=ACSIncomeBatch(
            inputs=batch.inputs.double(),
            targets=batch.targets,
            sample_weights=batch.sample_weights.double(),
            protected_attributes=batch.protected_attributes,
            protected_missing_masks=batch.protected_missing_masks,
            person_tokens=batch.person_tokens,
            household_tokens=batch.household_tokens,
        ),
        person_tokens=persons,
        household_tokens=households,
    )


def _expanded_split(split: _PreparedEvaluation, inputs: Tensor) -> _PreparedEvaluation:
    return _PreparedEvaluation(
        split.state,
        ACSIncomeBatch(
            inputs=inputs,
            targets=split.batch.targets,
            sample_weights=split.batch.sample_weights,
            protected_attributes=split.batch.protected_attributes,
            protected_missing_masks=split.batch.protected_missing_masks,
            person_tokens=split.batch.person_tokens,
            household_tokens=split.batch.household_tokens,
        ),
        split.person_tokens,
        split.household_tokens,
    )


def _batched_fidelity(model: nn.Sequential, inputs: Tensor, *, batch_size: int) -> dict[str, Any]:
    kan = mlp_to_kan(model)
    round_trip = kan_to_mlp(kan)
    first_state = model.state_dict()
    second_state = round_trip.state_dict()
    state_equal = set(first_state) == set(second_state) and all(
        torch.equal(first_state[name], second_state[name]) for name in first_state
    )
    max_values = {
        "mlp_kan_abs": 0.0,
        "mlp_kan_scale": 1.0,
        "mlp_round_trip_abs": 0.0,
        "mlp_round_trip_scale": 1.0,
    }
    disagreements = 0
    covered = 0
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start : start + batch_size]
            first = model(batch)
            second = kan(batch)
            third = round_trip(batch)
            if not torch.isfinite(first).all() or not torch.isfinite(second).all() or not torch.isfinite(third).all():
                raise FloatingPointError("nonfinite output during fidelity evaluation")
            max_values["mlp_kan_abs"] = max(max_values["mlp_kan_abs"], float((first - second).abs().max()))
            max_values["mlp_kan_scale"] = max(max_values["mlp_kan_scale"], float(first.abs().max()), float(second.abs().max()))
            max_values["mlp_round_trip_abs"] = max(max_values["mlp_round_trip_abs"], float((first - third).abs().max()))
            max_values["mlp_round_trip_scale"] = max(max_values["mlp_round_trip_scale"], float(first.abs().max()), float(third.abs().max()))
            margin_first = first[:, 1] - first[:, 0]
            margin_second = second[:, 1] - second[:, 0]
            outside = margin_first.abs() > 2e-10
            disagreements += int(((margin_first >= 0) != (margin_second >= 0))[outside].sum())
            covered += len(batch)
    return {
        "backend": "exact_relu_kan",
        "rows_covered": covered,
        "round_trip_state_tensors_equal": state_equal,
        "normalized_output_error": max_values["mlp_kan_abs"] / max_values["mlp_kan_scale"],
        "normalized_round_trip_output_error": max_values["mlp_round_trip_abs"] / max_values["mlp_round_trip_scale"],
        "decision_disagreements_outside_abs_margin_2e_10": disagreements,
    }


def _run_full_audit(
    model: nn.Sequential,
    split: _PreparedEvaluation,
    feature_names: Sequence[str],
    feature_groups: Mapping[str, Sequence[int]],
    baseline: Tensor,
    local_indices: Tensor,
    global_indices: Tensor,
    protocol: Mapping[str, Any],
    *,
    forced_proxy: Optional[str] = None,
) -> AuditResult:
    config = AuditConfig(
        local_samples=len(local_indices),
        max_global_samples=len(global_indices),
        max_validation_samples=len(global_indices),
        max_path_intervals=int(protocol["audit_sampling_and_cost"]["region_interval_cap"]),
        bootstrap_replicates=0,
        top_features=min(20, len(feature_groups)),
        max_proxy_samples=len(split.batch.inputs),
        max_proxy_features=max(100, len(feature_groups) + 2),
        proxy_report_limit=max(100, len(feature_groups) + 2),
        seed=20_260_817,
    )
    return audit_model(
        model,
        split.batch.inputs,
        feature_names=feature_names,
        feature_groups=feature_groups,
        baseline=baseline,
        targets=split.batch.targets,
        sample_weight=split.batch.sample_weights,
        sensitive_features=split.batch.protected_attributes,
        local_indices=local_indices,
        global_indices=global_indices,
        validation_indices=global_indices,
        forced_proxy_group_names=None if forced_proxy is None else (forced_proxy,),
        config=config,
    )


def _compact_audit(audit: AuditResult) -> dict[str, Any]:
    proxies = []
    if audit.proxies is not None:
        for attribute in audit.proxies.get("attributes", []):
            candidates = []
            for item in attribute.get("top_input_candidates", []):
                candidates.append({
                    key: item.get(key)
                    for key in (
                        "feature_name",
                        "group_association",
                        "weighted_group_association",
                        "baseline_intervention_mean_abs_explained_scalar_change",
                        "weighted_baseline_intervention_mean_abs_explained_scalar_change",
                        "absolute_margin_proxy_score",
                        "weighted_absolute_margin_proxy_score",
                        "weighted_absolute_margin_proxy_score_association_basis",
                        "absolute_margin_proxy_score_method",
                        "valid_binary_toggle_mean_abs_score_change",
                        "valid_binary_toggle_decision_flip_rate",
                        "valid_binary_toggle_mean_abs_explained_scalar_change",
                        "weighted_valid_binary_toggle_mean_abs_score_change",
                        "weighted_valid_binary_toggle_decision_flip_rate",
                        "weighted_valid_binary_toggle_mean_abs_explained_scalar_change",
                        "proxy_candidate_score",
                        "forced_evaluation",
                    )
                })
            proxies.append({"attribute": attribute.get("attribute"), "candidates": candidates})
    fairness = None
    if audit.fairness is not None:
        fairness = {
            "status": audit.fairness.get("status"),
            "primary_estimand": audit.fairness.get("primary_estimand"),
            "intersectional_groups": len(audit.fairness["intersectional"]["groups"]),
        }
    grouped_global = None
    grouped_local = None
    if audit.grouped_explanations is not None:
        grouped_global = copy.deepcopy(
            audit.grouped_explanations.get("global")
        )
        grouped_local = _aggregate_grouped_local(
            audit.grouped_explanations.get("local", {})
        )
    return {
        "status": "complete",
        "backend": audit.summary.get("backend"),
        "exactness": audit.summary.get("exactness"),
        "sampling": {
            "local_case_selection": audit.summary.get("local_case_selection"),
            "local_case_count": audit.local_explanations.get("case_count"),
            "global_case_selection": audit.summary.get("global_case_selection"),
            "global_case_count": audit.summary.get("global_case_count"),
            "validation_case_selection": audit.summary.get(
                "validation_case_selection"
            ),
            "validation_case_count": audit.summary.get("validation_case_count"),
        },
        "validation": dict(audit.validation),
        "global_feature_summary": copy.deepcopy(audit.global_explanation),
        "grouped_global_summary": grouped_global,
        "grouped_local_summary": grouped_local,
        "fairness": fairness,
        "proxy_candidates": proxies,
        "warning_count": len(audit.warnings),
        "timings_seconds": dict(audit.timings_seconds),
    }


def _aggregate_grouped_local(local: Mapping[str, Any]) -> dict[str, Any]:
    values: dict[str, dict[str, list[float]]] = {}
    for case in local.get("cases", []):
        for group in case.get("groups", []):
            name = str(group["name"])
            bucket = values.setdefault(
                name,
                {"centered_contribution": [], "integrated_gradient": []},
            )
            bucket["centered_contribution"].append(
                float(group["centered_local_contribution"])
            )
            bucket["integrated_gradient"].append(
                float(group["integrated_gradient"])
            )
    groups = []
    for name in sorted(values):
        row: dict[str, Any] = {"name": name}
        for metric, raw in values[name].items():
            array = np.asarray(raw, dtype=float)
            row[f"mean_{metric}"] = float(array.mean())
            row[f"median_{metric}"] = float(np.median(array))
            row[f"mean_abs_{metric}"] = float(np.abs(array).mean())
            row[f"median_abs_{metric}"] = float(np.median(np.abs(array)))
        groups.append(row)
    return {
        "case_count": int(local.get("case_count", 0)),
        "groups": groups,
        "contains_row_level_records": False,
    }


def _auditor_proxy_rank(audit: AuditResult) -> tuple[int, str, float]:
    if audit.proxies is None:
        raise RuntimeError("full audit omitted the proxy report")
    attribute = next(
        (
            item
            for item in audit.proxies.get("attributes", [])
            if item.get("attribute") == "SEX"
        ),
        None,
    )
    if attribute is None:
        raise RuntimeError("full audit omitted the SEX proxy candidates")
    candidates = [
        item
        for item in attribute.get("top_input_candidates", [])
        if item.get("feature_name") not in {"SEX", "RAC1P"}
    ]
    candidates.sort(
        key=lambda item: (
            -float(item.get("weighted_absolute_margin_proxy_score", -math.inf)),
            str(item.get("feature_name")),
        )
    )
    for index, item in enumerate(candidates, start=1):
        if item.get("feature_name") == "synthetic_proxy":
            method = str(item.get("absolute_margin_proxy_score_method"))
            return (
                index,
                method,
                float(item.get("weighted_absolute_margin_proxy_score", math.nan)),
            )
    raise RuntimeError("forced synthetic proxy is absent from the auditor ranking")


def _synthetic_proxy_candidate(audit: AuditResult) -> Mapping[str, Any]:
    if audit.proxies is None:
        raise RuntimeError("full audit omitted the proxy report")
    attribute = next(
        (
            item
            for item in audit.proxies.get("attributes", [])
            if item.get("attribute") == "SEX"
        ),
        None,
    )
    if attribute is None:
        raise RuntimeError("full audit omitted the SEX proxy candidates")
    candidate = next(
        (
            item
            for item in attribute.get("top_input_candidates", [])
            if item.get("feature_name") == "synthetic_proxy"
        ),
        None,
    )
    if candidate is None:
        raise RuntimeError("forced synthetic proxy is absent from the full audit")
    return candidate


def _inside_region_verification(model: nn.Sequential, inputs: Tensor) -> dict[str, Any]:
    margin_model = _margin_model(model)
    kan = mlp_to_kan(margin_model)
    certificate = certify_affine_regions(kan, inputs)
    radii = certificate.certified_radius(2)
    max_error = certificate.max_reconstruction_error
    probes = 0
    for row, radius_value in enumerate(radii.tolist()):
        if radius_value == 0.0:
            continue
        radius = 1.0 if math.isinf(radius_value) else float(radius_value)
        for fraction in (0.25, 0.50, 0.90):
            seed_bytes = hashlib.sha256(f"region|{row}|{fraction}".encode("ascii")).digest()[:8]
            generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(seed_bytes, "big"))
            direction = torch.randn(inputs.shape[1], generator=generator, dtype=inputs.dtype)
            norm = torch.linalg.vector_norm(direction)
            if float(norm) == 0.0:
                direction[0] = 1.0
                norm = torch.linalg.vector_norm(direction)
            point = inputs[row] + direction.to(inputs.device) / norm * (fraction * radius)
            point_batch = inputs.clone()
            point_batch[row] = point
            if not bool(certificate.contains(point_batch)[row]):
                raise RuntimeError("registered inside-radius probe left the certificate")
            with torch.no_grad():
                observed = margin_model(point.unsqueeze(0))[0, 0]
                affine = certificate.affine_outputs(point_batch)[row, 0]
            max_error = max(max_error, float(abs(observed - affine)))
            probes += 1
    return {
        "case_count": len(inputs),
        "probe_count": probes,
        "zero_radius_count": int((radii == 0).sum()),
        "infinite_radius_count": int(torch.isinf(radii).sum()),
        "max_abs_affine_error": max_error,
    }


def _margin_model(model: nn.Sequential) -> nn.Sequential:
    result = copy.deepcopy(model)
    modules = list(result.children())
    final = modules[-1]
    if not isinstance(final, nn.Linear) or final.out_features != 2:
        raise ValueError("margin model requires two logits")
    margin = nn.Linear(final.in_features, 1, bias=final.bias is not None, dtype=final.weight.dtype, device=final.weight.device)
    with torch.no_grad():
        margin.weight.copy_(final.weight[1] - final.weight[0])
        if margin.bias is not None:
            if final.bias is None:
                raise AssertionError("inconsistent bias")
            margin.bias.copy_(final.bias[1] - final.bias[0])
    modules[-1] = margin
    return nn.Sequential(*modules).eval()


def _local_case_indices(split: _PreparedEvaluation, requested: int) -> Tensor:
    households: dict[bytes, list[int]] = {}
    for index, token in enumerate(split.household_tokens):
        households.setdefault(token, []).append(index)
    prefix = f"ACSIncome-local-v1|{split.state}|".encode("utf-8")
    ordered = sorted(households, key=lambda token: hashlib.sha256(prefix + token).digest())
    selected = []
    for household in ordered[:requested]:
        selected.append(min(households[household], key=lambda index: split.person_tokens[index]))
    if not selected:
        raise ValueError("no local explanation cases available")
    return torch.tensor(selected, dtype=torch.long)


def _registered_global_row_target(protocol: Mapping[str, Any]) -> int:
    value = protocol["audit_sampling_and_cost"]["global_explanation_households"]
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, str):
        numbers = re.findall(r"\d+", value.replace(" ", ""))
        if numbers:
            return int(numbers[-1])
    raise ProtocolIntegrityError("cannot parse registered global explanation size")


def _global_case_indices(split: _PreparedEvaluation, target_rows: int) -> Tensor:
    households: dict[bytes, list[int]] = {}
    for index, token in enumerate(split.household_tokens):
        households.setdefault(token, []).append(index)
    prefix = f"ACSIncome-local-v1|{split.state}|".encode("utf-8")
    ordered = sorted(households, key=lambda token: hashlib.sha256(prefix + token).digest())
    selected: list[int] = []
    for household in ordered:
        selected.extend(households[household])
        if len(selected) >= target_rows:
            break
    if not selected:
        raise ValueError("no global explanation rows available")
    return torch.tensor(sorted(selected), dtype=torch.long)


def _audit_coverage_expectations(
    split: _PreparedEvaluation,
    local_indices: Tensor,
    global_indices: Tensor,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    requested_local = int(
        protocol["audit_sampling_and_cost"][
            "local_explanation_cases_per_model_state"
        ]
    )
    requested_global = _registered_global_row_target(protocol)
    household_count = len(set(split.household_tokens))
    local_expected = requested_local
    global_minimum = requested_global
    selected = {int(value) for value in global_indices.tolist()}
    household_members: dict[bytes, set[int]] = {}
    for index, token in enumerate(split.household_tokens):
        household_members.setdefault(token, set()).add(index)
    household_complete = all(
        not (members & selected) or members.issubset(selected)
        for members in household_members.values()
    )
    return {
        "row_count": len(split.batch.inputs),
        "available_household_count": household_count,
        "registered_local_case_target": requested_local,
        "local_case_count": local_expected,
        "registered_global_row_target": requested_global,
        "global_minimum_row_count": global_minimum,
        "global_case_count": len(global_indices),
        "validation_case_count": len(global_indices),
        "global_household_complete": household_complete,
        "local_indices_unique": len(set(int(value) for value in local_indices.tolist()))
        == len(local_indices),
        "global_indices_unique": len(selected) == len(global_indices),
    }


def _analytic_injection_error(
    base: nn.Sequential,
    injected: nn.Sequential,
    base_inputs: Tensor,
    proxy: Tensor,
    dose: float,
    batch_size: int,
) -> float:
    maximum = 0.0
    scale = 1.0
    with torch.no_grad():
        for start in range(0, len(base_inputs), batch_size):
            x = base_inputs[start : start + batch_size]
            z = proxy[start : start + batch_size]
            base_logits = base(x)
            observed = injected(torch.cat((x, z), dim=1))
            base_margin = base_logits[:, 1] - base_logits[:, 0]
            expected = base_margin + 0.5 * dose * (z[:, 1] - z[:, 0])
            actual = observed[:, 1] - observed[:, 0]
            maximum = max(maximum, float((actual - expected).abs().max()))
            scale = max(scale, float(actual.abs().max()), float(expected.abs().max()))
    return maximum / scale


def _toggle_metrics(
    model: nn.Sequential,
    base_inputs: Tensor,
    weights: Tensor,
    dose: float,
    batch_size: int,
) -> dict[str, Any]:
    total_weight = float(weights.sum())
    weighted_margin = 0.0
    weighted_probability = 0.0
    weighted_flips = 0.0
    raw_flips = 0
    maximum_oracle_error = 0.0
    with torch.no_grad():
        for start in range(0, len(base_inputs), batch_size):
            x = base_inputs[start : start + batch_size]
            w = weights[start : start + batch_size]
            z0 = torch.tensor([1.0, 0.0], dtype=x.dtype, device=x.device).expand(len(x), 2)
            z1 = torch.tensor([0.0, 1.0], dtype=x.dtype, device=x.device).expand(len(x), 2)
            out0 = model(torch.cat((x, z0), dim=1))
            out1 = model(torch.cat((x, z1), dim=1))
            margin0 = out0[:, 1] - out0[:, 0]
            margin1 = out1[:, 1] - out1[:, 0]
            delta = (margin1 - margin0).abs()
            maximum_oracle_error = max(maximum_oracle_error, float((delta - abs(dose)).abs().max()))
            weighted_margin += float((w * delta).sum())
            probability_delta = (torch.sigmoid(margin1) - torch.sigmoid(margin0)).abs()
            weighted_probability += float((w * probability_delta).sum())
            flips = (margin0 >= 0) != (margin1 >= 0)
            weighted_flips += float((w * flips.double()).sum())
            raw_flips += int(flips.sum())
    return {
        "independent_weighted_mean_abs_margin_toggle": (
            weighted_margin / total_weight
        ),
        "independent_toggle_oracle_max_abs_error": maximum_oracle_error,
        "independent_weighted_mean_abs_probability_toggle": (
            weighted_probability / total_weight
        ),
        "independent_weighted_decision_flip_fraction": (
            weighted_flips / total_weight
        ),
        "independent_unweighted_decision_flip_fraction": (
            raw_flips / len(base_inputs)
        ),
    }


def _batched_auditor_toggle_metrics(
    model: nn.Sequential,
    inputs: Tensor,
    feature_indices: Sequence[int],
    weights: Tensor,
    batch_size: int,
) -> dict[str, Any]:
    """Aggregate the public auditor toggle primitive over deterministic batches."""

    unweighted_names = (
        "valid_binary_toggle_mean_abs_score_change",
        "valid_binary_toggle_decision_flip_rate",
        "valid_binary_toggle_mean_abs_explained_scalar_change",
    )
    weighted_names = (
        "weighted_valid_binary_toggle_mean_abs_score_change",
        "weighted_valid_binary_toggle_decision_flip_rate",
        "weighted_valid_binary_toggle_mean_abs_explained_scalar_change",
    )
    raw_sums = {name: 0.0 for name in unweighted_names}
    weighted_sums = {name: 0.0 for name in weighted_names}
    total_rows = 0
    total_weight = 0.0
    expected_indices = [int(value) for value in feature_indices]
    for start in range(0, len(inputs), batch_size):
        batch_inputs = inputs[start : start + batch_size]
        batch_weights = weights[start : start + batch_size]
        observed = _audit_api.categorical_toggle_metrics(
            model,
            batch_inputs,
            feature_indices,
            sample_weight=batch_weights,
            config=AuditConfig(),
        )
        count = int(observed.get("sample_count", -1))
        weight_sum = float(batch_weights.sum())
        if (
            observed.get("method") != "valid_binary_category_toggle"
            or observed.get("feature_indices") != expected_indices
            or count != len(batch_inputs)
        ):
            raise ProtocolIntegrityError(
                "auditor categorical-toggle helper returned invalid coverage metadata"
            )
        for name in unweighted_names:
            value = float(observed.get(name, math.nan))
            if not math.isfinite(value):
                raise ProtocolIntegrityError(
                    f"auditor categorical toggle returned non-finite {name}"
                )
            raw_sums[name] += count * value
        for name in weighted_names:
            value = float(observed.get(name, math.nan))
            if not math.isfinite(value):
                raise ProtocolIntegrityError(
                    f"auditor categorical toggle returned non-finite {name}"
                )
            weighted_sums[name] += weight_sum * value
        total_rows += count
        total_weight += weight_sum
    if total_rows != len(inputs) or total_weight <= 0.0:
        raise ProtocolIntegrityError("auditor categorical toggle did not cover all rows")
    return {
        "method": "valid_binary_category_toggle",
        "sample_count": total_rows,
        "feature_indices": expected_indices,
        **{name: value / total_rows for name, value in raw_sums.items()},
        **{name: value / total_weight for name, value in weighted_sums.items()},
    }


def _semantic_proxy_rank(
    model: nn.Sequential,
    inputs: Tensor,
    groups: Mapping[str, Sequence[int]],
    baseline: Tensor,
    anchor: Tensor,
    weights: Tensor,
    batch_size: int,
) -> tuple[int, list[dict[str, Any]]]:
    original_margin = _margins(model, inputs, batch_size)
    rows = []
    for name, raw_indices in groups.items():
        if name in {"SEX", "RAC1P"}:
            continue
        indices = tuple(int(value) for value in raw_indices)
        block = inputs[:, indices]
        association = _block_association(block, anchor)
        total = 0.0
        total_weight = float(weights.sum())
        for start in range(0, len(inputs), batch_size):
            changed = inputs[start : start + batch_size].clone()
            changed[:, indices] = baseline[list(indices)]
            changed_margin = _margins(model, changed, batch_size)
            total += float((weights[start : start + batch_size] * (changed_margin - original_margin[start : start + batch_size]).abs()).sum())
        use = total / total_weight
        rows.append({"feature": name, "association": association, "absolute_margin_use": use, "score": association * use})
    rows.sort(key=lambda item: (-item["score"], item["feature"]))
    rank = next(index + 1 for index, item in enumerate(rows) if item["feature"] == "synthetic_proxy")
    return rank, rows


def _block_association(block: Tensor, groups: Tensor) -> float:
    values = block.detach().cpu().double()
    rounded = values.round()
    if values.shape[1] >= 2 and torch.allclose(values, rounded, atol=1e-8, rtol=0.0) and torch.all((rounded == 0) | (rounded == 1)) and torch.all(rounded.sum(dim=1) == 1):
        categories = torch.argmax(rounded, dim=1)
        return _cramers_v(categories, groups)
    return max((_correlation_ratio(values[:, index], groups) for index in range(values.shape[1])), default=0.0)


def _binary_table(a: Tensor, z: Tensor) -> list[list[int]]:
    return [[int(((a == row) & (z == column)).sum()) for column in (0, 1)] for row in (0, 1)]


def _oracle_binary_table(a: Tensor, q: float) -> list[list[int]]:
    counts = [int((a == value).sum()) for value in (0, 1)]
    matches = [int(math.floor(q * count + 0.5)) for count in counts]
    return [[matches[0], counts[0] - matches[0]], [counts[1] - matches[1], matches[1]]]


def _phi_from_table(table: Sequence[Sequence[int]]) -> float:
    n00, n01 = (int(value) for value in table[0])
    n10, n11 = (int(value) for value in table[1])
    denominator = math.sqrt((n10 + n11) * (n00 + n01) * (n01 + n11) * (n00 + n10))
    if denominator == 0:
        raise ValueError("phi denominator is zero")
    return (n11 * n00 - n10 * n01) / denominator


def _weighted_phi(a: Tensor, z: Tensor, weights: Tensor) -> float:
    a_values = a.double()
    z_values = z.double()
    w = weights.double()
    total = w.sum()
    mean_a = (w * a_values).sum() / total
    mean_z = (w * z_values).sum() / total
    covariance = (w * (a_values - mean_a) * (z_values - mean_z)).sum() / total
    variance_a = (w * (a_values - mean_a).square()).sum() / total
    variance_z = (w * (z_values - mean_z).square()).sum() / total
    denominator = torch.sqrt(variance_a * variance_z)
    return float(covariance / denominator) if float(denominator) > 0 else math.nan


def _correlation_ratio(values: Tensor, groups: Tensor) -> float:
    x = values.detach().cpu().double()
    g = groups.detach().cpu()
    mean = x.mean()
    denominator = ((x - mean) ** 2).sum()
    if float(denominator) == 0.0:
        return 0.0
    numerator = x.new_zeros(())
    for value in torch.unique(g):
        subset = x[g == value]
        numerator += len(subset) * (subset.mean() - mean) ** 2
    return math.sqrt(max(0.0, float(numerator / denominator)))


def _cramers_v(categories: Tensor, groups: Tensor) -> float:
    c = categories.detach().cpu().long()
    g = groups.detach().cpu().long()
    c_values, c_inverse = torch.unique(c, sorted=True, return_inverse=True)
    g_values, g_inverse = torch.unique(g, sorted=True, return_inverse=True)
    if len(c_values) < 2 or len(g_values) < 2:
        return 0.0
    table = torch.zeros((len(c_values), len(g_values)), dtype=torch.float64)
    table.index_put_(
        (c_inverse, g_inverse),
        torch.ones(len(c), dtype=table.dtype),
        accumulate=True,
    )
    expected = table.sum(1, keepdim=True) * table.sum(0, keepdim=True) / table.sum()
    chi = torch.where(expected > 0, (table - expected).square() / expected, torch.zeros_like(expected)).sum()
    return math.sqrt(float(chi / (table.sum() * min(len(c_values) - 1, len(g_values) - 1))))


def _independent_binary_metrics(y: Tensor, score: Tensor, pred: Tensor, w: Tensor) -> dict[str, Any]:
    positive = y == 1
    negative = ~positive
    selected = pred == 1
    rejected = ~selected
    tp = positive & selected
    fp = negative & selected
    tn = negative & rejected
    fn = positive & rejected
    def raw(mask: Tensor) -> int:
        return int(mask.sum())
    def weighted(mask: Tensor) -> float:
        return float(w[mask].sum())
    weight_sum = float(w.sum())
    positive_weight = weighted(positive)
    negative_weight = weighted(negative)
    selected_weight = weighted(selected)
    rejected_weight = weighted(rejected)
    tpw, fpw, tnw, fnw = weighted(tp), weighted(fp), weighted(tn), weighted(fn)
    def ratio(numerator: float, denominator: float) -> Optional[float]:
        return None if denominator == 0 else numerator / denominator
    return {
        "n": len(y),
        "positives": raw(positive), "negatives": raw(negative),
        "selected": raw(selected), "rejected": raw(rejected),
        "true_positives": raw(tp), "false_positives": raw(fp),
        "true_negatives": raw(tn), "false_negatives": raw(fn),
        "weight_sum": weight_sum,
        "effective_sample_size": (weight_sum * weight_sum / float((w * w).sum())) if float((w * w).sum()) else 0.0,
        "positive_weight": positive_weight, "negative_weight": negative_weight,
        "selected_weight": selected_weight, "rejected_weight": rejected_weight,
        "true_positive_weight": tpw, "false_positive_weight": fpw,
        "true_negative_weight": tnw, "false_negative_weight": fnw,
        "prevalence": ratio(positive_weight, weight_sum),
        "selection_rate": ratio(selected_weight, weight_sum),
        "accuracy": ratio(tpw + tnw, weight_sum),
        "tpr": ratio(tpw, positive_weight), "fnr": ratio(fnw, positive_weight),
        "fpr": ratio(fpw, negative_weight), "tnr": ratio(tnw, negative_weight),
        "ppv": ratio(tpw, selected_weight), "npv": ratio(tnw, rejected_weight),
        "brier": ratio(float((w * (score - y.double()).square()).sum()), weight_sum),
    }


def _evaluate_gates(
    protocol: Mapping[str, Any],
    base: Sequence[Mapping[str, Any]],
    controlled: Sequence[Mapping[str, Any]],
    fairness: Sequence[Mapping[str, Any]],
    *,
    expected_base: int,
    expected_controlled: int,
    synthetic_smoke: bool,
) -> dict[str, Any]:
    h1_thresholds = protocol["confirmatory_hypotheses"]["H1_exact_fidelity"]["gates"]
    h2_thresholds = protocol["confirmatory_hypotheses"]["H2_association_times_use"]["per_repetition_gates"]
    required = (
        int(protocol.get("smoke_test", {}).get("required_successes", 0))
        if synthetic_smoke
        else 27
    )
    training_seeds = [
        int(value) for value in protocol["model_training"]["training_seeds"]
    ]
    proxy_seeds = [
        int(value)
        for value in protocol["controlled_proxy_oracle"]["proxy_seeds"]
    ]
    expected_splits = (
        tuple(protocol.get("smoke_test", {}).get("expected_evaluation_splits", ()))
        if synthetic_smoke
        else ("CA_test", "TX", "IN", "NY")
    )
    expected_base_identities = {
        ("base", repetition, seed, split)
        for repetition, seed in enumerate(training_seeds)
        for split in expected_splits
    }
    observed_base_identities = [
        (
            str(record.get("kind", "")),
            int(record.get("repetition", -1)),
            int(record.get("seed", -1)),
            str(record.get("split", "")),
        )
        for record in base
    ]
    base_identities_exact = (
        len(observed_base_identities) == len(expected_base_identities)
        and set(observed_base_identities) == expected_base_identities
    )
    q_values = [
        float(value)
        for value in protocol["controlled_proxy_oracle"]["association_levels_q"]
    ]
    d_values = [
        float(value)
        for value in protocol["controlled_proxy_oracle"]["use_levels_margin_toggle_d"]
    ]
    expected_controlled_identities = {
        ("controlled", repetition, training_seed, proxy_seed, q, d)
        for repetition, (training_seed, proxy_seed) in enumerate(
            zip(training_seeds, proxy_seeds)
        )
        for q in q_values
        for d in d_values
    }
    observed_controlled_identities = [
        (
            str(record.get("kind", "")),
            int(record.get("repetition", -1)),
            int(record.get("training_seed", -1)),
            int(record.get("proxy_seed", -1)),
            float(record.get("q", math.nan)),
            float(record.get("d", math.nan)),
        )
        for record in controlled
    ]
    controlled_identities_exact = (
        len(observed_controlled_identities) == len(expected_controlled_identities)
        and set(observed_controlled_identities) == expected_controlled_identities
    )
    sentinel_roles = {
        (float(item["q"]), float(item["d"])): str(item["role"])
        for item in protocol["audit_sampling_and_cost"]["execution_tiers"][
            "full_audit_sentinel_cells"
        ]
    }
    sentinel_pairs = set(sentinel_roles)
    h1_items = []
    for record in (*base, *controlled):
        complete = record.get("status") == "complete"
        fidelity = record.get("fidelity", {})
        passed = complete and fidelity.get("backend") == "exact_relu_kan" and fidelity.get("round_trip_state_tensors_equal") is True and int(fidelity.get("rows_covered", -1)) == int(record.get("row_count", -2)) and float(fidelity.get("normalized_output_error", math.inf)) <= float(h1_thresholds["normalized_output_error_lte"]) and float(fidelity.get("normalized_round_trip_output_error", math.inf)) <= float(h1_thresholds["normalized_output_error_lte"]) and int(fidelity.get("decision_disagreements_outside_abs_margin_2e_10", 1)) == 0
        if complete and record.get("kind") == "controlled":
            passed &= float(
                record.get("analytic_injection_normalized_error", math.inf)
            ) <= float(h1_thresholds["normalized_output_error_lte"])
            pair = (float(record["q"]), float(record["d"]))
            if pair in sentinel_pairs:
                passed &= (
                    "full_audit" in record
                    and isinstance(record.get("full_auditor_proxy"), Mapping)
                    and record.get("full_audit", {}).get("role")
                    == sentinel_roles[pair]
                )
            else:
                passed &= (
                    "full_audit" not in record
                    and "full_auditor_proxy" not in record
                )
        if complete and record.get("kind") == "base":
            passed &= "audit" in record
        if complete and "audit" in record:
            compact_audit = record["audit"]
            validation = compact_audit["validation"]
            passed &= float(validation.get("local_reconstruction_max_abs_error", math.inf)) <= float(h1_thresholds["max_abs_local_affine_reconstruction_error_lte"])
            passed &= float(validation.get("path_completeness_max_abs_error", math.inf)) <= float(h1_thresholds["max_abs_IG_completeness_error_lte"])
            passed &= float(validation.get("input_vjp_max_abs_error", math.inf)) <= float(h1_thresholds["max_abs_input_VJP_error_lte"])
            passed &= float(record["inside_region"]["max_abs_affine_error"]) <= float(h1_thresholds["inside_region_affine_error_lte"])
            passed &= _full_audit_coverage_pass(
                compact_audit,
                record["inside_region"],
            )
        if complete and "full_audit" in record:
            compact_audit = record["full_audit"]
            validation = compact_audit["validation"]
            passed &= float(validation.get("local_reconstruction_max_abs_error", math.inf)) <= float(h1_thresholds["max_abs_local_affine_reconstruction_error_lte"])
            passed &= float(validation.get("path_completeness_max_abs_error", math.inf)) <= float(h1_thresholds["max_abs_IG_completeness_error_lte"])
            passed &= float(validation.get("input_vjp_max_abs_error", math.inf)) <= float(h1_thresholds["max_abs_input_VJP_error_lte"])
            passed &= float(record["full_audit"]["inside_region"]["max_abs_affine_error"]) <= float(h1_thresholds["inside_region_affine_error_lte"])
            passed &= _full_audit_coverage_pass(
                compact_audit,
                compact_audit["inside_region"],
            )
        h1_items.append(bool(passed))
    h1_pass = (
        len(base) == expected_base
        and len(controlled) == expected_controlled
        and base_identities_exact
        and controlled_identities_exact
        and all(h1_items)
    )

    by_rep: dict[int, list[Mapping[str, Any]]] = {}
    for record in controlled:
        by_rep.setdefault(int(record.get("repetition", -1)), []).append(record)
    rank_successes = 0
    h2_exact_all = True
    h3_series_successes: dict[float, int] = {}
    h3_oracle_all = True
    repetition_details = []
    expected_pairs = {(q, d) for q in q_values for d in d_values}
    maximum_rank_cells = [
        (float(item["q"]), float(item["d"]))
        for item in protocol["audit_sampling_and_cost"]["execution_tiers"][
            "full_audit_sentinel_cells"
        ]
        if item.get("role") == "maximum_registered_signal_and_ranking"
    ]
    rank_target = maximum_rank_cells[0] if len(maximum_rank_cells) == 1 else None
    for repetition, rows in sorted(by_rep.items()):
        complete = all(row.get("status") == "complete" for row in rows)
        observed_pairs = [
            (float(row.get("q", math.nan)), float(row.get("d", math.nan)))
            for row in rows
        ]
        grid_complete = (
            len(observed_pairs) == len(expected_pairs)
            and set(observed_pairs) == expected_pairs
        )
        h2_exact = complete and grid_complete
        for row in rows:
            if row.get("status") != "complete":
                h2_exact = False
                continue
            h2_exact &= all(
                math.isfinite(float(row.get(name, math.nan)))
                for name in (
                    "auditor_abs_phi",
                    "auditor_weighted_abs_phi_descriptive",
                    "weighted_valid_binary_toggle_mean_abs_explained_scalar_change",
                    "S_abs",
                )
            )
            h2_exact &= (
                row.get("method") == "valid_binary_category_toggle"
                and int(row.get("sample_count", -1))
                == int(row.get("row_count", -2))
            )
            h2_exact &= float(row["phi_abs_error"]) <= float(h2_thresholds["auditor_abs_phi_vs_analytic_phi_abs_error_lte"])
            if float(row["d"]) == 0.0:
                h2_exact &= float(row["weighted_valid_binary_toggle_mean_abs_explained_scalar_change"]) <= float(h2_thresholds["all_d_0_margin_toggle_effect_lte"])
            else:
                h2_exact &= float(row["auditor_toggle_margin_oracle_abs_error"]) <= float(h2_thresholds["all_d_positive_oracle_abs_error_lte"])
            h2_exact &= float(row["independent_toggle_oracle_max_abs_error"]) <= float(h2_thresholds["all_d_positive_oracle_abs_error_lte"])
            h2_exact &= float(row["S_abs_error"]) <= float(h2_thresholds["S_abs_vs_abs_phi_oracle_times_d_abs_error_lte"])
            pair = (float(row["q"]), float(row["d"]))
            full_proxy = row.get("full_auditor_proxy")
            if pair in sentinel_pairs:
                h2_exact &= isinstance(full_proxy, Mapping)
            else:
                h2_exact &= full_proxy is None
            if isinstance(full_proxy, Mapping):
                h2_exact &= float(
                    full_proxy.get("association_oracle_abs_error", math.inf)
                ) <= float(
                    h2_thresholds[
                        "auditor_abs_phi_vs_analytic_phi_abs_error_lte"
                    ]
                )
                h2_exact &= (
                    full_proxy.get("score_method")
                    == "valid_binary_category_toggle"
                )
                h2_exact &= (
                    full_proxy.get("score_association_basis")
                    == "unweighted_group_association"
                )
                h2_exact &= abs(
                    float(full_proxy.get("valid_toggle_margin", math.inf))
                    - abs(float(row["d"]))
                ) <= float(h2_thresholds["all_d_positive_oracle_abs_error_lte"])
                h2_exact &= math.isfinite(
                    float(
                        full_proxy.get("weighted_group_association", math.nan)
                    )
                )
                h2_exact &= math.isfinite(
                    float(
                        full_proxy.get(
                            "weighted_absolute_margin_proxy_score", math.nan
                        )
                    )
                )
                h2_exact &= float(
                    full_proxy.get("weighted_score_oracle_abs_error", math.inf)
                ) <= float(
                    h2_thresholds[
                        "S_abs_vs_abs_phi_oracle_times_d_abs_error_lte"
                    ]
                )
                h2_exact &= abs(
                    float(
                        full_proxy.get(
                            "weighted_valid_toggle_margin", math.inf
                        )
                    )
                    - abs(float(row["d"]))
                ) <= float(h2_thresholds["all_d_positive_oracle_abs_error_lte"])
        phi_order = []
        for q in sorted({float(row["q"]) for row in rows}):
            candidates = [row for row in rows if float(row["q"]) == q and row.get("status") == "complete"]
            if candidates:
                phi_order.append(float(candidates[0]["abs_phi_oracle"]))
        strict_order = all(left < right for left, right in zip(phi_order, phi_order[1:]))
        if len(phi_order) > 1:
            h2_exact &= strict_order
        rank_rows = [
            row
            for row in rows
            if row.get("auditor_proxy_rank_nonprotected") is not None
        ]
        rank_ok = (
            rank_target is not None
            and len(rank_rows) == 1
            and (float(rank_rows[0]["q"]), float(rank_rows[0]["d"]))
            == rank_target
            and int(rank_rows[0]["auditor_proxy_rank_nonprotected"]) <= 3
            and rank_rows[0].get("auditor_proxy_score_method")
            == "valid_binary_category_toggle"
        )
        rank_successes += int(rank_ok)
        h2_exact_all &= h2_exact
        series_status = {}
        for q in sorted({float(row["q"]) for row in rows}):
            series = sorted((row for row in rows if float(row["q"]) == q), key=lambda row: float(row["d"]))
            values = [float(row.get("weighted_valid_binary_toggle_mean_abs_score_change", math.nan)) for row in series]
            flips = [float(row.get("weighted_valid_binary_toggle_decision_flip_rate", math.nan)) for row in series]
            scores = [float(row.get("S_abs", math.nan)) for row in series]
            oracle = all(row.get("status") == "complete" and row.get("method") == "valid_binary_category_toggle" and int(row.get("sample_count", -1)) == int(row.get("row_count", -2)) and float(row.get("auditor_toggle_margin_oracle_abs_error", math.inf)) <= 1e-10 and float(row.get("independent_toggle_oracle_max_abs_error", math.inf)) <= 1e-10 for row in series)
            h3_oracle_all &= oracle
            monotone = _nondecreasing(values) and _nondecreasing(flips) and _nondecreasing(scores)
            spearman = _spearman([float(row["d"]) for row in series], values)
            success = complete and oracle and monotone and spearman >= 0.999999
            h3_series_successes[q] = h3_series_successes.get(q, 0) + int(success)
            series_status[str(q)] = {"success": success, "spearman": spearman}
        repetition_details.append({"repetition": repetition, "grid_complete": grid_complete, "H2_exact": h2_exact, "rank_top3": rank_ok, "H3": series_status})
    h2_pass = (
        controlled_identities_exact
        and h2_exact_all
        and rank_successes >= required
        and len(by_rep) >= required
    )
    h3_pass = (
        controlled_identities_exact
        and h3_oracle_all
        and bool(h3_series_successes)
        and all(value >= required for value in h3_series_successes.values())
    )
    expected_fairness = len(by_rep) * 5
    expected_fairness_identities = {
        ("base", repetition, seed, split)
        for repetition, seed in enumerate(training_seeds)
        for split in expected_splits
    } | {
        ("controlled_q0.95_d1", repetition, seed, "CA_test")
        for repetition, seed in enumerate(training_seeds)
    }
    observed_fairness_identities = [
        (
            str(item.get("kind", "")),
            int(item.get("repetition", -1)),
            int(item.get("seed", -1)),
            str(item.get("split", "")),
        )
        for item in fairness
    ]
    fairness_identities_exact = (
        len(observed_fairness_identities) == len(expected_fairness_identities)
        and set(observed_fairness_identities) == expected_fairness_identities
    )
    h4_pass = fairness_identities_exact and len(fairness) == expected_fairness and all(
        item.get("status") == "pass"
        and int(item.get("group_comparisons", -1)) == 29
        and item.get("counts_equal") is True
        and item.get("undefined_masks_equal") is True
        and math.isfinite(
            float(item.get("max_weighted_sum_normalized_error", math.nan))
        )
        and float(item["max_weighted_sum_normalized_error"]) <= 1e-10
        and math.isfinite(
            float(item.get("max_finite_rate_or_gap_abs_error", math.nan))
        )
        and float(item["max_finite_rate_or_gap_abs_error"]) <= 1e-10
        for item in fairness
    )
    hypotheses = {"H1": h1_pass, "H2": h2_pass, "H3": h3_pass, "H4": h4_pass}
    decision = (
        "SMOKE_PASS" if synthetic_smoke else protocol["decision_rule"]["scientific_pass_label"]
    ) if all(hypotheses.values()) else (
        "SMOKE_FAIL" if synthetic_smoke else protocol["decision_rule"]["scientific_fail_label"]
    )
    return {
        "decision": decision,
        "all_primary_hypotheses_required": True,
        "hypotheses": hypotheses,
        "coverage": {
            "base_expected": expected_base, "base_observed": len(base),
            "controlled_expected": expected_controlled, "controlled_observed": len(controlled),
            "fairness_expected": expected_fairness, "fairness_observed": len(fairness),
            "base_identities_exact": base_identities_exact,
            "controlled_identities_exact": controlled_identities_exact,
            "fairness_identities_exact": fairness_identities_exact,
        },
        "H2_rank_successes": rank_successes,
        "H3_successes_by_q": {str(key): value for key, value in h3_series_successes.items()},
        "required_empirical_successes": required,
        "repetitions": repetition_details,
    }


def _full_audit_coverage_pass(
    compact: Mapping[str, Any],
    region: Mapping[str, Any],
) -> bool:
    sampling = compact.get("sampling", {})
    validation = compact.get("validation", {})
    expected = compact.get("expected_coverage", {})
    local_count = int(sampling.get("local_case_count", -1))
    global_count = int(sampling.get("global_case_count", -2))
    validation_count = int(sampling.get("validation_case_count", -3))
    registered_local = int(expected.get("registered_local_case_target", -6))
    available_households = int(expected.get("available_household_count", -7))
    expected_local = registered_local
    row_count = int(expected.get("row_count", -8))
    registered_global = int(expected.get("registered_global_row_target", -9))
    global_minimum = registered_global
    return (
        compact.get("backend") == "exact_relu_kan"
        and compact.get("exactness") == "algebraically_exact"
        and validation.get("round_trip_state_tensors_equal") is True
        and sampling.get("local_case_selection") == "explicit_indices"
        and sampling.get("global_case_selection") == "explicit_indices"
        and sampling.get("validation_case_selection") == "explicit_indices"
        and registered_local > 0
        and available_households >= registered_local
        and row_count >= registered_global
        and local_count == expected_local
        and local_count == int(expected.get("local_case_count", -10))
        and global_count >= global_minimum
        and global_count == int(expected.get("global_case_count", -11))
        and global_count == validation_count
        and validation_count
        == int(expected.get("validation_case_count", -12))
        and int(expected.get("global_minimum_row_count", -13))
        == global_minimum
        and expected.get("global_household_complete") is True
        and expected.get("local_indices_unique") is True
        and expected.get("global_indices_unique") is True
        and int(validation.get("observed_rows", -4)) == global_count
        and int(region.get("case_count", -5)) == local_count
    )


def _practical_gates(
    protocol: Mapping[str, Any],
    light: Sequence[float],
    full: Sequence[float],
    *,
    total_elapsed_seconds: float,
    failed_runs: int,
    peak_resident_memory_gib: float,
) -> dict[str, Any]:
    limits = protocol["audit_sampling_and_cost"]["runtime_thresholds"]
    light_summary = _timing_summary(light)
    full_summary = _timing_summary(full)
    checks = {
        "light_median": light_summary["median_seconds"] <= float(limits["median_seconds_per_lightweight_injected_model_lte"]),
        "light_p95": light_summary["p95_seconds"] <= float(limits["p95_seconds_per_lightweight_injected_model_lte"]),
        "full_median": full_summary["median_seconds"] <= float(limits["median_seconds_per_full_sentinel_audit_lte"]),
        "full_p95": full_summary["p95_seconds"] <= float(limits["p95_seconds_per_full_sentinel_audit_lte"]),
        "total_wall_clock": total_elapsed_seconds / 3_600.0
        <= float(limits["total_audit_wall_clock_hours_excluding_training_and_download_lte"]),
        "peak_resident_memory": peak_resident_memory_gib
        <= float(limits["peak_resident_memory_gib_lte"]),
        "failed_or_overflowed_runs": failed_runs
        <= int(limits["failed_or_overflowed_runs"]),
    }
    return {
        "decision": "PRACTICAL_PASS" if all(checks.values()) else "PRACTICAL_FAIL",
        "checks": checks,
        "lightweight": light_summary,
        "full_audit": full_summary,
        "total_wall_clock_hours": total_elapsed_seconds / 3_600.0,
        "peak_resident_memory_gib": peak_resident_memory_gib,
        "failed_runs": failed_runs,
    }


def _positive_scores(model: nn.Sequential, inputs: Tensor, batch_size: int) -> Tensor:
    return torch.sigmoid(_margins(model, inputs, batch_size))


def _logits(model: nn.Sequential, inputs: Tensor, batch_size: int) -> Tensor:
    values = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            values.append(model(inputs[start : start + batch_size]).detach().cpu())
    return torch.cat(values).to(dtype=torch.float64)


def _margins(model: nn.Sequential, inputs: Tensor, batch_size: int) -> Tensor:
    values = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            output = model(inputs[start : start + batch_size])
            values.append((output[:, 1] - output[:, 0]).detach().cpu())
    return torch.cat(values).to(dtype=torch.float64)


def _nondecreasing(values: Sequence[float], tolerance: float = 1e-12) -> bool:
    return all(math.isfinite(value) for value in values) and all(right + tolerance >= left for left, right in zip(values, values[1:]))


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 2 or len(x) != len(y) or any(not math.isfinite(value) for value in (*x, *y)):
        return math.nan
    ranks_x = _average_ranks(x)
    ranks_y = _average_ranks(y)
    centered_x = np.asarray(ranks_x) - np.mean(ranks_x)
    centered_y = np.asarray(ranks_y) - np.mean(ranks_y)
    denominator = float(np.linalg.norm(centered_x) * np.linalg.norm(centered_y))
    return float(centered_x @ centered_y / denominator) if denominator else 0.0


def _average_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        rank = 0.5 * ((cursor + 1) + end)
        for index in order[cursor:end]:
            ranks[index] = rank
        cursor = end
    return ranks


def _timing_summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "median_seconds": math.inf, "p95_seconds": math.inf}
    array = np.asarray(values, dtype=float)
    return {"count": len(values), "median_seconds": float(np.median(array)), "p95_seconds": float(np.quantile(array, 0.95))}


def _peak_resident_memory_gib() -> float:
    try:
        import resource

        raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes; Linux and the other supported Unix runners
        # report KiB.
        divisor = 1024.0**3 if sys.platform == "darwin" else 1024.0**2
        return raw / divisor
    except (ImportError, ValueError):  # pragma: no cover - non-Unix fallback
        return math.inf


def _freeze_protocol_copy(bundle: ProtocolBundle, root: Path) -> None:
    destination = root / "frozen_protocol.json"
    if destination.exists():
        if destination.read_bytes() != bundle.path.read_bytes():
            raise ProtocolIntegrityError("existing frozen_protocol.json differs")
    else:
        destination.write_bytes(bundle.path.read_bytes())
    (root / "protocol.sha256").write_text(
        bundle.raw_sha256 + "  frozen_protocol.json\n", encoding="ascii"
    )


def _verify_protocol_copy(bundle: ProtocolBundle, root: Path) -> None:
    frozen = root / "frozen_protocol.json"
    if not frozen.is_file() or _sha256_file(frozen) != bundle.raw_sha256:
        raise ProtocolIntegrityError("frozen protocol copy/hash mismatch")
    sidecar = (root / "protocol.sha256").read_text(encoding="ascii").split()[0]
    if sidecar != bundle.raw_sha256:
        raise ProtocolIntegrityError("protocol hash sidecar mismatch")


def _validate_live_git_seal(bundle: ProtocolBundle) -> None:
    """Bind every confirmatory phase to the sealed, clean source checkout."""

    if bundle.smoke:
        return
    if bundle.external_seal is None:
        raise ProtocolIntegrityError("confirmatory execution lacks an external seal")

    module_path = Path(__file__).resolve()

    def git(*arguments: str) -> str:
        completed = subprocess.run(
            ("git", "-C", str(module_path.parent), *arguments),
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            diagnostic = completed.stderr.strip() or completed.stdout.strip()
            raise ProtocolIntegrityError(
                "cannot verify the live Git seal"
                + (f": {diagnostic}" if diagnostic else "")
            )
        return completed.stdout.strip()

    repository = Path(git("rev-parse", "--show-toplevel")).resolve()
    try:
        module_path.relative_to(repository)
    except ValueError as error:
        raise ProtocolIntegrityError(
            "acs_confirmatory.py is not loaded from the sealed Git tree"
        ) from error

    expected_commit = str(bundle.external_seal["code_commit"])
    live_commit = git("rev-parse", "HEAD")
    if live_commit != expected_commit:
        raise ProtocolIntegrityError("live Git HEAD differs from sealed code_commit")

    code_tag = str(bundle.external_seal["code_tag"])
    tagged_commit = git("rev-list", "-n", "1", code_tag)
    if tagged_commit != expected_commit:
        raise ProtocolIntegrityError("sealed code_tag does not point to code_commit")

    # Git already omits ignored paths, so registered private/output directories
    # may remain on disk without weakening this tracked/untracked source gate.
    dirty = git("status", "--porcelain=v1", "--untracked-files=all")
    if dirty:
        raise ProtocolIntegrityError(
            "confirmatory execution requires a clean sealed Git worktree"
        )


def _stage_runtime_evidence(
    bundle: ProtocolBundle,
    root: Path,
    *,
    environment_manifest_path: Optional[PathLike],
    dependency_lock_path: Optional[PathLike],
) -> None:
    """Copy sealed runtime evidence into a new run without overwriting bytes."""

    if bundle.smoke:
        if environment_manifest_path is not None or dependency_lock_path is not None:
            raise ValueError(
                "synthetic smoke creates its own runtime evidence; external "
                "runtime artifacts are confirmatory-only"
            )
        return
    if bundle.external_seal is None:
        raise ProtocolIntegrityError("confirmatory execution lacks an external seal")
    if (environment_manifest_path is None) != (dependency_lock_path is None):
        raise PhaseOrderError(
            "environment_manifest_path and dependency_lock_path must be supplied together"
        )
    if environment_manifest_path is None or dependency_lock_path is None:
        # Direct library callers may have staged both artifacts themselves.
        return

    environment_source = Path(environment_manifest_path)
    dependency_source = Path(dependency_lock_path)
    for source, label in (
        (environment_source, "environment manifest"),
        (dependency_source, "dependency lock"),
    ):
        if not source.is_file():
            raise PhaseOrderError(f"sealed {label} is missing: {source}")
    if _sha256_file(environment_source) != bundle.external_seal[
        "container_or_environment_sha256"
    ]:
        raise ProtocolIntegrityError("selected environment manifest is not sealed")
    dependency_hash = _sha256_file(dependency_source)
    if dependency_hash != bundle.external_seal["dependency_lock_sha256"]:
        raise ProtocolIntegrityError("selected dependency lock is not sealed")
    if dependency_source.name == "dependency_lock.sha256":
        raise ValueError("dependency lock filename collides with its SHA-256 sidecar")

    _copy_bytes_new(environment_source, root / "environment_manifest.json")
    dependency_destination = root / dependency_source.name
    _copy_bytes_new(dependency_source, dependency_destination)
    _write_text_new(
        root / "dependency_lock.sha256",
        f"{dependency_hash}  {dependency_destination.name}\n",
    )
    _write_text_new(
        root / "code_commit.txt",
        str(bundle.external_seal["code_commit"]) + "\n",
    )


def _stage_initial_publication_evidence(
    bundle: ProtocolBundle,
    root: Path,
    *,
    seal_manifest_path: Optional[PathLike],
    evidence_path: Optional[PathLike],
    api_snapshot_path: Optional[PathLike],
) -> None:
    """Archive the already-verified first Zenodo seal as immutable evidence.

    These files are provenance only: they cannot mint an access capability.
    The access guard has already validated the external seal while loading the
    protocol.  Here we additionally bind the saved Zenodo response/evidence to
    that seal so the later aggregate release can expose a safe timestamp chain.
    """

    supplied = (seal_manifest_path, evidence_path, api_snapshot_path)
    if bundle.smoke:
        if any(value is not None for value in supplied):
            raise ValueError(
                "synthetic smoke cannot consume initial publication evidence"
            )
        return
    if any(value is None for value in supplied):
        raise PhaseOrderError(
            "confirmatory training requires the initial seal manifest, "
            "Zenodo evidence, and Zenodo API snapshot"
        )
    if bundle.external_seal is None:
        raise ProtocolIntegrityError("confirmatory execution lacks an external seal")

    seal_source = Path(seal_manifest_path)  # type: ignore[arg-type]
    evidence_source = Path(evidence_path)  # type: ignore[arg-type]
    snapshot_source = Path(api_snapshot_path)  # type: ignore[arg-type]
    expected_names = {
        seal_source: "acs_initial_seal_manifest.json",
        evidence_source: "acs_initial_zenodo_evidence.json",
        snapshot_source: "acs_initial_zenodo_record.json",
    }
    for source, expected_name in expected_names.items():
        if not source.is_file() or source.is_symlink():
            raise PhaseOrderError(f"initial publication artifact is missing: {expected_name}")
        if source.name != expected_name:
            raise ProtocolIntegrityError(
                f"initial publication artifact must be named {expected_name}"
            )

    seal_payload = _read_json(seal_source)
    if seal_payload != bundle.external_seal:
        raise ProtocolIntegrityError(
            "initial seal provenance differs from the validated external seal"
        )
    evidence = _read_json(evidence_source)
    snapshot_bytes = snapshot_source.read_bytes()
    snapshot = _read_json(snapshot_source)
    required_evidence = {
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
    if set(evidence) != required_evidence:
        raise ProtocolIntegrityError("initial Zenodo evidence schema differs")
    if (
        evidence.get("kind") != "exactkan_acs_initial_zenodo_evidence"
        or evidence.get("provider") != "Zenodo"
        or evidence.get("access") != "public"
        or evidence.get("license") != "CC0-1.0"
        or evidence.get("verification_transport") != "official_network"
        or evidence.get("api_snapshot_filename") != snapshot_source.name
        or evidence.get("api_response_sha256") != _sha256_bytes(snapshot_bytes)
        or evidence.get("api_response_size") != len(snapshot_bytes)
    ):
        raise ProtocolIntegrityError("initial Zenodo evidence binding is invalid")
    policy = bundle.payload["protocol_state"].get(
        "initial_publication_verification"
    )
    if not isinstance(policy, Mapping):
        raise ProtocolIntegrityError("initial publication policy is missing")
    allowlist = policy.get("attachment_allowlist")
    if not isinstance(allowlist, list) or len(allowlist) != 7:
        raise ProtocolIntegrityError("initial attachment allowlist is invalid")
    expected_orcid = _normalized_orcid(
        bundle.payload["responsibility_and_funding"]["author"]["orcid"]
    )
    if _normalized_orcid(evidence.get("creator_orcid")) != expected_orcid:
        raise ProtocolIntegrityError("initial Zenodo creator ORCID differs")
    relation = policy.get("required_relation")
    if (
        not isinstance(relation, Mapping)
        or relation.get("relation") != "IsSupplementTo"
        or evidence.get("relation_is_supplement_to")
        != relation.get("identifier")
        or evidence.get("license") != policy.get("required_license")
    ):
        raise ProtocolIntegrityError("initial Zenodo publication policy differs")
    record_id = evidence.get("zenodo_record_id")
    if isinstance(record_id, bool) or not isinstance(record_id, int) or record_id <= 0:
        raise ProtocolIntegrityError("initial Zenodo record id is invalid")
    doi = f"10.5281/zenodo.{record_id}"
    if evidence.get("zenodo_doi") != doi:
        raise ProtocolIntegrityError("initial Zenodo DOI differs from its record id")
    if bundle.external_seal.get("timestamp_record_url_or_doi") not in {
        doi,
        f"https://doi.org/{doi}",
    }:
        raise ProtocolIntegrityError("initial Zenodo DOI differs from the sealed DOI")
    if evidence.get("published_utc") != bundle.external_seal.get(
        "trusted_timestamp_utc"
    ):
        raise ProtocolIntegrityError(
            "initial Zenodo timestamp differs from the sealed timestamp"
        )
    attachments = evidence.get("attachments")
    if not isinstance(attachments, list) or len(attachments) != len(allowlist):
        raise ProtocolIntegrityError("initial Zenodo attachment evidence is empty")
    keyed: dict[str, Mapping[str, Any]] = {}
    for item in attachments:
        if not isinstance(item, Mapping):
            raise ProtocolIntegrityError("initial Zenodo attachment is invalid")
        if set(item) != {
            "filename",
            "sha256",
            "size",
            "provider_checksum",
            "download_url_sha256",
        }:
            raise ProtocolIntegrityError("initial attachment evidence schema differs")
        filename = item.get("filename")
        if not isinstance(filename, str) or filename in keyed:
            raise ProtocolIntegrityError("initial Zenodo attachment names are invalid")
        if not _is_sha256(item.get("sha256")):
            raise ProtocolIntegrityError("initial Zenodo attachment hash is invalid")
        size = item.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ProtocolIntegrityError("initial Zenodo attachment size is invalid")
        keyed[filename] = item
    if set(keyed) != set(allowlist):
        raise ProtocolIntegrityError("initial attachment evidence allowlist differs")
    _validate_initial_snapshot_metadata(
        snapshot,
        evidence,
        keyed,
        allowlist=allowlist,
        expected_orcid=expected_orcid,
        relation_identifier=str(relation["identifier"]),
    )
    protocol_attachment = keyed.get(bundle.path.name)
    if (
        protocol_attachment is None
        or protocol_attachment.get("sha256") != bundle.raw_sha256
        or protocol_attachment.get("size") != bundle.path.stat().st_size
    ):
        raise ProtocolIntegrityError(
            "initial Zenodo evidence does not bind the frozen protocol bytes"
        )
    local_artifacts = {
        allowlist[0]: bundle.path,
        allowlist[3]: _registered_dependency_lock_path(root),
        allowlist[4]: root / "environment_manifest.json",
        allowlist[5]: root / "split_algorithm_test_vectors.json",
        allowlist[6]: Path(__file__).resolve().parents[2]
        / "docs"
        / "ACS_CONFIRMATORY_PROTOCOL.md",
    }
    for filename, path in local_artifacts.items():
        if not path.is_file():
            raise PhaseOrderError(f"initial public artifact is missing: {filename}")
        if (
            keyed[filename]["sha256"] != _sha256_file(path)
            or keyed[filename]["size"] != path.stat().st_size
        ):
            raise ProtocolIntegrityError(
                f"initial public artifact binding differs: {filename}"
            )

    for source, destination_name in expected_names.items():
        _copy_bytes_new(source, root / destination_name)


def _validate_initial_snapshot_metadata(
    snapshot: Mapping[str, Any],
    evidence: Mapping[str, Any],
    attachments: Mapping[str, Mapping[str, Any]],
    *,
    allowlist: Sequence[str],
    expected_orcid: str,
    relation_identifier: str,
) -> None:
    record_id = evidence["zenodo_record_id"]
    if (
        str(snapshot.get("id")) != str(record_id)
        or str(snapshot.get("doi", "")).casefold()
        != str(evidence["zenodo_doi"]).casefold()
        or not _same_utc_timestamp(
            snapshot.get("created"), evidence.get("published_utc")
        )
        or snapshot.get("status") != "published"
        or snapshot.get("state") != "done"
        or snapshot.get("submitted") is not True
    ):
        raise ProtocolIntegrityError("initial Zenodo API record binding is invalid")
    metadata = snapshot.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ProtocolIntegrityError("initial Zenodo API metadata is missing")
    creators = metadata.get("creators")
    if not isinstance(creators, list) or not any(
        isinstance(item, Mapping)
        and _normalized_orcid(item.get("orcid")) == expected_orcid
        for item in creators
    ):
        raise ProtocolIntegrityError("initial Zenodo API creator ORCID differs")
    related = metadata.get("related_identifiers")
    if not isinstance(related, list) or not any(
        isinstance(item, Mapping)
        and re.sub(
            r"[^a-z]", "", str(item.get("relation", "")).casefold()
        )
        == "issupplementto"
        and _normalized_doi(item.get("identifier"))
        == _normalized_doi(relation_identifier)
        for item in related
    ):
        raise ProtocolIntegrityError("initial Zenodo API relation is missing")
    license_value = metadata.get("license")
    if isinstance(license_value, Mapping):
        license_value = license_value.get("id") or license_value.get("title")
    if str(license_value).casefold() not in {"cc-zero", "cc0-1.0"}:
        raise ProtocolIntegrityError("initial Zenodo API license is not CC0")
    access = snapshot.get("access")
    access_status = access.get("status") if isinstance(access, Mapping) else None
    if not (
        str(snapshot.get("access_right", "")).casefold() == "open"
        or str(metadata.get("access_right", "")).casefold() == "open"
        or str(access_status).casefold() == "open"
    ):
        raise ProtocolIntegrityError("initial Zenodo API record is not public")
    files = snapshot.get("files")
    if not isinstance(files, list) or len(files) != len(allowlist):
        raise ProtocolIntegrityError("initial Zenodo API file list is incomplete")
    api_files: dict[str, Mapping[str, Any]] = {}
    for item in files:
        if not isinstance(item, Mapping):
            raise ProtocolIntegrityError("initial Zenodo API file metadata is invalid")
        name = item.get("key") or item.get("filename")
        if not isinstance(name, str) or name in api_files:
            raise ProtocolIntegrityError("initial Zenodo API filenames are invalid")
        api_files[name] = item
    if set(api_files) != set(allowlist):
        raise ProtocolIntegrityError("initial Zenodo API file allowlist differs")
    for filename in allowlist:
        api_item = api_files[filename]
        binding = attachments[filename]
        checksum = api_item.get("checksum")
        links = api_item.get("links")
        url = (
            links.get("self") or links.get("content") or links.get("download")
            if isinstance(links, Mapping)
            else None
        )
        if (
            api_item.get("size") != binding["size"]
            or checksum != binding.get("provider_checksum")
            or not isinstance(url, str)
            or _sha256_bytes(url.encode("utf-8"))
            != binding.get("download_url_sha256")
        ):
            raise ProtocolIntegrityError(
                f"initial Zenodo API attachment binding differs: {filename}"
            )
        if isinstance(checksum, str) and checksum.casefold().startswith("sha256:"):
            if checksum.split(":", 1)[1].casefold() != binding["sha256"]:
                raise ProtocolIntegrityError(
                    f"initial Zenodo attachment checksum differs: {filename}"
                )


def _normalized_orcid(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    candidate = value.strip().removeprefix("https://orcid.org/")
    return candidate.upper()


def _normalized_doi(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    candidate = value.strip().casefold()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if candidate.startswith(prefix):
            candidate = candidate[len(prefix) :]
    return candidate


def _same_utc_timestamp(first: Any, second: Any) -> bool:
    if not isinstance(first, str) or not isinstance(second, str):
        return False
    try:
        first_value = datetime.fromisoformat(first.replace("Z", "+00:00"))
        second_value = datetime.fromisoformat(second.replace("Z", "+00:00"))
    except ValueError:
        return False
    if first_value.tzinfo is None or second_value.tzinfo is None:
        return False
    return first_value.astimezone(timezone.utc) == second_value.astimezone(timezone.utc)


def _registered_dependency_lock_path(root: Path) -> Path:
    """Resolve the one dependency-lock file named by its immutable sidecar."""

    sidecar = root / "dependency_lock.sha256"
    if not sidecar.is_file():
        raise PhaseOrderError("dependency_lock.sha256 is required before pre-unlock")
    fields = sidecar.read_text(encoding="ascii").strip().split("  ", 1)
    if len(fields) != 2 or not _is_sha256(fields[0]):
        raise ProtocolIntegrityError("dependency lock sidecar is malformed")
    lock = _bounded_artifact_path(root, fields[1])
    if lock.parent.resolve() != root.resolve():
        raise ProtocolIntegrityError("dependency lock must be stored in the run root")
    if _sha256_file(lock) != fields[0]:
        raise ProtocolIntegrityError("dependency lock differs from its sidecar")
    return lock


def _validate_runtime_environment(bundle: ProtocolBundle, root: Path) -> None:
    """Compare the executing runtime and dependency bytes with the seal."""

    if bundle.smoke:
        return
    if bundle.external_seal is None:
        raise ProtocolIntegrityError("confirmatory execution lacks an external seal")
    seal = bundle.external_seal
    environment_path = root / "environment_manifest.json"
    code_path = root / "code_commit.txt"
    dependency_sidecar = root / "dependency_lock.sha256"
    for path in (environment_path, code_path, dependency_sidecar):
        if not path.is_file():
            raise PhaseOrderError(
                f"{path.name} is required for confirmatory runtime verification"
            )

    if _sha256_file(environment_path) != seal["container_or_environment_sha256"]:
        raise ProtocolIntegrityError("environment manifest differs from frozen seal")
    if code_path.read_text(encoding="utf-8").strip() != seal["code_commit"]:
        raise ProtocolIntegrityError("code_commit.txt differs from frozen seal")

    sidecar_fields = dependency_sidecar.read_text(encoding="utf-8").strip().split()
    if len(sidecar_fields) != 2 or not _is_sha256(sidecar_fields[0]):
        raise ProtocolIntegrityError(
            "dependency_lock.sha256 must bind one concrete dependency-lock file"
        )
    dependency_hash, dependency_relative = sidecar_fields
    if dependency_hash != seal["dependency_lock_sha256"]:
        raise ProtocolIntegrityError("dependency lock hash differs from frozen seal")
    dependency_path = _bounded_artifact_path(root, dependency_relative)
    if dependency_path == dependency_sidecar.resolve():
        raise ProtocolIntegrityError("dependency sidecar cannot hash itself")
    if _sha256_file(dependency_path) != dependency_hash:
        raise ProtocolIntegrityError("effective dependency-lock bytes changed")

    manifest = _read_json(environment_path)
    try:
        import pandas as pd
    except ImportError as error:  # pragma: no cover - training already needs pandas
        raise ProtocolIntegrityError("pandas is absent from the sealed runtime") from error

    expected_versions = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
    }
    for name, expected in expected_versions.items():
        observed = _environment_manifest_value(
            manifest,
            (name, f"{name}_version"),
            sections=("runtime", "versions", "packages", "dependencies"),
        )
        if str(observed) != expected:
            raise ProtocolIntegrityError(
                f"effective {name} version differs from environment manifest"
            )
    observed_platform = _environment_manifest_value(
        manifest,
        ("platform", "platform_string"),
        sections=("runtime", "system"),
    )
    if str(observed_platform) != platform.platform():
        raise ProtocolIntegrityError(
            "effective platform differs from environment manifest"
        )
    runtime = manifest.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ProtocolIntegrityError("environment manifest lacks runtime details")
    if runtime.get("system") != platform.system():
        raise ProtocolIntegrityError("effective operating system differs from manifest")
    if runtime.get("machine") != platform.machine():
        raise ProtocolIntegrityError("effective machine architecture differs from manifest")
    executable = Path(sys.executable).resolve()
    if str(executable) != runtime.get("python_executable_resolved"):
        raise ProtocolIntegrityError("effective Python executable path differs from manifest")
    if _sha256_file(executable) != runtime.get("python_executable_sha256"):
        raise ProtocolIntegrityError("effective Python executable bytes differ from manifest")

    packages = manifest.get("packages")
    if not isinstance(packages, Mapping) or not packages:
        raise ProtocolIntegrityError("environment manifest lacks package versions")
    for distribution, expected_version in packages.items():
        try:
            observed_version = importlib.metadata.version(str(distribution))
        except importlib.metadata.PackageNotFoundError as error:
            raise ProtocolIntegrityError(
                f"sealed package is missing: {distribution}"
            ) from error
        if observed_version != str(expected_version):
            raise ProtocolIntegrityError(
                f"effective {distribution} version differs from manifest"
            )

    dependency_manifest = manifest.get("dependency_lock")
    if not isinstance(dependency_manifest, Mapping):
        raise ProtocolIntegrityError("environment manifest lacks dependency-lock binding")
    if dependency_manifest.get("sha256") != dependency_hash:
        raise ProtocolIntegrityError(
            "environment manifest names a different dependency lock"
        )
    torch_runtime = manifest.get("torch_runtime")
    if not isinstance(torch_runtime, Mapping):
        raise ProtocolIntegrityError("environment manifest lacks torch runtime details")
    if torch_runtime.get("training_device") != "cpu":
        raise ProtocolIntegrityError("confirmatory training_device must be cpu")
    if torch_runtime.get("default_dtype") != str(torch.get_default_dtype()):
        raise ProtocolIntegrityError("effective torch default dtype differs from manifest")
    _validate_torch_thread_settings(torch_runtime)

    registered_determinism = bundle.payload["model_training"]["determinism"]
    declared_determinism = manifest.get("determinism")
    if not isinstance(declared_determinism, Mapping):
        declared_determinism = manifest.get("deterministic_settings")
    if not isinstance(declared_determinism, Mapping):
        raise ProtocolIntegrityError(
            "environment manifest lacks deterministic runtime settings"
        )
    for key in ("torch_use_deterministic_algorithms", "data_loader_workers"):
        if declared_determinism.get(key) != registered_determinism[key]:
            raise ProtocolIntegrityError(
                f"environment determinism setting {key} differs from protocol"
            )
    deterministic_before = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        if not torch.are_deterministic_algorithms_enabled():
            raise ProtocolIntegrityError(
                "effective torch runtime cannot enable deterministic algorithms"
            )
    finally:
        torch.use_deterministic_algorithms(deterministic_before)


def _validate_torch_thread_settings(torch_runtime: Mapping[str, Any]) -> None:
    expected = {
        "intraop_threads_at_capture": torch.get_num_threads(),
        "interop_threads_at_capture": torch.get_num_interop_threads(),
    }
    for key, observed in expected.items():
        declared = torch_runtime.get(key)
        if isinstance(declared, bool) or not isinstance(declared, int):
            raise ProtocolIntegrityError(
                f"environment manifest lacks integer torch setting {key}"
            )
        if declared != observed:
            raise ProtocolIntegrityError(
                f"effective torch setting {key} differs from environment manifest"
            )


def _environment_manifest_value(
    manifest: Mapping[str, Any],
    keys: Sequence[str],
    *,
    sections: Sequence[str],
) -> Any:
    containers: list[Mapping[str, Any]] = [manifest]
    containers.extend(
        value
        for name in sections
        if isinstance((value := manifest.get(name)), Mapping)
    )
    for container in containers:
        for key in keys:
            if key not in container:
                continue
            value = container[key]
            if isinstance(value, Mapping) and "version" in value:
                value = value["version"]
            return value
    raise ProtocolIntegrityError(
        "environment manifest lacks " + "/".join(keys)
    )


def _stage_split_algorithm_test_vectors(
    bundle: ProtocolBundle,
    root: Path,
) -> None:
    filename = "split_algorithm_test_vectors.json"
    repository_candidate = (
        Path(__file__).resolve().parents[2] / "benchmark" / "protocols" / filename
    )
    candidates = (bundle.path.parent / filename, repository_candidate)
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        raise PhaseOrderError(f"{filename} is required before training")
    _validate_split_algorithm_test_vectors(source)
    destination = root / filename
    payload = source.read_bytes()
    if destination.exists():
        if destination.read_bytes() != payload:
            raise ProtocolIntegrityError(f"existing {filename} differs")
    else:
        destination.write_bytes(payload)


def _validate_split_algorithm_test_vectors(path: Path) -> None:
    if not path.is_file():
        raise PhaseOrderError("split_algorithm_test_vectors.json is missing")
    payload = _read_json(path)
    if payload.get("synthetic_only") is not True:
        raise ProtocolIntegrityError("split test vectors must be synthetic-only")
    vectors = payload.get("vectors")
    if not isinstance(vectors, list) or not vectors:
        raise ProtocolIntegrityError("split test vectors are empty")
    observed_splits: set[str] = set()
    for item in vectors:
        if not isinstance(item, Mapping):
            raise ProtocolIntegrityError("split test vector is not an object")
        household_key = item.get("household_key")
        if not isinstance(household_key, str) or not household_key:
            raise ProtocolIntegrityError("split test vector has an invalid household key")
        raw = (
            "ACSIncome-v1|2018|1-Year|CA|" + household_key
        ).encode("utf-8")
        digest = hashlib.sha256(raw).digest()
        independent_bucket = int.from_bytes(digest[:8], "big", signed=False) % 10_000
        bucket = household_hash_bucket(household_key)
        split = "train" if bucket < 7_000 else "validation" if bucket < 8_500 else "test"
        if (
            bucket != independent_bucket
            or item.get("sha256") != digest.hex()
            or item.get("first_eight_bytes_hex") != digest[:8].hex()
            or item.get("bucket") != bucket
            or item.get("split") != split
        ):
            raise ProtocolIntegrityError("split algorithm test vector failed")
        observed_splits.add(split)
    if observed_splits != {"train", "validation", "test"}:
        raise ProtocolIntegrityError("split vectors do not cover all partitions")


def _stage_category_dictionary_manifest(
    bundle: ProtocolBundle,
    root: Path,
    source_manifest: Mapping[str, Any],
    valid_category_codes: Optional[Mapping[str, Sequence[int]]],
) -> None:
    if valid_category_codes is None:
        raise ProtocolIntegrityError(
            "official category codes are required before checkpoint training"
        )
    normalized = {
        str(name): [int(value) for value in values]
        for name, values in sorted(valid_category_codes.items())
    }
    category_codes_hash = _canonical_hash(normalized)
    if bundle.smoke:
        dictionary_hash = category_codes_hash
        kind = "synthetic_smoke_category_dictionary_binding"
    else:
        dictionary_hash = source_manifest.get("category_dictionary_sha256")
        source_codes_hash = source_manifest.get("category_codes_sha256")
        if not _is_sha256(dictionary_hash) or not _is_sha256(source_codes_hash):
            raise ProtocolIntegrityError(
                "canonical ingestion manifest lacks category dictionary bindings"
            )
        if source_codes_hash != category_codes_hash:
            raise ProtocolIntegrityError(
                "development category codes differ from the ingestion manifest"
            )
        kind = "sealed_acs_category_dictionary_binding"
    _atomic_json(
        root / "category_dictionary_manifest.json",
        {
            "schema_version": "1.0",
            "kind": kind,
            "protocol_raw_sha256": bundle.raw_sha256,
            "category_dictionary_sha256": dictionary_hash,
            "category_codes_sha256": category_codes_hash,
            "source_manifest_sha256": _sha256_file(root / "source_manifest.json"),
            "contains_dictionary_rows": False,
        },
    )


def _validate_category_dictionary_manifest(root: Path) -> None:
    path = root / "category_dictionary_manifest.json"
    if not path.is_file():
        raise PhaseOrderError("category dictionary manifest is missing")
    manifest = _read_json(path)
    for key in (
        "protocol_raw_sha256",
        "category_dictionary_sha256",
        "category_codes_sha256",
        "source_manifest_sha256",
    ):
        if not _is_sha256(manifest.get(key)):
            raise ProtocolIntegrityError(
                f"category dictionary manifest has invalid {key}"
            )
    source_path = root / "source_manifest.json"
    if _sha256_file(source_path) != manifest["source_manifest_sha256"]:
        raise ProtocolIntegrityError(
            "category dictionary binding points to a different source manifest"
        )
    source = _read_json(source_path)
    if source.get("kind") != "synthetic":
        if source.get("category_dictionary_sha256") != manifest[
            "category_dictionary_sha256"
        ]:
            raise ProtocolIntegrityError(
                "category dictionary hash differs from source manifest"
            )
        if source.get("category_codes_sha256") != manifest[
            "category_codes_sha256"
        ]:
            raise ProtocolIntegrityError(
                "category-code hash differs from source manifest"
            )


def _ensure_environment_evidence(bundle: ProtocolBundle, root: Path) -> None:
    environment = root / "environment_manifest.json"
    if not environment.exists():
        if not bundle.smoke:
            raise PhaseOrderError("frozen environment_manifest.json is required before training")
        _atomic_json(environment, {
            "kind": "synthetic_smoke_environment",
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "network_access": False,
        })
    if not bundle.smoke:
        for name in ("code_commit.txt", "dependency_lock.sha256"):
            if not (root / name).is_file():
                raise PhaseOrderError(f"{name} is required before confirmatory training")


def _phase_access_ledger(
    bundle: ProtocolBundle,
    root: Path,
    provider: Optional[ConfirmatoryDataProvider] = None,
) -> Any:
    """Return one hash-chain ledger shared with the guarded data provider."""

    from .acs_access import HashChainLedger

    expected_path = (root / "access_log.ndjson").resolve()
    supplied = getattr(provider, "access_ledger", None) if provider is not None else None
    ledger = supplied() if callable(supplied) else None
    if ledger is None:
        ledger = HashChainLedger(expected_path, code_commit=_code_commit(bundle))
    if not isinstance(ledger, HashChainLedger):
        raise TypeError("provider access_ledger() must return HashChainLedger")
    if ledger.path.resolve() != expected_path:
        raise ProtocolIntegrityError(
            "provider and runner must share output/access_log.ndjson as their sole ledger"
        )
    if ledger.code_commit != _code_commit(bundle):
        raise ProtocolIntegrityError("access ledger uses a different code commit")
    ledger.verify()
    return ledger


def _initialize_private_phase5_records(
    root: Path,
) -> tuple[Path, Path, Path, Path, Path]:
    """Create every private stream before any held-out provider call."""

    records = root / "records"
    records.mkdir(parents=True, exist_ok=False)
    _atomic_json_new(
        records / "MANIFEST.json",
        {
            "classification": "PRIVATE_INTERNAL_NOT_FOR_PUBLICATION",
            "reason": (
                "Compact run-level evidence may contain aggregate cells below "
                "the registered public-release support threshold."
            ),
            "contains_raw_rows": False,
            "contains_stable_row_identifiers": False,
            "public_release_requires_suppression_pipeline": True,
        },
    )
    paths = (
        records / "base.jsonl",
        records / "controlled.jsonl",
        records / "full_audit.jsonl",
        records / "fairness_reproduction.jsonl",
        root / "deviation_log.ndjson",
    )
    for path in paths:
        path.touch(exist_ok=False)
    return paths


def _validate_provider_mode(
    bundle: ProtocolBundle,
    provider: ConfirmatoryDataProvider,
) -> None:
    """Prevent a custom adapter from bypassing the real ACS access guard."""

    if bundle.smoke:
        if not isinstance(provider, SyntheticSmokeProvider):
            raise ProtocolIntegrityError(
                "synthetic smoke requires SyntheticSmokeProvider"
            )
        return
    if type(provider) is not GuardedACSArrayProvider:
        raise ProtocolIntegrityError(
            "confirmatory ACS execution requires the concrete guarded provider"
        )
    provider_ledger = provider.access_ledger()
    if provider_ledger.path.resolve() != (
        provider._checkpoint_manifest_path.parent / "access_log.ndjson"
    ).resolve():
        raise ProtocolIntegrityError(
            "confirmatory guarded provider does not use its canonical run ledger"
        )


def _verify_unlock_token(bundle: ProtocolBundle, root: Path, *, synthetic_smoke: bool) -> dict[str, Any]:
    token_path = root / "test_release_token.json"
    if not token_path.is_file():
        raise PhaseOrderError("evaluation is locked; release token is missing")
    token = _read_json(token_path)
    if token.get("kind") != "one_way_test_release" or token.get("synthetic_smoke") is not synthetic_smoke:
        raise ProtocolIntegrityError("release token type does not match this execution")
    if token.get("protocol_raw_sha256") != bundle.raw_sha256:
        raise ProtocolIntegrityError("release token protocol hash mismatch")
    expected_token_hash = token.get("token_sha256")
    unsigned = dict(token)
    unsigned.pop("token_sha256", None)
    if expected_token_hash != _canonical_hash(unsigned):
        raise ProtocolIntegrityError("release token content hash mismatch")
    for name, expected in token.get("artifact_sha256", {}).items():
        artifact = root / name
        if not artifact.is_file() or _sha256_file(artifact) != expected:
            raise ProtocolIntegrityError(f"post-unlock artifact changed: {name}")
    checkpoint_manifest = _read_json(root / "checkpoint_manifest.json")
    for entry in checkpoint_manifest["entries"]:
        for path_key, hash_key in (("checkpoint", "checkpoint_sha256"), ("manifest", "manifest_sha256")):
            if _sha256_file(_bounded_artifact_path(root, entry[path_key])) != entry[hash_key]:
                raise ProtocolIntegrityError("checkpoint changed after test unlock")
    return token


def _failure_record(kind: str, error: Exception, **context: Any) -> dict[str, Any]:
    return {"kind": kind, **context, "status": "failed", "error_type": type(error).__name__, "error": str(error)}


def _write_flat_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    keys = sorted({key for record in records for key, value in record.items() if not isinstance(value, (dict, list, tuple))})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for record in records:
            writer.writerow({key: _json_safe(record.get(key)) for key in keys})


def _write_sha256s(root: Path) -> None:
    destination = root / "SHA256SUMS"
    rows = []
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item != destination):
        rows.append(f"{_sha256_file(path)}  {path.relative_to(root)}")
    destination.write_text("\n".join(rows) + "\n", encoding="ascii")


def _strict_json_object(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    payload = _json_safe(dict(value))
    if not isinstance(payload, dict):
        raise TypeError(f"{name} must serialize as an object")
    json.dumps(payload, allow_nan=False)
    return payload


def _reject_private_manifest_fields(value: Any) -> None:
    forbidden = {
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
    }
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in forbidden:
                raise ProtocolIntegrityError(
                    f"source manifest contains prohibited row-level field {key!r}"
                )
            _reject_private_manifest_fields(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_private_manifest_fields(item)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(serialized)
        temporary = Path(handle.name)
    temporary.replace(path)


def _atomic_json_new(path: Path, payload: Mapping[str, Any]) -> None:
    serialized = json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(serialized)


def _copy_bytes_new(source: Path, destination: Path) -> None:
    payload = source.read_bytes()
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)


def _write_text_new(destination: Path, payload: str) -> None:
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(payload)


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_json_safe(payload), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ProtocolIntegrityError(f"{path.name} must contain a JSON object")
    return value


def _bounded_artifact_path(root: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ProtocolIntegrityError("artifact path is invalid")
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise ProtocolIntegrityError("artifact path escapes run directory") from error
    if not candidate.is_file():
        raise ProtocolIntegrityError(f"artifact is missing: {relative}")
    return candidate


def _assert_phase_absent(root: Path, name: str, phase: str) -> None:
    if (root / name).exists():
        raise PhaseOrderError(f"cannot enter {phase}; {name} already exists")


def _validate_token(value: bytes, kind: str) -> bytes:
    if not isinstance(value, bytes) or len(value) != 32:
        raise ProtocolIntegrityError(f"{kind} token must be exactly 32 bytes")
    return value


def _synthetic_tokens(frame: Any, *, person: bool) -> tuple[bytes, ...]:
    result = []
    for state, serial, order in zip(frame["ST"], frame["SERIALNO"], frame["SPORDER"]):
        household_key = f"{int(state):02d}:{str(serial).strip()}"
        if person:
            payload = f"ACSIncome-person-token-v1|{household_key}:{int(order):03d}"
        else:
            payload = f"ACSIncome-household-token-v1|{household_key}"
        result.append(hashlib.sha256(payload.encode("utf-8")).digest())
    return tuple(result)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_sha256(value: Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _canonical_hash(value: Mapping[str, Any]) -> str:
    return _sha256_bytes(json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8"))


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _HEX_64.fullmatch(value) is not None


def _normalized_scalar_error(first: float, second: float) -> float:
    return abs(first - second) / max(1.0, abs(first), abs(second))


def _finite_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    converted = float(value)
    return converted if math.isfinite(converted) else None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _code_commit(bundle: ProtocolBundle) -> str:
    if bundle.external_seal is not None:
        return str(bundle.external_seal["code_commit"])
    return "synthetic-smoke-no-commit-claim"


__all__ = [
    "ConfirmatoryDataProvider",
    "DevelopmentFrames",
    "EvaluationFrame",
    "EvaluationSummary",
    "GuardedACSArrayProvider",
    "PhaseOrderError",
    "ProtocolBundle",
    "ProtocolIntegrityError",
    "SyntheticSmokeProvider",
    "TrainSummary",
    "compare_independent_fairness",
    "create_unlock_token",
    "derive_synthetic_smoke_protocol",
    "independent_fairness_metrics",
    "load_and_validate_protocol",
    "record_pre_evaluation_invalidation",
    "record_post_unlock_terminal_failure",
    "run_evaluate_phase",
    "run_train_phase",
]
