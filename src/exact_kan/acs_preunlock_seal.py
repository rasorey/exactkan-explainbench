"""Public, second-stage seal required before ACS evaluation unlock.

The first ACS seal freezes the prospective protocol, source code, and runtime.
This module implements the distinct seal made *after* development but *before*
held-out data are opened.  It binds the complete development result to one
canonical manifest and verifies the exact bytes against a published Zenodo
record through Zenodo's official public API.

No function publishes anything, and no ACS source is accessed here.  After a
caller deposits :func:`create_preunlock_seal_manifest`'s output,
:func:`verify_published_preunlock_seal` explicitly queries Zenodo and downloads
that one public attachment.  Tests inject a local transport and use no network.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import subprocess
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Optional, Sequence, Union
from urllib.parse import unquote, urlsplit

from . import acs_access as access


PathLike = Union[str, os.PathLike[str]]

_SCHEMA_VERSION = "1.0"
_MANIFEST_KIND = "exactkan_acs_preunlock_seal_manifest"
_EVIDENCE_KIND = "exactkan_acs_preunlock_zenodo_evidence"
_MANIFEST_FILENAME = "acs_preunlock_seal_manifest.json"
_EVIDENCE_FILENAME = "acs_preunlock_zenodo_evidence.json"
_API_SNAPSHOT_FILENAME = "acs_preunlock_zenodo_record.json"
_INITIAL_COMMITMENT_FILENAME = "acs_initial_seal_commitment.json"
_INITIAL_SEAL_MANIFEST_FILENAME = "acs_initial_seal_manifest.json"
_INITIAL_EVIDENCE_FILENAME = "acs_initial_zenodo_evidence.json"
_INITIAL_API_SNAPSHOT_FILENAME = "acs_initial_zenodo_record.json"
_INITIAL_COMMITMENT_KIND = "exactkan_acs_initial_seal_commitment"
_INITIAL_EVIDENCE_KIND = "exactkan_acs_initial_zenodo_evidence"
_MANIFEST_MAX_BYTES = 10_000_000
_JSON_ARTIFACT_MAX_BYTES = 100_000_000
_DEPENDENCY_LOCK_MAX_BYTES = 500_000_000
_DEFAULT_CHECKPOINT_MAX_BYTES = 2_000_000_000
_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MINT_SECRET = secrets.token_bytes(32)
_ZENODO_HOSTS = frozenset(("zenodo.org", "www.zenodo.org"))
_RELATED_DATASET_DOI = "10.5281/zenodo.21533619"
_CC0_IDENTIFIERS = frozenset(("cc-zero", "cc0-1.0"))
_CONFIRMATORY_PROTOCOL_ID = "exactkan-auditor-acs-income-confirmatory"
_TEST_PROTOCOL_IDS = frozenset(
    (
        "exactkan-auditor-acs-income-confirmatory-test",
        "exactkan-auditor-acs-income-confirmatory-smoke",
    )
)
Opener = Callable[[str], Any]

_REQUIRED_BINDINGS = (
    "protocol_sha256",
    "initial_seal_manifest",
    "code_commit",
    "code_tag",
    "dependency_lock",
    "environment_manifest",
    "ingestion_manifest",
    "source_manifest",
    "preprocessor_manifest",
    "checkpoint_manifest",
    "30_checkpoint_model_manifest_pairs",
    "split_test_vectors",
    "access_ledger_head",
)
_REQUIRED_EVIDENCE_FIELDS = (
    "preunlock_manifest_sha256",
    "zenodo_record_id",
    "zenodo_doi",
    "published_utc",
    "api_response_sha256",
    "attached_manifest_sha256",
    "creator_orcid",
    "relation_is_supplement_to",
    "license",
)


class PreUnlockSealError(RuntimeError):
    """Raised when the second public seal is missing, altered, or incomplete."""


class VerifiedInitialSeal:
    """Opaque proof that the frozen protocol commitment is public on Zenodo."""

    __slots__ = (
        "_artifact_bindings",
        "_evidence_sha256",
        "_protocol_sha256",
        "_record_id",
        "_transport",
        "_signature",
    )

    def __init__(
        self,
        *,
        protocol_sha256: str,
        evidence_sha256: str,
        record_id: int,
        transport: str,
        artifact_bindings: tuple[tuple[str, str, int, int], ...],
        signature: bytes,
        _mint: object,
    ) -> None:
        if _mint is not _MINT_SECRET:
            raise TypeError("initial seal proofs require published Zenodo evidence")
        self._protocol_sha256 = protocol_sha256
        self._evidence_sha256 = evidence_sha256
        self._record_id = record_id
        self._transport = transport
        self._artifact_bindings = artifact_bindings
        self._signature = signature

    @property
    def evidence_sha256(self) -> str:
        return self._evidence_sha256

    def __reduce__(self) -> Any:
        raise TypeError("verified initial seals are process-local and nonserializable")


@dataclass(frozen=True)
class PreUnlockSealManifest:
    """Canonical local manifest awaiting an external public timestamp."""

    path: Path
    sha256: str
    checkpoint_set_sha256: str
    ledger_entries: int
    ledger_head_sha256: str


@dataclass(frozen=True)
class InitialSealCommitment:
    """Canonical pre-publication commitment without a timestamp cycle."""

    path: Path
    sha256: str
    protocol_sha256: str
    source_snapshot_sha256: str


@dataclass(frozen=True)
class InitialSealManifest:
    """External first-seal manifest materialized from a published record."""

    path: Path
    sha256: str
    zenodo_record_id: int
    zenodo_doi: str
    trusted_timestamp_utc: str


@dataclass(frozen=True)
class PreUnlockSealBinding:
    """Non-secret hashes incorporated into the evaluation release token."""

    manifest_sha256: str
    public_evidence_sha256: str
    checkpoint_manifest_sha256: str
    checkpoint_set_sha256: str
    ingestion_manifest_sha256: str
    ledger_snapshot_head_sha256: str
    evidence_ledger_entry_sha256: str


class VerifiedPreUnlockSeal:
    """Opaque proof of an exact manifest fetched from a published Zenodo record."""

    __slots__ = (
        "_artifact_bindings",
        "_checkpoint_manifest_path",
        "_checkpoint_manifest_sha256",
        "_checkpoint_set_sha256",
        "_ingestion_manifest_path",
        "_ingestion_manifest_sha256",
        "_ledger_path",
        "_ledger_snapshot_entries",
        "_ledger_snapshot_head_sha256",
        "_manifest_path",
        "_manifest_sha256",
        "_protocol_sha256",
        "_evidence_ledger_entry_sha256",
        "_evidence_path",
        "_evidence_sha256",
        "_signature",
        "_transport",
    )

    def __init__(
        self,
        *,
        protocol_sha256: str,
        manifest_path: Path,
        manifest_sha256: str,
        evidence_path: Path,
        evidence_sha256: str,
        ingestion_manifest_path: Path,
        ingestion_manifest_sha256: str,
        checkpoint_manifest_path: Path,
        checkpoint_manifest_sha256: str,
        checkpoint_set_sha256: str,
        ledger_path: Path,
        ledger_snapshot_entries: int,
        ledger_snapshot_head_sha256: str,
        evidence_ledger_entry_sha256: str,
        artifact_bindings: tuple[tuple[str, str, int, int], ...],
        transport: str,
        signature: bytes,
        _mint: object,
    ) -> None:
        if _mint is not _MINT_SECRET:
            raise TypeError(
                "pre-unlock proofs require verified published Zenodo evidence"
            )
        self._protocol_sha256 = protocol_sha256
        self._manifest_path = manifest_path
        self._manifest_sha256 = manifest_sha256
        self._evidence_path = evidence_path
        self._evidence_sha256 = evidence_sha256
        self._ingestion_manifest_path = ingestion_manifest_path
        self._ingestion_manifest_sha256 = ingestion_manifest_sha256
        self._checkpoint_manifest_path = checkpoint_manifest_path
        self._checkpoint_manifest_sha256 = checkpoint_manifest_sha256
        self._checkpoint_set_sha256 = checkpoint_set_sha256
        self._ledger_path = ledger_path
        self._ledger_snapshot_entries = ledger_snapshot_entries
        self._ledger_snapshot_head_sha256 = ledger_snapshot_head_sha256
        self._evidence_ledger_entry_sha256 = evidence_ledger_entry_sha256
        self._artifact_bindings = artifact_bindings
        self._transport = transport
        self._signature = signature

    @property
    def manifest_sha256(self) -> str:
        """Return the exact hash recorded by the public provider."""

        return self._manifest_sha256

    @property
    def public_evidence_sha256(self) -> str:
        """Return the hash of the locally archived Zenodo verification evidence."""

        return self._evidence_sha256

    def __reduce__(self) -> Any:
        raise TypeError(
            "verified pre-unlock seals are process-local and cannot be serialized"
        )


def required_initial_seal_publication_policy() -> dict[str, Any]:
    """Return the frozen policy for proving the first seal on Zenodo."""

    return {
        "required_before_blind_ingestion": True,
        "provider": "Zenodo",
        "official_api_origin": "https://zenodo.org",
        "commitment_filename": _INITIAL_COMMITMENT_FILENAME,
        "external_seal_manifest_filename": _INITIAL_SEAL_MANIFEST_FILENAME,
        "commitment_kind": _INITIAL_COMMITMENT_KIND,
        "api_snapshot_filename": _INITIAL_API_SNAPSHOT_FILENAME,
        "evidence_filename": _INITIAL_EVIDENCE_FILENAME,
        "attachment_allowlist": [
            "acs_income_confirmatory_v1.json",
            _INITIAL_COMMITMENT_FILENAME,
            "exactkan_source_snapshot.tar.gz",
            "acs-confirmatory-macos-arm64.lock",
            "acs_confirmatory_macos_arm64.json",
            "split_algorithm_test_vectors.json",
            "ACS_CONFIRMATORY_PROTOCOL.md",
        ],
        "authoritative_timestamp_field": "record.created",
        "commitment_timestamp_marker": "ZENODO_RECORD_CREATED",
        "commitment_record_marker": "ZENODO_RESERVED_RECORD",
        "required_relation": {
            "relation": "IsSupplementTo",
            "identifier": _RELATED_DATASET_DOI,
        },
        "required_license": "CC0-1.0",
    }


def required_preunlock_seal_policy() -> dict[str, Any]:
    """Return the exact policy object required in a frozen ACS protocol."""

    return {
        "required": True,
        "manifest_filename": _MANIFEST_FILENAME,
        "manifest_schema_version": _SCHEMA_VERSION,
        "manifest_kind": _MANIFEST_KIND,
        "evidence_filename": _EVIDENCE_FILENAME,
        "api_snapshot_filename": _API_SNAPSHOT_FILENAME,
        "evidence_schema_version": _SCHEMA_VERSION,
        "evidence_kind": _EVIDENCE_KIND,
        "provider": "Zenodo",
        "official_api_origin": "https://zenodo.org",
        "publication_must_precede_test_unlock": True,
        "required_bindings": list(_REQUIRED_BINDINGS),
        "required_evidence_fields": list(_REQUIRED_EVIDENCE_FIELDS),
        "required_relation": {
            "relation": "IsSupplementTo",
            "identifier": _RELATED_DATASET_DOI,
        },
        "required_license": "CC0-1.0",
        "ledger_operations": {
            "manifest": "seal_preunlock_manifest",
            "evidence": "verify_published_zenodo_preunlock_evidence",
        },
    }


def create_initial_seal_commitment(
    protocol_path: PathLike,
    destination_path: PathLike,
    *,
    code_commit: str,
    code_tag: str,
    author_data_access_attestation: str,
    source_snapshot_path: PathLike,
    dependency_lock_path: PathLike,
    environment_manifest_path: PathLike,
    split_test_vectors_path: PathLike,
    protocol_documentation_path: PathLike,
) -> InitialSealCommitment:
    """Build the canonical commitment that is uploaded before the first seal.

    ``trusted_timestamp_utc`` and the Zenodo record identity are markers here;
    :func:`materialize_initial_seal_manifest` later obtains both authoritative
    values from the published record API, avoiding a self-reference cycle.
    """

    protocol_file, protocol_payload = _json_object_file(
        protocol_path,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="frozen protocol",
    )
    if protocol_file.name != "acs_income_confirmatory_v1.json":
        raise PreUnlockSealError("frozen protocol filename is invalid")
    state = protocol_payload.get("protocol_state")
    if (
        not isinstance(state, dict)
        or state.get("label") != "FROZEN_PREREGISTERED"
        or state.get("frozen") is not True
        or state.get("preregistered") is not True
        or state.get("confirmatory") is not True
        or state.get("initial_publication_verification")
        != required_initial_seal_publication_policy()
    ):
        raise PreUnlockSealError("initial commitment requires a frozen protocol")
    destination = Path(destination_path)
    if destination.name != _INITIAL_COMMITMENT_FILENAME:
        raise ValueError(
            f"initial commitment must be named {_INITIAL_COMMITMENT_FILENAME}"
        )
    paths = tuple(
        _regular_file(path, maximum_bytes=_DEPENDENCY_LOCK_MAX_BYTES, label=label)
        for path, label in (
            (source_snapshot_path, "source snapshot"),
            (dependency_lock_path, "dependency lock"),
            (environment_manifest_path, "environment manifest"),
            (split_test_vectors_path, "split test vectors"),
            (protocol_documentation_path, "protocol documentation"),
        )
    )
    expected_names = tuple(
        required_initial_seal_publication_policy()["attachment_allowlist"][2:]
    )
    if tuple(path.name for path in paths) != expected_names:
        raise PreUnlockSealError("initial public artifacts do not use frozen names")
    _json_object_file(
        environment_manifest_path,
        maximum_bytes=_JSON_ARTIFACT_MAX_BYTES,
        label="environment manifest",
    )
    _json_object_file(
        split_test_vectors_path,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="split test vectors",
    )
    _verify_git_archive_snapshot_values(
        protocol_file,
        paths[0],
        code_commit=code_commit,
        code_tag=code_tag,
        tracked_artifact_paths=paths[1:],
    )
    public_artifacts = [
        {
            "filename": path.name,
            "sha256": _sha256_file(path, maximum_bytes=_DEPENDENCY_LOCK_MAX_BYTES),
            "size": path.stat().st_size,
        }
        for path in paths
    ]
    protocol_hash = hashlib.sha256(protocol_file.read_bytes()).hexdigest()
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "kind": _INITIAL_COMMITMENT_KIND,
        "protocol_sha256": protocol_hash,
        "code_commit": _bounded_text(code_commit, "code commit", maximum=128),
        "code_tag": _bounded_text(code_tag, "code tag", maximum=200),
        "dependency_lock_sha256": public_artifacts[1]["sha256"],
        "container_or_environment_sha256": public_artifacts[2]["sha256"],
        "author_data_access_attestation": _bounded_text(
            author_data_access_attestation,
            "author data-access attestation",
            maximum=10_000,
        ),
        "trusted_timestamp_utc": "ZENODO_RECORD_CREATED",
        "timestamp_record_url_or_doi": "ZENODO_RESERVED_RECORD",
        "source_snapshot_sha256": public_artifacts[0]["sha256"],
        "public_artifacts": public_artifacts,
    }
    encoded = _canonical_json_bytes(payload) + b"\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_new(encoded, destination, maximum_bytes=_MANIFEST_MAX_BYTES)
    return InitialSealCommitment(
        path=destination,
        sha256=hashlib.sha256(encoded).hexdigest(),
        protocol_sha256=protocol_hash,
        source_snapshot_sha256=public_artifacts[0]["sha256"],
    )


def materialize_initial_seal_manifest(
    protocol_path: PathLike,
    initial_commitment_path: PathLike,
    destination_path: PathLike,
    *,
    zenodo_record_id: int,
    author_data_access_attestation: str,
    source_snapshot_path: PathLike,
    dependency_lock_path: PathLike,
    environment_manifest_path: PathLike,
    split_test_vectors_path: PathLike,
    protocol_documentation_path: PathLike,
    opener: Optional[Opener] = None,
) -> InitialSealManifest:
    """Create the external first-seal JSON from a published Zenodo record.

    This is phase two of the initial seal.  The commitment and every declared
    attachment must already be public.  The authoritative timestamp and DOI
    are taken from Zenodo's public record API, never typed by the operator.
    """

    protocol_file, protocol_payload = _json_object_file(
        protocol_path,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="frozen protocol",
    )
    if protocol_file.name != "acs_income_confirmatory_v1.json":
        raise PreUnlockSealError("frozen protocol filename is invalid")
    state = protocol_payload.get("protocol_state")
    if (
        not isinstance(state, dict)
        or state.get("label") != "FROZEN_PREREGISTERED"
        or state.get("frozen") is not True
        or state.get("preregistered") is not True
        or state.get("confirmatory") is not True
        or state.get("initial_publication_verification")
        != required_initial_seal_publication_policy()
    ):
        raise PreUnlockSealError("initial seal requires a frozen protocol")
    try:
        access._validate_protocol_contract(protocol_payload)
    except (TypeError, ValueError, access.ProtocolSealError) as error:
        raise PreUnlockSealError("frozen protocol contract is invalid") from error

    protocol_id = _bounded_text(
        protocol_payload.get("protocol_id"), "protocol id", maximum=200
    )
    transport = _verification_transport(protocol_id, opener)
    commitment_file, commitment = _json_object_file(
        initial_commitment_path,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="initial seal commitment",
    )
    if commitment_file.name != _INITIAL_COMMITMENT_FILENAME:
        raise PreUnlockSealError("initial commitment filename is invalid")
    raw_commitment = commitment_file.read_bytes()
    if raw_commitment != _canonical_json_bytes(commitment) + b"\n":
        raise PreUnlockSealError("initial commitment is not canonical JSON")

    attestation = _bounded_text(
        author_data_access_attestation,
        "author data-access attestation",
        maximum=10_000,
    )
    if commitment.get("author_data_access_attestation") != attestation:
        raise PreUnlockSealError(
            "author data-access attestation differs from the published commitment"
        )
    public_artifacts = tuple(
        _regular_file(path, maximum_bytes=_DEPENDENCY_LOCK_MAX_BYTES, label=label)
        for path, label in (
            (source_snapshot_path, "source snapshot"),
            (dependency_lock_path, "dependency lock"),
            (environment_manifest_path, "environment manifest"),
            (split_test_vectors_path, "split test vectors"),
            (protocol_documentation_path, "protocol documentation"),
        )
    )
    expected_names = tuple(
        required_initial_seal_publication_policy()["attachment_allowlist"][2:]
    )
    if tuple(path.name for path in public_artifacts) != expected_names:
        raise PreUnlockSealError("initial public artifacts do not use frozen names")
    code_commit = _bounded_text(
        commitment.get("code_commit"), "code commit", maximum=128
    )
    code_tag = _bounded_text(commitment.get("code_tag"), "code tag", maximum=200)
    _verify_git_archive_snapshot_values(
        protocol_file,
        public_artifacts[0],
        code_commit=code_commit,
        code_tag=code_tag,
        tracked_artifact_paths=public_artifacts[1:],
    )
    public_records = [
        {
            "filename": path.name,
            "sha256": _sha256_file(path, maximum_bytes=_DEPENDENCY_LOCK_MAX_BYTES),
            "size": path.stat().st_size,
        }
        for path in public_artifacts
    ]
    protocol_hash = hashlib.sha256(protocol_file.read_bytes()).hexdigest()
    expected_commitment = {
        "schema_version": _SCHEMA_VERSION,
        "kind": _INITIAL_COMMITMENT_KIND,
        "protocol_sha256": protocol_hash,
        "code_commit": code_commit,
        "code_tag": code_tag,
        "dependency_lock_sha256": public_records[1]["sha256"],
        "container_or_environment_sha256": public_records[2]["sha256"],
        "author_data_access_attestation": attestation,
        "trusted_timestamp_utc": "ZENODO_RECORD_CREATED",
        "timestamp_record_url_or_doi": "ZENODO_RESERVED_RECORD",
        "source_snapshot_sha256": public_records[0]["sha256"],
        "public_artifacts": public_records,
    }
    if commitment != expected_commitment:
        raise PreUnlockSealError(
            "published initial commitment does not match the local sealed artifacts"
        )

    record_id = _positive_integer(zenodo_record_id, "zenodo_record_id")
    expected_files = {
        protocol_file.name: protocol_file.read_bytes(),
        commitment_file.name: raw_commitment,
        **{path.name: path.read_bytes() for path in public_artifacts},
    }
    api_payload, created = _fetch_and_verify_initial_publication(
        protocol_payload,
        record_id=record_id,
        expected_files=expected_files,
        opener=opener,
    )
    del api_payload  # verification is repeated when the opaque proof is minted
    doi = f"10.5281/zenodo.{record_id}"
    seal_payload = {
        "protocol_sha256": protocol_hash,
        "code_commit": code_commit,
        "code_tag": code_tag,
        "dependency_lock_sha256": public_records[1]["sha256"],
        "container_or_environment_sha256": public_records[2]["sha256"],
        "trusted_timestamp_utc": _canonical_utc(created),
        "timestamp_record_url_or_doi": f"https://doi.org/{doi}",
        "author_data_access_attestation": attestation,
        "protocol_id": protocol_id,
        "protocol_version": _bounded_text(
            protocol_payload.get("protocol_version"),
            "protocol version",
            maximum=100,
        ),
        "publication_verification_transport": transport,
    }
    destination = Path(destination_path)
    if destination.name != _INITIAL_SEAL_MANIFEST_FILENAME:
        raise ValueError(
            f"initial seal manifest must be named {_INITIAL_SEAL_MANIFEST_FILENAME}"
        )
    encoded = _canonical_json_bytes(seal_payload) + b"\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_new(encoded, destination, maximum_bytes=_MANIFEST_MAX_BYTES)
    return InitialSealManifest(
        path=destination,
        sha256=hashlib.sha256(encoded).hexdigest(),
        zenodo_record_id=record_id,
        zenodo_doi=doi,
        trusted_timestamp_utc=_canonical_utc(created),
    )


def verify_published_initial_seal(
    protocol: access.FrozenACSProtocol,
    initial_commitment_path: PathLike,
    *,
    source_snapshot_path: PathLike,
    dependency_lock_path: PathLike,
    environment_manifest_path: PathLike,
    split_test_vectors_path: PathLike,
    protocol_documentation_path: PathLike,
    evidence_directory: PathLike,
    opener: Optional[Opener] = None,
) -> VerifiedInitialSeal:
    """Verify the first frozen-protocol commitment on published Zenodo.

    The published commitment uses markers for Zenodo's eventual record time and
    identity.  After publication, the local external seal must use the API's
    authoritative ``created`` timestamp and version DOI exactly.
    """

    if not isinstance(protocol, access.FrozenACSProtocol):
        raise TypeError("protocol must be a validated FrozenACSProtocol")
    _validate_initial_policy(protocol)
    transport = _verification_transport(
        str(protocol.data.get("protocol_id", "")), opener
    )
    commitment_file, commitment = _json_object_file(
        initial_commitment_path,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="initial seal commitment",
    )
    if commitment_file.name != _INITIAL_COMMITMENT_FILENAME:
        raise PreUnlockSealError("initial commitment filename is invalid")
    public_artifacts = tuple(
        _regular_file(path, maximum_bytes=_DEPENDENCY_LOCK_MAX_BYTES, label=label)
        for path, label in (
            (source_snapshot_path, "source snapshot"),
            (dependency_lock_path, "dependency lock"),
            (environment_manifest_path, "environment manifest"),
            (split_test_vectors_path, "split test vectors"),
            (protocol_documentation_path, "protocol documentation"),
        )
    )
    expected_names = (
        "exactkan_source_snapshot.tar.gz",
        "acs-confirmatory-macos-arm64.lock",
        "acs_confirmatory_macos_arm64.json",
        "split_algorithm_test_vectors.json",
        "ACS_CONFIRMATORY_PROTOCOL.md",
    )
    if tuple(path.name for path in public_artifacts) != expected_names:
        raise PreUnlockSealError("initial public artifacts do not use frozen names")
    _verify_git_archive_snapshot(
        protocol,
        public_artifacts[0],
        tracked_artifact_paths=public_artifacts[1:],
    )
    public_records = [
        {
            "filename": path.name,
            "sha256": _sha256_file(path, maximum_bytes=_DEPENDENCY_LOCK_MAX_BYTES),
            "size": path.stat().st_size,
        }
        for path in public_artifacts
    ]
    if public_records[1]["sha256"] != protocol.seal["dependency_lock_sha256"]:
        raise PreUnlockSealError("published dependency lock differs from first seal")
    if (
        public_records[2]["sha256"]
        != protocol.seal["container_or_environment_sha256"]
    ):
        raise PreUnlockSealError("published environment differs from first seal")
    expected_commitment = {
        "schema_version": _SCHEMA_VERSION,
        "kind": _INITIAL_COMMITMENT_KIND,
        "protocol_sha256": protocol.sha256,
        "code_commit": protocol.seal["code_commit"],
        "code_tag": protocol.seal["code_tag"],
        "dependency_lock_sha256": protocol.seal["dependency_lock_sha256"],
        "container_or_environment_sha256": protocol.seal[
            "container_or_environment_sha256"
        ],
        "author_data_access_attestation": protocol.seal[
            "author_data_access_attestation"
        ],
        "trusted_timestamp_utc": "ZENODO_RECORD_CREATED",
        "timestamp_record_url_or_doi": "ZENODO_RESERVED_RECORD",
        "source_snapshot_sha256": public_records[0]["sha256"],
        "public_artifacts": public_records,
    }
    if commitment != expected_commitment:
        raise PreUnlockSealError("initial commitment fields do not match the seal")
    raw_commitment = commitment_file.read_bytes()
    if raw_commitment != _canonical_json_bytes(commitment) + b"\n":
        raise PreUnlockSealError("initial commitment is not canonical JSON")

    record_id = _zenodo_record_id(protocol.seal["timestamp_record_url_or_doi"])
    api_url = f"https://zenodo.org/api/records/{record_id}"
    api_bytes = _fetch_zenodo_bytes(
        api_url,
        opener=opener,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="initial Zenodo record API response",
        expected_path=f"/api/records/{record_id}",
    )
    try:
        api_payload = _load_json_bytes(api_bytes, "initial Zenodo record API response")
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise PreUnlockSealError("initial Zenodo API response is not strict JSON") from error
    if not isinstance(api_payload, dict):
        raise PreUnlockSealError("initial Zenodo API response must be an object")
    metadata = _validate_common_zenodo_record(protocol, api_payload, record_id)
    created = _utc_timestamp(api_payload["created"])
    if created != _utc_timestamp(protocol.seal["trusted_timestamp_utc"]):
        raise PreUnlockSealError(
            "initial seal timestamp differs from authoritative Zenodo record.created"
        )
    files = api_payload.get("files")
    allowlist = required_initial_seal_publication_policy()["attachment_allowlist"]
    if not isinstance(files, list) or len(files) != len(allowlist):
        raise PreUnlockSealError("initial Zenodo attachment allowlist is incomplete")
    keyed: dict[str, Mapping[str, Any]] = {}
    for item in files:
        if not isinstance(item, dict):
            raise PreUnlockSealError("initial Zenodo file metadata is invalid")
        key = item.get("key") or item.get("filename")
        if not isinstance(key, str) or key in keyed:
            raise PreUnlockSealError("initial Zenodo attachment names are invalid")
        keyed[key] = item
    if set(keyed) != set(allowlist):
        raise PreUnlockSealError(
            "initial Zenodo record contains an unregistered attachment"
        )
    expected_files = {
        protocol.path.name: protocol.path.read_bytes(),
        commitment_file.name: raw_commitment,
        **{path.name: path.read_bytes() for path in public_artifacts},
    }
    if set(expected_files) != set(allowlist):
        raise PreUnlockSealError(
            "local initial artifacts do not use the frozen publication filenames"
        )
    downloaded_bindings: list[dict[str, Any]] = []
    for filename in allowlist:
        expected = expected_files[filename]
        item = keyed[filename]
        if _nonnegative_integer(item.get("size"), "Zenodo file size") != len(expected):
            raise PreUnlockSealError("initial Zenodo attachment size differs")
        url = _zenodo_file_url(
            item,
            record_id=record_id,
            expected_filename=filename,
        )
        downloaded = _fetch_zenodo_bytes(
            url,
            opener=opener,
            maximum_bytes=_DEPENDENCY_LOCK_MAX_BYTES,
            label=f"initial Zenodo attachment {filename}",
            expected_path=urlsplit(url).path,
        )
        if downloaded != expected:
            raise PreUnlockSealError("initial Zenodo attachment bytes differ")
        checksum = item.get("checksum")
        if checksum is not None:
            checksum = _bounded_text(checksum, "Zenodo file checksum", maximum=300)
            _validate_advertised_checksum(checksum, downloaded)
        downloaded_bindings.append(
            {
                "filename": filename,
                "sha256": hashlib.sha256(downloaded).hexdigest(),
                "size": len(downloaded),
                "provider_checksum": checksum,
                "download_url_sha256": hashlib.sha256(url.encode("utf-8")).hexdigest(),
            }
        )

    evidence_dir = Path(evidence_directory)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    snapshot_file = evidence_dir / _INITIAL_API_SNAPSHOT_FILENAME
    evidence_file = evidence_dir / _INITIAL_EVIDENCE_FILENAME
    if snapshot_file.exists() or evidence_file.exists():
        raise FileExistsError("refusing to overwrite initial Zenodo evidence")
    snapshot_bytes = _canonical_json_bytes(api_payload) + b"\n"
    snapshot_hash = hashlib.sha256(snapshot_bytes).hexdigest()
    creator_name, creator_orcid = _matching_protocol_creator(protocol, metadata)
    evidence_payload = {
        "schema_version": _SCHEMA_VERSION,
        "kind": _INITIAL_EVIDENCE_KIND,
        "provider": "Zenodo",
        "zenodo_record_id": record_id,
        "zenodo_doi": f"10.5281/zenodo.{record_id}",
        "published_utc": _canonical_utc(created),
        "api_snapshot_filename": snapshot_file.name,
        "api_response_sha256": snapshot_hash,
        "api_response_size": len(snapshot_bytes),
        "attachments": downloaded_bindings,
        "creator_name": creator_name,
        "creator_orcid": creator_orcid,
        "relation_is_supplement_to": _RELATED_DATASET_DOI,
        "license": "CC0-1.0",
        "access": "public",
        "verification_transport": transport,
    }
    evidence_bytes = _canonical_json_bytes(evidence_payload) + b"\n"
    evidence_hash = hashlib.sha256(evidence_bytes).hexdigest()
    created_files: list[Path] = []
    try:
        _atomic_write_new(
            snapshot_bytes, snapshot_file, maximum_bytes=_MANIFEST_MAX_BYTES
        )
        created_files.append(snapshot_file)
        _atomic_write_new(
            evidence_bytes, evidence_file, maximum_bytes=_MANIFEST_MAX_BYTES
        )
        created_files.append(evidence_file)
    except BaseException:
        for path in reversed(created_files):
            with contextlib.suppress(OSError):
                path.unlink()
        raise
    bindings = tuple(
        sorted(
            (
                _file_binding_tuple(protocol.path, _MANIFEST_MAX_BYTES),
                _file_binding_tuple(protocol.seal_path, _MANIFEST_MAX_BYTES),
                _file_binding_tuple(commitment_file, _MANIFEST_MAX_BYTES),
                *(
                    _file_binding_tuple(path, _DEPENDENCY_LOCK_MAX_BYTES)
                    for path in public_artifacts
                ),
                _file_binding_tuple(snapshot_file, _MANIFEST_MAX_BYTES),
                _file_binding_tuple(evidence_file, _MANIFEST_MAX_BYTES),
            )
        )
    )
    signature_payload = {
        "protocol_sha256": protocol.sha256,
        "evidence_sha256": evidence_hash,
        "record_id": record_id,
        "transport": transport,
        "artifact_bindings": [list(item) for item in bindings],
    }
    signature = hmac.new(
        _MINT_SECRET,
        _canonical_json_bytes(signature_payload),
        hashlib.sha256,
    ).digest()
    return VerifiedInitialSeal(
        protocol_sha256=protocol.sha256,
        evidence_sha256=evidence_hash,
        record_id=record_id,
        transport=transport,
        artifact_bindings=bindings,
        signature=signature,
        _mint=_MINT_SECRET,
    )


def require_verified_initial_seal(
    seal: object,
    protocol: access.FrozenACSProtocol,
) -> str:
    """Rehash and authenticate a published initial-seal proof."""

    if not isinstance(seal, VerifiedInitialSeal):
        raise access.ProtocolSealError(
            "blind ingestion is locked until the initial Zenodo seal verifies"
        )
    signature_payload = {
        "protocol_sha256": seal._protocol_sha256,
        "evidence_sha256": seal._evidence_sha256,
        "record_id": seal._record_id,
        "transport": seal._transport,
        "artifact_bindings": [list(item) for item in seal._artifact_bindings],
    }
    expected = hmac.new(
        _MINT_SECRET,
        _canonical_json_bytes(signature_payload),
        hashlib.sha256,
    ).digest()
    if (
        not hmac.compare_digest(expected, seal._signature)
        or seal._protocol_sha256 != protocol.sha256
        or (
            protocol.data.get("protocol_id") == _CONFIRMATORY_PROTOCOL_ID
            and seal._transport != "official_network"
        )
    ):
        raise access.ProtocolSealError("initial published seal proof is invalid")
    for raw_path, digest, size, maximum in seal._artifact_bindings:
        _verify_file_binding(
            Path(raw_path),
            expected_hash=digest,
            expected_size=size,
            maximum_bytes=maximum,
        )
    return seal._evidence_sha256


def create_preunlock_seal_manifest(
    protocol: access.FrozenACSProtocol,
    destination_path: PathLike,
    *,
    dependency_lock_path: PathLike,
    environment_manifest_path: PathLike,
    ingestion_manifest_path: PathLike,
    source_manifest_path: PathLike,
    preprocessor_manifest_path: PathLike,
    checkpoint_manifest_path: PathLike,
    split_test_vectors_path: PathLike,
    ledger: access.HashChainLedger,
    maximum_checkpoint_bytes: int = _DEFAULT_CHECKPOINT_MAX_BYTES,
) -> PreUnlockSealManifest:
    """Create the exact manifest that must be publicly timestamped.

    The function is local-only.  It validates and hashes every prerequisite,
    snapshots the verified ledger head, writes canonical JSON atomically, and
    appends the manifest hash to the same access ledger.
    """

    _require_protocol_and_ledger(protocol, ledger)
    destination = Path(destination_path)
    if destination.name != _MANIFEST_FILENAME:
        raise ValueError(f"pre-unlock manifest must be named {_MANIFEST_FILENAME}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload, private = _collect_bindings(
        protocol,
        dependency_lock_path=dependency_lock_path,
        environment_manifest_path=environment_manifest_path,
        ingestion_manifest_path=ingestion_manifest_path,
        source_manifest_path=source_manifest_path,
        preprocessor_manifest_path=preprocessor_manifest_path,
        checkpoint_manifest_path=checkpoint_manifest_path,
        split_test_vectors_path=split_test_vectors_path,
        ledger=ledger,
        maximum_checkpoint_bytes=maximum_checkpoint_bytes,
    )
    encoded = _canonical_json_bytes(payload) + b"\n"
    _atomic_write_new(encoded, destination, maximum_bytes=_MANIFEST_MAX_BYTES)
    manifest_hash = hashlib.sha256(encoded).hexdigest()
    try:
        ledger.append(
            phase="preunlock_seal",
            requested_split="all_evaluation",
            operation="seal_preunlock_manifest",
            outcome="success",
            artifact_sha256=manifest_hash,
            details={
                "ledger_snapshot_entries": payload["access_ledger"]["entries"],
                "ledger_snapshot_head_sha256": payload["access_ledger"][
                    "head_sha256"
                ],
            },
        )
    except BaseException:
        with contextlib.suppress(OSError):
            destination.unlink()
            _fsync_directory(destination.parent)
        raise
    return PreUnlockSealManifest(
        path=destination,
        sha256=manifest_hash,
        checkpoint_set_sha256=private["checkpoint_set_sha256"],
        ledger_entries=int(payload["access_ledger"]["entries"]),
        ledger_head_sha256=str(payload["access_ledger"]["head_sha256"]),
    )


def verify_published_preunlock_seal(
    protocol: access.FrozenACSProtocol,
    preunlock_manifest_path: PathLike,
    *,
    zenodo_record_id: int,
    evidence_directory: PathLike,
    dependency_lock_path: PathLike,
    environment_manifest_path: PathLike,
    ingestion_manifest_path: PathLike,
    source_manifest_path: PathLike,
    preprocessor_manifest_path: PathLike,
    checkpoint_manifest_path: PathLike,
    split_test_vectors_path: PathLike,
    ledger: access.HashChainLedger,
    opener: Optional[Opener] = None,
    maximum_checkpoint_bytes: int = _DEFAULT_CHECKPOINT_MAX_BYTES,
) -> VerifiedPreUnlockSeal:
    """Verify a published Zenodo record and its exact manifest attachment.

    The production path uses Zenodo's official public API.  Tests can inject a
    transport returning synthetic API and attachment responses; no ACS source
    is ever opened by this function.  Draft/deposition endpoints, non-Zenodo
    redirects, non-public records, a different attachment, missing CC0, or a
    missing ``IsSupplementTo`` relation all fail closed.
    """

    _require_protocol_and_ledger(protocol, ledger)
    transport = _verification_transport(
        str(protocol.data.get("protocol_id", "")), opener
    )
    record_id = _positive_integer(zenodo_record_id, "zenodo_record_id")
    evidence_dir = Path(evidence_directory)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence_file = evidence_dir / _EVIDENCE_FILENAME
    api_snapshot_file = evidence_dir / _API_SNAPSHOT_FILENAME
    if evidence_file.exists() or api_snapshot_file.exists():
        raise FileExistsError(
            "refusing to overwrite existing Zenodo pre-unlock evidence"
        )
    created: list[Path] = []
    try:
        manifest_file, manifest_payload, manifest_hash = _load_preunlock_manifest(
            preunlock_manifest_path
        )
        expected_payload, private = _collect_bindings(
            protocol,
            dependency_lock_path=dependency_lock_path,
            environment_manifest_path=environment_manifest_path,
            ingestion_manifest_path=ingestion_manifest_path,
            source_manifest_path=source_manifest_path,
            preprocessor_manifest_path=preprocessor_manifest_path,
            checkpoint_manifest_path=checkpoint_manifest_path,
            split_test_vectors_path=split_test_vectors_path,
            ledger=ledger,
            maximum_checkpoint_bytes=maximum_checkpoint_bytes,
        )
        expected_without_ledger = dict(expected_payload)
        expected_without_ledger.pop("access_ledger")
        observed_without_ledger = dict(manifest_payload)
        observed_without_ledger.pop("access_ledger")
        if observed_without_ledger != expected_without_ledger:
            raise PreUnlockSealError(
                "pre-unlock manifest does not match the current sealed artifacts"
            )
        snapshot_entries, snapshot_head = _validate_historical_ledger_snapshot(
            manifest_payload["access_ledger"], ledger
        )
        _require_ledger_event(
            ledger,
            after_sequence=snapshot_entries,
            phase="preunlock_seal",
            requested_split="all_evaluation",
            operation="seal_preunlock_manifest",
            artifact_sha256=manifest_hash,
        )
        api_payload, evidence_payload = _fetch_published_zenodo_record(
            protocol,
            record_id=record_id,
            expected_manifest_bytes=manifest_file.read_bytes(),
            opener=opener,
        )
        api_snapshot_bytes = _canonical_json_bytes(api_payload) + b"\n"
        api_snapshot_hash = hashlib.sha256(api_snapshot_bytes).hexdigest()
        evidence_payload["api_response_sha256"] = api_snapshot_hash
        evidence_payload["api_response_size"] = len(api_snapshot_bytes)
        evidence_payload["verification_transport"] = transport
        evidence_bytes = _canonical_json_bytes(evidence_payload) + b"\n"
        evidence_hash = hashlib.sha256(evidence_bytes).hexdigest()
        _atomic_write_new(
            api_snapshot_bytes,
            api_snapshot_file,
            maximum_bytes=_MANIFEST_MAX_BYTES,
        )
        created.append(api_snapshot_file)
        _atomic_write_new(
            evidence_bytes,
            evidence_file,
            maximum_bytes=_MANIFEST_MAX_BYTES,
        )
        created.append(evidence_file)
        evidence_event_hash = ledger.append(
            phase="preunlock_seal",
            requested_split="all_evaluation",
            operation="verify_published_zenodo_preunlock_evidence",
            outcome="success",
            artifact_sha256=evidence_hash,
            details={
                "preunlock_manifest_sha256": manifest_hash,
                "api_response_sha256": api_snapshot_hash,
                "zenodo_record_id": record_id,
            },
        )
        artifact_bindings = tuple(
            sorted(
                (
                    *private["artifact_bindings"],
                    (
                        str(api_snapshot_file.resolve()),
                        api_snapshot_hash,
                        len(api_snapshot_bytes),
                        _MANIFEST_MAX_BYTES,
                    ),
                )
            )
        )
        signature_payload = _verification_signature_payload(
            protocol_sha256=protocol.sha256,
            manifest_path=manifest_file,
            manifest_sha256=manifest_hash,
            evidence_path=evidence_file,
            evidence_sha256=evidence_hash,
            ingestion_manifest_path=Path(ingestion_manifest_path),
            ingestion_manifest_sha256=private["ingestion_manifest_sha256"],
            checkpoint_manifest_path=Path(checkpoint_manifest_path),
            checkpoint_manifest_sha256=private["checkpoint_manifest_sha256"],
            checkpoint_set_sha256=private["checkpoint_set_sha256"],
            ledger_path=ledger.path,
            ledger_snapshot_entries=snapshot_entries,
            ledger_snapshot_head_sha256=snapshot_head,
            evidence_ledger_entry_sha256=evidence_event_hash,
            artifact_bindings=artifact_bindings,
            transport=transport,
        )
        signature = hmac.new(
            _MINT_SECRET,
            _canonical_json_bytes(signature_payload),
            hashlib.sha256,
        ).digest()
        return VerifiedPreUnlockSeal(
            protocol_sha256=protocol.sha256,
            manifest_path=manifest_file.resolve(),
            manifest_sha256=manifest_hash,
            evidence_path=evidence_file.resolve(),
            evidence_sha256=evidence_hash,
            ingestion_manifest_path=Path(ingestion_manifest_path).resolve(),
            ingestion_manifest_sha256=private["ingestion_manifest_sha256"],
            checkpoint_manifest_path=Path(checkpoint_manifest_path).resolve(),
            checkpoint_manifest_sha256=private["checkpoint_manifest_sha256"],
            checkpoint_set_sha256=private["checkpoint_set_sha256"],
            ledger_path=ledger.path.resolve(),
            ledger_snapshot_entries=snapshot_entries,
            ledger_snapshot_head_sha256=snapshot_head,
            evidence_ledger_entry_sha256=evidence_event_hash,
            artifact_bindings=artifact_bindings,
            transport=transport,
            signature=signature,
            _mint=_MINT_SECRET,
        )
    except BaseException:
        for created_file in reversed(created):
            with contextlib.suppress(OSError):
                created_file.unlink()
        if created:
            with contextlib.suppress(OSError):
                _fsync_directory(evidence_dir)
        with contextlib.suppress(Exception):
            ledger.append(
                phase="preunlock_seal",
                requested_split="all_evaluation",
                operation="verify_published_zenodo_preunlock_evidence",
                outcome="denial",
            )
        raise


def require_verified_preunlock_seal(
    seal: object,
    *,
    protocol: access.FrozenACSProtocol,
    ingestion_manifest_path: PathLike,
    checkpoint_manifest_path: PathLike,
    ledger: access.HashChainLedger,
) -> PreUnlockSealBinding:
    """Revalidate an opaque public-seal proof immediately before unlock."""

    _require_protocol_and_ledger(protocol, ledger)
    if not isinstance(seal, VerifiedPreUnlockSeal):
        raise access.EvaluationLockedError(
            "evaluation is locked until published Zenodo evidence verifies"
        )
    signature_payload = _verification_signature_payload(
        protocol_sha256=seal._protocol_sha256,
        manifest_path=seal._manifest_path,
        manifest_sha256=seal._manifest_sha256,
        evidence_path=seal._evidence_path,
        evidence_sha256=seal._evidence_sha256,
        ingestion_manifest_path=seal._ingestion_manifest_path,
        ingestion_manifest_sha256=seal._ingestion_manifest_sha256,
        checkpoint_manifest_path=seal._checkpoint_manifest_path,
        checkpoint_manifest_sha256=seal._checkpoint_manifest_sha256,
        checkpoint_set_sha256=seal._checkpoint_set_sha256,
        ledger_path=seal._ledger_path,
        ledger_snapshot_entries=seal._ledger_snapshot_entries,
        ledger_snapshot_head_sha256=seal._ledger_snapshot_head_sha256,
        evidence_ledger_entry_sha256=seal._evidence_ledger_entry_sha256,
        artifact_bindings=seal._artifact_bindings,
        transport=seal._transport,
    )
    expected_signature = hmac.new(
        _MINT_SECRET,
        _canonical_json_bytes(signature_payload),
        hashlib.sha256,
    ).digest()
    if not hmac.compare_digest(expected_signature, seal._signature):
        raise access.EvaluationLockedError("public pre-unlock proof is invalid")
    if seal._protocol_sha256 != protocol.sha256:
        raise access.EvaluationLockedError(
            "public pre-unlock proof belongs to another protocol"
        )
    if (
        protocol.data.get("protocol_id") == _CONFIRMATORY_PROTOCOL_ID
        and seal._transport != "official_network"
    ):
        raise access.EvaluationLockedError(
            "confirmatory unlock requires official Zenodo network verification"
        )
    if ledger.path.resolve() != seal._ledger_path:
        raise access.EvaluationLockedError(
            "public pre-unlock proof belongs to another access ledger"
        )
    supplied_ingestion = Path(ingestion_manifest_path).resolve()
    supplied_checkpoints = Path(checkpoint_manifest_path).resolve()
    if supplied_ingestion != seal._ingestion_manifest_path:
        raise access.EvaluationLockedError(
            "public pre-unlock proof binds another ingestion manifest"
        )
    if supplied_checkpoints != seal._checkpoint_manifest_path:
        raise access.EvaluationLockedError(
            "public pre-unlock proof binds another checkpoint manifest"
        )
    for raw_path, expected_hash, expected_size, maximum_bytes in (
        seal._artifact_bindings
    ):
        _verify_file_binding(
            Path(raw_path),
            expected_hash=expected_hash,
            expected_size=expected_size,
            maximum_bytes=maximum_bytes,
        )
    _verify_file_binding(
        seal._manifest_path,
        expected_hash=seal._manifest_sha256,
        expected_size=seal._manifest_path.stat().st_size,
        maximum_bytes=_MANIFEST_MAX_BYTES,
    )
    _verify_file_binding(
        seal._evidence_path,
        expected_hash=seal._evidence_sha256,
        expected_size=seal._evidence_path.stat().st_size,
        maximum_bytes=_MANIFEST_MAX_BYTES,
    )
    _validate_historical_ledger_snapshot(
        {
            "schema_version": access._LEDGER_SCHEMA_VERSION,
            "filename": seal._ledger_path.name,
            "entries": seal._ledger_snapshot_entries,
            "head_sha256": seal._ledger_snapshot_head_sha256,
        },
        ledger,
    )
    _require_ledger_event(
        ledger,
        after_sequence=seal._ledger_snapshot_entries,
        phase="preunlock_seal",
        requested_split="all_evaluation",
        operation="seal_preunlock_manifest",
        artifact_sha256=seal._manifest_sha256,
    )
    _require_ledger_event(
        ledger,
        after_sequence=seal._ledger_snapshot_entries,
        phase="preunlock_seal",
        requested_split="all_evaluation",
        operation="verify_published_zenodo_preunlock_evidence",
        artifact_sha256=seal._evidence_sha256,
        entry_sha256=seal._evidence_ledger_entry_sha256,
    )
    return PreUnlockSealBinding(
        manifest_sha256=seal._manifest_sha256,
        public_evidence_sha256=seal._evidence_sha256,
        checkpoint_manifest_sha256=seal._checkpoint_manifest_sha256,
        checkpoint_set_sha256=seal._checkpoint_set_sha256,
        ingestion_manifest_sha256=seal._ingestion_manifest_sha256,
        ledger_snapshot_head_sha256=seal._ledger_snapshot_head_sha256,
        evidence_ledger_entry_sha256=seal._evidence_ledger_entry_sha256,
    )


def _collect_bindings(
    protocol: access.FrozenACSProtocol,
    *,
    dependency_lock_path: PathLike,
    environment_manifest_path: PathLike,
    ingestion_manifest_path: PathLike,
    source_manifest_path: PathLike,
    preprocessor_manifest_path: PathLike,
    checkpoint_manifest_path: PathLike,
    split_test_vectors_path: PathLike,
    ledger: access.HashChainLedger,
    maximum_checkpoint_bytes: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    _validate_protocol_policy(protocol)
    checkpoint_limit = _positive_integer(
        maximum_checkpoint_bytes, "maximum_checkpoint_bytes"
    )
    prerequisites = access.verify_access_prerequisites(
        protocol, ingestion_manifest_path, ledger=ledger
    )
    ingestion_file, ingestion_payload = _json_object_file(
        ingestion_manifest_path,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="canonical ingestion manifest",
    )
    if (
        hashlib.sha256(ingestion_file.read_bytes()).hexdigest()
        != prerequisites.ingestion_manifest_sha256
    ):
        raise PreUnlockSealError("ingestion manifest changed during verification")

    source_file, source_payload = _json_object_file(
        source_manifest_path,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="staged source manifest",
    )
    if source_payload != ingestion_payload:
        raise PreUnlockSealError(
            "source manifest is not the canonical ingestion-manifest payload"
        )
    _reject_private_identifier_fields(source_payload)

    preprocessor_file, preprocessor_payload = _json_object_file(
        preprocessor_manifest_path,
        maximum_bytes=_JSON_ARTIFACT_MAX_BYTES,
        label="preprocessor manifest",
    )
    _reject_private_identifier_fields(preprocessor_payload)
    if not preprocessor_payload:
        raise PreUnlockSealError("preprocessor manifest cannot be empty")

    checkpoint_file, checkpoint_payload = _json_object_file(
        checkpoint_manifest_path,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="checkpoint manifest",
    )
    checkpoint_records, checkpoint_bindings = _checkpoint_records(
        protocol,
        checkpoint_file,
        checkpoint_payload,
        expected_preprocessor_payload=preprocessor_payload,
        maximum_checkpoint_bytes=checkpoint_limit,
    )
    checkpoint_set_hash = hashlib.sha256(
        _canonical_json_bytes(checkpoint_records)
    ).hexdigest()

    dependency_file = _regular_file(
        dependency_lock_path,
        maximum_bytes=_DEPENDENCY_LOCK_MAX_BYTES,
        label="dependency lock",
    )
    environment_file, _ = _json_object_file(
        environment_manifest_path,
        maximum_bytes=_JSON_ARTIFACT_MAX_BYTES,
        label="environment manifest",
    )
    split_file, _ = _json_object_file(
        split_test_vectors_path,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="split test vectors",
    )
    dependency_record = _artifact_record(
        dependency_file, maximum_bytes=_DEPENDENCY_LOCK_MAX_BYTES
    )
    environment_record = _artifact_record(
        environment_file, maximum_bytes=_JSON_ARTIFACT_MAX_BYTES
    )
    if dependency_record["sha256"] != protocol.seal["dependency_lock_sha256"]:
        raise PreUnlockSealError("dependency lock differs from the first seal")
    if (
        environment_record["sha256"]
        != protocol.seal["container_or_environment_sha256"]
    ):
        raise PreUnlockSealError("environment manifest differs from the first seal")

    split_record = _artifact_record(split_file, maximum_bytes=_MANIFEST_MAX_BYTES)
    registered_split = ingestion_payload.get("split_test_vectors")
    if not isinstance(registered_split, dict) or (
        split_record["sha256"] != registered_split.get("sha256")
        or split_record["size"] != registered_split.get("size")
    ):
        raise PreUnlockSealError(
            "split test vectors differ from the canonical ingestion manifest"
        )
    source_set_hash = hashlib.sha256(
        _canonical_json_bytes(ingestion_payload.get("sources"))
    ).hexdigest()
    ledger_state = ledger.verify()

    protocol_record = _artifact_record(
        protocol.path, maximum_bytes=_MANIFEST_MAX_BYTES
    )
    initial_seal_record = _artifact_record(
        protocol.seal_path, maximum_bytes=_MANIFEST_MAX_BYTES
    )
    ingestion_record = _artifact_record(
        ingestion_file, maximum_bytes=_MANIFEST_MAX_BYTES
    )
    ingestion_record.update(
        {
            "artifact_set_sha256": prerequisites.artifact_set_sha256,
            "source_set_sha256": source_set_hash,
        }
    )
    checkpoint_record = _artifact_record(
        checkpoint_file, maximum_bytes=_MANIFEST_MAX_BYTES
    )
    checkpoint_record.update(
        {
            "count": len(checkpoint_records),
            "checkpoint_set_sha256": checkpoint_set_hash,
        }
    )
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "kind": _MANIFEST_KIND,
        "protocol": {
            **protocol_record,
            "protocol_id": protocol.data["protocol_id"],
            "protocol_version": protocol.data["protocol_version"],
        },
        "initial_seal_manifest": initial_seal_record,
        "code": {
            "commit": protocol.seal["code_commit"],
            "tag": protocol.seal["code_tag"],
        },
        "dependency_lock": dependency_record,
        "environment_manifest": environment_record,
        "ingestion_manifest": ingestion_record,
        "source_manifest": _artifact_record(
            source_file, maximum_bytes=_MANIFEST_MAX_BYTES
        ),
        "preprocessor_manifest": _artifact_record(
            preprocessor_file, maximum_bytes=_JSON_ARTIFACT_MAX_BYTES
        ),
        "checkpoint_manifest": checkpoint_record,
        "checkpoints": checkpoint_records,
        "split_test_vectors": split_record,
        "access_ledger": {
            "schema_version": access._LEDGER_SCHEMA_VERSION,
            "filename": ledger.path.name,
            "entries": ledger_state.entries,
            "head_sha256": ledger_state.tail_sha256,
        },
    }
    artifact_bindings: list[tuple[str, str, int, int]] = []
    for path, record, limit in (
        (protocol.path, protocol_record, _MANIFEST_MAX_BYTES),
        (protocol.seal_path, initial_seal_record, _MANIFEST_MAX_BYTES),
        (dependency_file, dependency_record, _DEPENDENCY_LOCK_MAX_BYTES),
        (environment_file, environment_record, _JSON_ARTIFACT_MAX_BYTES),
        (ingestion_file, ingestion_record, _MANIFEST_MAX_BYTES),
        (
            source_file,
            payload["source_manifest"],
            _MANIFEST_MAX_BYTES,
        ),
        (
            preprocessor_file,
            payload["preprocessor_manifest"],
            _JSON_ARTIFACT_MAX_BYTES,
        ),
        (checkpoint_file, checkpoint_record, _MANIFEST_MAX_BYTES),
        (split_file, split_record, _MANIFEST_MAX_BYTES),
    ):
        artifact_bindings.append(
            (
                str(path.resolve()),
                str(record["sha256"]),
                int(record["size"]),
                limit,
            )
        )
    artifact_bindings.extend(checkpoint_bindings)
    return payload, {
        "artifact_bindings": tuple(sorted(artifact_bindings)),
        "checkpoint_manifest_sha256": checkpoint_record["sha256"],
        "checkpoint_set_sha256": checkpoint_set_hash,
        "ingestion_manifest_sha256": ingestion_record["sha256"],
    }


def _checkpoint_records(
    protocol: access.FrozenACSProtocol,
    manifest_file: Path,
    payload: Mapping[str, Any],
    *,
    expected_preprocessor_payload: Mapping[str, Any],
    maximum_checkpoint_bytes: int,
) -> tuple[list[dict[str, Any]], tuple[tuple[str, str, int, int], ...]]:
    raw_entries = payload.get("checkpoints")
    if not isinstance(raw_entries, list) or len(raw_entries) != 30:
        raise access.EvaluationLockedError(
            "pre-unlock seal requires exactly 30 checkpoint entries"
        )
    expected_seeds = protocol.training_seeds
    if len(expected_seeds) != 30 or len(set(expected_seeds)) != 30:
        raise PreUnlockSealError("frozen protocol does not contain 30 unique seeds")
    runner_entries = payload.get("entries")
    if not isinstance(runner_entries, list) or len(runner_entries) != 30:
        raise access.EvaluationLockedError(
            "checkpoint manifest must contain the runner's 30 complete entries"
        )
    base = manifest_file.parent.resolve()
    records: list[dict[str, Any]] = []
    bindings: list[tuple[str, str, int, int]] = []
    seen_paths: set[Path] = set()
    for index, (entry, expected_seed) in enumerate(zip(raw_entries, expected_seeds)):
        if not isinstance(entry, dict):
            raise PreUnlockSealError(f"checkpoint entry {index} is not an object")
        if entry.get("seed") != expected_seed:
            raise access.EvaluationLockedError(
                "checkpoint entries are not in the 30 registered-seed order"
            )
        runner_entry = runner_entries[index]
        if not isinstance(runner_entry, dict):
            raise access.EvaluationLockedError("runner checkpoint entry is invalid")
        expected_projection = {
            "seed": runner_entry.get("seed"),
            "checkpoint_path": runner_entry.get("checkpoint"),
            "checkpoint_sha256": runner_entry.get("checkpoint_sha256"),
            "manifest_path": runner_entry.get("manifest"),
            "manifest_sha256": runner_entry.get("manifest_sha256"),
        }
        if runner_entry.get("status") != "complete" or entry != expected_projection:
            raise access.EvaluationLockedError(
                "checkpoint list is not the exact projection of runner entries"
            )
        checkpoint_hash = _required_sha256(
            entry.get("checkpoint_sha256"), "checkpoint SHA-256"
        )
        model_manifest_hash = _required_sha256(
            entry.get("manifest_sha256"), "model-manifest SHA-256"
        )
        checkpoint_path_text, checkpoint = _confined_manifest_path(
            base,
            entry.get("checkpoint_path"),
            maximum_bytes=maximum_checkpoint_bytes,
            label="checkpoint",
        )
        model_path_text, model_manifest = _confined_manifest_path(
            base,
            entry.get("manifest_path"),
            maximum_bytes=_JSON_ARTIFACT_MAX_BYTES,
            label="model manifest",
        )
        if checkpoint in seen_paths or model_manifest in seen_paths:
            raise access.EvaluationLockedError(
                "checkpoint and model-manifest paths must be unique"
            )
        seen_paths.update((checkpoint, model_manifest))
        checkpoint_record = _artifact_record(
            checkpoint, maximum_bytes=maximum_checkpoint_bytes
        )
        model_record = _artifact_record(
            model_manifest, maximum_bytes=_JSON_ARTIFACT_MAX_BYTES
        )
        if checkpoint_record["sha256"] != checkpoint_hash:
            raise access.EvaluationLockedError("a checkpoint hash does not match")
        if model_record["sha256"] != model_manifest_hash:
            raise access.EvaluationLockedError("a model-manifest hash does not match")
        _, model_payload = _json_object_file(
            model_manifest,
            maximum_bytes=_JSON_ARTIFACT_MAX_BYTES,
            label="model manifest",
        )
        training = model_payload.get("training")
        checkpoint_binding = model_payload.get("checkpoint")
        if not isinstance(training, dict) or training.get("seed") != expected_seed:
            raise access.EvaluationLockedError(
                "model-manifest seed does not match its checkpoint entry"
            )
        if (
            not isinstance(checkpoint_binding, dict)
            or checkpoint_binding.get("sha256") != checkpoint_hash
        ):
            raise access.EvaluationLockedError(
                "model manifest does not bind its checkpoint SHA-256"
            )
        if model_payload.get("preprocessing") != expected_preprocessor_payload:
            raise access.EvaluationLockedError(
                "model manifest preprocessing differs from the sealed preprocessor"
            )
        records.append(
            {
                "seed": expected_seed,
                "checkpoint": {
                    "path": checkpoint_path_text,
                    "sha256": checkpoint_hash,
                    "size": checkpoint_record["size"],
                },
                "model_manifest": {
                    "path": model_path_text,
                    "sha256": model_manifest_hash,
                    "size": model_record["size"],
                },
            }
        )
        bindings.extend(
            (
                (
                    str(checkpoint),
                    checkpoint_hash,
                    int(checkpoint_record["size"]),
                    maximum_checkpoint_bytes,
                ),
                (
                    str(model_manifest),
                    model_manifest_hash,
                    int(model_record["size"]),
                    _JSON_ARTIFACT_MAX_BYTES,
                ),
            )
        )
    return records, tuple(bindings)


def _load_preunlock_manifest(
    path: PathLike,
) -> tuple[Path, dict[str, Any], str]:
    manifest, payload = _json_object_file(
        path,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="pre-unlock seal manifest",
    )
    if manifest.name != _MANIFEST_FILENAME:
        raise PreUnlockSealError("pre-unlock manifest filename is invalid")
    expected_keys = {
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
    if set(payload) != expected_keys:
        raise PreUnlockSealError("pre-unlock manifest has unexpected fields")
    if payload["schema_version"] != _SCHEMA_VERSION or payload["kind"] != _MANIFEST_KIND:
        raise PreUnlockSealError("pre-unlock manifest schema is invalid")
    raw = manifest.read_bytes()
    if raw != _canonical_json_bytes(payload) + b"\n":
        raise PreUnlockSealError("pre-unlock manifest is not canonical JSON")
    return manifest, payload, hashlib.sha256(raw).hexdigest()


def _verification_transport(protocol_id: str, opener: Optional[Opener]) -> str:
    """Classify transport and forbid synthetic transport for the real study."""

    identifier = _bounded_text(protocol_id, "protocol id", maximum=200)
    if opener is None:
        return "official_network"
    if identifier not in _TEST_PROTOCOL_IDS:
        raise PreUnlockSealError(
            "an injected Zenodo transport is allowed only for explicit test/smoke protocols"
        )
    return "injected_test_transport"


def _fetch_and_verify_initial_publication(
    protocol_payload: Mapping[str, Any],
    *,
    record_id: int,
    expected_files: Mapping[str, bytes],
    opener: Optional[Opener],
) -> tuple[dict[str, Any], dt.datetime]:
    """Fetch a first-seal record and byte-compare its exact allowlist."""

    allowlist = required_initial_seal_publication_policy()["attachment_allowlist"]
    if list(expected_files) != allowlist and set(expected_files) != set(allowlist):
        raise PreUnlockSealError("local initial publication allowlist is incomplete")
    api_url = f"https://zenodo.org/api/records/{record_id}"
    api_bytes = _fetch_zenodo_bytes(
        api_url,
        opener=opener,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="initial Zenodo record API response",
        expected_path=f"/api/records/{record_id}",
    )
    try:
        api_payload = _load_json_bytes(api_bytes, "initial Zenodo record API response")
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise PreUnlockSealError(
            "initial Zenodo API response is not strict JSON"
        ) from error
    if not isinstance(api_payload, dict):
        raise PreUnlockSealError("initial Zenodo API response must be an object")
    _validate_common_zenodo_record_payload(protocol_payload, api_payload, record_id)
    created = _utc_timestamp(api_payload.get("created"))
    files = api_payload.get("files")
    if not isinstance(files, list) or len(files) != len(allowlist):
        raise PreUnlockSealError("initial Zenodo attachment allowlist is incomplete")
    keyed: dict[str, Mapping[str, Any]] = {}
    for item in files:
        if not isinstance(item, dict):
            raise PreUnlockSealError("initial Zenodo file metadata is invalid")
        key = item.get("key") or item.get("filename")
        if not isinstance(key, str) or key in keyed:
            raise PreUnlockSealError("initial Zenodo attachment names are invalid")
        keyed[key] = item
    if set(keyed) != set(allowlist):
        raise PreUnlockSealError(
            "initial Zenodo record contains an unregistered attachment"
        )
    for filename in allowlist:
        expected = expected_files[filename]
        item = keyed[filename]
        if _nonnegative_integer(item.get("size"), "Zenodo file size") != len(expected):
            raise PreUnlockSealError("initial Zenodo attachment size differs")
        url = _zenodo_file_url(
            item,
            record_id=record_id,
            expected_filename=filename,
        )
        downloaded = _fetch_zenodo_bytes(
            url,
            opener=opener,
            maximum_bytes=_DEPENDENCY_LOCK_MAX_BYTES,
            label=f"initial Zenodo attachment {filename}",
            expected_path=urlsplit(url).path,
        )
        if downloaded != expected:
            raise PreUnlockSealError("initial Zenodo attachment bytes differ")
        checksum = item.get("checksum")
        if checksum is not None:
            _validate_advertised_checksum(
                _bounded_text(checksum, "Zenodo file checksum", maximum=300),
                downloaded,
            )
    return api_payload, created


def _validate_common_zenodo_record(
    protocol: access.FrozenACSProtocol,
    payload: Mapping[str, Any],
    record_id: int,
) -> dict[str, Any]:
    return _validate_common_zenodo_record_payload(protocol.data, payload, record_id)


def _validate_common_zenodo_record_payload(
    protocol_payload: Mapping[str, Any],
    payload: Mapping[str, Any],
    record_id: int,
) -> dict[str, Any]:
    if str(payload.get("id")) != str(record_id):
        raise PreUnlockSealError("Zenodo API returned a different record identity")
    expected_doi = f"10.5281/zenodo.{record_id}"
    if _normalize_doi(payload.get("doi")) != expected_doi.casefold():
        raise PreUnlockSealError("Zenodo record DOI does not match its record id")
    _require_published_record(payload)
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise PreUnlockSealError("Zenodo record lacks public metadata")
    _require_open_access(payload, metadata)
    if _zenodo_license(metadata) not in _CC0_IDENTIFIERS:
        raise PreUnlockSealError("Zenodo seal record must use CC0")
    if not _has_required_relation(metadata):
        raise PreUnlockSealError(
            "Zenodo record lacks the required IsSupplementTo project relation"
        )
    _matching_protocol_creator_payload(protocol_payload, metadata)
    return metadata


def _zenodo_record_id(value: Any) -> int:
    doi = _normalize_doi(value)
    match = re.fullmatch(r"10\.5281/zenodo\.(\d+)", doi)
    if match is None:
        raise PreUnlockSealError("seal record must use a Zenodo version DOI")
    return _positive_integer(int(match.group(1)), "Zenodo record id")


def _file_binding_tuple(path: Path, maximum: int) -> tuple[str, str, int, int]:
    record = _artifact_record(path, maximum_bytes=maximum)
    return str(path.resolve()), str(record["sha256"]), int(record["size"]), maximum


def _verify_git_archive_snapshot(
    protocol: access.FrozenACSProtocol,
    snapshot_path: Path,
    *,
    tracked_artifact_paths: Sequence[PathLike] = (),
) -> None:
    """Require the exact deterministic archive of the sealed Git commit."""

    _verify_git_archive_snapshot_values(
        protocol.path,
        snapshot_path,
        code_commit=str(protocol.seal["code_commit"]),
        code_tag=str(protocol.seal["code_tag"]),
        tracked_artifact_paths=tracked_artifact_paths,
    )


def _verify_git_archive_snapshot_values(
    protocol_path: Path,
    snapshot_path: Path,
    *,
    code_commit: str,
    code_tag: str,
    tracked_artifact_paths: Sequence[PathLike] = (),
) -> None:
    """Validate one snapshot against explicit, preregistered Git values."""

    def git(*arguments: str) -> bytes:
        completed = subprocess.run(
            ("git", "-C", str(protocol_path.parent), *arguments),
            check=False,
            capture_output=True,
            timeout=120,
        )
        if completed.returncode != 0:
            diagnostic = completed.stderr.decode("utf-8", errors="replace").strip()
            raise PreUnlockSealError(
                "cannot verify sealed Git source snapshot"
                + (f": {diagnostic}" if diagnostic else "")
            )
        return completed.stdout

    repository = Path(
        git("rev-parse", "--show-toplevel").decode("utf-8").strip()
    ).resolve()
    try:
        protocol_relative = protocol_path.resolve().relative_to(repository)
    except ValueError as error:
        raise PreUnlockSealError(
            "frozen protocol is outside the sealed Git repository"
        ) from error
    commit = _bounded_text(code_commit, "code commit", maximum=128)
    if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit) is None:
        raise PreUnlockSealError("code commit is not a full Git object id")
    tag = _bounded_text(code_tag, "code tag", maximum=200)
    if any(character in tag for character in ("\x00", "\n", "\r")):
        raise PreUnlockSealError("sealed code tag is unsafe")
    tagged_commit = git("rev-list", "-n", "1", tag).decode("ascii").strip()
    if tagged_commit != commit:
        raise PreUnlockSealError("sealed code tag does not resolve to code commit")
    head = git("rev-parse", "HEAD").decode("ascii").strip()
    if head != commit:
        raise PreUnlockSealError("live Git HEAD differs from sealed code commit")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise PreUnlockSealError(
            "sealed Git worktree has tracked or untracked modifications"
        )

    tracked = (protocol_path, *(Path(path) for path in tracked_artifact_paths))
    for path in tracked:
        try:
            relative = path.resolve().relative_to(repository)
        except ValueError as error:
            raise PreUnlockSealError(
                "initial public artifact is outside the sealed Git repository"
            ) from error
        if relative == protocol_relative:
            label = "frozen protocol"
        else:
            label = f"initial public artifact {path.name}"
        committed = git("show", f"{commit}:{relative.as_posix()}")
        observed_file = _regular_file(
            path,
            maximum_bytes=_DEPENDENCY_LOCK_MAX_BYTES,
            label=label,
        )
        if observed_file.read_bytes() != committed:
            raise PreUnlockSealError(
                f"{label} differs from the bytes in sealed code_commit"
            )
    archive = subprocess.run(
        (
            "git",
            "-C",
            str(repository),
            "archive",
            "--format=tar.gz",
            "--prefix=exactkan/",
            commit,
        ),
        check=False,
        capture_output=True,
        timeout=120,
    )
    if archive.returncode != 0:
        diagnostic = archive.stderr.decode("utf-8", errors="replace").strip()
        raise PreUnlockSealError(
            "cannot verify sealed Git source snapshot"
            + (f": {diagnostic}" if diagnostic else "")
        )
    expected = archive.stdout
    if len(expected) > _DEPENDENCY_LOCK_MAX_BYTES:
        raise PreUnlockSealError("sealed source snapshot exceeds its size limit")
    observed = _regular_file(
        snapshot_path,
        maximum_bytes=_DEPENDENCY_LOCK_MAX_BYTES,
        label="Git source snapshot",
    ).read_bytes()
    if observed != expected:
        raise PreUnlockSealError(
            "source snapshot is not the exact git archive of sealed code_commit"
        )


def _fetch_published_zenodo_record(
    protocol: access.FrozenACSProtocol,
    *,
    record_id: int,
    expected_manifest_bytes: bytes,
    opener: Optional[Opener],
) -> tuple[dict[str, Any], dict[str, Any]]:
    api_url = f"https://zenodo.org/api/records/{record_id}"
    api_bytes = _fetch_zenodo_bytes(
        api_url,
        opener=opener,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="Zenodo record API response",
        expected_path=f"/api/records/{record_id}",
    )
    try:
        payload = _load_json_bytes(api_bytes, "Zenodo record API response")
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise PreUnlockSealError("Zenodo API response is not strict JSON") from error
    if not isinstance(payload, dict):
        raise PreUnlockSealError("Zenodo record API response must be an object")
    expected_doi = f"10.5281/zenodo.{record_id}"
    metadata = _validate_common_zenodo_record(protocol, payload, record_id)
    published = _utc_timestamp(payload.get("created"))
    first_seal = _utc_timestamp(protocol.seal["trusted_timestamp_utc"])
    if published < first_seal:
        raise PreUnlockSealError(
            "Zenodo record publication predates the frozen protocol seal"
        )
    publication_date = metadata.get("publication_date")
    if not isinstance(publication_date, str) or not publication_date.strip():
        raise PreUnlockSealError("Zenodo record lacks a publication date")

    creator_name, creator_orcid = _matching_protocol_creator(protocol, metadata)

    files = payload.get("files")
    if not isinstance(files, list):
        raise PreUnlockSealError("Zenodo record does not expose attached files")
    if len(files) != 1:
        raise PreUnlockSealError(
            "Zenodo pre-unlock record must contain only the public seal manifest"
        )
    matches = [
        item
        for item in files
        if isinstance(item, dict)
        and (item.get("key") or item.get("filename")) == _MANIFEST_FILENAME
    ]
    if len(matches) != 1:
        raise PreUnlockSealError(
            "published Zenodo record must contain exactly one pre-unlock manifest"
        )
    file_metadata = matches[0]
    expected_size = len(expected_manifest_bytes)
    if _nonnegative_integer(file_metadata.get("size"), "Zenodo file size") != expected_size:
        raise PreUnlockSealError("Zenodo attachment size differs from the manifest")
    download_url = _zenodo_file_url(
        file_metadata,
        record_id=record_id,
        expected_filename=_MANIFEST_FILENAME,
    )
    downloaded = _fetch_zenodo_bytes(
        download_url,
        opener=opener,
        maximum_bytes=_MANIFEST_MAX_BYTES,
        label="Zenodo manifest attachment",
        expected_path=urlsplit(download_url).path,
    )
    if downloaded != expected_manifest_bytes:
        raise PreUnlockSealError(
            "Zenodo attachment bytes differ from the pre-unlock manifest"
        )
    manifest_hash = hashlib.sha256(expected_manifest_bytes).hexdigest()
    checksum = file_metadata.get("checksum")
    if checksum is not None:
        checksum = _bounded_text(checksum, "Zenodo file checksum", maximum=300)
        _validate_advertised_checksum(checksum, downloaded)
    evidence = {
        "schema_version": _SCHEMA_VERSION,
        "kind": _EVIDENCE_KIND,
        "provider": "Zenodo",
        "zenodo_record_id": record_id,
        "zenodo_doi": expected_doi,
        "record_api_url": api_url,
        "published_utc": _canonical_utc(published),
        "publication_date": publication_date,
        "preunlock_manifest_sha256": manifest_hash,
        "attached_manifest_sha256": manifest_hash,
        "attached_manifest_size": expected_size,
        "attachment_filename": _MANIFEST_FILENAME,
        "attachment_url_sha256": hashlib.sha256(
            download_url.encode("utf-8")
        ).hexdigest(),
        "attachment_provider_checksum": checksum,
        "api_snapshot_filename": _API_SNAPSHOT_FILENAME,
        "api_response_sha256": None,
        "api_response_size": None,
        "creator_name": creator_name,
        "creator_orcid": creator_orcid,
        "relation_is_supplement_to": _RELATED_DATASET_DOI,
        "license": "CC0-1.0",
        "access": "public",
    }
    return payload, evidence


def _require_published_record(payload: Mapping[str, Any]) -> None:
    if (
        payload.get("status") != "published"
        or payload.get("state") != "done"
        or payload.get("submitted") is not True
    ):
        raise PreUnlockSealError(
            "Zenodo record is not affirmatively published, completed, and submitted"
        )
    if payload.get("is_published") is False or payload.get("draft") is True:
        raise PreUnlockSealError("Zenodo draft/deposition records are forbidden")


def _require_open_access(
    payload: Mapping[str, Any], metadata: Mapping[str, Any]
) -> None:
    raw = payload.get("access")
    if raw is not None and (
        not isinstance(raw, dict)
        or raw.get("record") != "public"
        or raw.get("files") != "public"
    ):
        raise PreUnlockSealError(
            "Zenodo access metadata explicitly marks record or files non-public"
        )
    if metadata.get("access_right") != "open":
        raise PreUnlockSealError("Zenodo pre-unlock record and files must be public")


def _zenodo_license(metadata: Mapping[str, Any]) -> str:
    raw = metadata.get("license")
    identifier = raw.get("id") if isinstance(raw, dict) else raw
    text = _bounded_text(identifier, "Zenodo license", maximum=100)
    return text.casefold()


def _has_required_relation(metadata: Mapping[str, Any]) -> bool:
    raw = metadata.get("related_identifiers")
    if not isinstance(raw, list):
        return False
    for relation in raw:
        if not isinstance(relation, dict):
            continue
        relation_name = re.sub(
            r"[^a-z]", "", str(relation.get("relation", "")).casefold()
        )
        try:
            identifier = _normalize_doi(relation.get("identifier"))
        except PreUnlockSealError:
            continue
        if (
            relation_name == "issupplementto"
            and identifier == _RELATED_DATASET_DOI.casefold()
        ):
            return True
    return False


def _matching_protocol_creator(
    protocol: access.FrozenACSProtocol,
    metadata: Mapping[str, Any],
) -> tuple[str, str]:
    return _matching_protocol_creator_payload(protocol.data, metadata)


def _matching_protocol_creator_payload(
    protocol_payload: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> tuple[str, str]:
    try:
        author = protocol_payload["responsibility_and_funding"]["author"]
        expected_orcid = _normalize_orcid(author["orcid"])
    except (KeyError, TypeError, PreUnlockSealError) as error:
        raise PreUnlockSealError(
            "frozen protocol lacks the author ORCID required by Zenodo"
        ) from error
    creators = metadata.get("creators")
    if not isinstance(creators, list):
        raise PreUnlockSealError("Zenodo record lacks creator identities")
    for creator in creators:
        if not isinstance(creator, dict) or "orcid" not in creator:
            continue
        if _normalize_orcid(creator["orcid"]) == expected_orcid:
            name = _bounded_text(creator.get("name"), "Zenodo creator name", maximum=500)
            return name, f"https://orcid.org/{expected_orcid}"
    raise PreUnlockSealError("Zenodo creators do not include the frozen author ORCID")


def _zenodo_file_url(
    file_metadata: Mapping[str, Any],
    *,
    record_id: int,
    expected_filename: str,
) -> str:
    links = file_metadata.get("links")
    if not isinstance(links, dict):
        raise PreUnlockSealError("Zenodo file metadata lacks a download link")
    raw = links.get("self") or links.get("content") or links.get("download")
    url = _validate_zenodo_url(raw, label="Zenodo attachment URL")
    path = urlsplit(url).path
    parts = path.split("/")
    if (
        len(parts) != 8
        or parts[:4] != ["", "api", "records", str(record_id)]
        or parts[4] != "files"
        or unquote(parts[5]) != expected_filename
        or parts[6:] != ["content", ""]
    ):
        # Current Zenodo uses no trailing slash.  Accept that exact variant too.
        if (
            len(parts) != 7
            or parts[:4] != ["", "api", "records", str(record_id)]
            or parts[4] != "files"
            or unquote(parts[5]) != expected_filename
            or parts[6] != "content"
        ):
            raise PreUnlockSealError(
                "Zenodo file link does not identify the expected record and filename"
            )
    return url


def _validate_advertised_checksum(checksum: str, payload: bytes) -> None:
    if ":" not in checksum:
        return
    algorithm, expected = checksum.split(":", 1)
    algorithm = algorithm.casefold()
    if algorithm not in {"md5", "sha256"}:
        return
    observed = hashlib.new(algorithm, payload).hexdigest()
    if not hmac.compare_digest(observed, expected.casefold()):
        raise PreUnlockSealError("Zenodo advertised file checksum is invalid")


def _fetch_zenodo_bytes(
    url: str,
    *,
    opener: Optional[Opener],
    maximum_bytes: int,
    label: str,
    expected_path: str,
) -> bytes:
    requested = _validate_zenodo_url(url, label=label)
    open_url = opener or _default_zenodo_open
    response = open_url(requested)
    manager: Any
    if hasattr(response, "__enter__") and hasattr(response, "__exit__"):
        manager = response
    else:
        manager = contextlib.closing(response)
    chunks: list[bytes] = []
    total = 0
    with manager as source:
        status = getattr(source, "status", None)
        if status is None or int(status) != 200:
            raise PreUnlockSealError(f"{label} did not return HTTP 200")
        geturl = getattr(source, "geturl", None)
        if not callable(geturl):
            raise PreUnlockSealError(f"{label} lacks a verifiable final URL")
        final_url = _validate_zenodo_url(geturl(), label=f"final {label}")
        if urlsplit(final_url).path != expected_path:
            raise PreUnlockSealError(f"{label} redirected to an unexpected Zenodo path")
        headers = getattr(source, "headers", {})
        length_text = headers.get("Content-Length") if hasattr(headers, "get") else None
        if length_text is not None:
            try:
                advertised = int(length_text)
            except (TypeError, ValueError) as error:
                raise PreUnlockSealError(f"{label} Content-Length is invalid") from error
            if advertised < 0 or advertised > maximum_bytes:
                raise PreUnlockSealError(f"{label} exceeds its size limit")
        while True:
            block = source.read(1_048_576)
            if not block:
                break
            if not isinstance(block, (bytes, bytearray, memoryview)):
                raise PreUnlockSealError(f"{label} returned non-byte content")
            chunk = bytes(block)
            total += len(chunk)
            if total > maximum_bytes:
                raise PreUnlockSealError(f"{label} exceeds its size limit")
            chunks.append(chunk)
    if length_text is not None and total != advertised:
        raise PreUnlockSealError(f"{label} Content-Length does not match its bytes")
    if total == 0:
        raise PreUnlockSealError(f"{label} is empty")
    return b"".join(chunks)


class _ZenodoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Any,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Any:
        _validate_zenodo_url(newurl, label="Zenodo redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _default_zenodo_open(url: str) -> Any:
    opener = urllib.request.build_opener(_ZenodoRedirectHandler())
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json, application/octet-stream"},
        method="GET",
    )
    return opener.open(request, timeout=60)


def _validate_protocol_policy(protocol: access.FrozenACSProtocol) -> None:
    evaluation_lock = protocol.data.get("evaluation_lock")
    if not isinstance(evaluation_lock, dict) or (
        evaluation_lock.get("preunlock_public_seal")
        != required_preunlock_seal_policy()
    ):
        raise access.ProtocolSealError(
            "frozen protocol does not require the exact public pre-unlock seal policy"
        )


def _validate_initial_policy(protocol: access.FrozenACSProtocol) -> None:
    state = protocol.data.get("protocol_state")
    if not isinstance(state, dict) or (
        state.get("initial_publication_verification")
        != required_initial_seal_publication_policy()
    ):
        raise access.ProtocolSealError(
            "frozen protocol lacks the exact initial Zenodo publication policy"
        )


def _require_protocol_and_ledger(
    protocol: access.FrozenACSProtocol,
    ledger: access.HashChainLedger,
) -> None:
    if not isinstance(protocol, access.FrozenACSProtocol):
        raise TypeError("protocol must be a validated FrozenACSProtocol")
    if not isinstance(ledger, access.HashChainLedger):
        raise TypeError("ledger must be a HashChainLedger")
    if ledger.code_commit != protocol.code_commit:
        raise access.ProtocolSealError(
            "access ledger code commit differs from the frozen protocol"
        )
    _validate_protocol_policy(protocol)


def _validate_historical_ledger_snapshot(
    raw: Any,
    ledger: access.HashChainLedger,
) -> tuple[int, str]:
    if not isinstance(raw, dict) or set(raw) != {
        "schema_version",
        "filename",
        "entries",
        "head_sha256",
    }:
        raise PreUnlockSealError("pre-unlock ledger snapshot is invalid")
    if (
        raw["schema_version"] != access._LEDGER_SCHEMA_VERSION
        or raw["filename"] != ledger.path.name
    ):
        raise PreUnlockSealError("pre-unlock ledger snapshot metadata is invalid")
    entries = _nonnegative_integer(raw["entries"], "ledger snapshot entries")
    head = _required_sha256(raw["head_sha256"], "ledger snapshot head")
    records = access._verified_ledger_records(ledger.path)
    if len(records) < entries:
        raise access.LedgerIntegrityError("access ledger is shorter than its public seal")
    expected = "0" * 64 if entries == 0 else records[entries - 1]["entry_sha256"]
    if not hmac.compare_digest(head, str(expected)):
        raise access.LedgerIntegrityError(
            "access ledger no longer contains the pre-unlock sealed head"
        )
    return entries, head


def _require_ledger_event(
    ledger: access.HashChainLedger,
    *,
    after_sequence: int,
    phase: str,
    requested_split: str,
    operation: str,
    artifact_sha256: str,
    entry_sha256: Optional[str] = None,
) -> None:
    records = access._verified_ledger_records(ledger.path)
    for record in records:
        if (
            int(record.get("sequence", -1)) > after_sequence
            and record.get("phase") == phase
            and record.get("requested_split") == requested_split
            and record.get("operation") == operation
            and record.get("outcome") == "success"
            and record.get("artifact_sha256") == artifact_sha256
            and (
                entry_sha256 is None
                or record.get("entry_sha256") == entry_sha256
            )
        ):
            return
    raise access.LedgerIntegrityError(
        f"required chained pre-unlock event {operation!r} is absent"
    )


def _verification_signature_payload(
    *,
    protocol_sha256: str,
    manifest_path: Path,
    manifest_sha256: str,
    evidence_path: Path,
    evidence_sha256: str,
    ingestion_manifest_path: Path,
    ingestion_manifest_sha256: str,
    checkpoint_manifest_path: Path,
    checkpoint_manifest_sha256: str,
    checkpoint_set_sha256: str,
    ledger_path: Path,
    ledger_snapshot_entries: int,
    ledger_snapshot_head_sha256: str,
    evidence_ledger_entry_sha256: str,
    artifact_bindings: tuple[tuple[str, str, int, int], ...],
    transport: str,
) -> dict[str, Any]:
    return {
        "protocol_sha256": protocol_sha256,
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": manifest_sha256,
        "evidence_path": str(evidence_path.resolve()),
        "evidence_sha256": evidence_sha256,
        "ingestion_manifest_path": str(ingestion_manifest_path.resolve()),
        "ingestion_manifest_sha256": ingestion_manifest_sha256,
        "checkpoint_manifest_path": str(checkpoint_manifest_path.resolve()),
        "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
        "checkpoint_set_sha256": checkpoint_set_sha256,
        "ledger_path": str(ledger_path.resolve()),
        "ledger_snapshot_entries": ledger_snapshot_entries,
        "ledger_snapshot_head_sha256": ledger_snapshot_head_sha256,
        "evidence_ledger_entry_sha256": evidence_ledger_entry_sha256,
        "artifact_bindings": [list(item) for item in artifact_bindings],
        "transport": transport,
    }


def _json_object_file(
    path: PathLike,
    *,
    maximum_bytes: int,
    label: str,
) -> tuple[Path, dict[str, Any]]:
    source = _regular_file(path, maximum_bytes=maximum_bytes, label=label)
    try:
        payload = _load_json_bytes(source.read_bytes(), label)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise PreUnlockSealError(f"{label} is not strict JSON") from error
    if not isinstance(payload, dict):
        raise PreUnlockSealError(f"{label} must be a JSON object")
    return source, payload


def _load_json_bytes(raw: bytes, label: str) -> Any:
    def no_duplicates(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate key {key!r}")
            result[key] = value
        return result

    def no_constants(value: str) -> Any:
        raise ValueError(f"{label} contains non-finite number {value}")

    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=no_duplicates,
        parse_constant=no_constants,
    )


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")


def _regular_file(path: PathLike, *, maximum_bytes: int, label: str) -> Path:
    source = Path(path)
    try:
        details = source.lstat()
    except FileNotFoundError as error:
        raise PreUnlockSealError(f"{label} is missing") from error
    if stat.S_ISLNK(details.st_mode) or not stat.S_ISREG(details.st_mode):
        raise PreUnlockSealError(f"{label} must be a regular, non-symlink file")
    if details.st_size <= 0 or details.st_size > maximum_bytes:
        raise PreUnlockSealError(f"{label} size is outside the safe limit")
    return source


def _artifact_record(path: Path, *, maximum_bytes: int) -> dict[str, Any]:
    source = _regular_file(
        path, maximum_bytes=maximum_bytes, label=f"artifact {path.name}"
    )
    return {
        "filename": source.name,
        "sha256": _sha256_file(source, maximum_bytes=maximum_bytes),
        "size": source.stat().st_size,
    }


def _verify_file_binding(
    path: Path,
    *,
    expected_hash: str,
    expected_size: int,
    maximum_bytes: int,
) -> None:
    source = _regular_file(
        path, maximum_bytes=maximum_bytes, label=f"sealed artifact {path.name}"
    )
    if source.stat().st_size != expected_size:
        raise access.EvaluationLockedError(
            f"sealed artifact size changed after public receipt: {source.name}"
        )
    observed = _sha256_file(source, maximum_bytes=maximum_bytes)
    if not hmac.compare_digest(observed, expected_hash):
        raise access.EvaluationLockedError(
            f"sealed artifact hash changed after public receipt: {source.name}"
        )


def _sha256_file(path: Path, *, maximum_bytes: int) -> str:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(1_048_576)
            if not block:
                break
            total += len(block)
            if total > maximum_bytes:
                raise PreUnlockSealError("artifact grew beyond its size limit")
            digest.update(block)
    return digest.hexdigest()


def _confined_manifest_path(
    base: Path,
    raw_path: Any,
    *,
    maximum_bytes: int,
    label: str,
) -> tuple[str, Path]:
    text = _bounded_text(raw_path, f"{label} path", maximum=1_000)
    if "\\" in text or "\x00" in text:
        raise PreUnlockSealError(f"{label} path is unsafe")
    pure = PurePosixPath(text)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise PreUnlockSealError(f"{label} path traversal is forbidden")
    candidate = (base / Path(*pure.parts)).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as error:
        raise PreUnlockSealError(f"{label} escapes the checkpoint directory") from error
    source = _regular_file(candidate, maximum_bytes=maximum_bytes, label=label)
    return pure.as_posix(), source.resolve()


def _atomic_write_new(payload: bytes, destination: Path, *, maximum_bytes: int) -> None:
    if not payload or len(payload) > maximum_bytes:
        raise ValueError("pre-unlock manifest size is outside the safe limit")
    descriptor, raw = tempfile.mkstemp(
        prefix=f".{destination.name}-",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    temporary = Path(raw)
    try:
        os.chmod(temporary, 0o600)
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError as error:
            raise FileExistsError(
                "refusing to overwrite an existing pre-unlock manifest"
            ) from error
        os.chmod(destination, 0o600)
        _fsync_directory(destination.parent)
    finally:
        with contextlib.suppress(OSError):
            os.close(descriptor)
        with contextlib.suppress(OSError):
            temporary.unlink()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _validate_zenodo_url(value: Any, *, label: str) -> str:
    text = _bounded_text(value, label, maximum=2_000)
    parsed = urlsplit(text)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in _ZENODO_HOSTS
        or parsed.port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise PreUnlockSealError(f"{label} must stay on the official Zenodo HTTPS origin")
    return text


def _normalize_doi(value: Any) -> str:
    text = _bounded_text(value, "Zenodo DOI", maximum=500).casefold()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    if re.fullmatch(r"10\.\d{4,9}/[^\s/]+(?:/[^\s]+)*", text) is None:
        raise PreUnlockSealError("Zenodo DOI is invalid")
    return text


def _normalize_orcid(value: Any) -> str:
    text = _bounded_text(value, "ORCID", maximum=100).casefold()
    for prefix in ("https://orcid.org/", "http://orcid.org/"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    if re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dx]", text) is None:
        raise PreUnlockSealError("ORCID is invalid")
    return text


def _canonical_utc(value: dt.datetime) -> str:
    normalized = value.astimezone(dt.timezone.utc).isoformat(timespec="microseconds")
    return normalized.replace("+00:00", "Z")


def _utc_timestamp(value: Any) -> dt.datetime:
    text = _bounded_text(value, "trusted UTC timestamp", maximum=100)
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = dt.datetime.fromisoformat(normalized)
    except ValueError as error:
        raise PreUnlockSealError("trusted timestamp is not ISO-8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() != dt.timedelta(0):
        raise PreUnlockSealError("trusted timestamp must explicitly use UTC")
    return parsed


def _bounded_text(value: Any, label: str, *, maximum: int) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise PreUnlockSealError(f"{label} must be a nonempty canonical string")
    if len(value) > maximum or "\x00" in value:
        raise PreUnlockSealError(f"{label} exceeds its safe limit")
    return value


def _required_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _HEX_SHA256.fullmatch(value) is None:
        raise PreUnlockSealError(f"{label} is not a lowercase SHA-256 digest")
    return value


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PreUnlockSealError(f"{label} must be a nonnegative integer")
    return value


def _reject_private_identifier_fields(value: Any) -> None:
    forbidden = {"st", "serialno", "sporder", "person_key", "household_key"}
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).casefold() in forbidden:
                raise PreUnlockSealError(
                    "public pre-unlock artifacts cannot contain raw ACS identifiers"
                )
            _reject_private_identifier_fields(child)
    elif isinstance(value, list):
        for child in value:
            _reject_private_identifier_fields(child)


__all__ = [
    "InitialSealCommitment",
    "InitialSealManifest",
    "PreUnlockSealBinding",
    "PreUnlockSealError",
    "PreUnlockSealManifest",
    "VerifiedInitialSeal",
    "VerifiedPreUnlockSeal",
    "create_initial_seal_commitment",
    "create_preunlock_seal_manifest",
    "materialize_initial_seal_manifest",
    "required_initial_seal_publication_policy",
    "required_preunlock_seal_policy",
    "require_verified_initial_seal",
    "require_verified_preunlock_seal",
    "verify_published_initial_seal",
    "verify_published_preunlock_seal",
]
