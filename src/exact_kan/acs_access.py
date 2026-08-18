"""Fail-closed acquisition and evaluation access for the ACS protocol.

The module is intentionally separate from model training and auditing.  Its
job is to make accidental access to the held-out ACS partitions difficult and
auditable:

* a protocol is usable only after an external seal matches its exact bytes;
* each source archive is streamed twice and both SHA-256 digests must agree;
* ZIP paths and expansion sizes are validated before the CSV member is read;
* raw Census identifiers are replaced with one-way digests before persistence;
* test and out-of-distribution NPZ files require an in-memory release token;
* every access event can be written to an fsync'ed SHA-256 hash-chain ledger.

Nothing in this module downloads data at import time.  Network access occurs
only when :func:`download_verified_archive` is called explicitly.  Tests can
inject an opener returning local, synthetic byte streams.
"""

from __future__ import annotations

import contextlib
import copy
import datetime as dt
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import tempfile
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, BinaryIO, Callable, Mapping, Optional, Sequence, Union

import numpy as np


PathLike = Union[str, os.PathLike[str]]
Opener = Callable[[str], Any]

_ZERO_SHA256 = "0" * 64
_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_SAFE_LABEL = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_PROTOCOL_MAX_BYTES = 2_000_000
_SEAL_MAX_BYTES = 1_000_000
_MANIFEST_MAX_BYTES = 10_000_000
_LEDGER_MAX_BYTES = 100_000_000
_LEDGER_LINE_MAX_BYTES = 1_000_000
_DEFAULT_ARCHIVE_MAX_BYTES = 1_000_000_000
_DEFAULT_MEMBER_MAX_BYTES = 5_000_000_000
_DEFAULT_NPZ_MAX_BYTES = 5_000_000_000
_DEFAULT_ROWS_MAX = 5_000_000
_DEFAULT_CHUNK_ROWS = 50_000
_NPZ_SCHEMA_VERSION = "1.0"
_LEDGER_SCHEMA_VERSION = "1.0"
_STATE_INGESTION_MANIFEST_SCHEMA_VERSION = "1.0"
_CANONICAL_INGESTION_MANIFEST_SCHEMA_VERSION = "1.0"
_TOKEN_SECRET = secrets.token_bytes(32)
_SOURCE_RECEIPT_SECRET = secrets.token_bytes(32)
_EXTERNAL_SEAL_MARKER = "RECORDED_IN_SEAL_MANIFEST"
_CONFIRMATORY_PROTOCOL_ID = "exactkan-auditor-acs-income-confirmatory"
_SYNTHETIC_PROTOCOL_IDS = frozenset(
    (
        "exactkan-auditor-acs-income-confirmatory-test",
        "exactkan-auditor-acs-income-confirmatory-smoke",
    )
)

_REQUIRED_SEAL_FIELDS = (
    "protocol_sha256",
    "code_commit",
    "code_tag",
    "dependency_lock_sha256",
    "container_or_environment_sha256",
    "trusted_timestamp_utc",
    "timestamp_record_url_or_doi",
    "author_data_access_attestation",
)
_HASH_SEAL_FIELDS = (
    "protocol_sha256",
    "dependency_lock_sha256",
    "container_or_environment_sha256",
)
_FORBIDDEN_IDENTIFIER_KEYS = {
    "st",
    "serialno",
    "sporder",
    "person_key",
    "household_key",
}
_DEVELOPMENT_PARTITIONS = frozenset(("ca_train", "ca_validation"))
_EVALUATION_PARTITIONS = frozenset(
    ("ca_test", "tx_ood", "in_ood", "ny_ood")
)
_STATE_PARTITIONS = {
    "CA": ("ca_train", "ca_validation", "ca_test"),
    "TX": ("tx_ood",),
    "IN": ("in_ood",),
    "NY": ("ny_ood",),
}


class ProtocolSealError(RuntimeError):
    """Raised when a protocol or its external seal is not frozen and valid."""


class SourceVerificationError(RuntimeError):
    """Raised when source bytes, headers, or ZIP structure do not match."""


class EvaluationLockedError(PermissionError):
    """Raised when held-out arrays are requested without a valid release."""


class LedgerIntegrityError(RuntimeError):
    """Raised when an append-only access ledger fails hash-chain validation."""


@dataclass(frozen=True)
class FrozenACSProtocol:
    """Validated protocol bytes paired with an external immutable seal."""

    path: Path
    seal_path: Path
    sha256: str
    seal: Mapping[str, Any]
    _payload: Mapping[str, Any]

    @property
    def data(self) -> dict[str, Any]:
        """Return a defensive copy of the validated JSON protocol."""

        return copy.deepcopy(dict(self._payload))

    @property
    def code_commit(self) -> str:
        """Return the code revision recorded in the seal."""

        return str(self.seal["code_commit"])

    @property
    def training_seeds(self) -> tuple[int, ...]:
        """Return the exact registered training-seed sequence."""

        raw = self._payload["model_training"]["training_seeds"]
        return tuple(int(value) for value in raw)

    def archive(self, state: str) -> dict[str, Any]:
        """Return the registered source descriptor for one state."""

        normalized = _state_label(state)
        archives = self._payload["official_sources"]["census"]["archives"]
        if normalized not in archives:
            raise KeyError(f"state {normalized!r} is not registered in the protocol")
        descriptor = archives[normalized]
        if not isinstance(descriptor, Mapping):
            raise ProtocolSealError("registered archive descriptor is invalid")
        return copy.deepcopy(dict(descriptor))


class VerifiedArchive:
    """Opaque process-local proof of two identical archive downloads."""

    __slots__ = (
        "state",
        "path",
        "url",
        "member",
        "sha256",
        "size",
        "last_modified",
        "protocol_sha256",
        "initial_publication_evidence_sha256",
        "download_count",
        "_transport",
        "_signature",
    )

    def __init__(
        self,
        *,
        state: str,
        path: Path,
        url: str,
        member: str,
        sha256: str,
        size: int,
        last_modified: Optional[str],
        protocol_sha256: str,
        initial_publication_evidence_sha256: str,
        transport: str,
        signature: bytes,
        _mint: object,
    ) -> None:
        if _mint is not _SOURCE_RECEIPT_SECRET:
            raise TypeError("verified archives require the double-download verifier")
        self.state = state
        self.path = path
        self.url = url
        self.member = member
        self.sha256 = sha256
        self.size = size
        self.last_modified = last_modified
        self.protocol_sha256 = protocol_sha256
        self.initial_publication_evidence_sha256 = (
            initial_publication_evidence_sha256
        )
        self.download_count = 2
        self._transport = transport
        self._signature = signature

    def __reduce__(self) -> Any:
        raise TypeError("verified archive proofs are process-local")


class VerifiedCategoryDictionary:
    """Opaque process-local proof of two identical dictionary downloads."""

    __slots__ = (
        "path",
        "url",
        "sha256",
        "size",
        "last_modified",
        "protocol_sha256",
        "initial_publication_evidence_sha256",
        "download_count",
        "_transport",
        "_signature",
    )

    def __init__(
        self,
        *,
        path: Path,
        url: str,
        sha256: str,
        size: int,
        last_modified: Optional[str],
        protocol_sha256: str,
        initial_publication_evidence_sha256: str,
        transport: str,
        signature: bytes,
        _mint: object,
    ) -> None:
        if _mint is not _SOURCE_RECEIPT_SECRET:
            raise TypeError(
                "verified dictionaries require the double-download verifier"
            )
        self.path = path
        self.url = url
        self.sha256 = sha256
        self.size = size
        self.last_modified = last_modified
        self.protocol_sha256 = protocol_sha256
        self.initial_publication_evidence_sha256 = (
            initial_publication_evidence_sha256
        )
        self.download_count = 2
        self._transport = transport
        self._signature = signature

    def __reduce__(self) -> Any:
        raise TypeError("verified dictionary proofs are process-local")


@dataclass(frozen=True)
class IngestedPartition:
    """One private, atomically written ACS array artifact."""

    partition: str
    path: Path
    sha256: str
    size: int


@dataclass(frozen=True)
class IngestionResult:
    """Private artifacts produced from one verified state archive."""

    state: str
    source_sha256: str
    partitions: tuple[IngestedPartition, ...]
    locked_metadata: IngestedPartition
    state_manifest_path: Path
    state_manifest_sha256: str


@dataclass(frozen=True)
class CanonicalIngestionManifest:
    """Immutable binding of all four sources and every private artifact."""

    path: Path
    sha256: str
    artifact_set_sha256: str
    artifacts: Mapping[str, IngestedPartition]


@dataclass(frozen=True)
class AccessPrerequisiteState:
    """Verified pre-unlock ledger and ingestion-manifest binding."""

    ledger: LedgerState
    ingestion_manifest_sha256: str
    artifact_set_sha256: str


@dataclass(frozen=True)
class IngestionMetadata:
    """Aggregate ingestion counts released only after evaluation unlock."""

    source_row_count: int
    exclusion_counts: Mapping[str, int]
    category_dictionary_sha256: str
    category_codes_sha256: str


@dataclass(frozen=True)
class ACSArrayBundle:
    """Validated arrays loaded without pickle support."""

    partition: str
    inputs_raw: np.ndarray
    targets: np.ndarray
    sample_weights: np.ndarray
    person_tokens: np.ndarray
    household_tokens: np.ndarray
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class LedgerState:
    """Verified ledger length and current chain head."""

    entries: int
    tail_sha256: str


class EvaluationToken:
    """Opaque, process-local proof that all registered checkpoints exist."""

    __slots__ = (
        "_artifact_set_sha256",
        "_checkpoint_digest",
        "_ingestion_manifest_sha256",
        "_prerequisite_ledger_entries",
        "_prerequisite_ledger_tail_sha256",
        "_preunlock_manifest_sha256",
        "_protocol_sha256",
        "_public_evidence_sha256",
        "_signature",
    )

    def __init__(
        self,
        checkpoint_digest: str,
        protocol_sha256: str,
        ingestion_manifest_sha256: str,
        artifact_set_sha256: str,
        preunlock_manifest_sha256: str,
        public_evidence_sha256: str,
        prerequisite_ledger_entries: int,
        prerequisite_ledger_tail_sha256: str,
        signature: bytes,
        *,
        _mint: object,
    ) -> None:
        if _mint is not _TOKEN_SECRET:
            raise TypeError(
                "evaluation tokens can only be created from the complete "
                "checkpoint manifest"
            )
        self._checkpoint_digest = checkpoint_digest
        self._protocol_sha256 = protocol_sha256
        self._ingestion_manifest_sha256 = ingestion_manifest_sha256
        self._artifact_set_sha256 = artifact_set_sha256
        self._preunlock_manifest_sha256 = preunlock_manifest_sha256
        self._public_evidence_sha256 = public_evidence_sha256
        self._prerequisite_ledger_entries = prerequisite_ledger_entries
        self._prerequisite_ledger_tail_sha256 = prerequisite_ledger_tail_sha256
        self._signature = signature

    def __reduce__(self) -> Any:
        raise TypeError("evaluation tokens are process-local and cannot be serialized")


def load_frozen_protocol(
    protocol_path: PathLike,
    seal_manifest_path: PathLike,
) -> FrozenACSProtocol:
    """Validate exact protocol bytes and a separately timestamped seal.

    Draft-like labels, draft version strings, incomplete seal fields, duplicate
    JSON keys, and any mismatch between the byte hash and external seal fail
    closed.  Every embedded seal field may contain the literal
    ``RECORDED_IN_SEAL_MANIFEST`` to avoid cycles involving the protocol hash,
    code commit, timestamp, or publication DOI.  The external manifest always
    contains and validates the real values.
    """

    protocol_file = _regular_file(protocol_path, _PROTOCOL_MAX_BYTES, "protocol")
    seal_file = _regular_file(seal_manifest_path, _SEAL_MAX_BYTES, "seal manifest")
    protocol_bytes = protocol_file.read_bytes()
    seal_bytes = seal_file.read_bytes()
    protocol = _load_json_bytes(protocol_bytes, "protocol")
    seal_root = _load_json_bytes(seal_bytes, "seal manifest")
    if not isinstance(protocol, dict) or not isinstance(seal_root, dict):
        raise ProtocolSealError("protocol and seal manifest must be JSON objects")

    state = protocol.get("protocol_state")
    if not isinstance(state, dict):
        raise ProtocolSealError("protocol_state must be a JSON object")
    label = state.get("label")
    version = str(protocol.get("protocol_version", ""))
    if (
        label != "FROZEN_PREREGISTERED"
        or state.get("frozen") is not True
        or state.get("preregistered") is not True
        or state.get("confirmatory") is not True
        or "draft" in version.lower()
    ):
        raise ProtocolSealError("DRAFT protocol denied: a frozen preregistration is required")

    seal_candidate = seal_root.get("seal", seal_root)
    if not isinstance(seal_candidate, dict):
        raise ProtocolSealError("seal payload must be a JSON object")
    seal = dict(seal_candidate)
    for field in _REQUIRED_SEAL_FIELDS:
        value = seal.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ProtocolSealError(f"seal field {field!r} is missing")
    for field in _HASH_SEAL_FIELDS:
        if not _valid_sha256(seal[field]):
            raise ProtocolSealError(f"seal field {field!r} is not a SHA-256 digest")
    if _GIT_COMMIT.fullmatch(str(seal["code_commit"])) is None:
        raise ProtocolSealError("seal code_commit must be a full Git object ID")
    _validate_timestamp(str(seal["trusted_timestamp_utc"]))
    if not str(seal["timestamp_record_url_or_doi"]).startswith(("https://", "doi:")):
        raise ProtocolSealError("seal timestamp record must be a public HTTPS URL or DOI")

    protocol_hash = hashlib.sha256(protocol_bytes).hexdigest()
    if not hmac.compare_digest(protocol_hash, str(seal["protocol_sha256"])):
        raise ProtocolSealError("protocol SHA-256 does not match the external seal")
    for key in ("protocol_id", "protocol_version"):
        if key in seal and seal[key] != protocol.get(key):
            raise ProtocolSealError(f"sealed {key} does not match the protocol")

    embedded = state.get("seal_required_fields")
    if not isinstance(embedded, dict):
        raise ProtocolSealError("protocol lacks embedded seal_required_fields")
    expected_binding_policy = {
        "marker": _EXTERNAL_SEAL_MARKER,
        "scope": "all_seal_required_fields",
        "external_manifest_required": True,
    }
    if state.get("seal_binding_policy") != expected_binding_policy:
        raise ProtocolSealError("protocol does not declare the external seal policy")
    for field in _REQUIRED_SEAL_FIELDS:
        value = embedded.get(field)
        if value is None or value == "":
            raise ProtocolSealError(f"embedded seal field {field!r} is unresolved")
        if value == _EXTERNAL_SEAL_MARKER:
            continue
        if value != seal[field]:
            raise ProtocolSealError(f"embedded and external seal field {field!r} differ")

    _validate_protocol_contract(protocol)
    return FrozenACSProtocol(
        path=protocol_file,
        seal_path=seal_file,
        sha256=protocol_hash,
        seal=MappingProxyType(copy.deepcopy(seal)),
        _payload=MappingProxyType(copy.deepcopy(protocol)),
    )


def ca_household_bucket(protocol: FrozenACSProtocol, household_key: str) -> int:
    """Return the exact registered CA household bucket in ``[0, 9999]``."""

    if not isinstance(protocol, FrozenACSProtocol):
        raise TypeError("protocol must be a validated FrozenACSProtocol")
    if not isinstance(household_key, str) or not household_key.strip():
        raise ValueError("household_key must be a nonempty string")
    split = protocol._payload["split"]
    expected = (
        "SHA-256 over UTF-8 bytes of 'ACSIncome-v1|2018|1-Year|CA|' + "
        "household_key; interpret the first 8 digest bytes as an unsigned "
        "big-endian integer and take modulo 10000."
    )
    if split.get("algorithm") != expected:
        raise ProtocolSealError("unsupported or modified household split algorithm")
    digest = hashlib.sha256(
        ("ACSIncome-v1|2018|1-Year|CA|" + household_key).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=False) % 10_000


def ca_household_split(protocol: FrozenACSProtocol, household_key: str) -> str:
    """Assign one CA household using the exact frozen bucket boundaries."""

    bucket = ca_household_bucket(protocol, household_key)
    if bucket <= 6_999:
        return "train"
    if bucket <= 8_499:
        return "validation"
    return "test"


def _source_transport(
    protocol: FrozenACSProtocol,
    opener: Optional[Opener],
) -> tuple[Opener, str]:
    protocol_id = str(protocol.data.get("protocol_id", ""))
    if opener is None:
        return _network_opener, "official_network"
    if protocol_id not in _SYNTHETIC_PROTOCOL_IDS:
        raise ProtocolSealError(
            "an injected Census transport is allowed only for explicit test/smoke protocols"
        )
    return opener, "injected_test_transport"


def _source_receipt_signature(payload: Mapping[str, Any]) -> bytes:
    return hmac.new(
        _SOURCE_RECEIPT_SECRET,
        _canonical_json_bytes(payload),
        hashlib.sha256,
    ).digest()


def _archive_receipt_payload(
    *,
    state: str,
    path: Path,
    url: str,
    member: str,
    sha256: str,
    size: int,
    last_modified: Optional[str],
    protocol_sha256: str,
    initial_publication_evidence_sha256: str,
    transport: str,
) -> dict[str, Any]:
    return {
        "kind": "verified_archive",
        "state": state,
        "path": str(path.resolve()),
        "url": url,
        "member": member,
        "sha256": sha256,
        "size": size,
        "last_modified": last_modified,
        "protocol_sha256": protocol_sha256,
        "initial_publication_evidence_sha256": (
            initial_publication_evidence_sha256
        ),
        "download_count": 2,
        "transport": transport,
    }


def _dictionary_receipt_payload(
    *,
    path: Path,
    url: str,
    sha256: str,
    size: int,
    last_modified: Optional[str],
    protocol_sha256: str,
    initial_publication_evidence_sha256: str,
    transport: str,
) -> dict[str, Any]:
    return {
        "kind": "verified_category_dictionary",
        "path": str(path.resolve()),
        "url": url,
        "sha256": sha256,
        "size": size,
        "last_modified": last_modified,
        "protocol_sha256": protocol_sha256,
        "initial_publication_evidence_sha256": (
            initial_publication_evidence_sha256
        ),
        "download_count": 2,
        "transport": transport,
    }


def download_verified_archive(
    protocol: FrozenACSProtocol,
    state: str,
    destination_directory: PathLike,
    *,
    initial_seal: Optional[Any] = None,
    opener: Optional[Opener] = None,
    ledger: Optional["HashChainLedger"] = None,
    chunk_bytes: int = 1_048_576,
    maximum_archive_bytes: int = _DEFAULT_ARCHIVE_MAX_BYTES,
    maximum_member_bytes: int = _DEFAULT_MEMBER_MAX_BYTES,
) -> VerifiedArchive:
    """Stream a registered archive twice, compare hashes, then inspect its ZIP.

    The ZIP central directory is not opened until both complete downloads have
    passed fixed-header checks and yielded the same SHA-256 digest.
    """

    if not isinstance(protocol, FrozenACSProtocol):
        raise TypeError("protocol must be a validated FrozenACSProtocol")
    open_source, transport = _source_transport(protocol, opener)
    from .acs_preunlock_seal import require_verified_initial_seal

    initial_evidence_hash = require_verified_initial_seal(initial_seal, protocol)
    if ledger is not None:
        _require_ledger_protocol(protocol, ledger)
    normalized_state = _state_label(state)
    descriptor = protocol.archive(normalized_state)
    url = _nonempty_string(descriptor.get("url"), "archive URL")
    member = _safe_zip_member_name(
        _nonempty_string(descriptor.get("member"), "archive member")
    )
    expected_length = _optional_positive_integer(
        descriptor.get("http_content_length_observed"),
        "registered Content-Length",
    )
    expected_modified = descriptor.get("http_last_modified_observed")
    if expected_modified is not None:
        expected_modified = _nonempty_string(
            expected_modified, "registered Last-Modified"
        )
    chunk_size = _positive_integer(chunk_bytes, "chunk_bytes")
    size_limit = _positive_integer(maximum_archive_bytes, "maximum_archive_bytes")
    if expected_length is not None and expected_length > size_limit:
        raise SourceVerificationError("registered archive exceeds the size limit")

    output_dir = Path(destination_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    _chmod_private_directory(output_dir)
    destination = output_dir / f"{normalized_state}.source.zip"
    temporary_paths: list[Path] = []
    receipts: list[tuple[str, int, Optional[str]]] = []
    destination_created = False
    try:
        for attempt in (1, 2):
            descriptor_fd, raw_path = tempfile.mkstemp(
                prefix=f".{normalized_state}.download-{attempt}-",
                suffix=".tmp",
                dir=str(output_dir),
            )
            temporary = Path(raw_path)
            temporary_paths.append(temporary)
            try:
                os.chmod(temporary, 0o600)
                digest, length, modified = _stream_one_download(
                    url,
                    descriptor_fd,
                    open_source,
                    chunk_size=chunk_size,
                    maximum_bytes=size_limit,
                    expected_length=expected_length,
                    expected_modified=expected_modified,
                )
            except BaseException:
                with contextlib.suppress(OSError):
                    os.close(descriptor_fd)
                raise
            receipts.append((digest, length, modified))

        if receipts[0][:2] != receipts[1][:2] or not hmac.compare_digest(
            receipts[0][0], receipts[1][0]
        ):
            raise SourceVerificationError(
                "the two complete source downloads have different SHA-256 digests"
            )
        registered_sha = descriptor.get("sha256")
        if _valid_sha256(registered_sha) and not hmac.compare_digest(
            receipts[0][0], str(registered_sha)
        ):
            raise SourceVerificationError(
                "downloaded archive does not match the registered SHA-256"
            )

        if destination.exists():
            existing = _sha256_file(destination, maximum_bytes=size_limit)
            if not hmac.compare_digest(existing, receipts[0][0]):
                raise FileExistsError(
                    "refusing to replace an existing archive with different bytes"
                )
            temporary_paths[0].unlink()
        else:
            os.replace(temporary_paths[0], destination)
            os.chmod(destination, 0o600)
            destination_created = True
            _fsync_directory(output_dir)
        temporary_paths.pop(0)
        temporary_paths[0].unlink()
        temporary_paths.clear()

        _validate_zip_archive(
            destination,
            member,
            maximum_member_bytes=maximum_member_bytes,
        )
        receipt_payload = _archive_receipt_payload(
            state=normalized_state,
            path=destination.resolve(),
            url=url,
            member=member,
            sha256=receipts[0][0],
            size=receipts[0][1],
            last_modified=receipts[0][2],
            protocol_sha256=protocol.sha256,
            initial_publication_evidence_sha256=initial_evidence_hash,
            transport=transport,
        )
        receipt = VerifiedArchive(
            state=normalized_state,
            path=destination.resolve(),
            url=url,
            member=member,
            sha256=receipts[0][0],
            size=receipts[0][1],
            last_modified=receipts[0][2],
            protocol_sha256=protocol.sha256,
            initial_publication_evidence_sha256=initial_evidence_hash,
            transport=transport,
            signature=_source_receipt_signature(receipt_payload),
            _mint=_SOURCE_RECEIPT_SECRET,
        )
        if ledger is not None:
            ledger.append(
                phase="blind_ingestion",
                requested_split=f"{normalized_state}_source",
                operation="download_twice_and_verify",
                outcome="success",
                artifact_sha256=receipt.sha256,
                details={
                    "initial_publication_evidence_sha256": initial_evidence_hash
                },
            )
        return receipt
    except BaseException:
        if destination_created:
            with contextlib.suppress(OSError):
                destination.unlink()
                _fsync_directory(output_dir)
        if ledger is not None:
            with contextlib.suppress(Exception):
                ledger.append(
                    phase="blind_ingestion",
                    requested_split=f"{normalized_state}_source",
                    operation="download_twice_and_verify",
                    outcome="failure",
                )
        raise
    finally:
        for temporary in temporary_paths:
            with contextlib.suppress(OSError):
                temporary.unlink()


def download_verified_category_dictionary(
    protocol: FrozenACSProtocol,
    destination_directory: PathLike,
    *,
    initial_seal: Optional[Any] = None,
    opener: Optional[Opener] = None,
    ledger: Optional["HashChainLedger"] = None,
    chunk_bytes: int = 1_048_576,
    maximum_bytes: int = 100_000_000,
) -> VerifiedCategoryDictionary:
    """Download the registered PUMS dictionary twice before any parsing."""

    if not isinstance(protocol, FrozenACSProtocol):
        raise TypeError("protocol must be a validated FrozenACSProtocol")
    open_source, transport = _source_transport(protocol, opener)
    from .acs_preunlock_seal import require_verified_initial_seal

    initial_hash = require_verified_initial_seal(initial_seal, protocol)
    if ledger is not None:
        _require_ledger_protocol(protocol, ledger)
    try:
        descriptor = protocol._payload["official_sources"]["census"][
            "data_dictionary"
        ]
    except (KeyError, TypeError) as error:
        raise ProtocolSealError("protocol lacks the PUMS dictionary source") from error
    if not isinstance(descriptor, Mapping):
        raise ProtocolSealError("PUMS dictionary descriptor is invalid")
    url = _nonempty_string(descriptor.get("url"), "dictionary URL")
    parsed = urllib.parse.urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "www2.census.gov"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path
        != "/programs-surveys/acs/tech_docs/pums/data_dict/"
        "PUMS_Data_Dictionary_2018.csv"
    ):
        raise ProtocolSealError("PUMS dictionary URL is not the exact official source")
    expected_length = _optional_positive_integer(
        descriptor.get("http_content_length_observed"),
        "dictionary Content-Length",
    )
    expected_modified = descriptor.get("http_last_modified_observed")
    if expected_modified is not None:
        expected_modified = _nonempty_string(
            expected_modified, "dictionary Last-Modified"
        )
    limit = _positive_integer(maximum_bytes, "maximum_bytes")
    chunk_size = _positive_integer(chunk_bytes, "chunk_bytes")
    if expected_length is not None and expected_length > limit:
        raise SourceVerificationError("registered dictionary exceeds the size limit")
    output = Path(destination_directory)
    output.mkdir(parents=True, exist_ok=True)
    _chmod_private_directory(output)
    destination = output / "PUMS_Data_Dictionary_2018.csv"
    temporary_paths: list[Path] = []
    observations: list[tuple[str, int, Optional[str]]] = []
    created = False
    try:
        for attempt in (1, 2):
            descriptor_fd, raw = tempfile.mkstemp(
                prefix=f".dictionary-download-{attempt}-",
                suffix=".tmp",
                dir=str(output),
            )
            temporary = Path(raw)
            temporary_paths.append(temporary)
            os.chmod(temporary, 0o600)
            try:
                observations.append(
                    _stream_one_download(
                        url,
                        descriptor_fd,
                        open_source,
                        chunk_size=chunk_size,
                        maximum_bytes=limit,
                        expected_length=expected_length,
                        expected_modified=expected_modified,
                    )
                )
            except BaseException:
                with contextlib.suppress(OSError):
                    os.close(descriptor_fd)
                raise
        if observations[0][:2] != observations[1][:2] or not hmac.compare_digest(
            observations[0][0], observations[1][0]
        ):
            raise SourceVerificationError(
                "the two dictionary downloads have different SHA-256 digests"
            )
        registered = descriptor.get("sha256")
        if _valid_sha256(registered) and not hmac.compare_digest(
            observations[0][0], str(registered)
        ):
            raise SourceVerificationError(
                "dictionary bytes differ from the registered SHA-256"
            )
        if destination.exists():
            existing = _sha256_file(destination, maximum_bytes=limit)
            if not hmac.compare_digest(existing, observations[0][0]):
                raise FileExistsError("existing PUMS dictionary has different bytes")
            temporary_paths[0].unlink()
        else:
            os.replace(temporary_paths[0], destination)
            os.chmod(destination, 0o600)
            created = True
            _fsync_directory(output)
        temporary_paths.pop(0)
        temporary_paths[0].unlink()
        temporary_paths.clear()
        result_payload = _dictionary_receipt_payload(
            path=destination.resolve(),
            url=url,
            sha256=observations[0][0],
            size=observations[0][1],
            last_modified=observations[0][2],
            protocol_sha256=protocol.sha256,
            initial_publication_evidence_sha256=initial_hash,
            transport=transport,
        )
        result = VerifiedCategoryDictionary(
            path=destination.resolve(),
            url=url,
            sha256=observations[0][0],
            size=observations[0][1],
            last_modified=observations[0][2],
            protocol_sha256=protocol.sha256,
            initial_publication_evidence_sha256=initial_hash,
            transport=transport,
            signature=_source_receipt_signature(result_payload),
            _mint=_SOURCE_RECEIPT_SECRET,
        )
        if ledger is not None:
            ledger.append(
                phase="blind_ingestion",
                requested_split="category_dictionary_source",
                operation="download_dictionary_twice_and_verify",
                outcome="success",
                artifact_sha256=result.sha256,
                details={"initial_publication_evidence_sha256": initial_hash},
            )
        return result
    except BaseException:
        if created:
            with contextlib.suppress(OSError):
                destination.unlink()
        if ledger is not None:
            with contextlib.suppress(Exception):
                ledger.append(
                    phase="blind_ingestion",
                    requested_split="category_dictionary_source",
                    operation="download_dictionary_twice_and_verify",
                    outcome="failure",
                )
        raise
    finally:
        for temporary in temporary_paths:
            with contextlib.suppress(OSError):
                temporary.unlink()


def _require_verified_archive_receipt(
    archive: object,
    protocol: FrozenACSProtocol,
    *,
    initial_evidence_sha256: str,
) -> VerifiedArchive:
    if not isinstance(archive, VerifiedArchive):
        raise TypeError("archive must be returned by download_verified_archive")
    try:
        payload = _archive_receipt_payload(
            state=archive.state,
            path=Path(archive.path),
            url=archive.url,
            member=archive.member,
            sha256=archive.sha256,
            size=archive.size,
            last_modified=archive.last_modified,
            protocol_sha256=archive.protocol_sha256,
            initial_publication_evidence_sha256=(
                archive.initial_publication_evidence_sha256
            ),
            transport=archive._transport,
        )
        expected_signature = _source_receipt_signature(payload)
        signature_valid = hmac.compare_digest(
            expected_signature, archive._signature
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise SourceVerificationError("archive proof is incomplete or forged") from error
    if not signature_valid or archive.download_count != 2:
        raise SourceVerificationError("archive proof signature is invalid")
    if (
        archive.protocol_sha256 != protocol.sha256
        or archive.initial_publication_evidence_sha256
        != initial_evidence_sha256
    ):
        raise SourceVerificationError(
            "archive proof belongs to another protocol or initial seal"
        )
    if (
        protocol.data.get("protocol_id") not in _SYNTHETIC_PROTOCOL_IDS
        and archive._transport != "official_network"
    ):
        raise SourceVerificationError(
            "confirmatory archive proof lacks official Census transport"
        )
    descriptor = protocol.archive(archive.state)
    if (
        descriptor.get("url") != archive.url
        or descriptor.get("member") != archive.member
    ):
        raise SourceVerificationError("archive proof differs from the protocol")
    archive_file = _regular_file(
        archive.path, _DEFAULT_ARCHIVE_MAX_BYTES, "verified archive"
    )
    if archive_file.resolve() != Path(archive.path).resolve():
        raise SourceVerificationError("archive proof path is not canonical")
    if archive_file.stat().st_size != archive.size:
        raise SourceVerificationError("verified archive size changed before ingestion")
    actual_hash = _sha256_file(
        archive_file, maximum_bytes=_DEFAULT_ARCHIVE_MAX_BYTES
    )
    if not hmac.compare_digest(actual_hash, archive.sha256):
        raise SourceVerificationError("verified archive bytes changed before ingestion")
    return archive


def _require_verified_dictionary_receipt(
    dictionary: object,
    protocol: FrozenACSProtocol,
    *,
    initial_evidence_sha256: str,
) -> VerifiedCategoryDictionary:
    if not isinstance(dictionary, VerifiedCategoryDictionary):
        raise TypeError(
            "category_dictionary must come from its double-download verifier"
        )
    try:
        payload = _dictionary_receipt_payload(
            path=Path(dictionary.path),
            url=dictionary.url,
            sha256=dictionary.sha256,
            size=dictionary.size,
            last_modified=dictionary.last_modified,
            protocol_sha256=dictionary.protocol_sha256,
            initial_publication_evidence_sha256=(
                dictionary.initial_publication_evidence_sha256
            ),
            transport=dictionary._transport,
        )
        expected_signature = _source_receipt_signature(payload)
        signature_valid = hmac.compare_digest(
            expected_signature, dictionary._signature
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise SourceVerificationError(
            "category dictionary proof is incomplete or forged"
        ) from error
    if not signature_valid or dictionary.download_count != 2:
        raise SourceVerificationError("category dictionary proof signature is invalid")
    if (
        dictionary.protocol_sha256 != protocol.sha256
        or dictionary.initial_publication_evidence_sha256
        != initial_evidence_sha256
    ):
        raise SourceVerificationError(
            "category dictionary proof belongs to another protocol or initial seal"
        )
    if (
        protocol.data.get("protocol_id") not in _SYNTHETIC_PROTOCOL_IDS
        and dictionary._transport != "official_network"
    ):
        raise SourceVerificationError(
            "confirmatory dictionary proof lacks official Census transport"
        )
    try:
        descriptor = protocol._payload["official_sources"]["census"][
            "data_dictionary"
        ]
    except (KeyError, TypeError) as error:
        raise ProtocolSealError("protocol lacks the PUMS dictionary source") from error
    if not isinstance(descriptor, Mapping) or descriptor.get("url") != dictionary.url:
        raise SourceVerificationError("category dictionary URL differs from protocol")
    dictionary_file = _regular_file(
        dictionary.path, 100_000_000, "verified category dictionary"
    )
    if dictionary_file.stat().st_size != dictionary.size:
        raise SourceVerificationError(
            "verified category dictionary size changed before ingestion"
        )
    actual_hash = _sha256_file(dictionary_file, maximum_bytes=100_000_000)
    if not hmac.compare_digest(actual_hash, dictionary.sha256):
        raise SourceVerificationError(
            "verified category dictionary changed before ingestion"
        )
    return dictionary


def ingest_verified_archive(
    protocol: FrozenACSProtocol,
    archive: VerifiedArchive,
    output_directory: PathLike,
    *,
    ledger: "HashChainLedger",
    initial_seal: Optional[Any] = None,
    category_dictionary: VerifiedCategoryDictionary,
    chunksize: int = _DEFAULT_CHUNK_ROWS,
    maximum_rows: int = _DEFAULT_ROWS_MAX,
    maximum_member_bytes: int = _DEFAULT_MEMBER_MAX_BYTES,
) -> IngestionResult:
    """Convert one verified CSV archive into private identifier-free NPZ files.

    Pandas is imported lazily and reads only the exact registered columns in
    bounded chunks.  Raw ``ST``, ``SERIALNO`` and ``SPORDER`` values exist only
    inside a chunk; they are never written to disk, returned, printed, or put
    in the ledger.
    """

    if not isinstance(protocol, FrozenACSProtocol):
        raise TypeError("protocol must be a validated FrozenACSProtocol")
    if not isinstance(ledger, HashChainLedger):
        raise TypeError("ledger is required for ACS ingestion")
    _require_ledger_protocol(protocol, ledger)
    from .acs_preunlock_seal import require_verified_initial_seal

    initial_evidence_hash = require_verified_initial_seal(initial_seal, protocol)
    archive = _require_verified_archive_receipt(
        archive,
        protocol,
        initial_evidence_sha256=initial_evidence_hash,
    )
    category_dictionary = _require_verified_dictionary_receipt(
        category_dictionary,
        protocol,
        initial_evidence_sha256=initial_evidence_hash,
    )
    dictionary_hash = category_dictionary.sha256
    _validate_zip_archive(
        archive.path,
        archive.member,
        maximum_member_bytes=maximum_member_bytes,
    )

    chunk_rows = _positive_integer(chunksize, "chunksize")
    row_limit = _positive_integer(maximum_rows, "maximum_rows")
    data_contract = protocol._payload["data_contract"]
    required = tuple(str(value) for value in data_contract["required_columns"])
    features = tuple(str(value) for value in data_contract["features_in_order"])
    from .acs_income import load_acs_2018_category_codes

    parsed_category_codes = load_acs_2018_category_codes(
        category_dictionary.path
    )
    category_codes = _validated_category_codes(protocol, parsed_category_codes)
    category_codes_hash = hashlib.sha256(
        _canonical_json_bytes(
            {
                name: [int(value) for value in values]
                for name, values in sorted(category_codes.items())
            }
        )
    ).hexdigest()
    if len(required) > 128 or len(features) > 64:
        raise ProtocolSealError("registered data shape exceeds the ingestion limit")
    if set(("ST", "SERIALNO", "SPORDER")).difference(required):
        raise ProtocolSealError("registered data contract lacks raw identifiers")

    partitions = (
        ("ca_train", "ca_validation", "ca_test")
        if archive.state == "CA"
        else (f"{archive.state.lower()}_ood",)
    )
    if not set(partitions).issubset(
        _DEVELOPMENT_PARTITIONS | _EVALUATION_PARTITIONS
    ):
        raise ProtocolSealError("state is not mapped to a registered partition")
    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    _chmod_private_directory(output_dir)
    targets = {name: output_dir / f"{name}.npz" for name in partitions}
    metadata_target = output_dir / f"{archive.state.lower()}_locked_metadata.npz"
    state_manifest_target = (
        output_dir / f"{archive.state.lower()}_ingestion_receipt.json"
    )
    existing = [
        path
        for path in (*targets.values(), metadata_target, state_manifest_target)
        if path.exists()
    ]
    if existing:
        raise FileExistsError("refusing to overwrite an existing ingested partition")

    accumulators: dict[str, dict[str, list[np.ndarray]]] = {
        name: {
            "inputs": [],
            "targets": [],
            "weights": [],
            "person_tokens": [],
            "household_tokens": [],
        }
        for name in partitions
    }
    seen_people: set[bytes] = set()
    rows_seen = 0
    exclusion_counts = np.zeros(4, dtype=np.int64)
    try:
        import pandas as pd  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError("pandas is required only for ACS CSV ingestion") from error

    try:
        with zipfile.ZipFile(archive.path, mode="r") as zipped:
            with zipped.open(archive.member, mode="r") as member_handle:
                reader = pd.read_csv(
                    member_handle,
                    usecols=list(required),
                    dtype={"SERIALNO": "string"},
                    chunksize=chunk_rows,
                    low_memory=False,
                )
                for frame in reader:
                    rows_seen += int(len(frame))
                    if rows_seen > row_limit:
                        raise ValueError("source CSV exceeds the registered row limit")
                    chunk, chunk_exclusions = _ingest_frame_chunk(
                        protocol,
                        archive.state,
                        frame,
                        features,
                        seen_people,
                        category_codes,
                    )
                    exclusion_counts += chunk_exclusions
                    for partition, arrays in chunk.items():
                        destination = accumulators[partition]
                        for key, value in arrays.items():
                            destination[key].append(value)
    except BaseException:
        ledger.append(
            phase="blind_ingestion",
            requested_split=f"{archive.state}_private_partitions",
            operation="parse_required_columns_and_pseudonymize",
            outcome="failure",
            artifact_sha256=archive.sha256,
        )
        raise

    staged: list[tuple[str, Path, Path, str, int]] = []
    metadata_stage: Optional[tuple[Path, Path, str, int]] = None
    try:
        for partition in partitions:
            arrays = _combine_partition_arrays(
                accumulators[partition], len(features)
            )
            temporary = _temporary_path(output_dir, f".{partition}-", ".npz")
            _write_npz(
                temporary,
                partition=partition,
                feature_names=features,
                arrays=arrays,
            )
            digest = _sha256_file(temporary, maximum_bytes=_DEFAULT_NPZ_MAX_BYTES)
            staged.append(
                (partition, temporary, targets[partition], digest, temporary.stat().st_size)
            )
        metadata_temporary = _temporary_path(
            output_dir, f".{archive.state.lower()}-locked-metadata-", ".npz"
        )
        _write_locked_metadata_npz(
            metadata_temporary,
            source_row_count=rows_seen,
            exclusion_counts=exclusion_counts,
            category_dictionary_sha256=dictionary_hash,
            category_codes_sha256=category_codes_hash,
        )
        metadata_hash = _sha256_file(
            metadata_temporary, maximum_bytes=_MANIFEST_MAX_BYTES
        )
        metadata_stage = (
            metadata_temporary,
            metadata_target,
            metadata_hash,
            metadata_temporary.stat().st_size,
        )
        for _, temporary, target, _, _ in staged:
            os.replace(temporary, target)
            os.chmod(target, 0o600)
        os.replace(metadata_temporary, metadata_target)
        os.chmod(metadata_target, 0o600)
        _fsync_directory(output_dir)
    finally:
        for _, temporary, _, _, _ in staged:
            with contextlib.suppress(OSError):
                temporary.unlink()
        if metadata_stage is not None:
            with contextlib.suppress(OSError):
                metadata_stage[0].unlink()

    results = tuple(
        IngestedPartition(
            partition=partition,
            path=target,
            sha256=digest,
            size=size,
        )
        for partition, _, target, digest, size in staged
    )
    for result in results:
        ledger.append(
            phase="blind_ingestion",
            requested_split=result.partition,
            operation="write_private_identifier_free_npz",
            outcome="success",
            artifact_sha256=result.sha256,
        )
    if metadata_stage is None:
        raise AssertionError("locked ingestion metadata was not staged")
    locked_metadata = IngestedPartition(
        partition=f"{archive.state.lower()}_locked_metadata",
        path=metadata_target,
        sha256=metadata_stage[2],
        size=metadata_stage[3],
    )
    ledger.append(
        phase="blind_ingestion",
        requested_split=locked_metadata.partition,
        operation="write_locked_aggregate_metadata",
        outcome="success",
        artifact_sha256=locked_metadata.sha256,
    )
    state_manifest_payload = {
        "schema_version": _STATE_INGESTION_MANIFEST_SCHEMA_VERSION,
        "kind": "exactkan_acs_state_ingestion_receipt",
        "state": archive.state,
        "protocol_sha256": protocol.sha256,
        "source": {
            "archive_sha256": archive.sha256,
            "archive_size": archive.size,
            "registered_url_sha256": hashlib.sha256(
                archive.url.encode("utf-8")
            ).hexdigest(),
            "registered_member": archive.member,
        },
        "category_dictionary_sha256": dictionary_hash,
        "category_dictionary_source": {
            "filename": category_dictionary.path.name,
            "sha256": dictionary_hash,
            "size": category_dictionary.size,
            "registered_url_sha256": hashlib.sha256(
                category_dictionary.url.encode("utf-8")
            ).hexdigest(),
            "last_modified": category_dictionary.last_modified,
        },
        "category_codes_sha256": category_codes_hash,
        "artifacts": [
            {
                "kind": "partition",
                "partition": item.partition,
                "filename": item.path.name,
                "sha256": item.sha256,
                "size": item.size,
            }
            for item in results
        ]
        + [
            {
                "kind": "locked_metadata",
                "partition": locked_metadata.partition,
                "filename": locked_metadata.path.name,
                "sha256": locked_metadata.sha256,
                "size": locked_metadata.size,
            }
        ],
    }
    _atomic_json_write(state_manifest_payload, state_manifest_target)
    state_manifest_hash = _sha256_file(
        state_manifest_target, maximum_bytes=_MANIFEST_MAX_BYTES
    )
    ledger.append(
        phase="blind_ingestion",
        requested_split=f"{archive.state.lower()}_ingestion_receipt",
        operation="seal_state_ingestion_receipt",
        outcome="success",
        artifact_sha256=state_manifest_hash,
    )
    return IngestionResult(
        state=archive.state,
        source_sha256=archive.sha256,
        partitions=results,
        locked_metadata=locked_metadata,
        state_manifest_path=state_manifest_target,
        state_manifest_sha256=state_manifest_hash,
    )


def finalize_ingestion_manifest(
    protocol: FrozenACSProtocol,
    state_manifest_paths: Sequence[PathLike],
    destination_path: PathLike,
    *,
    ledger: "HashChainLedger",
    split_test_vectors_path: PathLike,
) -> CanonicalIngestionManifest:
    """Bind all four state receipts and every NPZ into one canonical manifest."""

    if not isinstance(protocol, FrozenACSProtocol):
        raise TypeError("protocol must be a validated FrozenACSProtocol")
    if not isinstance(ledger, HashChainLedger):
        raise TypeError("ledger is required to finalize ACS ingestion")
    _require_ledger_protocol(protocol, ledger)
    if isinstance(state_manifest_paths, (str, bytes)):
        raise TypeError("state_manifest_paths must be a sequence of four paths")
    paths = tuple(Path(value) for value in state_manifest_paths)
    if len(paths) != 4 or len({path.resolve() for path in paths}) != 4:
        raise ValueError("exactly four unique state-ingestion receipts are required")
    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _chmod_private_directory(destination.parent)
    if destination.name != "ingestion_manifest.json":
        raise ValueError("canonical manifest filename must be ingestion_manifest.json")
    vector_source = _regular_file(
        split_test_vectors_path,
        _MANIFEST_MAX_BYTES,
        "split-algorithm test vectors",
    )
    vector_bytes = vector_source.read_bytes()
    _validate_split_test_vectors(protocol, vector_bytes)
    vector_hash = hashlib.sha256(vector_bytes).hexdigest()
    vector_target = destination.parent / "split_algorithm_test_vectors.json"
    if vector_source.resolve() != vector_target.resolve():
        _atomic_bytes_write(vector_bytes, vector_target)
    elif not vector_target.exists():
        raise FileNotFoundError("split-algorithm test vectors are missing")
    ledger.append(
        phase="blind_ingestion",
        requested_split="split_algorithm_test_vectors",
        operation="seal_split_algorithm_test_vectors",
        outcome="success",
        artifact_sha256=vector_hash,
    )

    ledger_records = _verified_ledger_records(ledger.path)
    receipts: dict[str, dict[str, Any]] = {}
    receipt_hashes: dict[str, str] = {}
    receipt_filenames: dict[str, str] = {}
    artifacts: dict[str, IngestedPartition] = {}
    sources: list[dict[str, Any]] = []
    dictionary_hashes: set[str] = set()
    dictionary_source_bindings: set[bytes] = set()
    category_code_hashes: set[str] = set()
    for path in paths:
        receipt_file = _regular_file(
            path, _MANIFEST_MAX_BYTES, "state-ingestion receipt"
        )
        if receipt_file.parent.resolve() != destination.parent.resolve():
            raise ValueError(
                "state receipts and canonical manifest must share one directory"
            )
        receipt_bytes = receipt_file.read_bytes()
        receipt_hash = hashlib.sha256(receipt_bytes).hexdigest()
        payload = _load_json_bytes(receipt_bytes, "state-ingestion receipt")
        state = _validate_state_ingestion_receipt(
            protocol,
            payload,
            receipt_file,
            receipt_hash,
            ledger_records,
        )
        if state in receipts:
            raise ValueError("state-ingestion receipts must have unique states")
        receipts[state] = payload
        receipt_hashes[state] = receipt_hash
        receipt_filenames[state] = receipt_file.name
        dictionary_hashes.add(str(payload["category_dictionary_sha256"]))
        dictionary_source_bindings.add(
            _canonical_json_bytes(payload["category_dictionary_source"])
        )
        category_code_hashes.add(str(payload["category_codes_sha256"]))
        source = payload["source"]
        sources.append(
            {
                "state": state,
                "archive_sha256": source["archive_sha256"],
                "archive_size": source["archive_size"],
                "registered_url_sha256": source["registered_url_sha256"],
                "registered_member": source["registered_member"],
            }
        )
        for raw_artifact in payload["artifacts"]:
            partition = str(raw_artifact["partition"])
            if partition in artifacts:
                raise ValueError("ingestion artifact partitions must be unique")
            artifact_path = receipt_file.parent / str(raw_artifact["filename"])
            _verify_artifact_binding(artifact_path, raw_artifact)
            artifacts[partition] = IngestedPartition(
                partition=partition,
                path=artifact_path,
                sha256=str(raw_artifact["sha256"]),
                size=int(raw_artifact["size"]),
            )
    if set(receipts) != set(_STATE_PARTITIONS):
        raise ValueError("canonical ingestion requires CA, TX, IN, and NY receipts")
    if (
        len(dictionary_hashes) != 1
        or len(dictionary_source_bindings) != 1
        or len(category_code_hashes) != 1
    ):
        raise ValueError("all state ingestions must use one sealed category dictionary")
    expected_artifacts = {
        *(_DEVELOPMENT_PARTITIONS | _EVALUATION_PARTITIONS),
        *(f"{state.lower()}_locked_metadata" for state in _STATE_PARTITIONS),
    }
    if set(artifacts) != expected_artifacts:
        raise ValueError("canonical ingestion artifact set is incomplete")

    artifact_records = [
        {
            "kind": (
                "locked_metadata"
                if partition.endswith("_locked_metadata")
                else "partition"
            ),
            "partition": partition,
            "filename": artifacts[partition].path.name,
            "sha256": artifacts[partition].sha256,
            "size": artifacts[partition].size,
        }
        for partition in sorted(artifacts)
    ]
    ordered_sources = sorted(sources, key=lambda item: item["state"])
    dictionary_source = _load_json_bytes(
        next(iter(dictionary_source_bindings)), "category dictionary binding"
    )
    binding_payload = {
        "protocol_sha256": protocol.sha256,
        "category_dictionary_sha256": next(iter(dictionary_hashes)),
        "category_dictionary_source": dictionary_source,
        "category_codes_sha256": next(iter(category_code_hashes)),
        "split_test_vectors": {
            "filename": vector_target.name,
            "sha256": vector_hash,
            "size": len(vector_bytes),
        },
        "sources": ordered_sources,
        "artifacts": artifact_records,
    }
    artifact_set_hash = hashlib.sha256(
        _canonical_json_bytes(binding_payload)
    ).hexdigest()
    manifest_payload = {
        "schema_version": _CANONICAL_INGESTION_MANIFEST_SCHEMA_VERSION,
        "kind": "exactkan_acs_canonical_ingestion_manifest",
        **binding_payload,
        "state_receipts": [
            {
                "state": state,
                "filename": receipt_filenames[state],
                "sha256": receipt_hashes[state],
            }
            for state in sorted(receipts)
        ],
        "artifact_set_sha256": artifact_set_hash,
    }
    _atomic_json_write(manifest_payload, destination)
    manifest_hash = _sha256_file(
        destination, maximum_bytes=_MANIFEST_MAX_BYTES
    )
    ledger.append(
        phase="blind_ingestion",
        requested_split="canonical_ingestion_manifest",
        operation="seal_canonical_ingestion_manifest",
        outcome="success",
        artifact_sha256=manifest_hash,
    )
    return CanonicalIngestionManifest(
        path=destination,
        sha256=manifest_hash,
        artifact_set_sha256=artifact_set_hash,
        artifacts=MappingProxyType(dict(artifacts)),
    )


def verify_access_prerequisites(
    protocol: FrozenACSProtocol,
    ingestion_manifest_path: PathLike,
    *,
    ledger: "HashChainLedger",
) -> AccessPrerequisiteState:
    """Verify the sole ledger chain, required events, and all ingested bytes."""

    if not isinstance(protocol, FrozenACSProtocol):
        raise TypeError("protocol must be a validated FrozenACSProtocol")
    if not isinstance(ledger, HashChainLedger):
        raise TypeError("ledger must be a HashChainLedger")
    _require_ledger_protocol(protocol, ledger)
    payload, manifest_hash, artifact_set_hash, artifacts = (
        _validated_canonical_ingestion_manifest(
            protocol,
            ingestion_manifest_path,
            ledger=ledger,
            verify_all_artifacts=True,
        )
    )
    records = _verified_ledger_records(ledger.path)
    if any(record.get("code_commit") != protocol.code_commit for record in records):
        raise LedgerIntegrityError("access ledger mixes code revisions")
    for source in payload["sources"]:
        _require_ledger_event(
            records,
            requested_split=f"{source['state']}_source",
            operation="download_twice_and_verify",
            artifact_sha256=str(source["archive_sha256"]),
        )
    for receipt in payload["state_receipts"]:
        _require_ledger_event(
            records,
            requested_split=f"{str(receipt['state']).lower()}_ingestion_receipt",
            operation="seal_state_ingestion_receipt",
            artifact_sha256=str(receipt["sha256"]),
        )
    for partition, artifact in artifacts.items():
        _require_ledger_event(
            records,
            requested_split=partition,
            operation=(
                "write_locked_aggregate_metadata"
                if partition.endswith("_locked_metadata")
                else "write_private_identifier_free_npz"
            ),
            artifact_sha256=artifact.sha256,
        )
    return AccessPrerequisiteState(
        ledger=verify_ledger(ledger.path),
        ingestion_manifest_sha256=manifest_hash,
        artifact_set_sha256=artifact_set_hash,
    )


def load_development_partition(
    path: PathLike,
    *,
    protocol: FrozenACSProtocol,
    ingestion_manifest_path: PathLike,
    ledger: "HashChainLedger",
    maximum_rows: int = _DEFAULT_ROWS_MAX,
    maximum_file_bytes: int = _DEFAULT_NPZ_MAX_BYTES,
) -> ACSArrayBundle:
    """Load only CA train or validation arrays with pickle disabled."""

    if not isinstance(protocol, FrozenACSProtocol):
        raise TypeError("protocol must be a validated FrozenACSProtocol")
    if not isinstance(ledger, HashChainLedger):
        raise TypeError("ledger is required to open development data")
    _require_ledger_protocol(protocol, ledger)
    source = Path(path)
    expected_from_name = {
        "ca_train.npz": "ca_train",
        "ca_validation.npz": "ca_validation",
    }.get(source.name)
    if expected_from_name is None:
        ledger.append(
            phase="development",
            requested_split="locked_evaluation",
            operation="load_development_partition",
            outcome="denial",
        )
        raise EvaluationLockedError(
            "development loader refuses every filename except ca_train.npz "
            "and ca_validation.npz"
        )
    try:
        _, _, _, artifacts = _validated_canonical_ingestion_manifest(
            protocol,
            ingestion_manifest_path,
            ledger=ledger,
            verify_all_artifacts=False,
        )
        bound = artifacts[expected_from_name]
        if source.resolve() != bound.path.resolve():
            raise EvaluationLockedError(
                "development path is not the artifact bound by the manifest"
            )
        _verify_artifact_binding(source, {
            "size": bound.size,
            "sha256": bound.sha256,
        })
        bundle = _load_npz_bundle(
            source,
            maximum_rows=maximum_rows,
            maximum_file_bytes=maximum_file_bytes,
        )
    except BaseException:
        ledger.append(
            phase="development",
            requested_split=expected_from_name,
            operation="load_development_partition",
            outcome="denial",
        )
        raise
    if bundle.partition != expected_from_name:
        ledger.append(
            phase="development",
            requested_split=bundle.partition,
            operation="load_development_partition",
            outcome="denial",
        )
        raise EvaluationLockedError(
            "test and OOD partitions cannot be opened by the development loader"
        )
    ledger.append(
        phase="development",
        requested_split=bundle.partition,
        operation="load_development_partition",
        outcome="success",
        artifact_sha256=bound.sha256,
    )
    return bundle


def create_evaluation_token(
    protocol: FrozenACSProtocol,
    checkpoint_manifest_path: PathLike,
    ingestion_manifest_path: PathLike,
    *,
    ledger: "HashChainLedger",
    preunlock_seal: Optional[Any] = None,
    maximum_checkpoint_bytes: int = 2_000_000_000,
) -> EvaluationToken:
    """Mint a token only after the public seal and all 30 checkpoints verify.

    The checkpoint-list schema is intentionally small::

        {"checkpoints": [{"seed": 1,
          "checkpoint_path": "model.pt", "checkpoint_sha256": "...",
          "manifest_path": "model.json", "manifest_sha256": "..."}]}

    Paths are resolved relative to the list file.  The exact training seeds in
    the frozen protocol must each occur once, and both files' hashes are read
    and checked before the token is minted.
    """

    if not isinstance(protocol, FrozenACSProtocol):
        raise TypeError("protocol must be a validated FrozenACSProtocol")
    if not isinstance(ledger, HashChainLedger):
        raise TypeError("ledger is required to unlock evaluation")
    _require_ledger_protocol(protocol, ledger)
    prerequisites = verify_access_prerequisites(
        protocol,
        ingestion_manifest_path,
        ledger=ledger,
    )
    manifest_file = _regular_file(
        checkpoint_manifest_path,
        _MANIFEST_MAX_BYTES,
        "checkpoint manifest",
    )
    try:
        root = _load_json_bytes(manifest_file.read_bytes(), "checkpoint manifest")
        if not isinstance(root, dict) or not isinstance(root.get("checkpoints"), list):
            raise ValueError("checkpoint manifest must contain a checkpoints list")
        entries = root["checkpoints"]
        expected_seeds = protocol.training_seeds
        if len(expected_seeds) != 30 or len(set(expected_seeds)) != 30:
            raise ProtocolSealError("frozen protocol must register exactly 30 unique seeds")
        if len(entries) != 30:
            raise EvaluationLockedError("all 30 checkpoint entries are required")

        verified: list[dict[str, Any]] = []
        seen: set[int] = set()
        seen_checkpoint_paths: set[Path] = set()
        seen_manifest_paths: set[Path] = set()
        base = manifest_file.parent
        checkpoint_limit = _positive_integer(
            maximum_checkpoint_bytes, "maximum_checkpoint_bytes"
        )
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"checkpoint entry {index} must be an object")
            seed = _nonnegative_integer(entry.get("seed"), f"checkpoint seed {index}")
            if seed in seen:
                raise EvaluationLockedError("checkpoint seeds must be unique")
            seen.add(seed)
            checkpoint_hash = _required_sha256(
                entry.get("checkpoint_sha256"), "checkpoint_sha256"
            )
            model_manifest_hash = _required_sha256(
                entry.get("manifest_sha256"), "manifest_sha256"
            )
            checkpoint = _resolve_manifest_file(
                base, entry.get("checkpoint_path"), checkpoint_limit, "checkpoint"
            )
            model_manifest = _resolve_manifest_file(
                base,
                entry.get("manifest_path"),
                _MANIFEST_MAX_BYTES,
                "model manifest",
            )
            checkpoint_resolved = checkpoint.resolve()
            manifest_resolved = model_manifest.resolve()
            if (
                checkpoint_resolved in seen_checkpoint_paths
                or manifest_resolved in seen_manifest_paths
                or checkpoint_resolved == manifest_resolved
            ):
                raise EvaluationLockedError(
                    "checkpoint and model-manifest paths must be unique"
                )
            seen_checkpoint_paths.add(checkpoint_resolved)
            seen_manifest_paths.add(manifest_resolved)
            if not hmac.compare_digest(
                _sha256_file(checkpoint, maximum_bytes=checkpoint_limit),
                checkpoint_hash,
            ):
                raise EvaluationLockedError("a checkpoint hash does not match")
            manifest_bytes = model_manifest.read_bytes()
            if not hmac.compare_digest(
                hashlib.sha256(manifest_bytes).hexdigest(), model_manifest_hash
            ):
                raise EvaluationLockedError("a model-manifest hash does not match")
            model_payload = _load_json_bytes(manifest_bytes, "model manifest")
            _validate_model_manifest_seed(model_payload, seed, checkpoint_hash)
            verified.append(
                {
                    "seed": seed,
                    "checkpoint_sha256": checkpoint_hash,
                    "manifest_sha256": model_manifest_hash,
                }
            )
        if set(expected_seeds) != seen:
            raise EvaluationLockedError(
                "checkpoint seeds do not equal the 30 frozen training seeds"
            )
        from .acs_preunlock_seal import require_verified_preunlock_seal

        public_seal = require_verified_preunlock_seal(
            preunlock_seal,
            protocol=protocol,
            ingestion_manifest_path=ingestion_manifest_path,
            checkpoint_manifest_path=checkpoint_manifest_path,
            ledger=ledger,
        )
        refreshed_ledger = verify_ledger(ledger.path)
        canonical = _canonical_json_bytes(
            {
                "protocol_sha256": protocol.sha256,
                "ingestion_manifest_sha256": (
                    prerequisites.ingestion_manifest_sha256
                ),
                "artifact_set_sha256": prerequisites.artifact_set_sha256,
                "preunlock_manifest_sha256": public_seal.manifest_sha256,
                "public_evidence_sha256": public_seal.public_evidence_sha256,
                "checkpoints": sorted(verified, key=lambda item: item["seed"]),
            }
        )
        checkpoint_digest = hashlib.sha256(canonical).hexdigest()
        unlock_binding = {
            "protocol_sha256": protocol.sha256,
            "ingestion_manifest_sha256": (
                prerequisites.ingestion_manifest_sha256
            ),
            "artifact_set_sha256": prerequisites.artifact_set_sha256,
            "checkpoint_digest": checkpoint_digest,
            "preunlock_manifest_sha256": public_seal.manifest_sha256,
            "public_evidence_sha256": public_seal.public_evidence_sha256,
            "prerequisite_ledger_entries": refreshed_ledger.entries,
            "prerequisite_ledger_tail_sha256": (
                refreshed_ledger.tail_sha256
            ),
        }
        unlock_digest = hashlib.sha256(
            _canonical_json_bytes(unlock_binding)
        ).hexdigest()
        signature = hmac.new(
            _TOKEN_SECRET,
            unlock_digest.encode("ascii"),
            hashlib.sha256,
        ).digest()
        token = EvaluationToken(
            checkpoint_digest,
            protocol.sha256,
            prerequisites.ingestion_manifest_sha256,
            prerequisites.artifact_set_sha256,
            public_seal.manifest_sha256,
            public_seal.public_evidence_sha256,
            refreshed_ledger.entries,
            refreshed_ledger.tail_sha256,
            signature,
            _mint=_TOKEN_SECRET,
        )
        ledger.append(
            phase="test_unlock",
            requested_split="all_evaluation",
            operation="verify_30_checkpoints_and_mint_token",
            outcome="success",
            artifact_sha256=unlock_digest,
        )
        return token
    except BaseException:
        with contextlib.suppress(Exception):
            ledger.append(
                phase="test_unlock",
                requested_split="all_evaluation",
                operation="verify_30_checkpoints_and_mint_token",
                outcome="denial",
            )
        raise


def load_evaluation_partition(
    path: PathLike,
    token: Optional[EvaluationToken],
    *,
    protocol: FrozenACSProtocol,
    ingestion_manifest_path: PathLike,
    ledger: "HashChainLedger",
    maximum_rows: int = _DEFAULT_ROWS_MAX,
    maximum_file_bytes: int = _DEFAULT_NPZ_MAX_BYTES,
) -> ACSArrayBundle:
    """Load a CA-test or OOD NPZ only with a valid process-local token."""

    if not isinstance(protocol, FrozenACSProtocol):
        raise TypeError("protocol must be a validated FrozenACSProtocol")
    if not isinstance(ledger, HashChainLedger):
        raise TypeError("ledger is required to open evaluation")
    _require_ledger_protocol(protocol, ledger)
    source = Path(path)
    partition_from_name = {
        "ca_test.npz": "ca_test",
        "tx_ood.npz": "tx_ood",
        "in_ood.npz": "in_ood",
        "ny_ood.npz": "ny_ood",
    }.get(source.name)
    if partition_from_name is None or not isinstance(token, EvaluationToken):
        ledger.append(
            phase="evaluation",
            requested_split="locked_evaluation",
            operation="load_evaluation_partition",
            outcome="denial",
        )
        raise EvaluationLockedError(
            "evaluation is locked until all 30 checkpoint hashes verify"
        )
    try:
        _, manifest_hash, artifact_set_hash, artifacts = (
            _validated_canonical_ingestion_manifest(
                protocol,
                ingestion_manifest_path,
                ledger=ledger,
                verify_all_artifacts=False,
            )
        )
        if not _valid_evaluation_token(
            token,
            protocol,
            manifest_hash,
            artifact_set_hash,
            ledger,
        ):
            raise EvaluationLockedError(
                "evaluation token is not bound to this ingestion manifest"
            )
        bound = artifacts[partition_from_name]
        if source.resolve() != bound.path.resolve():
            raise EvaluationLockedError(
                "evaluation path is not the artifact bound by the manifest"
            )
        _verify_artifact_binding(
            source, {"size": bound.size, "sha256": bound.sha256}
        )
        bundle = _load_npz_bundle(
            source,
            maximum_rows=maximum_rows,
            maximum_file_bytes=maximum_file_bytes,
        )
    except BaseException:
        ledger.append(
            phase="evaluation",
            requested_split=partition_from_name,
            operation="load_evaluation_partition",
            outcome="denial",
        )
        raise
    if bundle.partition not in _EVALUATION_PARTITIONS:
        ledger.append(
            phase="evaluation",
            requested_split=bundle.partition,
            operation="load_evaluation_partition",
            outcome="denial",
        )
        raise ValueError("evaluation loader accepts only CA test and registered OOD data")
    ledger.append(
        phase="evaluation",
        requested_split=bundle.partition,
        operation="load_evaluation_partition",
        outcome="success",
        artifact_sha256=bound.sha256,
    )
    return bundle


def load_ingestion_metadata(
    path: PathLike,
    token: Optional[EvaluationToken],
    *,
    protocol: FrozenACSProtocol,
    ingestion_manifest_path: PathLike,
    ledger: "HashChainLedger",
) -> IngestionMetadata:
    """Release aggregate source/exclusion counts only after test unlock."""

    if not isinstance(protocol, FrozenACSProtocol):
        raise TypeError("protocol must be a validated FrozenACSProtocol")
    if not isinstance(ledger, HashChainLedger):
        raise TypeError("ledger is required to open ingestion metadata")
    _require_ledger_protocol(protocol, ledger)
    source = Path(path)
    partition_from_name = {
        f"{state.lower()}_locked_metadata.npz": (
            f"{state.lower()}_locked_metadata"
        )
        for state in _STATE_PARTITIONS
    }.get(source.name)
    if partition_from_name is None or not isinstance(token, EvaluationToken):
        ledger.append(
            phase="evaluation",
            requested_split="locked_ingestion_metadata",
            operation="load_ingestion_metadata",
            outcome="denial",
        )
        raise EvaluationLockedError(
            "ingestion counts remain locked until all 30 checkpoints verify"
        )
    _, manifest_hash, artifact_set_hash, artifacts = (
        _validated_canonical_ingestion_manifest(
            protocol,
            ingestion_manifest_path,
            ledger=ledger,
            verify_all_artifacts=False,
        )
    )
    if not _valid_evaluation_token(
        token,
        protocol,
        manifest_hash,
        artifact_set_hash,
        ledger,
    ):
        ledger.append(
            phase="evaluation",
            requested_split="locked_ingestion_metadata",
            operation="load_ingestion_metadata",
            outcome="denial",
        )
        raise EvaluationLockedError(
            "evaluation token is not bound to this ingestion manifest"
        )
    bound = artifacts[partition_from_name]
    if source.resolve() != bound.path.resolve():
        raise EvaluationLockedError(
            "metadata path is not the artifact bound by the manifest"
        )
    _verify_artifact_binding(
        source, {"size": bound.size, "sha256": bound.sha256}
    )
    source = _regular_file(source, _MANIFEST_MAX_BYTES, "locked ingestion metadata")
    _validate_npz_zip(source, _MANIFEST_MAX_BYTES)
    required = {
        "schema_version",
        "source_row_count",
        "exclusion_reasons",
        "exclusion_counts",
        "category_dictionary_sha256",
        "category_codes_sha256",
    }
    with np.load(source, allow_pickle=False) as stored:
        if set(stored.files) != required:
            raise ValueError("locked ingestion metadata has unexpected arrays")
        arrays = {name: np.array(stored[name], copy=True) for name in stored.files}
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError("object arrays are forbidden in ingestion metadata")
    if (
        arrays["schema_version"].shape != ()
        or str(arrays["schema_version"]) != _NPZ_SCHEMA_VERSION
    ):
        raise ValueError("unsupported ingestion-metadata schema")
    reasons = tuple(str(value) for value in arrays["exclusion_reasons"].tolist())
    if reasons != ("AGEP", "PINCP", "WKHP", "PWGTP"):
        raise ValueError("ingestion exclusion reasons are not in frozen order")
    counts = arrays["exclusion_counts"]
    if counts.shape != (4,) or counts.dtype != np.int64 or np.any(counts < 0):
        raise ValueError("ingestion exclusion counts are invalid")
    source_rows_array = arrays["source_row_count"]
    if source_rows_array.shape != () or source_rows_array.dtype != np.int64:
        raise ValueError("ingestion source-row count is invalid")
    source_rows = int(source_rows_array)
    if source_rows < 0 or int(np.sum(counts)) > source_rows:
        raise ValueError("ingestion counts are internally inconsistent")
    dictionary_hash = str(arrays["category_dictionary_sha256"])
    codes_hash = str(arrays["category_codes_sha256"])
    _required_sha256(dictionary_hash, "category_dictionary_sha256")
    _required_sha256(codes_hash, "category_codes_sha256")
    ledger.append(
        phase="evaluation",
        requested_split="locked_ingestion_metadata",
        operation="load_ingestion_metadata",
        outcome="success",
        artifact_sha256=bound.sha256,
    )
    return IngestionMetadata(
        source_row_count=source_rows,
        exclusion_counts=MappingProxyType(
            {name: int(value) for name, value in zip(reasons, counts)}
        ),
        category_dictionary_sha256=dictionary_hash,
        category_codes_sha256=codes_hash,
    )


class HashChainLedger:
    """Fsync'ed JSONL access ledger with a SHA-256 predecessor chain."""

    def __init__(self, path: PathLike, *, code_commit: str) -> None:
        self.path = Path(path)
        self.code_commit = _nonempty_string(code_commit, "code_commit")
        if len(self.code_commit) > 200:
            raise ValueError("code_commit is unreasonably long")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _chmod_private_directory(self.path.parent)
        if self.path.exists():
            _regular_file(self.path, _LEDGER_MAX_BYTES, "access ledger")
            verify_ledger(self.path)
        else:
            descriptor = os.open(
                self.path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
            os.close(descriptor)
            _fsync_directory(self.path.parent)

    def append(
        self,
        *,
        phase: str,
        requested_split: str,
        operation: str,
        outcome: str,
        artifact_sha256: Optional[str] = None,
        details: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Append one canonical event, flush it, and return its chain hash."""

        clean_phase = _safe_label(phase, "phase")
        clean_split = _safe_label(requested_split, "requested_split")
        clean_operation = _safe_label(operation, "operation")
        if outcome not in {"success", "denial", "failure"}:
            raise ValueError("outcome must be success, denial, or failure")
        if artifact_sha256 is not None:
            artifact_sha256 = _required_sha256(
                artifact_sha256, "artifact_sha256"
            )
        clean_details: dict[str, Any] = {}
        if details is not None:
            if not isinstance(details, Mapping):
                raise TypeError("ledger details must be a mapping")
            clean_details = copy.deepcopy(dict(details))
            _reject_identifier_fields(clean_details)
            encoded = _canonical_json_bytes(clean_details)
            if len(encoded) > 100_000:
                raise ValueError("ledger details are unreasonably large")

        with self.path.open("r+b", buffering=0) as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                state = _verify_ledger_handle(handle)
                record_without_hash: dict[str, Any] = {
                    "schema_version": _LEDGER_SCHEMA_VERSION,
                    "sequence": state.entries + 1,
                    "timestamp_utc": _utc_now(),
                    "phase": clean_phase,
                    "process_identity": f"pid:{os.getpid()}",
                    "code_commit": self.code_commit,
                    "requested_split": clean_split,
                    "operation": clean_operation,
                    "outcome": outcome,
                    "artifact_sha256": artifact_sha256,
                    "previous_sha256": state.tail_sha256,
                }
                if clean_details:
                    record_without_hash["details"] = clean_details
                entry_hash = hashlib.sha256(
                    _canonical_json_bytes(record_without_hash)
                ).hexdigest()
                record = dict(record_without_hash)
                record["entry_sha256"] = entry_hash
                encoded_record = _canonical_json_bytes(record) + b"\n"
                if len(encoded_record) > _LEDGER_LINE_MAX_BYTES:
                    raise ValueError("ledger record is unreasonably large")
                handle.seek(0, os.SEEK_END)
                if handle.tell() + len(encoded_record) > _LEDGER_MAX_BYTES:
                    raise ValueError("access ledger exceeds its size limit")
                handle.write(encoded_record)
                os.fsync(handle.fileno())
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return entry_hash

    def verify(self) -> LedgerState:
        """Verify the complete file and return its chain state."""

        return verify_ledger(self.path)


def verify_ledger(path: PathLike) -> LedgerState:
    """Verify every JSONL entry, sequence number, predecessor, and hash."""

    ledger = _regular_file(path, _LEDGER_MAX_BYTES, "access ledger")
    with ledger.open("rb") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        try:
            return _verify_ledger_handle(handle)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _validated_canonical_ingestion_manifest(
    protocol: FrozenACSProtocol,
    manifest_path: PathLike,
    *,
    ledger: "HashChainLedger",
    verify_all_artifacts: bool,
) -> tuple[dict[str, Any], str, str, dict[str, IngestedPartition]]:
    manifest = _regular_file(
        manifest_path, _MANIFEST_MAX_BYTES, "canonical ingestion manifest"
    )
    if manifest.name != "ingestion_manifest.json":
        raise ValueError("canonical ingestion manifest filename is invalid")
    raw = manifest.read_bytes()
    manifest_hash = hashlib.sha256(raw).hexdigest()
    payload = _load_json_bytes(raw, "canonical ingestion manifest")
    expected_keys = {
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
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise ValueError("canonical ingestion manifest has unexpected fields")
    if (
        payload["schema_version"]
        != _CANONICAL_INGESTION_MANIFEST_SCHEMA_VERSION
        or payload["kind"] != "exactkan_acs_canonical_ingestion_manifest"
    ):
        raise ValueError("canonical ingestion manifest schema is invalid")
    if payload["protocol_sha256"] != protocol.sha256:
        raise ProtocolSealError("canonical ingestion manifest belongs to another protocol")
    _required_sha256(
        payload["category_dictionary_sha256"], "category_dictionary_sha256"
    )
    dictionary_source = payload["category_dictionary_source"]
    if not isinstance(dictionary_source, dict) or set(dictionary_source) != {
        "filename",
        "sha256",
        "size",
        "registered_url_sha256",
        "last_modified",
    }:
        raise ValueError("category dictionary source binding is invalid")
    if dictionary_source["filename"] != "PUMS_Data_Dictionary_2018.csv":
        raise ValueError("category dictionary filename is invalid")
    if dictionary_source["sha256"] != payload["category_dictionary_sha256"]:
        raise ValueError("category dictionary source hash is inconsistent")
    _positive_integer(dictionary_source["size"], "category dictionary size")
    dictionary_descriptor = protocol._payload["official_sources"]["census"][
        "data_dictionary"
    ]
    expected_dictionary_url_hash = hashlib.sha256(
        str(dictionary_descriptor["url"]).encode("utf-8")
    ).hexdigest()
    if dictionary_source["registered_url_sha256"] != expected_dictionary_url_hash:
        raise ValueError("category dictionary URL binding is invalid")
    if (
        dictionary_descriptor.get("http_last_modified_observed") is not None
        and dictionary_source["last_modified"]
        != dictionary_descriptor["http_last_modified_observed"]
    ):
        raise ValueError("category dictionary Last-Modified binding is invalid")
    _required_sha256(payload["category_codes_sha256"], "category_codes_sha256")
    split_vectors = payload["split_test_vectors"]
    if not isinstance(split_vectors, dict) or set(split_vectors) != {
        "filename",
        "sha256",
        "size",
    }:
        raise ValueError("split-test-vector binding is invalid")
    if split_vectors["filename"] != "split_algorithm_test_vectors.json":
        raise ValueError("split-test-vector filename is invalid")
    vector_hash = _required_sha256(
        split_vectors["sha256"], "split test-vector sha256"
    )
    vector_size = _positive_integer(
        split_vectors["size"], "split test-vector size"
    )
    vector_path = _regular_file(
        manifest.parent / "split_algorithm_test_vectors.json",
        _MANIFEST_MAX_BYTES,
        "split-algorithm test vectors",
    )
    vector_bytes = vector_path.read_bytes()
    if len(vector_bytes) != vector_size or not hmac.compare_digest(
        hashlib.sha256(vector_bytes).hexdigest(), vector_hash
    ):
        raise ValueError("split-algorithm test vectors differ from the manifest")
    _validate_split_test_vectors(protocol, vector_bytes)

    sources = payload["sources"]
    if not isinstance(sources, list) or len(sources) != 4:
        raise ValueError("canonical ingestion source list is incomplete")
    seen_states: set[str] = set()
    for source in sources:
        if not isinstance(source, dict) or set(source) != {
            "state",
            "archive_sha256",
            "archive_size",
            "registered_url_sha256",
            "registered_member",
        }:
            raise ValueError("canonical ingestion source entry is invalid")
        state = _state_label(source["state"])
        if state in seen_states:
            raise ValueError("canonical ingestion sources have duplicate states")
        seen_states.add(state)
        source_hash = _required_sha256(source["archive_sha256"], "archive_sha256")
        _positive_integer(source["archive_size"], "archive_size")
        descriptor = protocol.archive(state)
        if source["registered_url_sha256"] != hashlib.sha256(
            str(descriptor["url"]).encode("utf-8")
        ).hexdigest():
            raise ValueError("canonical source URL binding is invalid")
        if source["registered_member"] != descriptor["member"]:
            raise ValueError("canonical source member binding is invalid")
        registered = descriptor.get("sha256")
        if _valid_sha256(registered) and source_hash != registered:
            raise ValueError("canonical source hash differs from the protocol")
    if seen_states != set(_STATE_PARTITIONS):
        raise ValueError("canonical ingestion must bind CA, TX, IN, and NY")
    if [source["state"] for source in sources] != sorted(seen_states):
        raise ValueError("canonical ingestion sources are not in canonical order")

    expected_partitions = {
        *(_DEVELOPMENT_PARTITIONS | _EVALUATION_PARTITIONS),
        *(f"{state.lower()}_locked_metadata" for state in _STATE_PARTITIONS),
    }
    artifact_records = payload["artifacts"]
    if not isinstance(artifact_records, list) or len(artifact_records) != len(
        expected_partitions
    ):
        raise ValueError("canonical ingestion artifact list is incomplete")
    artifacts: dict[str, IngestedPartition] = {}
    for record in artifact_records:
        if not isinstance(record, dict) or set(record) != {
            "kind",
            "partition",
            "filename",
            "sha256",
            "size",
        }:
            raise ValueError("canonical ingestion artifact entry is invalid")
        partition = _safe_label(record["partition"], "partition")
        if partition in artifacts or partition not in expected_partitions:
            raise ValueError("canonical ingestion artifact partition is invalid")
        kind = (
            "locked_metadata"
            if partition.endswith("_locked_metadata")
            else "partition"
        )
        if record["kind"] != kind:
            raise ValueError("canonical ingestion artifact kind is invalid")
        expected_filename = (
            f"{partition.removesuffix('_locked_metadata')}_locked_metadata.npz"
            if kind == "locked_metadata"
            else f"{partition}.npz"
        )
        if record["filename"] != expected_filename:
            raise ValueError("canonical ingestion artifact filename is invalid")
        size = _positive_integer(record["size"], "artifact size")
        digest = _required_sha256(record["sha256"], "artifact sha256")
        artifact_path = manifest.parent / expected_filename
        artifact = IngestedPartition(partition, artifact_path, digest, size)
        artifacts[partition] = artifact
        if verify_all_artifacts:
            _verify_artifact_binding(artifact_path, record)
    if set(artifacts) != expected_partitions:
        raise ValueError("canonical ingestion artifact set is incomplete")
    if [item["partition"] for item in artifact_records] != sorted(artifacts):
        raise ValueError("canonical ingestion artifacts are not in canonical order")

    receipts = payload["state_receipts"]
    if not isinstance(receipts, list) or len(receipts) != 4:
        raise ValueError("canonical state-receipt list is incomplete")
    receipt_states: set[str] = set()
    for receipt in receipts:
        if not isinstance(receipt, dict) or set(receipt) != {
            "state",
            "filename",
            "sha256",
        }:
            raise ValueError("canonical state-receipt entry is invalid")
        state = _state_label(receipt["state"])
        if state in receipt_states:
            raise ValueError("canonical state receipts have duplicate states")
        receipt_states.add(state)
        expected_filename = f"{state.lower()}_ingestion_receipt.json"
        if receipt["filename"] != expected_filename:
            raise ValueError("canonical state-receipt filename is invalid")
        expected_hash = _required_sha256(receipt["sha256"], "receipt sha256")
        receipt_path = _regular_file(
            manifest.parent / expected_filename,
            _MANIFEST_MAX_BYTES,
            "state-ingestion receipt",
        )
        actual_hash = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        if not hmac.compare_digest(actual_hash, expected_hash):
            raise ValueError("state-ingestion receipt SHA-256 differs from canonical")
    if receipt_states != set(_STATE_PARTITIONS):
        raise ValueError("canonical state receipts are incomplete")
    if [receipt["state"] for receipt in receipts] != sorted(receipt_states):
        raise ValueError("canonical state receipts are not in canonical order")

    binding_payload = {
        "protocol_sha256": payload["protocol_sha256"],
        "category_dictionary_sha256": payload["category_dictionary_sha256"],
        "category_dictionary_source": dictionary_source,
        "category_codes_sha256": payload["category_codes_sha256"],
        "split_test_vectors": split_vectors,
        "sources": sources,
        "artifacts": artifact_records,
    }
    calculated_artifact_set_hash = hashlib.sha256(
        _canonical_json_bytes(binding_payload)
    ).hexdigest()
    artifact_set_hash = _required_sha256(
        payload["artifact_set_sha256"], "artifact_set_sha256"
    )
    if not hmac.compare_digest(calculated_artifact_set_hash, artifact_set_hash):
        raise ValueError("canonical artifact-set digest is invalid")
    records = _verified_ledger_records(ledger.path)
    _require_ledger_event(
        records,
        requested_split="category_dictionary_source",
        operation="download_dictionary_twice_and_verify",
        artifact_sha256=str(dictionary_source["sha256"]),
    )
    _require_ledger_event(
        records,
        requested_split="split_algorithm_test_vectors",
        operation="seal_split_algorithm_test_vectors",
        artifact_sha256=vector_hash,
    )
    _require_ledger_event(
        records,
        requested_split="canonical_ingestion_manifest",
        operation="seal_canonical_ingestion_manifest",
        artifact_sha256=manifest_hash,
    )
    return payload, manifest_hash, artifact_set_hash, artifacts


def _validate_state_ingestion_receipt(
    protocol: FrozenACSProtocol,
    payload: Any,
    receipt_path: Path,
    receipt_sha256: str,
    ledger_records: Sequence[Mapping[str, Any]],
) -> str:
    expected_keys = {
        "schema_version",
        "kind",
        "state",
        "protocol_sha256",
        "source",
        "category_dictionary_sha256",
        "category_dictionary_source",
        "category_codes_sha256",
        "artifacts",
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise ValueError("state-ingestion receipt has unexpected fields")
    if (
        payload["schema_version"] != _STATE_INGESTION_MANIFEST_SCHEMA_VERSION
        or payload["kind"] != "exactkan_acs_state_ingestion_receipt"
    ):
        raise ValueError("state-ingestion receipt schema is invalid")
    state = _state_label(payload["state"])
    if receipt_path.name != f"{state.lower()}_ingestion_receipt.json":
        raise ValueError("state-ingestion receipt filename is invalid")
    if payload["protocol_sha256"] != protocol.sha256:
        raise ProtocolSealError("state-ingestion receipt belongs to another protocol")
    dictionary_hash = _required_sha256(
        payload["category_dictionary_sha256"], "category_dictionary_sha256"
    )
    dictionary_source = payload["category_dictionary_source"]
    if not isinstance(dictionary_source, dict) or set(dictionary_source) != {
        "filename",
        "sha256",
        "size",
        "registered_url_sha256",
        "last_modified",
    }:
        raise ValueError("state dictionary source binding is invalid")
    if (
        dictionary_source["filename"] != "PUMS_Data_Dictionary_2018.csv"
        or dictionary_source["sha256"] != dictionary_hash
    ):
        raise ValueError("state dictionary source hash is inconsistent")
    _positive_integer(dictionary_source["size"], "dictionary size")
    dictionary_descriptor = protocol._payload["official_sources"]["census"][
        "data_dictionary"
    ]
    if dictionary_source["registered_url_sha256"] != hashlib.sha256(
        str(dictionary_descriptor["url"]).encode("utf-8")
    ).hexdigest():
        raise ValueError("state dictionary source URL binding is invalid")
    _require_ledger_event(
        ledger_records,
        requested_split="category_dictionary_source",
        operation="download_dictionary_twice_and_verify",
        artifact_sha256=dictionary_hash,
    )
    _required_sha256(payload["category_codes_sha256"], "category_codes_sha256")
    source = payload["source"]
    if not isinstance(source, dict) or set(source) != {
        "archive_sha256",
        "archive_size",
        "registered_url_sha256",
        "registered_member",
    }:
        raise ValueError("state-ingestion source binding is invalid")
    source_hash = _required_sha256(source["archive_sha256"], "archive_sha256")
    _positive_integer(source["archive_size"], "archive_size")
    descriptor = protocol.archive(state)
    expected_url_hash = hashlib.sha256(
        str(descriptor["url"]).encode("utf-8")
    ).hexdigest()
    if source["registered_url_sha256"] != expected_url_hash:
        raise ValueError("state-ingestion source URL binding is invalid")
    if source["registered_member"] != descriptor["member"]:
        raise ValueError("state-ingestion source member binding is invalid")
    registered_source_hash = descriptor.get("sha256")
    if _valid_sha256(registered_source_hash) and source_hash != registered_source_hash:
        raise ValueError("state-ingestion source hash differs from the protocol")

    artifacts = payload["artifacts"]
    expected_partitions = {
        *_STATE_PARTITIONS[state],
        f"{state.lower()}_locked_metadata",
    }
    if not isinstance(artifacts, list) or len(artifacts) != len(expected_partitions):
        raise ValueError("state-ingestion artifact list is incomplete")
    observed: set[str] = set()
    for raw in artifacts:
        if not isinstance(raw, dict) or set(raw) != {
            "kind",
            "partition",
            "filename",
            "sha256",
            "size",
        }:
            raise ValueError("state-ingestion artifact entry is invalid")
        partition = _safe_label(raw["partition"], "partition")
        if partition in observed or partition not in expected_partitions:
            raise ValueError("state-ingestion artifact partition is invalid")
        observed.add(partition)
        expected_kind = (
            "locked_metadata"
            if partition.endswith("_locked_metadata")
            else "partition"
        )
        if raw["kind"] != expected_kind:
            raise ValueError("state-ingestion artifact kind is invalid")
        expected_filename = (
            f"{state.lower()}_locked_metadata.npz"
            if expected_kind == "locked_metadata"
            else f"{partition}.npz"
        )
        if raw["filename"] != expected_filename:
            raise ValueError("state-ingestion artifact filename is invalid")
        _required_sha256(raw["sha256"], "artifact sha256")
        _positive_integer(raw["size"], "artifact size")
        operation = (
            "write_locked_aggregate_metadata"
            if expected_kind == "locked_metadata"
            else "write_private_identifier_free_npz"
        )
        _require_ledger_event(
            ledger_records,
            requested_split=partition,
            operation=operation,
            artifact_sha256=str(raw["sha256"]),
        )
    if observed != expected_partitions:
        raise ValueError("state-ingestion artifact set is incomplete")
    _require_ledger_event(
        ledger_records,
        requested_split=f"{state}_source",
        operation="download_twice_and_verify",
        artifact_sha256=source_hash,
    )
    _require_ledger_event(
        ledger_records,
        requested_split=f"{state.lower()}_ingestion_receipt",
        operation="seal_state_ingestion_receipt",
        artifact_sha256=receipt_sha256,
    )
    if dictionary_hash != payload["category_dictionary_sha256"]:
        raise AssertionError("validated above")
    return state


def _verify_artifact_binding(path: Path, record: Mapping[str, Any]) -> None:
    expected_size = _positive_integer(record.get("size"), "artifact size")
    expected_hash = _required_sha256(record.get("sha256"), "artifact sha256")
    source = _regular_file(path, _DEFAULT_NPZ_MAX_BYTES, "ingestion artifact")
    if source.stat().st_size != expected_size:
        raise ValueError("ingestion artifact size differs from its manifest")
    actual_hash = _sha256_file(source, maximum_bytes=_DEFAULT_NPZ_MAX_BYTES)
    if not hmac.compare_digest(actual_hash, expected_hash):
        raise ValueError("ingestion artifact SHA-256 differs from its manifest")


def _require_ledger_event(
    records: Sequence[Mapping[str, Any]],
    *,
    requested_split: str,
    operation: str,
    artifact_sha256: str,
) -> None:
    matches = [
        record
        for record in records
        if record.get("requested_split") == requested_split
        and record.get("operation") == operation
        and record.get("outcome") == "success"
        and record.get("artifact_sha256") == artifact_sha256
    ]
    if not matches:
        raise LedgerIntegrityError(
            f"required chained access event {operation!r} is absent"
        )


def _verified_ledger_records(path: PathLike) -> tuple[dict[str, Any], ...]:
    ledger = _regular_file(path, _LEDGER_MAX_BYTES, "access ledger")
    records: list[dict[str, Any]] = []
    with ledger.open("rb") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        try:
            _verify_ledger_handle(handle)
            handle.seek(0)
            for raw in handle:
                payload = _load_json_bytes(raw.rstrip(b"\n"), "ledger entry")
                if not isinstance(payload, dict):
                    raise LedgerIntegrityError(
                        "access ledger entry is not an object"
                    )
                records.append(payload)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return tuple(records)


def _validate_protocol_contract(protocol: Mapping[str, Any]) -> None:
    try:
        data = protocol["data_contract"]
        split = protocol["split"]
        census_sources = protocol["official_sources"]["census"]
        sources = census_sources["archives"]
        dictionary_source = census_sources["data_dictionary"]
        seeds = protocol["model_training"]["training_seeds"]
        evaluation_lock = protocol["evaluation_lock"]
    except (KeyError, TypeError) as error:
        raise ProtocolSealError("frozen protocol lacks required ACS sections") from error
    if (
        not isinstance(data, Mapping)
        or not isinstance(split, Mapping)
        or not isinstance(evaluation_lock, Mapping)
    ):
        raise ProtocolSealError("ACS data and split contracts must be objects")
    from .acs_preunlock_seal import (
        required_initial_seal_publication_policy,
        required_preunlock_seal_policy,
    )

    if (
        evaluation_lock.get("preunlock_public_seal")
        != required_preunlock_seal_policy()
    ):
        raise ProtocolSealError(
            "frozen protocol must require the exact public pre-unlock seal policy"
        )
    state = protocol.get("protocol_state")
    if not isinstance(state, Mapping) or (
        state.get("initial_publication_verification")
        != required_initial_seal_publication_policy()
    ):
        raise ProtocolSealError(
            "frozen protocol must require initial Zenodo publication evidence"
        )
    required = data.get("required_columns")
    features = data.get("features_in_order")
    if not isinstance(required, list) or not isinstance(features, list):
        raise ProtocolSealError("ACS required columns and features must be lists")
    required_strings = [str(value) for value in required]
    feature_strings = [str(value) for value in features]
    if len(required_strings) != len(set(required_strings)):
        raise ProtocolSealError("ACS required columns must be unique")
    if len(feature_strings) != len(set(feature_strings)) or len(feature_strings) != 10:
        raise ProtocolSealError("ACSIncome must register ten unique features")
    mandatory = {
        "ST",
        "SERIALNO",
        "SPORDER",
        "PINCP",
        "PWGTP",
        *feature_strings,
    }
    if not mandatory.issubset(required_strings):
        raise ProtocolSealError("ACS required-column contract is incomplete")
    opaque_tokens = data.get("opaque_tokens")
    token_formulas = (
        "person_token=SHA-256(UTF-8 'ACSIncome-person-token-v1|' + person_key)",
        "household_token=SHA-256(UTF-8 'ACSIncome-household-token-v1|' + household_key)",
    )
    if not isinstance(opaque_tokens, str) or any(
        formula not in opaque_tokens for formula in token_formulas
    ):
        raise ProtocolSealError("ACS opaque-token contract is missing or modified")
    if not isinstance(sources, Mapping) or set(sources) != {"CA", "TX", "IN", "NY"}:
        raise ProtocolSealError("ACS archives must be exactly CA, TX, IN, and NY")
    if not isinstance(dictionary_source, Mapping):
        raise ProtocolSealError("ACS dictionary source must be registered")
    dictionary_url = _nonempty_string(
        dictionary_source.get("url"), "dictionary URL"
    )
    parsed_dictionary_url = urllib.parse.urlsplit(dictionary_url)
    if (
        parsed_dictionary_url.scheme != "https"
        or parsed_dictionary_url.hostname != "www2.census.gov"
        or parsed_dictionary_url.username is not None
        or parsed_dictionary_url.password is not None
        or parsed_dictionary_url.path
        != "/programs-surveys/acs/tech_docs/pums/data_dict/"
        "PUMS_Data_Dictionary_2018.csv"
        or parsed_dictionary_url.query
        or parsed_dictionary_url.fragment
    ):
        raise ProtocolSealError("ACS dictionary URL is not the exact official source")
    for state, raw in sources.items():
        if not isinstance(raw, Mapping):
            raise ProtocolSealError(f"archive descriptor for {state} is invalid")
        archive_url = _nonempty_string(raw.get("url"), f"{state} archive URL")
        parsed_archive_url = urllib.parse.urlsplit(archive_url)
        expected_filename = f"csv_p{state.lower()}.zip"
        if state == "IN":
            expected_filename = "csv_pin.zip"
        expected_path = (
            "/programs-surveys/acs/data/pums/2018/1-Year/"
            + expected_filename
        )
        if (
            parsed_archive_url.scheme != "https"
            or parsed_archive_url.hostname != "www2.census.gov"
            or parsed_archive_url.username is not None
            or parsed_archive_url.password is not None
            or parsed_archive_url.path != expected_path
            or parsed_archive_url.query
            or parsed_archive_url.fragment
        ):
            raise ProtocolSealError(
                f"{state} archive URL is not the exact official Census source"
            )
        _safe_zip_member_name(
            _nonempty_string(raw.get("member"), f"{state} archive member")
        )
    if (
        not isinstance(seeds, list)
        or len(seeds) != 30
        or len({_nonnegative_integer(seed, "training seed") for seed in seeds}) != 30
    ):
        raise ProtocolSealError("exactly 30 unique training seeds are required")


def _validate_split_test_vectors(
    protocol: FrozenACSProtocol,
    raw: bytes,
) -> None:
    payload = _load_json_bytes(raw, "split-algorithm test vectors")
    if not isinstance(payload, dict) or set(payload) != {
        "schema_version",
        "artifact",
        "synthetic_only",
        "algorithm",
        "vectors",
    }:
        raise ValueError("split-algorithm test-vector schema is invalid")
    if (
        payload["schema_version"] != "1.0"
        or payload["artifact"] != "ACSIncome household split test vectors"
        or payload["synthetic_only"] is not True
    ):
        raise ValueError("split-algorithm test-vector metadata is invalid")
    algorithm = payload["algorithm"]
    if not isinstance(algorithm, dict) or algorithm != {
        "payload": "UTF-8('ACSIncome-v1|2018|1-Year|CA|' + household_key)",
        "digest": "SHA-256",
        "integer": "unsigned big-endian integer encoded by digest bytes 0..7",
        "bucket": "integer modulo 10000",
        "partitions": {
            "train": "0..6999",
            "validation": "7000..8499",
            "test": "8500..9999",
        },
    }:
        raise ValueError("split-algorithm declaration is invalid")
    vectors = payload["vectors"]
    boundary_buckets = {0, 6_999, 7_000, 8_499, 8_500, 9_999}
    if not isinstance(vectors, list) or len(vectors) != len(boundary_buckets):
        raise ValueError("split-algorithm boundary-vector set is incomplete")
    observed_buckets: set[int] = set()
    observed_keys: set[str] = set()
    for vector in vectors:
        if not isinstance(vector, dict) or set(vector) != {
            "household_key",
            "sha256",
            "first_eight_bytes_hex",
            "bucket",
            "split",
        }:
            raise ValueError("split-algorithm vector entry is invalid")
        key = _nonempty_string(vector["household_key"], "synthetic household key")
        if not key.startswith("06:SYNTHETIC-") or key in observed_keys:
            raise ValueError("split-algorithm vectors must use unique synthetic keys")
        observed_keys.add(key)
        digest = hashlib.sha256(
            ("ACSIncome-v1|2018|1-Year|CA|" + key).encode("utf-8")
        ).digest()
        digest_hex = digest.hex()
        bucket = ca_household_bucket(protocol, key)
        split = ca_household_split(protocol, key)
        if (
            vector["sha256"] != digest_hex
            or vector["first_eight_bytes_hex"] != digest[:8].hex()
            or vector["bucket"] != bucket
            or vector["split"] != split
        ):
            raise ValueError("split-algorithm vector does not reproduce exactly")
        observed_buckets.add(bucket)
    if observed_buckets != boundary_buckets:
        raise ValueError("split-algorithm boundary buckets are incomplete")


def _stream_one_download(
    url: str,
    descriptor: int,
    opener: Opener,
    *,
    chunk_size: int,
    maximum_bytes: int,
    expected_length: Optional[int],
    expected_modified: Optional[str],
) -> tuple[str, int, Optional[str]]:
    response = opener(url)
    manager: Any
    if hasattr(response, "__enter__") and hasattr(response, "__exit__"):
        manager = response
    else:
        manager = contextlib.closing(response)
    digest = hashlib.sha256()
    length = 0
    with os.fdopen(descriptor, "wb", closefd=True) as destination:
        with manager as source:
            status = getattr(source, "status", None)
            if status is None or int(status) != 200:
                raise SourceVerificationError(
                    f"source did not affirmatively return HTTP 200: {status}"
                )
            geturl = getattr(source, "geturl", None)
            if not callable(geturl) or geturl() != url:
                raise SourceVerificationError(
                    "source redirected away from the exact registered URL"
                )
            headers = getattr(source, "headers", {})
            observed_length_text = _header_value(headers, "Content-Length")
            observed_modified = _header_value(headers, "Last-Modified")
            if expected_length is not None:
                if observed_length_text is None:
                    raise SourceVerificationError("fixed Content-Length header is missing")
                try:
                    observed_length = int(observed_length_text)
                except (TypeError, ValueError) as error:
                    raise SourceVerificationError("Content-Length is not an integer") from error
                if observed_length != expected_length:
                    raise SourceVerificationError(
                        "Content-Length differs from the frozen protocol"
                    )
            if expected_modified is not None and observed_modified != expected_modified:
                raise SourceVerificationError(
                    "Last-Modified differs from the frozen protocol"
                )
            while True:
                block = source.read(chunk_size)
                if not block:
                    break
                if not isinstance(block, (bytes, bytearray, memoryview)):
                    raise SourceVerificationError("source stream returned non-byte data")
                raw = bytes(block)
                length += len(raw)
                if length > maximum_bytes:
                    raise SourceVerificationError("source exceeds the archive size limit")
                digest.update(raw)
                destination.write(raw)
            destination.flush()
            os.fsync(destination.fileno())
    if expected_length is not None and length != expected_length:
        raise SourceVerificationError(
            "streamed byte count differs from the frozen Content-Length"
        )
    return digest.hexdigest(), length, observed_modified


def _network_opener(url: str) -> Any:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "exact-kan-confirmatory-access/1.0"},
        method="GET",
    )
    return urllib.request.urlopen(request, timeout=120)


def _validate_zip_archive(
    path: Path,
    expected_member: str,
    *,
    maximum_member_bytes: int,
    maximum_members: int = 64,
    maximum_expansion_ratio: float = 1_000.0,
) -> zipfile.ZipInfo:
    member_limit = _positive_integer(maximum_member_bytes, "maximum_member_bytes")
    with zipfile.ZipFile(path, mode="r") as zipped:
        infos = zipped.infolist()
        if not infos or len(infos) > maximum_members:
            raise SourceVerificationError("ZIP member count is outside safe limits")
        names: set[str] = set()
        selected: Optional[zipfile.ZipInfo] = None
        total_size = 0
        for info in infos:
            safe_name = _safe_zip_member_name(info.filename, allow_directory=True)
            if safe_name in names:
                raise SourceVerificationError("ZIP contains duplicate member names")
            names.add(safe_name)
            mode = info.external_attr >> 16
            if mode and stat.S_ISLNK(mode):
                raise SourceVerificationError("ZIP symbolic links are forbidden")
            if info.flag_bits & 0x1:
                raise SourceVerificationError("encrypted ZIP members are forbidden")
            if info.file_size < 0 or info.compress_size < 0:
                raise SourceVerificationError("ZIP member size is invalid")
            total_size += info.file_size
            if total_size > member_limit:
                raise SourceVerificationError("ZIP expands beyond the size limit")
            if info.file_size and info.compress_size == 0:
                raise SourceVerificationError("ZIP expansion ratio is unbounded")
            if info.compress_size and info.file_size / info.compress_size > maximum_expansion_ratio:
                raise SourceVerificationError("ZIP expansion ratio exceeds the limit")
            if info.filename == expected_member:
                selected = info
        if selected is None or selected.is_dir():
            raise SourceVerificationError("exact registered ZIP member is absent")
        if selected.file_size > member_limit:
            raise SourceVerificationError("registered ZIP member exceeds the size limit")
        return selected


def _ingest_frame_chunk(
    protocol: FrozenACSProtocol,
    state: str,
    frame: Any,
    features: Sequence[str],
    seen_people: set[bytes],
    valid_category_codes: Mapping[str, np.ndarray],
) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray]:
    expected_fips = int(protocol.archive(state)["state_fips"])
    state_values = _numeric_series(frame, "ST")
    person_orders = _numeric_series(frame, "SPORDER")
    if (
        np.any(~np.isfinite(state_values))
        or np.any(state_values != np.floor(state_values))
        or np.any(state_values != expected_fips)
    ):
        raise ValueError("source contains an invalid or unexpected state code")
    if (
        np.any(~np.isfinite(person_orders))
        or np.any(person_orders != np.floor(person_orders))
        or np.any(person_orders <= 0)
    ):
        raise ValueError("source contains an invalid person-order identifier")
    serials = frame["SERIALNO"].astype("string")
    stripped = serials.str.strip()
    invalid_serial = serials.isna().to_numpy() | (stripped == "").to_numpy()
    if np.any(invalid_serial):
        raise ValueError("source contains a missing household identifier")

    age = _numeric_series(frame, "AGEP")
    income = _numeric_series(frame, "PINCP")
    hours = _numeric_series(frame, "WKHP")
    weights = _numeric_series(frame, "PWGTP")
    remaining = np.ones(len(frame), dtype=bool)
    exclusion_counts = np.zeros(4, dtype=np.int64)
    for index, failed in enumerate(
        (
            ~np.isfinite(age) | (age <= 16.0),
            ~np.isfinite(income) | (income <= 100.0),
            ~np.isfinite(hours) | (hours <= 0.0),
            ~np.isfinite(weights) | (weights < 1.0),
        )
    ):
        attributed = remaining & failed
        exclusion_counts[index] = np.count_nonzero(attributed)
        remaining &= ~failed
    eligible = remaining
    inputs = np.column_stack([_numeric_series(frame, name) for name in features])
    if np.any(np.isinf(inputs)):
        raise ValueError("source model features contain infinite values")
    categorical = set(protocol._payload["data_contract"]["categorical_features"])
    for index, name in enumerate(features):
        if name in categorical:
            finite = np.isfinite(inputs[:, index])
            if np.any(inputs[finite, index] != np.floor(inputs[finite, index])):
                raise ValueError("source categorical features must be integer-valued")
            observed = inputs[finite, index].astype(np.int64, copy=False)
            if np.any(~np.isin(observed, valid_category_codes[name])):
                raise ValueError(
                    "source categorical feature contains a code outside the "
                    "sealed official dictionary"
                )
    for name, allowed in (("SEX", (1, 2)), ("RAC1P", tuple(range(1, 10)))):
        index = features.index(name)
        values = inputs[:, index]
        invalid = eligible & (
            ~np.isfinite(values) | ~np.isin(values, np.asarray(allowed))
        )
        if np.any(invalid):
            raise ProtocolSealError(
                "eligible protected attributes must be complete and within "
                "the frozen SEX/RAC1P domains"
            )

    by_partition: dict[str, dict[str, list[Any]]] = {}
    for row in range(len(frame)):
        household_key = f"{expected_fips:02d}:{str(stripped.iloc[row])}"
        person_key = f"{household_key}:{int(person_orders[row]):03d}"
        person_token = hashlib.sha256(
            ("ACSIncome-person-token-v1|" + person_key).encode("utf-8")
        ).digest()
        if person_token in seen_people:
            raise ValueError("source contains a duplicate person identifier")
        seen_people.add(person_token)
        if not eligible[row]:
            continue
        household_token = hashlib.sha256(
            ("ACSIncome-household-token-v1|" + household_key).encode("utf-8")
        ).digest()
        if state == "CA":
            partition = "ca_" + ca_household_split(protocol, household_key)
        else:
            partition = f"{state.lower()}_ood"
        target = by_partition.setdefault(
            partition,
            {
                "inputs": [],
                "targets": [],
                "weights": [],
                "person_tokens": [],
                "household_tokens": [],
            },
        )
        target["inputs"].append(inputs[row])
        target["targets"].append(1 if income[row] > 50_000.0 else 0)
        target["weights"].append(weights[row])
        target["person_tokens"].append(
            np.frombuffer(person_token, dtype=np.uint8).copy()
        )
        target["household_tokens"].append(
            np.frombuffer(household_token, dtype=np.uint8).copy()
        )

    result: dict[str, dict[str, np.ndarray]] = {}
    for partition, values in by_partition.items():
        result[partition] = {
            "inputs": np.asarray(values["inputs"], dtype=np.float64),
            "targets": np.asarray(values["targets"], dtype=np.uint8),
            "weights": np.asarray(values["weights"], dtype=np.float64),
            "person_tokens": np.asarray(values["person_tokens"], dtype=np.uint8),
            "household_tokens": np.asarray(
                values["household_tokens"], dtype=np.uint8
            ),
        }
    return result, exclusion_counts


def _combine_partition_arrays(
    accumulator: Mapping[str, Sequence[np.ndarray]],
    feature_count: int,
) -> dict[str, np.ndarray]:
    def combine(name: str, empty: np.ndarray) -> np.ndarray:
        pieces = accumulator[name]
        return np.concatenate(pieces, axis=0) if pieces else empty

    arrays = {
        "inputs": combine(
            "inputs", np.empty((0, feature_count), dtype=np.float64)
        ),
        "targets": combine("targets", np.empty((0,), dtype=np.uint8)),
        "weights": combine("weights", np.empty((0,), dtype=np.float64)),
        "person_tokens": combine(
            "person_tokens", np.empty((0, 32), dtype=np.uint8)
        ),
        "household_tokens": combine(
            "household_tokens", np.empty((0, 32), dtype=np.uint8)
        ),
    }
    rows = arrays["inputs"].shape[0]
    if arrays["inputs"].shape != (rows, feature_count):
        raise ValueError("ingested feature matrix has the wrong shape")
    for name in ("targets", "weights"):
        if arrays[name].shape != (rows,):
            raise ValueError("ingested partition arrays have inconsistent rows")
    for name in ("person_tokens", "household_tokens"):
        if arrays[name].shape != (rows, 32):
            raise ValueError("ingested identifier tokens have inconsistent rows")
    if np.any(~np.isfinite(arrays["weights"])) or np.any(arrays["weights"] < 1.0):
        raise ValueError("ingested survey weights are invalid")
    return arrays


def _write_npz(
    path: Path,
    *,
    partition: str,
    feature_names: Sequence[str],
    arrays: Mapping[str, np.ndarray],
) -> None:
    np.savez_compressed(
        str(path),
        schema_version=np.asarray(_NPZ_SCHEMA_VERSION),
        partition=np.asarray(partition),
        feature_names=np.asarray(tuple(feature_names), dtype="U32"),
        inputs_raw=np.asarray(arrays["inputs"], dtype=np.float64),
        targets=np.asarray(arrays["targets"], dtype=np.uint8),
        sample_weights=np.asarray(arrays["weights"], dtype=np.float64),
        person_tokens=np.asarray(arrays["person_tokens"], dtype=np.uint8),
        household_tokens=np.asarray(arrays["household_tokens"], dtype=np.uint8),
    )
    os.chmod(path, 0o600)
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _atomic_json_write(payload: Mapping[str, Any], destination: Path) -> None:
    encoded = _canonical_json_bytes(dict(payload)) + b"\n"
    if len(encoded) > _MANIFEST_MAX_BYTES:
        raise ValueError("JSON manifest exceeds its size limit")
    temporary = _temporary_path(destination.parent, f".{destination.name}-", ".tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        if destination.exists():
            raise FileExistsError("refusing to overwrite an existing JSON manifest")
        os.replace(temporary, destination)
        os.chmod(destination, 0o600)
        _fsync_directory(destination.parent)
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink()


def _atomic_bytes_write(payload: bytes, destination: Path) -> None:
    if len(payload) > _MANIFEST_MAX_BYTES:
        raise ValueError("sealed byte artifact exceeds its size limit")
    temporary = _temporary_path(destination.parent, f".{destination.name}-", ".tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if destination.exists():
            raise FileExistsError("refusing to overwrite a sealed byte artifact")
        os.replace(temporary, destination)
        os.chmod(destination, 0o600)
        _fsync_directory(destination.parent)
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink()


def _write_locked_metadata_npz(
    path: Path,
    *,
    source_row_count: int,
    exclusion_counts: np.ndarray,
    category_dictionary_sha256: str,
    category_codes_sha256: str,
) -> None:
    if source_row_count < 0 or exclusion_counts.shape != (4,):
        raise ValueError("locked ingestion counts are invalid")
    if np.any(exclusion_counts < 0) or int(np.sum(exclusion_counts)) > source_row_count:
        raise ValueError("locked ingestion counts are internally inconsistent")
    np.savez_compressed(
        str(path),
        schema_version=np.asarray(_NPZ_SCHEMA_VERSION),
        source_row_count=np.asarray(source_row_count, dtype=np.int64),
        exclusion_reasons=np.asarray(
            ("AGEP", "PINCP", "WKHP", "PWGTP"), dtype="U5"
        ),
        exclusion_counts=np.asarray(exclusion_counts, dtype=np.int64),
        category_dictionary_sha256=np.asarray(category_dictionary_sha256),
        category_codes_sha256=np.asarray(category_codes_sha256),
    )
    os.chmod(path, 0o600)
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _load_npz_bundle(
    path: PathLike,
    *,
    maximum_rows: int,
    maximum_file_bytes: int,
) -> ACSArrayBundle:
    row_limit = _positive_integer(maximum_rows, "maximum_rows")
    file_limit = _positive_integer(maximum_file_bytes, "maximum_file_bytes")
    source = _regular_file(path, file_limit, "private ACS NPZ")
    _validate_npz_zip(source, file_limit)
    required = {
        "schema_version",
        "partition",
        "feature_names",
        "inputs_raw",
        "targets",
        "sample_weights",
        "person_tokens",
        "household_tokens",
    }
    with np.load(source, allow_pickle=False) as stored:
        if set(stored.files) != required:
            raise ValueError("private ACS NPZ has unexpected or missing arrays")
        arrays = {name: np.array(stored[name], copy=True) for name in stored.files}
    if any(array.dtype.hasobject for array in arrays.values()):
        raise ValueError("object arrays are forbidden in private ACS NPZ files")
    if arrays["schema_version"].shape != () or str(arrays["schema_version"]) != _NPZ_SCHEMA_VERSION:
        raise ValueError("unsupported private ACS NPZ schema")
    if arrays["partition"].shape != ():
        raise ValueError("private ACS partition marker must be scalar")
    partition = str(arrays["partition"])
    if partition not in _DEVELOPMENT_PARTITIONS | _EVALUATION_PARTITIONS:
        raise ValueError("private ACS NPZ partition marker is invalid")
    inputs = arrays["inputs_raw"]
    if inputs.ndim != 2 or inputs.shape[1] != 10 or inputs.shape[0] > row_limit:
        raise ValueError("private ACS input array exceeds shape limits")
    rows = inputs.shape[0]
    for name in ("targets", "sample_weights"):
        if arrays[name].shape != (rows,):
            raise ValueError("private ACS arrays have inconsistent row counts")
    for name in ("person_tokens", "household_tokens"):
        if arrays[name].shape != (rows, 32) or arrays[name].dtype != np.uint8:
            raise ValueError("private ACS identifier tokens must be uint8 (n, 32)")
    names = arrays["feature_names"]
    if names.shape != (10,) or names.dtype.kind not in {"U", "S"}:
        raise ValueError("private ACS feature names are invalid")
    if inputs.dtype != np.float64 or arrays["sample_weights"].dtype != np.float64:
        raise ValueError("private ACS numeric arrays have unexpected dtypes")
    if arrays["targets"].dtype != np.uint8 or np.any(arrays["targets"] > 1):
        raise ValueError("private ACS targets must be binary uint8 values")
    if np.any(~np.isfinite(arrays["sample_weights"])) or np.any(
        arrays["sample_weights"] < 1.0
    ):
        raise ValueError("private ACS sample weights are invalid")
    return ACSArrayBundle(
        partition=partition,
        inputs_raw=inputs,
        targets=arrays["targets"],
        sample_weights=arrays["sample_weights"],
        person_tokens=arrays["person_tokens"],
        household_tokens=arrays["household_tokens"],
        feature_names=tuple(str(value) for value in names.tolist()),
    )


def _validate_npz_zip(path: Path, maximum_file_bytes: int) -> None:
    with zipfile.ZipFile(path, mode="r") as zipped:
        infos = zipped.infolist()
        if not infos or len(infos) > 32:
            raise ValueError("private ACS NPZ member count is outside safe limits")
        total = 0
        for info in infos:
            _safe_zip_member_name(info.filename)
            total += info.file_size
            if total > maximum_file_bytes:
                raise ValueError("private ACS NPZ expands beyond the size limit")
            if info.file_size and info.compress_size == 0:
                raise ValueError("private ACS NPZ has an unbounded expansion ratio")
            if info.compress_size and info.file_size / info.compress_size > 1_000.0:
                raise ValueError("private ACS NPZ expansion ratio exceeds the limit")


def _validate_model_manifest_seed(
    payload: Any,
    expected_seed: int,
    expected_checkpoint_hash: str,
) -> None:
    if not isinstance(payload, dict):
        raise ValueError("model manifest must be a JSON object")
    training = payload.get("training")
    if not isinstance(training, dict) or training.get("seed") != expected_seed:
        raise EvaluationLockedError("model manifest seed does not match its entry")
    checkpoint = payload.get("checkpoint")
    if not isinstance(checkpoint, dict) or checkpoint.get("sha256") != expected_checkpoint_hash:
        raise EvaluationLockedError(
            "model manifest checkpoint hash does not match its entry"
        )


def _valid_evaluation_token(
    token: Optional[EvaluationToken],
    protocol: FrozenACSProtocol,
    ingestion_manifest_sha256: str,
    artifact_set_sha256: str,
    ledger: "HashChainLedger",
) -> bool:
    if not isinstance(token, EvaluationToken):
        return False
    if (
        token._protocol_sha256 != protocol.sha256
        or token._ingestion_manifest_sha256 != ingestion_manifest_sha256
        or token._artifact_set_sha256 != artifact_set_sha256
    ):
        return False
    unlock_digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "protocol_sha256": protocol.sha256,
                "ingestion_manifest_sha256": ingestion_manifest_sha256,
                "artifact_set_sha256": artifact_set_sha256,
                "checkpoint_digest": token._checkpoint_digest,
                "preunlock_manifest_sha256": (
                    token._preunlock_manifest_sha256
                ),
                "public_evidence_sha256": token._public_evidence_sha256,
                "prerequisite_ledger_entries": (
                    token._prerequisite_ledger_entries
                ),
                "prerequisite_ledger_tail_sha256": (
                    token._prerequisite_ledger_tail_sha256
                ),
            }
        )
    ).hexdigest()
    expected = hmac.new(
        _TOKEN_SECRET,
        unlock_digest.encode("ascii"),
        hashlib.sha256,
    ).digest()
    if not hmac.compare_digest(expected, token._signature):
        return False
    try:
        records = _verified_ledger_records(ledger.path)
    except (LedgerIntegrityError, OSError, ValueError):
        return False
    entries = token._prerequisite_ledger_entries
    if not isinstance(entries, int) or isinstance(entries, bool) or entries < 0:
        return False
    if len(records) < entries:
        return False
    signed_head = (
        _ZERO_SHA256 if entries == 0 else records[entries - 1].get("entry_sha256")
    )
    if not hmac.compare_digest(
        str(signed_head), token._prerequisite_ledger_tail_sha256
    ):
        return False
    return any(
        record.get("sequence", -1) > entries
        and record.get("phase") == "test_unlock"
        and record.get("requested_split") == "all_evaluation"
        and record.get("operation") == "verify_30_checkpoints_and_mint_token"
        and record.get("outcome") == "success"
        and record.get("artifact_sha256") == unlock_digest
        for record in records
    )


def _verify_ledger_handle(handle: BinaryIO) -> LedgerState:
    handle.seek(0)
    previous = _ZERO_SHA256
    entries = 0
    consumed = 0
    while True:
        raw = handle.readline(_LEDGER_LINE_MAX_BYTES + 1)
        if not raw:
            break
        consumed += len(raw)
        if consumed > _LEDGER_MAX_BYTES:
            raise LedgerIntegrityError("access ledger exceeds its size limit")
        if len(raw) > _LEDGER_LINE_MAX_BYTES or not raw.endswith(b"\n"):
            raise LedgerIntegrityError("access ledger contains an invalid line")
        try:
            record = _load_json_bytes(raw[:-1], "ledger entry")
        except (ValueError, UnicodeDecodeError) as error:
            raise LedgerIntegrityError("access ledger contains invalid JSON") from error
        if not isinstance(record, dict):
            raise LedgerIntegrityError("access ledger entries must be objects")
        entry_hash = record.pop("entry_sha256", None)
        if not _valid_sha256(entry_hash):
            raise LedgerIntegrityError("access ledger entry hash is invalid")
        if record.get("schema_version") != _LEDGER_SCHEMA_VERSION:
            raise LedgerIntegrityError("access ledger schema is invalid")
        if record.get("sequence") != entries + 1:
            raise LedgerIntegrityError("access ledger sequence is broken")
        if record.get("previous_sha256") != previous:
            raise LedgerIntegrityError("access ledger predecessor chain is broken")
        calculated = hashlib.sha256(_canonical_json_bytes(record)).hexdigest()
        if not hmac.compare_digest(calculated, str(entry_hash)):
            raise LedgerIntegrityError("access ledger entry was modified")
        _reject_identifier_fields(record)
        previous = str(entry_hash)
        entries += 1
    return LedgerState(entries=entries, tail_sha256=previous)


def _load_json_bytes(raw: bytes, label: str) -> Any:
    def no_duplicates(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate key {key!r}")
            result[key] = value
        return result

    return json.loads(raw.decode("utf-8"), object_pairs_hook=no_duplicates)


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")


def _regular_file(path: PathLike, maximum_bytes: int, label: str) -> Path:
    result = Path(path)
    details = result.lstat()
    if stat.S_ISLNK(details.st_mode) or not stat.S_ISREG(details.st_mode):
        raise ValueError(f"{label} must be a regular, non-symlink file")
    if details.st_size > maximum_bytes:
        raise ValueError(f"{label} exceeds its size limit")
    return result


def _resolve_manifest_file(
    base: Path,
    raw_path: Any,
    maximum_bytes: int,
    label: str,
) -> Path:
    text = _nonempty_string(raw_path, f"{label} path")
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = base / candidate
    return _regular_file(candidate, maximum_bytes, label)


def _sha256_file(path: Path, *, maximum_bytes: int) -> str:
    source = _regular_file(path, maximum_bytes, "hashed artifact")
    digest = hashlib.sha256()
    total = 0
    with source.open("rb") as handle:
        while True:
            block = handle.read(1_048_576)
            if not block:
                break
            total += len(block)
            if total > maximum_bytes:
                raise ValueError("hashed artifact exceeds its size limit")
            digest.update(block)
    return digest.hexdigest()


def _validate_timestamp(value: str) -> None:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = dt.datetime.fromisoformat(normalized)
    except ValueError as error:
        raise ProtocolSealError("trusted timestamp is not ISO-8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() != dt.timedelta(0):
        raise ProtocolSealError("trusted timestamp must include UTC timezone")


def _state_label(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("state must be a string")
    normalized = value.upper()
    if normalized not in {"CA", "TX", "IN", "NY"}:
        raise ValueError("state must be CA, TX, IN, or NY")
    return normalized


def _safe_zip_member_name(name: str, *, allow_directory: bool = False) -> str:
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        raise SourceVerificationError("ZIP member name is unsafe")
    pure = PurePosixPath(name)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise SourceVerificationError("ZIP member path traversal is forbidden")
    if name.endswith("/") and not allow_directory:
        raise SourceVerificationError("ZIP member must be a file")
    return name


def _header_value(headers: Any, name: str) -> Optional[str]:
    if hasattr(headers, "get"):
        value = headers.get(name)
        if value is None:
            value = headers.get(name.lower())
        return None if value is None else str(value)
    return None


def _validated_category_codes(
    protocol: FrozenACSProtocol,
    supplied: Mapping[str, Sequence[int]],
) -> dict[str, np.ndarray]:
    if not isinstance(supplied, Mapping):
        raise TypeError("valid_category_codes must be a mapping")
    expected = tuple(
        str(value)
        for value in protocol._payload["data_contract"]["categorical_features"]
    )
    if set(supplied) != set(expected):
        raise ValueError(
            "valid_category_codes must contain every and only registered "
            "categorical feature"
        )
    result: dict[str, np.ndarray] = {}
    for name in expected:
        raw = supplied[name]
        if isinstance(raw, (str, bytes)):
            raise TypeError("categorical code collections cannot be strings")
        try:
            values = list(raw)
        except TypeError as error:
            raise TypeError("categorical code collections must be iterable") from error
        if not values or len(values) > 100_000:
            raise ValueError("categorical code collection size is invalid")
        normalized: list[int] = []
        for value in values:
            if isinstance(value, bool):
                raise TypeError("official categorical codes must be integers")
            try:
                converted = int(value)
            except (TypeError, ValueError) as error:
                raise TypeError("official categorical codes must be integers") from error
            if converted != value or abs(converted) > 2_147_483_647:
                raise ValueError("official categorical code is invalid")
            normalized.append(converted)
        if len(normalized) != len(set(normalized)):
            raise ValueError("official categorical codes must be unique")
        result[name] = np.asarray(sorted(normalized), dtype=np.int64)
    if result["SEX"].tolist() != [1, 2] or result["RAC1P"].tolist() != list(
        range(1, 10)
    ):
        raise ValueError(
            "official protected domains must be SEX={1,2} and RAC1P={1..9}"
        )
    return result


def _require_ledger_protocol(
    protocol: FrozenACSProtocol,
    ledger: "HashChainLedger",
) -> None:
    if not isinstance(ledger, HashChainLedger):
        raise TypeError("ledger must be a HashChainLedger")
    if ledger.code_commit != protocol.code_commit:
        raise ProtocolSealError(
            "access ledger code commit differs from the frozen protocol"
        )


def _numeric_series(frame: Any, name: str) -> np.ndarray:
    try:
        import pandas as pd  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError("pandas is required only for ACS CSV ingestion") from error
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)


def _temporary_path(directory: Path, prefix: str, suffix: str) -> Path:
    descriptor, raw = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=str(directory))
    os.close(descriptor)
    path = Path(raw)
    os.chmod(path, 0o600)
    return path


def _chmod_private_directory(path: Path) -> None:
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and _HEX_SHA256.fullmatch(value) is not None


def _required_sha256(value: Any, label: str) -> str:
    if not _valid_sha256(value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return str(value)


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value.strip()


def _safe_label(value: Any, label: str) -> str:
    text = _nonempty_string(value, label)
    if _SAFE_LABEL.fullmatch(text) is None:
        raise ValueError(f"{label} contains unsafe characters")
    return text


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{label} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{label} must be an integer") from error
    if result <= 0 or result != value:
        raise ValueError(f"{label} must be a positive integer")
    return result


def _optional_positive_integer(value: Any, label: str) -> Optional[int]:
    if value is None:
        return None
    return _positive_integer(value, label)


def _nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{label} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{label} must be an integer") from error
    if result < 0 or result != value:
        raise ValueError(f"{label} must be a non-negative integer")
    return result


def _reject_identifier_fields(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if str(key).lower() in _FORBIDDEN_IDENTIFIER_KEYS:
                raise ValueError("raw Census identifier fields are forbidden in the ledger")
            _reject_identifier_fields(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _reject_identifier_fields(nested)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )
