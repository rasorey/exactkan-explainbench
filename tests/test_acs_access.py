from __future__ import annotations

import csv
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pytest

import exact_kan.acs_access as access
import exact_kan.acs_income as acs_income
import exact_kan.acs_preunlock_seal as preunlock


_LAST_MODIFIED = "Thu, 31 Oct 2019 19:11:07 GMT"
_SPLIT_ALGORITHM = (
    "SHA-256 over UTF-8 bytes of 'ACSIncome-v1|2018|1-Year|CA|' + "
    "household_key; interpret the first 8 digest bytes as an unsigned "
    "big-endian integer and take modulo 10000."
)
_REQUIRED_COLUMNS = (
    "ST",
    "SERIALNO",
    "SPORDER",
    "AGEP",
    "COW",
    "SCHL",
    "MAR",
    "OCCP",
    "POBP",
    "RELP",
    "WKHP",
    "SEX",
    "RAC1P",
    "PINCP",
    "PWGTP",
)
_FEATURES = (
    "AGEP",
    "COW",
    "SCHL",
    "MAR",
    "OCCP",
    "POBP",
    "RELP",
    "WKHP",
    "SEX",
    "RAC1P",
)
_DEPENDENCY_LOCK_BYTES = b"synthetic-dependency==1.0 --hash=sha256:test\n"
_ENVIRONMENT_MANIFEST_BYTES = b'{"kind":"synthetic-environment","schema_version":"1.0"}\n'
_EXTERNAL_SEAL_VALUES = {
    "code_commit": "0123456789abcdef0123456789abcdef01234567",
    "code_tag": "acs-confirmatory-v1",
    "dependency_lock_sha256": hashlib.sha256(_DEPENDENCY_LOCK_BYTES).hexdigest(),
    "container_or_environment_sha256": hashlib.sha256(
        _ENVIRONMENT_MANIFEST_BYTES
    ).hexdigest(),
    "trusted_timestamp_utc": "2026-08-18T10:00:00Z",
    "timestamp_record_url_or_doi": "https://doi.org/10.5281/zenodo.1234567",
    "author_data_access_attestation": "No ACS row was accessed before seal.",
}
_VALID_CATEGORY_CODES = {
    "COW": tuple(range(1, 5)),
    "SCHL": tuple(range(16, 24)),
    "MAR": tuple(range(1, 6)),
    "OCCP": tuple(range(100, 220, 10)),
    "POBP": tuple(range(1, 10)),
    "RELP": tuple(range(0, 6)),
    "SEX": (1, 2),
    "RAC1P": tuple(range(1, 10)),
}
_CATEGORY_DICTIONARY_BYTES = (
    "\n".join(
        ",".join(("VAL", name, "", "", str(code), str(code)))
        for name, codes in _VALID_CATEGORY_CODES.items()
        for code in codes
    )
    + "\n"
).encode("utf-8")
_CATEGORY_DICTIONARY_SHA256 = hashlib.sha256(
    _CATEGORY_DICTIONARY_BYTES
).hexdigest()
_SPLIT_VECTOR_PATH = (
    Path(__file__).resolve().parents[1]
    / "benchmark"
    / "protocols"
    / "split_algorithm_test_vectors.json"
)
_INITIAL_SEALS: dict[Path, preunlock.VerifiedInitialSeal] = {}
_DICTIONARIES: dict[
    tuple[Path, Path], access.VerifiedCategoryDictionary
] = {}


class _Response(io.BytesIO):
    def __init__(
        self,
        payload: bytes,
        *,
        url: str,
        content_length: int | None = None,
    ) -> None:
        super().__init__(payload)
        self.status = 200
        self.headers = {
            "Content-Length": str(
                len(payload) if content_length is None else content_length
            ),
            "Last-Modified": _LAST_MODIFIED,
        }
        self._url = url

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class _SequenceOpener:
    def __init__(
        self,
        payloads: Iterable[bytes],
        *,
        content_length: int | None = None,
    ) -> None:
        self.payloads = list(payloads)
        self.content_length = content_length
        self.urls: list[str] = []

    def __call__(self, url: str) -> _Response:
        self.urls.append(url)
        if not self.payloads:
            raise AssertionError("opener was called more than expected")
        return _Response(
            self.payloads.pop(0),
            url=url,
            content_length=self.content_length,
        )


def _rows(state_fips: int = 6, households: int = 100) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for household in range(households):
        serial = f"SYNTH{household:05d}"
        for member in range(2):
            value = 2 * household + member
            result.append(
                {
                    "ST": state_fips,
                    "SERIALNO": serial,
                    "SPORDER": member + 1,
                    "AGEP": 18 + value % 63,
                    "COW": 1 + value % 4,
                    "SCHL": 16 + value % 8,
                    "MAR": 1 + value % 5,
                    "OCCP": 100 + 10 * (value % 12),
                    "POBP": 1 + value % 9,
                    "RELP": value % 6,
                    "WKHP": 1 + value % 60,
                    "SEX": 1 + value % 2,
                    "RAC1P": 1 + value % 4,
                    "PINCP": 20_000 + 50_000 * (value % 3 == 0),
                    "PWGTP": 1 + value % 7,
                    "UNUSED": "must-not-be-read",
                }
            )
    return result


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=(*_REQUIRED_COLUMNS, "UNUSED"))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def _zip_bytes(
    rows: list[dict[str, Any]],
    *,
    member: str = "psam_p06.csv",
    unsafe_member: str | None = None,
) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, mode="w", compression=zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr(member, _csv_bytes(rows))
        if unsafe_member is not None:
            zipped.writestr(unsafe_member, b"do not extract")
    return output.getvalue()


def _protocol_payload(
    archive_length: int | Mapping[str, int],
    *,
    frozen: bool = True,
) -> dict[str, Any]:
    shared_seal = {
        field: "RECORDED_IN_SEAL_MANIFEST"
        for field in ("protocol_sha256", *_EXTERNAL_SEAL_VALUES)
    }
    descriptors = {
        "CA": ("06", "csv_pca.zip", "psam_p06.csv"),
        "TX": ("48", "csv_ptx.zip", "psam_p48.csv"),
        "IN": ("18", "csv_pin.zip", "psam_p18.csv"),
        "NY": ("36", "csv_pny.zip", "psam_p36.csv"),
    }
    archives = {
        state: {
            "state_fips": fips,
            "url": (
                "https://www2.census.gov/programs-surveys/acs/data/pums/"
                f"2018/1-Year/{filename}"
            ),
            "member": member,
            "http_content_length_observed": (
                archive_length[state]
                if isinstance(archive_length, Mapping)
                else archive_length
            ),
            "http_last_modified_observed": _LAST_MODIFIED,
            "sha256": "CAPTURE_AFTER_SEAL_BEFORE_EXTRACTION",
        }
        for state, (fips, filename, member) in descriptors.items()
    }
    return {
        "schema_version": "1.0",
        "protocol_id": "exactkan-auditor-acs-income-confirmatory-test",
        "protocol_version": "1.0.0" if frozen else "1.0.0-draft.1",
        "protocol_state": {
            "label": "FROZEN_PREREGISTERED" if frozen else "DRAFT_NOT_FROZEN",
            "frozen": frozen,
            "preregistered": frozen,
            "confirmatory": frozen,
            "seal_required_fields": shared_seal,
            "seal_binding_policy": {
                "marker": "RECORDED_IN_SEAL_MANIFEST",
                "scope": "all_seal_required_fields",
                "external_manifest_required": True,
            },
            "initial_publication_verification": (
                preunlock.required_initial_seal_publication_policy()
            ),
        },
        "official_sources": {
            "census": {
                "data_dictionary": {
                    "url": (
                        "https://www2.census.gov/programs-surveys/acs/"
                        "tech_docs/pums/data_dict/"
                        "PUMS_Data_Dictionary_2018.csv"
                    ),
                    "http_content_length_observed": len(
                        _CATEGORY_DICTIONARY_BYTES
                    ),
                    "http_last_modified_observed": _LAST_MODIFIED,
                    "sha256": _CATEGORY_DICTIONARY_SHA256,
                },
                "archives": archives,
            }
        },
        "data_contract": {
            "opaque_tokens": (
                "During blind ingestion compute person_token=SHA-256(UTF-8 "
                "'ACSIncome-person-token-v1|' + person_key) and "
                "household_token=SHA-256(UTF-8 "
                "'ACSIncome-household-token-v1|' + household_key), then "
                "discard the clear identifiers."
            ),
            "required_columns": list(_REQUIRED_COLUMNS),
            "features_in_order": list(_FEATURES),
            "categorical_features": [
                "COW",
                "SCHL",
                "MAR",
                "OCCP",
                "POBP",
                "RELP",
                "SEX",
                "RAC1P",
            ],
        },
        "split": {"algorithm": _SPLIT_ALGORITHM},
        "model_training": {
            "training_seeds": list(range(2_026_090_101, 2_026_090_131))
        },
        "evaluation_lock": {
            "preunlock_public_seal": preunlock.required_preunlock_seal_policy()
        },
        "responsibility_and_funding": {
            "author": {
                "display_name": "Synthetic Test Author",
                "orcid": "https://orcid.org/0000-0000-0000-0001",
            }
        },
    }


def _write_protocol(
    directory: Path,
    archive_length: int | Mapping[str, int],
    *,
    frozen: bool = True,
) -> tuple[Path, Path]:
    payload = _protocol_payload(archive_length, frozen=frozen)
    return _write_payload_and_seal(directory, payload)


def _write_payload_and_seal(
    directory: Path,
    payload: dict[str, Any],
) -> tuple[Path, Path]:
    protocol_path = directory / "acs_income_confirmatory_v1.json"
    protocol_path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    dependency_lock = directory / "acs-confirmatory-macos-arm64.lock"
    dependency_lock.write_bytes(_DEPENDENCY_LOCK_BYTES)
    environment = directory / "acs_confirmatory_macos_arm64.json"
    environment.write_bytes(_ENVIRONMENT_MANIFEST_BYTES)
    split_vectors = directory / "split_algorithm_test_vectors.json"
    split_vectors.write_bytes(_SPLIT_VECTOR_PATH.read_bytes())
    documentation = directory / "ACS_CONFIRMATORY_PROTOCOL.md"
    documentation.write_text(
        "# Synthetic frozen protocol documentation\n", encoding="utf-8"
    )
    gitignore = directory / ".gitignore"
    gitignore.write_text(
        "\n".join(
            (
                "/exactkan_source_snapshot.tar.gz",
                "/seal.json",
                "/acs_initial_seal_commitment.json",
                "/initial_publication/",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(("git", "init", "-q", str(directory)), check=True)
    subprocess.run(
        ("git", "-C", str(directory), "config", "user.email", "test@example.invalid"),
        check=True,
    )
    subprocess.run(
        ("git", "-C", str(directory), "config", "user.name", "Synthetic Test"),
        check=True,
    )
    subprocess.run(
        (
            "git",
            "-C",
            str(directory),
            "add",
            protocol_path.name,
            dependency_lock.name,
            environment.name,
            split_vectors.name,
            documentation.name,
            gitignore.name,
        ),
        check=True,
    )
    subprocess.run(
        ("git", "-C", str(directory), "commit", "-q", "-m", "synthetic seal"),
        check=True,
    )
    subprocess.run(
        (
            "git",
            "-C",
            str(directory),
            "tag",
            _EXTERNAL_SEAL_VALUES["code_tag"],
        ),
        check=True,
    )
    commit = subprocess.run(
        ("git", "-C", str(directory), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    source_snapshot = directory / "exactkan_source_snapshot.tar.gz"
    subprocess.run(
        (
            "git",
            "-C",
            str(directory),
            "archive",
            "--format=tar.gz",
            "--prefix=exactkan/",
            "-o",
            str(source_snapshot),
            commit,
        ),
        check=True,
    )
    protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    seal = dict(_EXTERNAL_SEAL_VALUES)
    seal["code_commit"] = commit
    seal["protocol_sha256"] = protocol_hash
    seal.update(
        {
            "protocol_id": payload["protocol_id"],
            "protocol_version": payload["protocol_version"],
        }
    )
    seal_path = directory / "seal.json"
    seal_path.write_text(json.dumps(seal, sort_keys=True), encoding="utf-8")
    return protocol_path, seal_path


def _frozen_protocol(directory: Path, archive: bytes) -> access.FrozenACSProtocol:
    protocol_path, seal_path = _write_protocol(directory, len(archive))
    protocol = access.load_frozen_protocol(protocol_path, seal_path)
    _INITIAL_SEALS[protocol.path.resolve()] = _published_initial_seal(
        directory, protocol
    )
    return protocol


def _all_archives(
    *,
    ca_rows: list[dict[str, Any]] | None = None,
    ood_households: int = 8,
) -> dict[str, bytes]:
    return {
        "CA": _zip_bytes(ca_rows or _rows(6, 100), member="psam_p06.csv"),
        "TX": _zip_bytes(_rows(48, ood_households), member="psam_p48.csv"),
        "IN": _zip_bytes(_rows(18, ood_households), member="psam_p18.csv"),
        "NY": _zip_bytes(_rows(36, ood_households), member="psam_p36.csv"),
    }


def _frozen_protocol_for_archives(
    directory: Path,
    archives: Mapping[str, bytes],
) -> access.FrozenACSProtocol:
    protocol_path, seal_path = _write_protocol(
        directory,
        {state: len(payload) for state, payload in archives.items()},
    )
    protocol = access.load_frozen_protocol(protocol_path, seal_path)
    _INITIAL_SEALS[protocol.path.resolve()] = _published_initial_seal(
        directory, protocol
    )
    return protocol


def _published_initial_seal(
    directory: Path,
    protocol: access.FrozenACSProtocol,
) -> preunlock.VerifiedInitialSeal:
    source_snapshot = directory / "exactkan_source_snapshot.tar.gz"
    dependency_lock = directory / "acs-confirmatory-macos-arm64.lock"
    environment = directory / "acs_confirmatory_macos_arm64.json"
    split_vectors = directory / "split_algorithm_test_vectors.json"
    documentation = directory / "ACS_CONFIRMATORY_PROTOCOL.md"
    public_paths = (
        source_snapshot,
        dependency_lock,
        environment,
        split_vectors,
        documentation,
    )
    commitment = directory / "acs_initial_seal_commitment.json"
    preunlock.create_initial_seal_commitment(
        protocol.path,
        commitment,
        code_commit=protocol.seal["code_commit"],
        code_tag=protocol.seal["code_tag"],
        author_data_access_attestation=protocol.seal[
            "author_data_access_attestation"
        ],
        source_snapshot_path=source_snapshot,
        dependency_lock_path=dependency_lock,
        environment_manifest_path=environment,
        split_test_vectors_path=split_vectors,
        protocol_documentation_path=documentation,
    )
    record_id = 1_234_567
    api_url = f"https://zenodo.org/api/records/{record_id}"
    payloads = {
        protocol.path.name: protocol.path.read_bytes(),
        commitment.name: commitment.read_bytes(),
        **{path.name: path.read_bytes() for path in public_paths},
    }
    files = []
    responses: dict[str, bytes] = {}
    for filename, payload in payloads.items():
        url = (
            f"https://zenodo.org/api/records/{record_id}/files/"
            f"{filename}/content"
        )
        responses[url] = payload
        files.append(
            {
                "key": filename,
                "size": len(payload),
                "checksum": "md5:" + hashlib.md5(payload).hexdigest(),
                "links": {"self": url},
            }
        )
    api_payload = {
        "id": record_id,
        "doi": f"10.5281/zenodo.{record_id}",
        "status": "published",
        "state": "done",
        "submitted": True,
        "created": _EXTERNAL_SEAL_VALUES["trusted_timestamp_utc"],
        "metadata": {
            "access_right": "open",
            "publication_date": "2026-08-18",
            "license": {"id": "cc-zero"},
            "creators": [
                {
                    "name": "Test Author, Synthetic",
                    "orcid": "0000-0000-0000-0001",
                }
            ],
            "related_identifiers": [
                {
                    "identifier": "10.5281/zenodo.21533619",
                    "relation": "isSupplementTo",
                }
            ],
        },
        "files": files,
    }
    responses[api_url] = json.dumps(api_payload, sort_keys=True).encode("utf-8")

    return preunlock.verify_published_initial_seal(
        protocol,
        commitment,
        source_snapshot_path=source_snapshot,
        dependency_lock_path=dependency_lock,
        environment_manifest_path=environment,
        split_test_vectors_path=split_vectors,
        protocol_documentation_path=documentation,
        evidence_directory=directory / "initial_publication",
        opener=_PublicMappingOpener(responses),
    )


def _initial_seal(protocol: access.FrozenACSProtocol) -> preunlock.VerifiedInitialSeal:
    return _INITIAL_SEALS[protocol.path.resolve()]


def _initial_publication_opener(
    directory: Path,
    protocol: access.FrozenACSProtocol,
    *,
    api_payload: Mapping[str, Any] | None = None,
    response_overrides: Mapping[str, bytes] | None = None,
    final_urls: Mapping[str, str] | None = None,
) -> _PublicMappingOpener:
    record_id = 1_234_567
    api_url = f"https://zenodo.org/api/records/{record_id}"
    observed = json.loads(
        (
            directory
            / "initial_publication"
            / "acs_initial_zenodo_record.json"
        ).read_text(encoding="utf-8")
    )
    payload = dict(api_payload or observed)
    local = {
        protocol.path.name: protocol.path,
        "acs_initial_seal_commitment.json": (
            directory / "acs_initial_seal_commitment.json"
        ),
        "exactkan_source_snapshot.tar.gz": (
            directory / "exactkan_source_snapshot.tar.gz"
        ),
        "acs-confirmatory-macos-arm64.lock": (
            directory / "acs-confirmatory-macos-arm64.lock"
        ),
        "acs_confirmatory_macos_arm64.json": (
            directory / "acs_confirmatory_macos_arm64.json"
        ),
        "split_algorithm_test_vectors.json": (
            directory / "split_algorithm_test_vectors.json"
        ),
        "ACS_CONFIRMATORY_PROTOCOL.md": (
            directory / "ACS_CONFIRMATORY_PROTOCOL.md"
        ),
    }
    responses = {api_url: json.dumps(payload, sort_keys=True).encode("utf-8")}
    for item in payload.get("files", []):
        if not isinstance(item, Mapping):
            continue
        filename = item.get("key") or item.get("filename")
        links = item.get("links")
        if isinstance(filename, str) and isinstance(links, Mapping):
            url = links.get("self")
            if isinstance(url, str) and filename in local:
                responses[url] = local[filename].read_bytes()
    responses.update(response_overrides or {})
    return _PublicMappingOpener(responses, final_urls=final_urls)


def _materialize_initial(
    directory: Path,
    protocol: access.FrozenACSProtocol,
    opener: _PublicMappingOpener,
) -> preunlock.InitialSealManifest:
    return preunlock.materialize_initial_seal_manifest(
        protocol.path,
        directory / "acs_initial_seal_commitment.json",
        directory / "acs_initial_seal_manifest.json",
        zenodo_record_id=1_234_567,
        author_data_access_attestation=protocol.seal[
            "author_data_access_attestation"
        ],
        source_snapshot_path=directory / "exactkan_source_snapshot.tar.gz",
        dependency_lock_path=directory / "acs-confirmatory-macos-arm64.lock",
        environment_manifest_path=directory / "acs_confirmatory_macos_arm64.json",
        split_test_vectors_path=directory / "split_algorithm_test_vectors.json",
        protocol_documentation_path=directory / "ACS_CONFIRMATORY_PROTOCOL.md",
        opener=opener,
    )


def _ingest_all_states(
    directory: Path,
    protocol: access.FrozenACSProtocol,
    ledger: access.HashChainLedger,
    archives: Mapping[str, bytes],
) -> tuple[dict[str, access.IngestionResult], access.CanonicalIngestionManifest]:
    dictionary = _dictionary_evidence(directory, protocol, ledger)
    results: dict[str, access.IngestionResult] = {}
    for state in ("CA", "TX", "IN", "NY"):
        payload = archives[state]
        receipt = access.download_verified_archive(
            protocol,
            state,
            directory / "sources",
            initial_seal=_initial_seal(protocol),
            opener=_SequenceOpener([payload, payload]),
            ledger=ledger,
        )
        results[state] = access.ingest_verified_archive(
            protocol,
            receipt,
            directory / "private",
            ledger=ledger,
            initial_seal=_initial_seal(protocol),
            category_dictionary=dictionary,
        )
    canonical = access.finalize_ingestion_manifest(
        protocol,
        [results[state].state_manifest_path for state in ("CA", "TX", "IN", "NY")],
        directory / "private" / "ingestion_manifest.json",
        ledger=ledger,
        split_test_vectors_path=_SPLIT_VECTOR_PATH,
    )
    return results, canonical


def _dictionary_evidence(
    directory: Path,
    protocol: access.FrozenACSProtocol,
    ledger: access.HashChainLedger,
) -> access.VerifiedCategoryDictionary:
    key = (protocol.path.resolve(), ledger.path.resolve())
    existing = _DICTIONARIES.get(key)
    if existing is not None:
        return existing
    result = access.download_verified_category_dictionary(
        protocol,
        directory / "dictionary",
        initial_seal=_initial_seal(protocol),
        opener=_SequenceOpener(
            [_CATEGORY_DICTIONARY_BYTES, _CATEGORY_DICTIONARY_BYTES]
        ),
        ledger=ledger,
    )
    _DICTIONARIES[key] = result
    return result


def _download_ca(
    directory: Path,
    protocol: access.FrozenACSProtocol,
    archive: bytes,
    ledger: access.HashChainLedger,
) -> access.VerifiedArchive:
    opener = _SequenceOpener([archive, archive])
    receipt = access.download_verified_archive(
        protocol,
        "CA",
        directory / "sources",
        initial_seal=_initial_seal(protocol),
        opener=opener,
        ledger=ledger,
    )
    assert opener.urls == [protocol.archive("CA")["url"]] * 2
    return receipt


def _checkpoint_manifest(
    directory: Path,
    protocol: access.FrozenACSProtocol,
) -> Path:
    checkpoint_directory = directory / "checkpoints"
    checkpoint_directory.mkdir()
    preprocessing = {
        "schema_version": "1.0",
        "kind": "synthetic-preprocessor",
        "feature_names": list(_FEATURES),
    }
    (directory / "preprocessor_manifest.json").write_text(
        json.dumps(preprocessing, sort_keys=True), encoding="utf-8"
    )
    entries: list[dict[str, Any]] = []
    runner_entries: list[dict[str, Any]] = []
    for seed in protocol.training_seeds:
        checkpoint = checkpoint_directory / f"model-{seed}.pt"
        checkpoint.write_bytes(f"synthetic-checkpoint-{seed}".encode("ascii"))
        checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        model_manifest = checkpoint_directory / f"model-{seed}.json"
        model_manifest.write_text(
            json.dumps(
                {
                    "training": {"seed": seed},
                    "checkpoint": {"sha256": checkpoint_hash},
                    "preprocessing": preprocessing,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        manifest_hash = hashlib.sha256(model_manifest.read_bytes()).hexdigest()
        entries.append(
            {
                "seed": seed,
                "checkpoint_path": checkpoint.name,
                "checkpoint_sha256": checkpoint_hash,
                "manifest_path": model_manifest.name,
                "manifest_sha256": manifest_hash,
            }
        )
        runner_entries.append(
            {
                "seed": seed,
                "status": "complete",
                "checkpoint": checkpoint.name,
                "checkpoint_sha256": checkpoint_hash,
                "manifest": model_manifest.name,
                "manifest_sha256": manifest_hash,
            }
        )
    result = checkpoint_directory / "checkpoint_manifest.json"
    result.write_text(
        json.dumps({"entries": runner_entries, "checkpoints": entries}),
        encoding="utf-8",
    )
    return result


class _PublicResponse(io.BytesIO):
    def __init__(self, payload: bytes, url: str) -> None:
        super().__init__(payload)
        self.status = 200
        self.headers = {"Content-Length": str(len(payload))}
        self._url = url

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> "_PublicResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class _PublicMappingOpener:
    def __init__(
        self,
        responses: Mapping[str, bytes],
        *,
        final_urls: Mapping[str, str] | None = None,
    ) -> None:
        self.responses = dict(responses)
        self.final_urls = dict(final_urls or {})
        self.urls: list[str] = []

    def __call__(self, url: str) -> _PublicResponse:
        self.urls.append(url)
        return _PublicResponse(
            self.responses[url], self.final_urls.get(url, url)
        )


def _verified_preunlock_seal(
    directory: Path,
    protocol: access.FrozenACSProtocol,
    ledger: access.HashChainLedger,
    canonical: access.CanonicalIngestionManifest,
    checkpoint_manifest: Path,
) -> preunlock.VerifiedPreUnlockSeal:
    dependency_lock = directory / "synthetic.lock"
    dependency_lock.write_bytes(_DEPENDENCY_LOCK_BYTES)
    environment = directory / "environment.json"
    environment.write_bytes(_ENVIRONMENT_MANIFEST_BYTES)
    source_manifest = directory / "source_manifest.json"
    source_manifest.write_text(
        json.dumps(
            json.loads(canonical.path.read_text(encoding="utf-8")),
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    seal_dir = directory / "preunlock"
    manifest = preunlock.create_preunlock_seal_manifest(
        protocol,
        seal_dir / "acs_preunlock_seal_manifest.json",
        dependency_lock_path=dependency_lock,
        environment_manifest_path=environment,
        ingestion_manifest_path=canonical.path,
        source_manifest_path=source_manifest,
        preprocessor_manifest_path=directory / "preprocessor_manifest.json",
        checkpoint_manifest_path=checkpoint_manifest,
        split_test_vectors_path=(
            canonical.path.parent / "split_algorithm_test_vectors.json"
        ),
        ledger=ledger,
    )
    record_id = 9_876_543
    attachment_url = (
        f"https://zenodo.org/api/records/{record_id}/files/"
        "acs_preunlock_seal_manifest.json/content"
    )
    api_url = f"https://zenodo.org/api/records/{record_id}"
    api_payload = {
        "id": record_id,
        "doi": f"10.5281/zenodo.{record_id}",
        "status": "published",
        "state": "done",
        "submitted": True,
        "created": "2026-08-19T10:00:00.000000+00:00",
        "metadata": {
            "access_right": "open",
            "publication_date": "2026-08-19",
            "license": {"id": "cc-zero"},
            "creators": [
                {
                    "name": "Test Author, Synthetic",
                    "orcid": "0000-0000-0000-0001",
                }
            ],
            "related_identifiers": [
                {
                    "identifier": "10.5281/zenodo.21533619",
                    "relation": "isSupplementTo",
                    "scheme": "doi",
                }
            ],
        },
        "files": [
            {
                "key": manifest.path.name,
                "size": manifest.path.stat().st_size,
                "checksum": (
                    "md5:" + hashlib.md5(manifest.path.read_bytes()).hexdigest()
                ),
                "links": {"self": attachment_url},
            }
        ],
    }
    api_bytes = json.dumps(api_payload, sort_keys=True).encode("utf-8")
    responses = {
        api_url: api_bytes,
        attachment_url: manifest.path.read_bytes(),
    }

    def opener(url: str) -> _PublicResponse:
        return _PublicResponse(responses[url], url)

    return preunlock.verify_published_preunlock_seal(
        protocol,
        manifest.path,
        zenodo_record_id=record_id,
        evidence_directory=seal_dir,
        dependency_lock_path=dependency_lock,
        environment_manifest_path=environment,
        ingestion_manifest_path=canonical.path,
        source_manifest_path=source_manifest,
        preprocessor_manifest_path=directory / "preprocessor_manifest.json",
        checkpoint_manifest_path=checkpoint_manifest,
        split_test_vectors_path=(
            canonical.path.parent / "split_algorithm_test_vectors.json"
        ),
        ledger=ledger,
        opener=opener,
    )


def test_draft_protocol_is_denied_even_with_matching_external_hash(
    tmp_path: Path,
) -> None:
    archive = _zip_bytes(_rows(6, 2))
    protocol_path, seal_path = _write_protocol(
        tmp_path, len(archive), frozen=False
    )

    with pytest.raises(access.ProtocolSealError, match="DRAFT"):
        access.load_frozen_protocol(protocol_path, seal_path)


def test_seal_detects_any_protocol_byte_change(tmp_path: Path) -> None:
    archive = _zip_bytes(_rows(6, 2))
    protocol_path, seal_path = _write_protocol(tmp_path, len(archive))
    protocol_path.write_bytes(protocol_path.read_bytes() + b" ")

    with pytest.raises(access.ProtocolSealError, match="SHA-256"):
        access.load_frozen_protocol(protocol_path, seal_path)


@pytest.mark.parametrize("embedded_value", [None, "PENDING", ""])
def test_embedded_seal_accepts_only_external_marker_or_exact_value(
    tmp_path: Path,
    embedded_value: str | None,
) -> None:
    archive = _zip_bytes(_rows(6, 2))
    payload = _protocol_payload(len(archive))
    payload["protocol_state"]["seal_required_fields"]["code_tag"] = embedded_value
    protocol_path, seal_path = _write_payload_and_seal(tmp_path, payload)

    with pytest.raises(access.ProtocolSealError, match="embedded.*seal"):
        access.load_frozen_protocol(protocol_path, seal_path)


def test_embedded_seal_may_repeat_the_exact_external_value(tmp_path: Path) -> None:
    archive = _zip_bytes(_rows(6, 2))
    payload = _protocol_payload(len(archive))
    payload["protocol_state"]["seal_required_fields"]["code_tag"] = (
        _EXTERNAL_SEAL_VALUES["code_tag"]
    )
    protocol_path, seal_path = _write_payload_and_seal(tmp_path, payload)

    frozen = access.load_frozen_protocol(protocol_path, seal_path)

    assert frozen.seal["code_tag"] == _EXTERNAL_SEAL_VALUES["code_tag"]


def test_initial_seal_manifest_is_materialized_only_from_published_bytes(
    tmp_path: Path,
) -> None:
    archive = _zip_bytes(_rows(6, 2))
    protocol = _frozen_protocol(tmp_path, archive)
    opener = _initial_publication_opener(tmp_path, protocol)

    result = preunlock.materialize_initial_seal_manifest(
        protocol.path,
        tmp_path / "acs_initial_seal_commitment.json",
        tmp_path / "acs_initial_seal_manifest.json",
        zenodo_record_id=1_234_567,
        author_data_access_attestation=protocol.seal[
            "author_data_access_attestation"
        ],
        source_snapshot_path=tmp_path / "exactkan_source_snapshot.tar.gz",
        dependency_lock_path=tmp_path / "acs-confirmatory-macos-arm64.lock",
        environment_manifest_path=tmp_path / "acs_confirmatory_macos_arm64.json",
        split_test_vectors_path=tmp_path / "split_algorithm_test_vectors.json",
        protocol_documentation_path=tmp_path / "ACS_CONFIRMATORY_PROTOCOL.md",
        opener=opener,
    )

    materialized = access.load_frozen_protocol(protocol.path, result.path)
    assert materialized.seal["trusted_timestamp_utc"] == (
        "2026-08-18T10:00:00.000000Z"
    )
    assert materialized.seal["timestamp_record_url_or_doi"] == (
        "https://doi.org/10.5281/zenodo.1234567"
    )
    assert len(opener.urls) == 8


@pytest.mark.parametrize(
    ("field", "value"),
    (("status", "draft"), ("state", "inprogress"), ("submitted", False)),
)
def test_initial_materializer_denies_nonpublished_record_state(
    tmp_path: Path,
    field: str,
    value: Any,
) -> None:
    archive = _zip_bytes(_rows(6, 2))
    protocol = _frozen_protocol(tmp_path, archive)
    api = json.loads(
        (
            tmp_path / "initial_publication" / "acs_initial_zenodo_record.json"
        ).read_text(encoding="utf-8")
    )
    api[field] = value
    opener = _initial_publication_opener(tmp_path, protocol, api_payload=api)

    with pytest.raises(preunlock.PreUnlockSealError, match="published"):
        preunlock.materialize_initial_seal_manifest(
            protocol.path,
            tmp_path / "acs_initial_seal_commitment.json",
            tmp_path / "acs_initial_seal_manifest.json",
            zenodo_record_id=1_234_567,
            author_data_access_attestation=protocol.seal[
                "author_data_access_attestation"
            ],
            source_snapshot_path=tmp_path / "exactkan_source_snapshot.tar.gz",
            dependency_lock_path=tmp_path / "acs-confirmatory-macos-arm64.lock",
            environment_manifest_path=tmp_path / "acs_confirmatory_macos_arm64.json",
            split_test_vectors_path=tmp_path / "split_algorithm_test_vectors.json",
            protocol_documentation_path=tmp_path / "ACS_CONFIRMATORY_PROTOCOL.md",
            opener=opener,
        )


@pytest.mark.parametrize("mutation", ("extra", "missing", "duplicate"))
def test_initial_materializer_requires_exact_attachment_allowlist(
    tmp_path: Path,
    mutation: str,
) -> None:
    archive = _zip_bytes(_rows(6, 2))
    protocol = _frozen_protocol(tmp_path, archive)
    api = json.loads(
        (
            tmp_path / "initial_publication" / "acs_initial_zenodo_record.json"
        ).read_text(encoding="utf-8")
    )
    if mutation == "extra":
        api["files"].append(
            {
                "key": "private-data.npz",
                "size": 1,
                "links": {
                    "self": (
                        "https://zenodo.org/api/records/1234567/files/"
                        "private-data.npz/content"
                    )
                },
            }
        )
    elif mutation == "missing":
        api["files"].pop()
    else:
        api["files"][-1] = dict(api["files"][0])

    with pytest.raises(preunlock.PreUnlockSealError, match="attachment"):
        _materialize_initial(
            tmp_path,
            protocol,
            _initial_publication_opener(tmp_path, protocol, api_payload=api),
        )


@pytest.mark.parametrize("mutation", ("bytes", "checksum", "size", "final_url"))
def test_initial_materializer_denies_attachment_or_transport_tampering(
    tmp_path: Path,
    mutation: str,
) -> None:
    archive = _zip_bytes(_rows(6, 2))
    protocol = _frozen_protocol(tmp_path, archive)
    api_path = tmp_path / "initial_publication" / "acs_initial_zenodo_record.json"
    api = json.loads(api_path.read_text(encoding="utf-8"))
    first = api["files"][0]
    url = first["links"]["self"]
    overrides: dict[str, bytes] = {}
    final_urls: dict[str, str] = {}
    if mutation == "bytes":
        original = protocol.path.read_bytes()
        overrides[url] = bytes([original[0] ^ 1]) + original[1:]
    elif mutation == "checksum":
        first["checksum"] = "md5:" + "0" * 32
    elif mutation == "size":
        first["size"] += 1
    else:
        api_url = "https://zenodo.org/api/records/1234567"
        final_urls[api_url] = "https://attacker.invalid/api/records/1234567"
    opener = _initial_publication_opener(
        tmp_path,
        protocol,
        api_payload=api,
        response_overrides=overrides,
        final_urls=final_urls,
    )

    with pytest.raises(preunlock.PreUnlockSealError):
        _materialize_initial(tmp_path, protocol, opener)


def test_initial_proof_rehashes_local_evidence_before_census_access(
    tmp_path: Path,
) -> None:
    archive = _zip_bytes(_rows(6, 2))
    protocol = _frozen_protocol(tmp_path, archive)
    evidence = (
        tmp_path / "initial_publication" / "acs_initial_zenodo_evidence.json"
    )
    evidence.write_bytes(evidence.read_bytes() + b" ")
    opener = _SequenceOpener([archive, archive])

    with pytest.raises(access.EvaluationLockedError, match="size changed"):
        access.download_verified_archive(
            protocol,
            "CA",
            tmp_path / "sources",
            initial_seal=_initial_seal(protocol),
            opener=opener,
        )
    assert opener.urls == []


def test_initial_proof_is_required_before_any_census_opener_call(
    tmp_path: Path,
) -> None:
    archive = _zip_bytes(_rows(6, 2))
    protocol_path, seal_path = _write_protocol(tmp_path, len(archive))
    protocol = access.load_frozen_protocol(protocol_path, seal_path)
    opener = _SequenceOpener([archive, archive])

    for fake in (None, object(), json.loads(seal_path.read_text(encoding="utf-8"))):
        with pytest.raises(access.ProtocolSealError, match="initial Zenodo"):
            access.download_verified_archive(
                protocol,
                "CA",
                tmp_path / "sources",
                initial_seal=fake,
                opener=opener,
            )
    assert opener.urls == []


def test_real_confirmatory_protocol_rejects_injected_zenodo_transport(
    tmp_path: Path,
) -> None:
    archive = _zip_bytes(_rows(6, 2))
    payload = _protocol_payload(len(archive))
    payload["protocol_id"] = "exactkan-auditor-acs-income-confirmatory"
    protocol_path, seal_path = _write_payload_and_seal(tmp_path, payload)
    protocol = access.load_frozen_protocol(protocol_path, seal_path)
    calls: list[str] = []

    def opener(url: str) -> _PublicResponse:
        calls.append(url)
        raise AssertionError("injected transport must not be called")

    with pytest.raises(preunlock.PreUnlockSealError, match="injected"):
        preunlock.verify_published_initial_seal(
            protocol,
            tmp_path / "missing-commitment.json",
            source_snapshot_path=tmp_path / "missing-snapshot.tar.gz",
            dependency_lock_path=tmp_path / "missing.lock",
            environment_manifest_path=tmp_path / "missing-environment.json",
            split_test_vectors_path=tmp_path / "missing-vectors.json",
            protocol_documentation_path=tmp_path / "missing.md",
            evidence_directory=tmp_path / "evidence",
            opener=opener,
        )
    assert calls == []


def test_real_confirmatory_protocol_rejects_injected_census_transport(
    tmp_path: Path,
) -> None:
    archive = _zip_bytes(_rows(6, 2))
    payload = _protocol_payload(len(archive))
    payload["protocol_id"] = "exactkan-auditor-acs-income-confirmatory"
    protocol_path, seal_path = _write_payload_and_seal(tmp_path, payload)
    protocol = access.load_frozen_protocol(protocol_path, seal_path)
    opener = _SequenceOpener([archive, archive])

    with pytest.raises(access.ProtocolSealError, match="injected Census"):
        access.download_verified_archive(
            protocol,
            "CA",
            tmp_path / "sources",
            initial_seal=None,
            opener=opener,
        )
    with pytest.raises(access.ProtocolSealError, match="injected Census"):
        access.download_verified_category_dictionary(
            protocol,
            tmp_path / "dictionary",
            initial_seal=None,
            opener=opener,
        )
    assert opener.urls == []


def test_initial_commitment_rejects_opaque_snapshot_and_dirty_protocol(
    tmp_path: Path,
) -> None:
    archive = _zip_bytes(_rows(6, 2))
    protocol_path, seal_path = _write_protocol(tmp_path, len(archive))
    protocol = access.load_frozen_protocol(protocol_path, seal_path)
    snapshot = tmp_path / "exactkan_source_snapshot.tar.gz"
    snapshot.write_bytes(b"opaque blob")

    with pytest.raises(preunlock.PreUnlockSealError, match="git archive"):
        preunlock.create_initial_seal_commitment(
            protocol.path,
            tmp_path / "acs_initial_seal_commitment.json",
            code_commit=protocol.code_commit,
            code_tag=protocol.seal["code_tag"],
            author_data_access_attestation=protocol.seal[
                "author_data_access_attestation"
            ],
            source_snapshot_path=snapshot,
            dependency_lock_path=tmp_path / "acs-confirmatory-macos-arm64.lock",
            environment_manifest_path=tmp_path / "acs_confirmatory_macos_arm64.json",
            split_test_vectors_path=tmp_path / "split_algorithm_test_vectors.json",
            protocol_documentation_path=tmp_path / "ACS_CONFIRMATORY_PROTOCOL.md",
        )

    subprocess.run(
        (
            "git",
            "-C",
            str(tmp_path),
            "archive",
            "--format=tar.gz",
            "--prefix=exactkan/",
            "-o",
            str(snapshot),
            protocol.code_commit,
        ),
        check=True,
    )
    protocol.path.write_bytes(protocol.path.read_bytes() + b" ")
    with pytest.raises(
        preunlock.PreUnlockSealError,
        match="tracked or untracked modifications",
    ):
        preunlock.create_initial_seal_commitment(
            protocol.path,
            tmp_path / "acs_initial_seal_commitment.json",
            code_commit=protocol.code_commit,
            code_tag=protocol.seal["code_tag"],
            author_data_access_attestation=protocol.seal[
                "author_data_access_attestation"
            ],
            source_snapshot_path=snapshot,
            dependency_lock_path=tmp_path / "acs-confirmatory-macos-arm64.lock",
            environment_manifest_path=tmp_path / "acs_confirmatory_macos_arm64.json",
            split_test_vectors_path=tmp_path / "split_algorithm_test_vectors.json",
            protocol_documentation_path=tmp_path / "ACS_CONFIRMATORY_PROTOCOL.md",
        )


def test_initial_commitment_rejects_untracked_unsealed_file(
    tmp_path: Path,
) -> None:
    archive = _zip_bytes(_rows(6, 2))
    protocol_path, seal_path = _write_protocol(tmp_path, len(archive))
    protocol = access.load_frozen_protocol(protocol_path, seal_path)
    (tmp_path / "untracked_experiment.py").write_text(
        "raise RuntimeError('not sealed')\n", encoding="utf-8"
    )

    with pytest.raises(
        preunlock.PreUnlockSealError,
        match="tracked or untracked modifications",
    ):
        preunlock.create_initial_seal_commitment(
            protocol.path,
            tmp_path / "acs_initial_seal_commitment.json",
            code_commit=protocol.code_commit,
            code_tag=protocol.seal["code_tag"],
            author_data_access_attestation=protocol.seal[
                "author_data_access_attestation"
            ],
            source_snapshot_path=tmp_path / "exactkan_source_snapshot.tar.gz",
            dependency_lock_path=tmp_path / "acs-confirmatory-macos-arm64.lock",
            environment_manifest_path=tmp_path / "acs_confirmatory_macos_arm64.json",
            split_test_vectors_path=tmp_path / "split_algorithm_test_vectors.json",
            protocol_documentation_path=tmp_path / "ACS_CONFIRMATORY_PROTOCOL.md",
        )


def test_git_snapshot_covers_repository_root_when_protocol_is_nested(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    protocol = repository / "benchmark/protocols/acs_income_confirmatory_v1.json"
    source = repository / "src/exact_kan/sentinel.py"
    protocol.parent.mkdir(parents=True)
    source.parent.mkdir(parents=True)
    protocol.write_text("{}\n", encoding="utf-8")
    source.write_text("SENTINEL = 'must be archived'\n", encoding="utf-8")
    subprocess.run(("git", "init", "-q", str(repository)), check=True)
    subprocess.run(
        ("git", "-C", str(repository), "config", "user.email", "test@example.invalid"),
        check=True,
    )
    subprocess.run(
        ("git", "-C", str(repository), "config", "user.name", "Synthetic Test"),
        check=True,
    )
    subprocess.run(("git", "-C", str(repository), "add", "."), check=True)
    subprocess.run(
        ("git", "-C", str(repository), "commit", "-q", "-m", "nested protocol"),
        check=True,
    )
    commit = subprocess.run(
        ("git", "-C", str(repository), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    tag = "nested-protocol-snapshot-v1"
    subprocess.run(("git", "-C", str(repository), "tag", tag), check=True)
    snapshot = tmp_path / "exactkan_source_snapshot.tar.gz"
    subprocess.run(
        (
            "git",
            "-C",
            str(repository),
            "archive",
            "--format=tar.gz",
            "--prefix=exactkan/",
            "-o",
            str(snapshot),
            commit,
        ),
        check=True,
    )

    preunlock._verify_git_archive_snapshot_values(
        protocol,
        snapshot,
        code_commit=commit,
        code_tag=tag,
    )


def test_download_streams_twice_and_requires_identical_sha256(
    tmp_path: Path,
) -> None:
    archive = _zip_bytes(_rows(6, 4))
    protocol = _frozen_protocol(tmp_path, archive)
    changed = archive[:-1] + bytes([archive[-1] ^ 0x01])
    opener = _SequenceOpener([archive, changed], content_length=len(archive))

    with pytest.raises(access.SourceVerificationError, match="different SHA-256"):
        access.download_verified_archive(
            protocol,
            "CA",
            tmp_path / "sources",
            initial_seal=_initial_seal(protocol),
            opener=opener,
        )

    assert len(opener.urls) == 2
    assert not (tmp_path / "sources" / "CA.source.zip").exists()


def test_source_receipts_are_opaque_and_mutation_fails_before_csv_parse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = _zip_bytes(_rows(6, 4))
    protocol = _frozen_protocol(tmp_path, archive)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    receipt = _download_ca(tmp_path, protocol, archive, ledger)
    dictionary = _dictionary_evidence(tmp_path, protocol, ledger)

    with pytest.raises(TypeError, match="double-download"):
        access.VerifiedArchive(
            state="CA",
            path=receipt.path,
            url=receipt.url,
            member=receipt.member,
            sha256=receipt.sha256,
            size=receipt.size,
            last_modified=receipt.last_modified,
            protocol_sha256=receipt.protocol_sha256,
            initial_publication_evidence_sha256=(
                receipt.initial_publication_evidence_sha256
            ),
            transport="official_network",
            signature=b"forged",
            _mint=object(),
        )
    with pytest.raises(TypeError, match="double-download"):
        access.VerifiedCategoryDictionary(
            path=dictionary.path,
            url=dictionary.url,
            sha256=dictionary.sha256,
            size=dictionary.size,
            last_modified=dictionary.last_modified,
            protocol_sha256=dictionary.protocol_sha256,
            initial_publication_evidence_sha256=(
                dictionary.initial_publication_evidence_sha256
            ),
            transport="official_network",
            signature=b"forged",
            _mint=object(),
        )

    parsed = False

    def forbidden_parse(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        nonlocal parsed
        parsed = True
        raise AssertionError("forged proof reached dictionary parsing")

    monkeypatch.setattr(acs_income, "load_acs_2018_category_codes", forbidden_parse)
    raw_forgery = object.__new__(access.VerifiedArchive)
    with pytest.raises(access.SourceVerificationError, match="forged"):
        access.ingest_verified_archive(
            protocol,
            raw_forgery,
            tmp_path / "private-forged",
            ledger=ledger,
            initial_seal=_initial_seal(protocol),
            category_dictionary=dictionary,
        )
    object.__setattr__(receipt, "sha256", "0" * 64)
    with pytest.raises(access.SourceVerificationError, match="signature"):
        access.ingest_verified_archive(
            protocol,
            receipt,
            tmp_path / "private",
            ledger=ledger,
            initial_seal=_initial_seal(protocol),
            category_dictionary=dictionary,
        )
    assert parsed is False


def test_download_checks_frozen_headers_before_accepting_bytes(
    tmp_path: Path,
) -> None:
    archive = _zip_bytes(_rows(6, 4))
    protocol = _frozen_protocol(tmp_path, archive)
    opener = _SequenceOpener(
        [archive, archive], content_length=len(archive) + 1
    )

    with pytest.raises(access.SourceVerificationError, match="Content-Length"):
        access.download_verified_archive(
            protocol,
            "CA",
            tmp_path / "sources",
            initial_seal=_initial_seal(protocol),
            opener=opener,
        )

    assert len(opener.urls) == 1


def test_zip_traversal_is_rejected_only_after_double_byte_verification(
    tmp_path: Path,
) -> None:
    archive = _zip_bytes(_rows(6, 2), unsafe_member="../escape.txt")
    protocol = _frozen_protocol(tmp_path, archive)
    opener = _SequenceOpener([archive, archive])

    with pytest.raises(access.SourceVerificationError, match="traversal"):
        access.download_verified_archive(
            protocol,
            "CA",
            tmp_path / "sources",
            initial_seal=_initial_seal(protocol),
            opener=opener,
        )

    assert len(opener.urls) == 2
    assert not (tmp_path / "escape.txt").exists()
    assert not (tmp_path / "sources" / "CA.source.zip").exists()


def test_exact_household_hash_and_private_tokens_have_no_household_leakage(
    tmp_path: Path,
) -> None:
    source_rows = _rows(6, 100)
    archives = _all_archives(ca_rows=source_rows)
    protocol = _frozen_protocol_for_archives(tmp_path, archives)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    results, canonical = _ingest_all_states(
        tmp_path, protocol, ledger, archives
    )
    result = results["CA"]

    first_key = "06:SYNTH00000"
    digest = hashlib.sha256(
        ("ACSIncome-v1|2018|1-Year|CA|" + first_key).encode("utf-8")
    ).digest()
    expected_bucket = int.from_bytes(digest[:8], "big") % 10_000
    assert access.ca_household_bucket(protocol, first_key) == expected_bucket

    assert {item.partition for item in result.partitions} == {
        "ca_train",
        "ca_validation",
        "ca_test",
    }
    train = access.load_development_partition(
        tmp_path / "private" / "ca_train.npz",
        protocol=protocol,
        ingestion_manifest_path=canonical.path,
        ledger=ledger,
    )
    validation = access.load_development_partition(
        tmp_path / "private" / "ca_validation.npz",
        protocol=protocol,
        ingestion_manifest_path=canonical.path,
        ledger=ledger,
    )
    with np.load(tmp_path / "private" / "ca_test.npz", allow_pickle=False) as heldout:
        test_households = {bytes(row) for row in heldout["household_tokens"]}
    train_households = {bytes(row) for row in train.household_tokens}
    validation_households = {bytes(row) for row in validation.household_tokens}
    assert train_households
    assert validation_households
    assert test_households
    assert train_households.isdisjoint(validation_households)
    assert train_households.isdisjoint(test_households)
    assert validation_households.isdisjoint(test_households)
    expected_first_household_token = hashlib.sha256(
        b"ACSIncome-household-token-v1|06:SYNTH00000"
    ).digest()
    assert expected_first_household_token in (
        train_households | validation_households | test_households
    )
    assert ledger.verify().entries >= 6


def test_ingestion_writes_only_nonobject_arrays_and_no_raw_identifiers(
    tmp_path: Path,
) -> None:
    source_rows = _rows(6, 40)
    archive = _zip_bytes(source_rows)
    protocol = _frozen_protocol(tmp_path, archive)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    receipt = _download_ca(tmp_path, protocol, archive, ledger)
    access.ingest_verified_archive(
        protocol,
        receipt,
        tmp_path / "private",
        ledger=ledger,
        initial_seal=_initial_seal(protocol),
        category_dictionary=_dictionary_evidence(tmp_path, protocol, ledger),
    )

    raw_serials = {row["SERIALNO"] for row in source_rows}
    all_person_tokens: set[bytes] = set()
    for path in sorted((tmp_path / "private").glob("*.npz")):
        with np.load(path, allow_pickle=False) as stored:
            assert not {"ST", "SERIALNO", "SPORDER"}.intersection(stored.files)
            assert all(not stored[name].dtype.hasobject for name in stored.files)
            strings: set[str] = set()
            for name in stored.files:
                array = stored[name]
                if array.dtype.kind == "U":
                    strings.update(str(value) for value in array.ravel().tolist())
                elif array.dtype.kind == "S":
                    strings.update(
                        bytes(value).decode("ascii")
                        for value in array.ravel().tolist()
                    )
            assert strings.isdisjoint(raw_serials)
            if path.name.endswith("_locked_metadata.npz"):
                continue
            assert stored["person_tokens"].dtype == np.uint8
            assert stored["person_tokens"].shape[1:] == (32,)
            assert stored["household_tokens"].dtype == np.uint8
            assert stored["household_tokens"].shape[1:] == (32,)
            all_person_tokens.update(bytes(row) for row in stored["person_tokens"])
    expected_first_token = hashlib.sha256(
        b"ACSIncome-person-token-v1|06:SYNTH00000:001"
    ).digest()
    assert expected_first_token in all_person_tokens


def test_guarded_arrays_feed_preprocessor_without_reconstructing_identifiers(
    tmp_path: Path,
) -> None:
    archives = _all_archives()
    protocol = _frozen_protocol_for_archives(tmp_path, archives)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    _, canonical = _ingest_all_states(
        tmp_path, protocol, ledger, archives
    )
    train = access.load_development_partition(
        tmp_path / "private" / "ca_train.npz",
        protocol=protocol,
        ingestion_manifest_path=canonical.path,
        ledger=ledger,
    )
    validation = access.load_development_partition(
        tmp_path / "private" / "ca_validation.npz",
        protocol=protocol,
        ingestion_manifest_path=canonical.path,
        ledger=ledger,
    )
    preprocessor = acs_income.ACSIncomePreprocessor(
        valid_category_codes=_VALID_CATEGORY_CODES
    ).fit_from_arrays(
        train.inputs_raw,
        train.targets,
        train.sample_weights,
        train.person_tokens,
        train.household_tokens,
        feature_names=train.feature_names,
        partition=train.partition,
    )

    batch = preprocessor.transform_batch_from_arrays(
        validation.inputs_raw,
        validation.targets,
        validation.sample_weights,
        validation.person_tokens,
        validation.household_tokens,
        feature_names=validation.feature_names,
    )

    assert np.array_equal(batch.person_tokens.numpy(), validation.person_tokens)
    assert np.array_equal(
        batch.household_tokens.numpy(), validation.household_tokens
    )


def test_blind_ingestion_rejects_code_outside_sealed_dictionary(
    tmp_path: Path,
) -> None:
    rows = _rows(6, 4)
    rows[3]["RAC1P"] = 999
    archive = _zip_bytes(rows)
    protocol = _frozen_protocol(tmp_path, archive)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    receipt = _download_ca(tmp_path, protocol, archive, ledger)

    with pytest.raises(ValueError, match="sealed official dictionary"):
        access.ingest_verified_archive(
            protocol,
            receipt,
            tmp_path / "private",
            ledger=ledger,
            initial_seal=_initial_seal(protocol),
            category_dictionary=_dictionary_evidence(tmp_path, protocol, ledger),
        )

    assert list((tmp_path / "private").glob("*.npz")) == []


def test_blind_category_validation_allows_missing_value(tmp_path: Path) -> None:
    rows = _rows(6, 8)
    rows[3]["COW"] = ""
    archive = _zip_bytes(rows)
    protocol = _frozen_protocol(tmp_path, archive)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    receipt = _download_ca(tmp_path, protocol, archive, ledger)

    result = access.ingest_verified_archive(
        protocol,
        receipt,
        tmp_path / "private",
        ledger=ledger,
        initial_seal=_initial_seal(protocol),
        category_dictionary=_dictionary_evidence(tmp_path, protocol, ledger),
    )

    assert len(result.partitions) == 3


@pytest.mark.parametrize("protected", ["SEX", "RAC1P"])
def test_eligible_protected_values_cannot_be_missing(
    tmp_path: Path,
    protected: str,
) -> None:
    rows = _rows(6, 8)
    rows[3][protected] = ""
    archive = _zip_bytes(rows)
    protocol = _frozen_protocol(tmp_path, archive)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    receipt = _download_ca(tmp_path, protocol, archive, ledger)

    with pytest.raises(access.ProtocolSealError, match="complete"):
        access.ingest_verified_archive(
            protocol,
            receipt,
            tmp_path / "private",
            ledger=ledger,
            initial_seal=_initial_seal(protocol),
            category_dictionary=_dictionary_evidence(tmp_path, protocol, ledger),
        )


def test_ood_state_is_written_as_one_locked_partition(tmp_path: Path) -> None:
    rows = _rows(48, 8)
    archive = _zip_bytes(rows, member="psam_p48.csv")
    protocol = _frozen_protocol(tmp_path, archive)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    opener = _SequenceOpener([archive, archive])
    receipt = access.download_verified_archive(
        protocol,
        "TX",
        tmp_path / "sources",
        initial_seal=_initial_seal(protocol),
        opener=opener,
        ledger=ledger,
    )
    result = access.ingest_verified_archive(
        protocol,
        receipt,
        tmp_path / "private",
        ledger=ledger,
        initial_seal=_initial_seal(protocol),
        category_dictionary=_dictionary_evidence(tmp_path, protocol, ledger),
    )

    assert [item.partition for item in result.partitions] == ["tx_ood"]
    with pytest.raises(access.EvaluationLockedError):
        access.load_development_partition(
            tmp_path / "private" / "tx_ood.npz",
            protocol=protocol,
            ingestion_manifest_path=tmp_path / "private" / "missing.json",
            ledger=ledger,
        )


def test_test_partition_denied_until_all_30_checkpoint_pairs_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archives = _all_archives()
    protocol = _frozen_protocol_for_archives(tmp_path, archives)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    _, canonical = _ingest_all_states(
        tmp_path, protocol, ledger, archives
    )
    test_path = tmp_path / "private" / "ca_test.npz"

    original_load = np.load
    opened = False

    def tracking_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal opened
        opened = True
        return original_load(*args, **kwargs)

    monkeypatch.setattr(np, "load", tracking_load)
    with pytest.raises(access.EvaluationLockedError, match="locked"):
        access.load_evaluation_partition(
            test_path,
            None,
            protocol=protocol,
            ingestion_manifest_path=canonical.path,
            ledger=ledger,
        )
    assert opened is False

    checkpoint_list = _checkpoint_manifest(tmp_path, protocol)
    payload = json.loads(checkpoint_list.read_text(encoding="utf-8"))
    payload["checkpoints"].pop()
    incomplete = checkpoint_list.parent / "incomplete.json"
    incomplete.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(access.EvaluationLockedError, match="30"):
        access.create_evaluation_token(
            protocol, incomplete, canonical.path, ledger=ledger
        )

    with pytest.raises(access.EvaluationLockedError, match="Zenodo"):
        access.create_evaluation_token(
            protocol, checkpoint_list, canonical.path, ledger=ledger
        )
    public_seal = _verified_preunlock_seal(
        tmp_path, protocol, ledger, canonical, checkpoint_list
    )
    token = access.create_evaluation_token(
        protocol,
        checkpoint_list,
        canonical.path,
        ledger=ledger,
        preunlock_seal=public_seal,
    )
    bundle = access.load_evaluation_partition(
        test_path,
        token,
        protocol=protocol,
        ingestion_manifest_path=canonical.path,
        ledger=ledger,
    )
    assert opened is True
    assert bundle.partition == "ca_test"
    assert len(bundle.targets) > 0

    test_path.write_bytes(test_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="size differs"):
        access.load_evaluation_partition(
            test_path,
            token,
            protocol=protocol,
            ingestion_manifest_path=canonical.path,
            ledger=ledger,
        )


def test_development_loader_denies_npz_modified_after_manifest(
    tmp_path: Path,
) -> None:
    archives = _all_archives()
    protocol = _frozen_protocol_for_archives(tmp_path, archives)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    _, canonical = _ingest_all_states(tmp_path, protocol, ledger, archives)
    train_path = tmp_path / "private" / "ca_train.npz"
    train_path.write_bytes(train_path.read_bytes() + b"tampered")

    with pytest.raises(ValueError, match="size differs"):
        access.load_development_partition(
            train_path,
            protocol=protocol,
            ingestion_manifest_path=canonical.path,
            ledger=ledger,
        )


def test_development_loader_rejects_unbound_copy_even_with_same_hash(
    tmp_path: Path,
) -> None:
    archives = _all_archives()
    protocol = _frozen_protocol_for_archives(tmp_path, archives)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    _, canonical = _ingest_all_states(tmp_path, protocol, ledger, archives)
    unbound_dir = tmp_path / "unbound"
    unbound_dir.mkdir()
    unbound = unbound_dir / "ca_train.npz"
    unbound.write_bytes((tmp_path / "private" / "ca_train.npz").read_bytes())

    with pytest.raises(access.EvaluationLockedError, match="not the artifact bound"):
        access.load_development_partition(
            unbound,
            protocol=protocol,
            ingestion_manifest_path=canonical.path,
            ledger=ledger,
        )


def test_canonical_manifest_tampering_breaks_ledger_binding(tmp_path: Path) -> None:
    archives = _all_archives()
    protocol = _frozen_protocol_for_archives(tmp_path, archives)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    _, canonical = _ingest_all_states(tmp_path, protocol, ledger, archives)
    canonical.path.write_bytes(canonical.path.read_bytes() + b" ")

    with pytest.raises(access.LedgerIntegrityError, match="required chained"):
        access.verify_access_prerequisites(
            protocol,
            canonical.path,
            ledger=ledger,
        )


def test_split_vectors_are_required_and_bound_to_unlock(tmp_path: Path) -> None:
    archives = _all_archives()
    protocol = _frozen_protocol_for_archives(tmp_path, archives)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    _, canonical = _ingest_all_states(tmp_path, protocol, ledger, archives)
    vector_copy = tmp_path / "private" / "split_algorithm_test_vectors.json"
    vector_copy.write_bytes(vector_copy.read_bytes() + b" ")

    with pytest.raises(ValueError, match="vectors differ"):
        access.verify_access_prerequisites(
            protocol,
            canonical.path,
            ledger=ledger,
        )


def test_exclusion_counts_stay_locked_and_follow_registered_order(
    tmp_path: Path,
) -> None:
    rows = _rows(6, 10)
    rows[0]["AGEP"] = 16
    rows[0]["PINCP"] = 0
    rows[1]["PINCP"] = 100
    rows[2]["WKHP"] = 0
    rows[3]["PWGTP"] = 0
    archives = _all_archives(ca_rows=rows)
    protocol = _frozen_protocol_for_archives(tmp_path, archives)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    results, canonical = _ingest_all_states(
        tmp_path, protocol, ledger, archives
    )
    result = results["CA"]

    with pytest.raises(access.EvaluationLockedError, match="locked"):
        access.load_ingestion_metadata(
            result.locked_metadata.path,
            None,
            protocol=protocol,
            ingestion_manifest_path=canonical.path,
            ledger=ledger,
        )
    checkpoint_list = _checkpoint_manifest(tmp_path, protocol)
    public_seal = _verified_preunlock_seal(
        tmp_path, protocol, ledger, canonical, checkpoint_list
    )
    token = access.create_evaluation_token(
        protocol,
        checkpoint_list,
        canonical.path,
        ledger=ledger,
        preunlock_seal=public_seal,
    )
    metadata = access.load_ingestion_metadata(
        result.locked_metadata.path,
        token,
        protocol=protocol,
        ingestion_manifest_path=canonical.path,
        ledger=ledger,
    )

    assert metadata.source_row_count == len(rows)
    assert dict(metadata.exclusion_counts) == {
        "AGEP": 1,
        "PINCP": 1,
        "WKHP": 1,
        "PWGTP": 1,
    }
    assert metadata.category_dictionary_sha256 == _CATEGORY_DICTIONARY_SHA256
    assert len(metadata.category_codes_sha256) == 64


def test_token_rejects_one_tampered_checkpoint(tmp_path: Path) -> None:
    archives = _all_archives(ca_rows=_rows(6, 20))
    protocol = _frozen_protocol_for_archives(tmp_path, archives)
    ledger = access.HashChainLedger(
        tmp_path / "access.ndjson", code_commit=protocol.code_commit
    )
    _, canonical = _ingest_all_states(tmp_path, protocol, ledger, archives)
    checkpoint_list = _checkpoint_manifest(tmp_path, protocol)
    payload = json.loads(checkpoint_list.read_text(encoding="utf-8"))
    checkpoint = checkpoint_list.parent / payload["checkpoints"][7]["checkpoint_path"]
    checkpoint.write_bytes(b"tampered")

    with pytest.raises(access.EvaluationLockedError, match="hash"):
        access.create_evaluation_token(
            protocol, checkpoint_list, canonical.path, ledger=ledger
        )


def test_ledger_hash_chain_detects_tampering_and_rejects_identifier_fields(
    tmp_path: Path,
) -> None:
    path = tmp_path / "access.ndjson"
    ledger = access.HashChainLedger(path, code_commit="deadbeef")
    ledger.append(
        phase="development",
        requested_split="ca_train",
        operation="load_development_partition",
        outcome="success",
        artifact_sha256="a" * 64,
    )
    ledger.append(
        phase="development",
        requested_split="ca_validation",
        operation="load_development_partition",
        outcome="success",
        artifact_sha256="b" * 64,
    )
    assert access.verify_ledger(path).entries == 2
    with pytest.raises(ValueError, match="identifier"):
        ledger.append(
            phase="development",
            requested_split="ca_train",
            operation="forbidden_detail",
            outcome="failure",
            details={"SERIALNO": "must-never-be-recorded"},
        )

    raw = path.read_text(encoding="utf-8")
    path.write_text(raw.replace("ca_train", "ca_trAin", 1), encoding="utf-8")
    with pytest.raises(access.LedgerIntegrityError, match="modified"):
        access.verify_ledger(path)
