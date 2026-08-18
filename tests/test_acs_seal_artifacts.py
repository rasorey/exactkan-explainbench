from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from exact_kan.acs_income import household_hash_bucket


ROOT = Path(__file__).resolve().parents[1]
VECTORS_PATH = ROOT / "benchmark/protocols/split_algorithm_test_vectors.json"
ENVIRONMENT_PATH = (
    ROOT / "benchmark/environments/acs_confirmatory_macos_arm64.json"
)
LOCK_PATH = ROOT / "requirements/acs-confirmatory-macos-arm64.lock"
PREFIX = "ACSIncome-v1|2018|1-Year|CA|"


def _expected_split(bucket: int) -> str:
    if bucket <= 6_999:
        return "train"
    if bucket <= 8_499:
        return "validation"
    return "test"


def test_split_vectors_cover_every_registered_boundary() -> None:
    payload = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))

    assert payload["schema_version"] == "1.0"
    assert payload["synthetic_only"] is True
    vectors = payload["vectors"]
    assert [row["bucket"] for row in vectors] == [0, 6_999, 7_000, 8_499, 8_500, 9_999]
    assert len({row["household_key"] for row in vectors}) == len(vectors)


def test_split_vectors_match_independent_hash_and_runtime_implementation() -> None:
    payload = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))

    for row in payload["vectors"]:
        digest = hashlib.sha256(
            (PREFIX + row["household_key"]).encode("utf-8")
        ).digest()
        independent_bucket = int.from_bytes(
            digest[:8], byteorder="big", signed=False
        ) % 10_000
        assert digest.hex() == row["sha256"]
        assert digest[:8].hex() == row["first_eight_bytes_hex"]
        assert independent_bucket == row["bucket"]
        assert household_hash_bucket(row["household_key"]) == row["bucket"]
        assert _expected_split(independent_bucket) == row["split"]


def test_household_hash_bucket_rejects_noncanonical_input() -> None:
    try:
        household_hash_bucket(" 06:SYNTHETIC-1")
    except ValueError as error:
        assert "canonical" in str(error)
    else:  # pragma: no cover - fails with a clearer message than bare assert
        raise AssertionError("leading whitespace must be rejected")


def test_environment_manifest_binds_complete_hashed_dependency_lock() -> None:
    manifest = json.loads(ENVIRONMENT_PATH.read_text(encoding="utf-8"))
    lock_bytes = LOCK_PATH.read_bytes()

    assert manifest["schema_version"] == "1.0"
    assert manifest["data_boundary"]["contains_acs_rows_or_summaries"] is False
    assert manifest["dependency_lock"]["clean_install_verified"] is True
    assert manifest["dependency_lock"]["sha256"] == hashlib.sha256(
        lock_bytes
    ).hexdigest()
    assert b"--hash=sha256:" in lock_bytes

    locked_versions = {}
    for line in lock_bytes.decode("utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9_.-]+)==([^ \\]+)", line)
        if match:
            name = match.group(1).lower().replace("_", "-")
            locked_versions[name] = match.group(2)
    assert locked_versions == manifest["packages"]
