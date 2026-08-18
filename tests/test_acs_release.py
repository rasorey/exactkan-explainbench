from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from exact_kan.acs_confirmatory import (
    SyntheticSmokeProvider,
    create_unlock_token,
    derive_synthetic_smoke_protocol,
    record_pre_evaluation_invalidation,
    run_evaluate_phase,
    run_train_phase,
)
from exact_kan.acs_release import (
    ReleaseValidationError,
    build_public_invalidation_release,
    build_public_release,
    validate_public_invalidation_release,
    validate_public_release,
)
import exact_kan.acs_release as release_api


BASE_PROTOCOL = (
    Path(__file__).parents[1]
    / "benchmark"
    / "protocols"
    / "acs_income_confirmatory_v1.json"
)


@pytest.fixture(scope="module")
def private_smoke_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("acs-public-release-smoke")
    base = json.loads(BASE_PROTOCOL.read_text(encoding="utf-8"))
    protocol = derive_synthetic_smoke_protocol(
        base,
        model_seeds=(91_001,),
        proxy_seeds=(92_001,),
        association_levels=(0.5, 0.95),
        dose_levels=(0.0, 1.0),
        hidden_widths=(8, 4),
        maximum_epochs=1,
    )
    protocol_path = directory / "synthetic_smoke_protocol.json"
    protocol_path.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    output = directory / "private-run"
    provider = SyntheticSmokeProvider(households=64)
    run_train_phase(protocol_path, output, provider, synthetic_smoke=True)
    create_unlock_token(protocol_path, output, synthetic_smoke=True)
    result = run_evaluate_phase(
        protocol_path,
        output,
        provider,
        synthetic_smoke=True,
        batch_size=256,
    )
    assert result.decision == "SMOKE_PASS"
    return output


@pytest.fixture(scope="module")
def public_release(
    private_smoke_run: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    destination = tmp_path_factory.mktemp("acs-public-package") / "public"
    result = build_public_release(private_smoke_run, destination)
    assert result.release_artifacts_complete is False
    assert result.pending_artifacts == ("PDF report",)
    return destination


def test_public_release_is_allowlisted_and_machine_readable(
    public_release: Path,
) -> None:
    validate_public_release(public_release)
    observed = {
        path.relative_to(public_release).as_posix()
        for path in public_release.rglob("*")
        if path.is_file()
    }
    assert "PUBLIC_SHA256SUMS" in observed
    assert "index.html" in observed
    assert not any(path.startswith("records/") for path in observed)
    assert not any("checkpoint" in path.lower() for path in observed)
    assert not any("token" in path.lower() for path in observed)
    assert not any(path.endswith((".npz", ".pt")) for path in observed)
    assert "base_results.csv" not in observed
    assert "controlled_results.csv" not in observed

    for name in (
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
    ):
        csv_path = public_release / "tables" / f"{name}.csv"
        parquet_path = public_release / "tables" / f"{name}.parquet"
        assert csv_path.is_file() and parquet_path.is_file()
        assert list(pd.read_parquet(parquet_path).columns)

    for name in ("hypotheses", "proxy_dose", "natural_performance", "runtime"):
        source = public_release / "figures" / f"{name}_source.csv"
        image = public_release / "figures" / f"{name}.png"
        assert source.is_file()
        with Image.open(image) as opened:
            assert opened.format == "PNG"
            assert opened.width >= 1_000


def test_small_subgroups_expose_only_counts_and_suppression(
    public_release: Path,
) -> None:
    frame = pd.read_parquet(
        public_release / "tables" / "natural_subgroup_metrics.parquet"
    )
    small = frame[frame["n"] < 100]
    assert not small.empty
    assert small["suppressed"].all()
    protected_values = (
        "weight_sum",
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
    assert all(small[name].isna().all() for name in protected_values)
    marginal = frame[frame["axis"].isin(("SEX", "RAC1P"))]
    assert marginal["suppressed"].all()
    assert set(marginal["suppression_reason"]) == {
        "hierarchical_disclosure_control"
    }
    assert all(marginal[name].isna().all() for name in protected_values)


def test_spanish_html_leads_with_conclusions_and_states_boundaries(
    public_release: Path,
) -> None:
    report = (public_release / "index.html").read_text(encoding="utf-8")
    assert '<html lang="es">' in report
    assert report.index("Conclusiones principales") < report.index("Evidencia visual")
    assert "Equivalencia" in report
    assert all(name in report for name in ("H1", "H2", "H3", "H4"))
    assert "Decisión práctica independiente" in report
    assert "observacionales" in report
    assert "no una validación externa" in report
    assert "Falta únicamente el informe PDF" in report
    assert report.count("<img ") == 4
    assert report.count(" alt=") >= 4
    assert "IC 95" in report
    assert "Umbral" in report or "umbral" in report

    summary = json.loads(
        (public_release / "release_summary.json").read_text(encoding="utf-8")
    )
    assert summary["release_artifacts_complete"] is False
    assert summary["release_artifacts_pending"] == ["PDF report"]


def test_public_json_has_no_nonfinite_constants_or_forbidden_keys(
    public_release: Path,
) -> None:
    forbidden = {
        "serialno",
        "sporder",
        "person_tokens",
        "household_tokens",
        "inputs_raw",
        "targets",
        "predictions",
        "assignment_sha256",
        "table_a_by_z",
        "oracle_table_a_by_z",
        "release_token_sha256",
    }

    def walk(value: object) -> None:
        if isinstance(value, dict):
            assert not (set(map(str.lower, value)) & forbidden)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for path in public_release.rglob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert "NaN" not in text
        payload = json.loads(text, parse_constant=lambda value: pytest.fail(value))
        walk(payload)


def test_validator_rejects_forbidden_public_key(
    public_release: Path,
    tmp_path: Path,
) -> None:
    corrupted = tmp_path / "corrupted"
    shutil.copytree(public_release, corrupted)
    summary_path = corrupted / "release_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["person_tokens"] = []
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ReleaseValidationError, match="forbidden public key"):
        validate_public_release(corrupted)


def test_builder_refuses_nonempty_destination(
    private_smoke_run: Path,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "public"
    destination.mkdir()
    (destination / "unexpected.txt").write_text("do not overwrite", encoding="utf-8")

    with pytest.raises(FileExistsError, match="absent or empty"):
        build_public_release(private_smoke_run, destination)


def _rewrite_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


def _refresh_private_checksum(root: Path, relative: str) -> None:
    target = root / relative
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    checksum_path = root / "SHA256SUMS"
    lines = checksum_path.read_text(encoding="ascii").splitlines()
    replaced = False
    output = []
    for line in lines:
        _, name = line.split("  ", 1)
        if name == relative:
            line = f"{digest}  {relative}"
            replaced = True
        output.append(line)
    assert replaced
    checksum_path.write_text("\n".join(output) + "\n", encoding="ascii")


def _refresh_public_checksum(root: Path, relative: str) -> None:
    target = root / relative
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    checksum_path = root / "PUBLIC_SHA256SUMS"
    lines = checksum_path.read_text(encoding="ascii").splitlines()
    output = []
    replaced = False
    for line in lines:
        _, name = line.split("  ", 1)
        if name == relative:
            line = f"{digest}  {relative}"
            replaced = True
        output.append(line)
    assert replaced
    checksum_path.write_text("\n".join(output) + "\n", encoding="ascii")


def test_builder_rejects_formula_like_split_and_unregistered_axis(
    private_smoke_run: Path,
    tmp_path: Path,
) -> None:
    formula_run = tmp_path / "formula-run"
    shutil.copytree(private_smoke_run, formula_run)
    base_path = formula_run / "records" / "base.jsonl"
    records = [
        json.loads(line) for line in base_path.read_text(encoding="utf-8").splitlines()
    ]
    records[0]["split"] = '=HYPERLINK("https://invalid.example","x")'
    _rewrite_jsonl(base_path, records)
    _refresh_private_checksum(formula_run, "records/base.jsonl")
    with pytest.raises(ReleaseValidationError, match="exact registered identities"):
        build_public_release(formula_run, tmp_path / "formula-public")

    axis_run = tmp_path / "axis-run"
    shutil.copytree(private_smoke_run, axis_run)
    axis_path = axis_run / "records" / "base.jsonl"
    axis_records = [
        json.loads(line) for line in axis_path.read_text(encoding="utf-8").splitlines()
    ]
    axes = axis_records[0]["natural_observational_metrics"]["group_axes"]
    axes['=HYPERLINK("https://invalid.example","x")'] = axes.pop("SEX")
    _rewrite_jsonl(axis_path, axis_records)
    _refresh_private_checksum(axis_run, "records/base.jsonl")
    with pytest.raises(ReleaseValidationError, match="registered axes"):
        build_public_release(axis_run, tmp_path / "axis-public")


def test_builder_rejects_duplicate_with_omitted_registered_record(
    private_smoke_run: Path,
    tmp_path: Path,
) -> None:
    corrupted = tmp_path / "duplicate-run"
    shutil.copytree(private_smoke_run, corrupted)
    base_path = corrupted / "records" / "base.jsonl"
    records = [
        json.loads(line) for line in base_path.read_text(encoding="utf-8").splitlines()
    ]
    records[1] = copy.deepcopy(records[0])
    _rewrite_jsonl(base_path, records)
    _refresh_private_checksum(corrupted, "records/base.jsonl")

    with pytest.raises(ReleaseValidationError, match="exact registered identities"):
        build_public_release(corrupted, tmp_path / "duplicate-public")


def test_unique_small_intersection_gets_complementary_suppression(
    private_smoke_run: Path,
    tmp_path: Path,
) -> None:
    private = tmp_path / "unique-small-run"
    shutil.copytree(private_smoke_run, private)
    base_path = private / "records" / "base.jsonl"
    records = [
        json.loads(line) for line in base_path.read_text(encoding="utf-8").splitlines()
    ]
    ca = next(record for record in records if record["split"] == "CA_test")
    groups = ca["natural_observational_metrics"]["group_axes"]["SEX_x_RAC1P"][
        "groups"
    ]
    for index, group in enumerate(groups):
        group["n"] = 99 if index == 0 else 150 + index
        group["weight_sum"] = float(group["n"] * 2)
    _rewrite_jsonl(base_path, records)
    _refresh_private_checksum(private, "records/base.jsonl")
    public = tmp_path / "unique-small-public"
    build_public_release(private, public)

    frame = pd.read_parquet(public / "tables" / "natural_subgroup_metrics.parquet")
    ca_intersection = frame[
        (frame["split"] == "CA_test") & (frame["axis"] == "SEX_x_RAC1P")
    ]
    suppressed = ca_intersection[ca_intersection["suppressed"]]
    assert len(suppressed) == 2
    assert set(suppressed["suppression_reason"]) == {
        "n<100",
        "complementary_disclosure_control",
    }
    assert suppressed["weight_sum"].isna().all()


def test_failed_controlled_cell_is_materialized_as_na(
    private_smoke_run: Path,
    tmp_path: Path,
) -> None:
    private = tmp_path / "failed-cell-run"
    shutil.copytree(private_smoke_run, private)
    controlled_path = private / "records" / "controlled.jsonl"
    controlled = [
        json.loads(line)
        for line in controlled_path.read_text(encoding="utf-8").splitlines()
    ]
    failed = next(
        item
        for item in controlled
        if float(item["q"]) == 0.5 and float(item["d"]) == 1.0
    )
    failed.clear()
    failed.update(
        {
            "kind": "controlled",
            "repetition": 0,
            "training_seed": 91_001,
            "proxy_seed": 92_001,
            "q": 0.5,
            "d": 1.0,
            "status": "failure",
        }
    )
    _rewrite_jsonl(controlled_path, controlled)
    _refresh_private_checksum(private, "records/controlled.jsonl")

    gates_path = private / "gate_results.json"
    gates = json.loads(gates_path.read_text(encoding="utf-8"))
    gates["decision"] = "SMOKE_FAIL"
    gates["hypotheses"]["H1"] = False
    gates["hypotheses"]["H2"] = False
    gates["hypotheses"]["H3"] = False
    gates["H3_successes_by_q"]["0.5"] = 0
    gates["repetitions"][0]["H2_exact"] = False
    gates["repetitions"][0]["H3"]["0.5"]["success"] = False
    gates_path.write_text(json.dumps(gates, sort_keys=True), encoding="utf-8")
    _refresh_private_checksum(private, "gate_results.json")

    practical_path = private / "practical_gates.json"
    practical = json.loads(practical_path.read_text(encoding="utf-8"))
    practical["decision"] = "PRACTICAL_FAIL"
    practical["failed_runs"] = 1
    practical["checks"]["failed_or_overflowed_runs"] = False
    practical_path.write_text(json.dumps(practical, sort_keys=True), encoding="utf-8")
    _refresh_private_checksum(private, "practical_gates.json")

    summary_path = private / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["scientific_decision"] = "SMOKE_FAIL"
    summary["practical_decision"] = "PRACTICAL_FAIL"
    summary_path.write_text(json.dumps(summary, sort_keys=True), encoding="utf-8")
    _refresh_private_checksum(private, "summary.json")

    public = tmp_path / "failed-cell-public"
    build_public_release(private, public)
    controlled_public = pd.read_parquet(
        public / "tables" / "controlled_metrics.parquet"
    )
    missing = controlled_public[
        (controlled_public["q"] == 0.5)
        & (controlled_public["d"] == 1.0)
        & (
            controlled_public["metric"]
            == "unweighted_association_times_weighted_use_score"
        )
    ].iloc[0]
    assert missing["repetitions_complete"] == 0
    assert pd.isna(missing["mean"])
    assert (public / "figures" / "proxy_dose.png").is_file()


def test_validator_rejects_private_png_metadata_even_with_fresh_checksum(
    public_release: Path,
    tmp_path: Path,
) -> None:
    from PIL.PngImagePlugin import PngInfo

    corrupted = tmp_path / "png-metadata"
    shutil.copytree(public_release, corrupted)
    path = corrupted / "figures" / "runtime.png"
    with Image.open(path) as opened:
        pixels = opened.copy()
    metadata = PngInfo()
    metadata.add_text("person_tokens", "private-payload")
    pixels.save(path, pnginfo=metadata)
    _refresh_public_checksum(corrupted, "figures/runtime.png")

    with pytest.raises(ReleaseValidationError, match="contains metadata"):
        validate_public_release(corrupted)


def test_canonical_source_provenance_accepts_dictionary_source() -> None:
    sha = "a" * 64
    source = {
        "schema_version": "1.0",
        "kind": "exactkan_acs_canonical_ingestion_manifest",
        "protocol_sha256": sha,
        "category_dictionary_sha256": sha,
        "category_dictionary_source": {
            "filename": "dictionary.json",
            "sha256": sha,
            "size": 123,
            "registered_url_sha256": sha,
            "last_modified": "Tue, 18 Aug 2026 00:00:00 GMT",
        },
        "category_codes_sha256": sha,
        "split_test_vectors": {"filename": "vectors.json", "sha256": sha, "size": 1},
        "sources": [
            {"state": state, "archive_sha256": sha} for state in ("CA", "TX", "IN", "NY")
        ],
        "artifacts": [],
        "state_receipts": [],
        "artifact_set_sha256": sha,
    }
    environment = json.loads(
        (
            Path(__file__).parents[1]
            / "benchmark"
            / "environments"
            / "acs_confirmatory_macos_arm64.json"
        ).read_text(encoding="utf-8")
    )

    release_api._validate_provenance_inputs(source, environment)


def _invalidation_private_run(
    tmp_path: Path,
    *,
    reason_code: str,
) -> Path:
    protocol = derive_synthetic_smoke_protocol(
        json.loads(BASE_PROTOCOL.read_text(encoding="utf-8")),
        model_seeds=(91_001,),
        proxy_seeds=(92_001,),
        association_levels=(0.5, 0.95),
        dose_levels=(0.0, 1.0),
        maximum_epochs=1,
    )
    protocol_path = tmp_path / "smoke_protocol.json"
    protocol_path.write_text(json.dumps(protocol) + "\n", encoding="utf-8")
    private = tmp_path / "private-invalidation"
    private.mkdir()
    (private / "frozen_protocol.json").write_bytes(protocol_path.read_bytes())
    failed = reason_code == "CHECKPOINT_INCOMPLETE"
    if failed:
        (private / "checkpoint_manifest.json").write_text(
            json.dumps(
                {
                    "entries": [
                        {
                            "seed": 91_001,
                            "status": "failed",
                            "error": "PRIVATE /secret/path must never be public",
                        }
                    ]
                }
            )
            + "\n",
            encoding="utf-8",
        )
    record_pre_evaluation_invalidation(
        protocol_path,
        private,
        stage="training" if failed else "preunlock_verification",
        reason_code=reason_code,
        failed_training_seeds=(91_001,) if failed else (),
    )
    return private


def test_checkpoint_failure_has_safe_complete_na_publication(tmp_path: Path) -> None:
    private = _invalidation_private_run(
        tmp_path,
        reason_code="CHECKPOINT_INCOMPLETE",
    )
    public = tmp_path / "public-checkpoint-failure"
    result = build_public_invalidation_release(private, public)
    assert result.release_artifacts_complete is True
    validate_public_invalidation_release(public)
    summary = json.loads((public / "release_summary.json").read_text())
    assert summary["decision"] == "PROTOCOL_INVALIDATED"
    assert summary["held_out_evaluation_opened"] is False
    base = pd.read_parquet(public / "tables/base_expected_grid.parquet")
    controlled = pd.read_parquet(
        public / "tables/controlled_expected_grid.parquet"
    )
    assert len(base) == 4 and len(controlled) == 4
    assert base[["cross_entropy", "roc_auc", "brier"]].isna().all().all()
    assert controlled[
        ["auditor_abs_phi", "auditor_valid_binary_toggle"]
    ].isna().all().all()
    public_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in public.rglob("*")
        if path.is_file() and path.suffix not in {".parquet"}
    )
    assert "PRIVATE" not in public_text
    assert "/secret/path" not in public_text

    invalidation_path = public / "protocol_invalidation.json"
    invalidation = json.loads(invalidation_path.read_text(encoding="utf-8"))
    invalidation["reason_code"] = "PUBLIC_PREUNLOCK_SEAL_DENIED"
    invalidation_path.write_text(json.dumps(invalidation) + "\n", encoding="utf-8")
    _refresh_public_checksum(public, "protocol_invalidation.json")
    with pytest.raises(ReleaseValidationError, match="invalid values"):
        validate_public_invalidation_release(public)


def test_preunlock_denial_publishes_without_normal_gate_files(tmp_path: Path) -> None:
    private = _invalidation_private_run(
        tmp_path,
        reason_code="PUBLIC_PREUNLOCK_SEAL_DENIED",
    )
    public = tmp_path / "public-preunlock-denial"
    build_public_invalidation_release(private, public)
    validate_public_invalidation_release(public)
    invalidation = json.loads(
        (public / "protocol_invalidation.json").read_text(encoding="utf-8")
    )
    assert invalidation["reason_code"] == "PUBLIC_PREUNLOCK_SEAL_DENIED"
    assert invalidation["failed_training_seeds"] == []
    assert not (public / "gate_results.json").exists()


def test_public_seal_timeline_requires_original_protocol_attachment_name(
    tmp_path: Path,
) -> None:
    frozen_base = json.loads(BASE_PROTOCOL.read_text(encoding="utf-8"))
    protocol = {
        "protocol_id": "exactkan-auditor-acs-income-confirmatory",
        "protocol_version": "1.0.0",
        "protocol_state": {
            "initial_publication_verification": frozen_base["protocol_state"][
                "initial_publication_verification"
            ]
        },
        "evaluation_lock": frozen_base["evaluation_lock"],
        "responsibility_and_funding": frozen_base["responsibility_and_funding"],
    }
    paths: dict[str, Path] = {}

    def write(name: str, payload: dict[str, object]) -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        paths[name] = path
        return path

    frozen = write("frozen_protocol.json", protocol)
    protocol_hash = hashlib.sha256(frozen.read_bytes()).hexdigest()
    first_time = "2026-08-18T08:00:00+00:00"
    second_time = "2026-08-18T09:00:00+00:00"
    initial_seal = {
        "protocol_sha256": protocol_hash,
        "code_commit": "c" * 40,
        "code_tag": "acs-v1",
        "dependency_lock_sha256": "d" * 64,
        "container_or_environment_sha256": "e" * 64,
        "trusted_timestamp_utc": first_time,
        "timestamp_record_url_or_doi": "https://doi.org/10.5281/zenodo.101",
        "author_data_access_attestation": "registered",
        "protocol_id": protocol["protocol_id"],
        "protocol_version": protocol["protocol_version"],
        "publication_verification_transport": "official_network",
    }
    seal_path = write("acs_initial_seal_manifest.json", initial_seal)
    allowlist = protocol["protocol_state"]["initial_publication_verification"][
        "attachment_allowlist"
    ]
    attachment_hashes = {
        name: (protocol_hash if index == 0 else f"{index + 1:x}" * 64)[:64]
        for index, name in enumerate(allowlist)
    }
    attachment_sizes = {
        name: (frozen.stat().st_size if index == 0 else index + 1)
        for index, name in enumerate(allowlist)
    }
    attachment_urls = {
        name: f"https://zenodo.org/api/records/101/files/{name}/content"
        for name in allowlist
    }
    initial_api = {
        "id": 101,
        "doi": "10.5281/zenodo.101",
        "created": first_time,
        "status": "published",
        "state": "done",
        "submitted": True,
        "access_right": "open",
        "metadata": {
            "creators": [
                {
                    "name": "Rafael Asorey Cacheda",
                    "orcid": "0000-0003-0722-4181",
                }
            ],
            "related_identifiers": [
                {
                    "relation": "IsSupplementTo",
                    "identifier": "10.5281/zenodo.21533619",
                }
            ],
            "license": {"id": "cc-zero"},
        },
        "files": [
            {
                "key": name,
                "size": attachment_sizes[name],
                "checksum": f"sha256:{attachment_hashes[name]}",
                "links": {"self": attachment_urls[name]},
            }
            for name in allowlist
        ],
    }
    initial_api_path = write("acs_initial_zenodo_record.json", initial_api)
    initial_evidence = {
        "schema_version": "1.0",
        "kind": "exactkan_acs_initial_zenodo_evidence",
        "provider": "Zenodo",
        "zenodo_record_id": 101,
        "zenodo_doi": "10.5281/zenodo.101",
        "published_utc": first_time,
        "api_snapshot_filename": initial_api_path.name,
        "api_response_sha256": hashlib.sha256(initial_api_path.read_bytes()).hexdigest(),
        "api_response_size": initial_api_path.stat().st_size,
        "attachments": [
            {
                "filename": name,
                "sha256": attachment_hashes[name],
                "size": attachment_sizes[name],
                "provider_checksum": f"sha256:{attachment_hashes[name]}",
                "download_url_sha256": hashlib.sha256(
                    attachment_urls[name].encode("utf-8")
                ).hexdigest(),
            }
            for name in allowlist
        ],
        "creator_name": "Rafael Asorey Cacheda",
        "creator_orcid": "https://orcid.org/0000-0003-0722-4181",
        "relation_is_supplement_to": "10.5281/zenodo.21533619",
        "license": "CC0-1.0",
        "access": "public",
        "verification_transport": "official_network",
    }
    initial_evidence_path = write(
        "acs_initial_zenodo_evidence.json", initial_evidence
    )
    preunlock_manifest = {
        "schema_version": "1.0",
        "kind": "exactkan_acs_preunlock_seal_manifest",
        "protocol": {"sha256": protocol_hash},
        "initial_seal_manifest": {
            "sha256": hashlib.sha256(seal_path.read_bytes()).hexdigest()
        },
        "code": {"commit": "c" * 40, "tag": "acs-v1"},
        "dependency_lock": {},
        "environment_manifest": {},
        "ingestion_manifest": {},
        "source_manifest": {},
        "preprocessor_manifest": {},
        "checkpoint_manifest": {
            "sha256": "a" * 64,
            "checkpoint_set_sha256": "b" * 64,
        },
        "checkpoints": [],
        "split_test_vectors": {},
        "access_ledger": {},
    }
    preunlock_path = write(
        "acs_preunlock_seal_manifest.json", preunlock_manifest
    )
    preunlock_url = (
        "https://zenodo.org/api/records/202/files/"
        "acs_preunlock_seal_manifest.json/content"
    )
    preunlock_api_path = write(
        "preunlock_evidence/acs_preunlock_zenodo_record.json",
        {
            "id": 202,
            "doi": "10.5281/zenodo.202",
            "created": second_time,
            "status": "published",
            "state": "done",
            "submitted": True,
            "access_right": "open",
            "metadata": {
                "access_right": "open",
                "creators": [
                    {
                        "name": "Rafael Asorey Cacheda",
                        "orcid": "0000-0003-0722-4181",
                    }
                ],
                "related_identifiers": [
                    {
                        "relation": "IsSupplementTo",
                        "identifier": "10.5281/zenodo.21533619",
                    }
                ],
                "license": {"id": "cc-zero"},
            },
            "files": [
                {
                    "key": "acs_preunlock_seal_manifest.json",
                    "size": preunlock_path.stat().st_size,
                    "checksum": f"sha256:{hashlib.sha256(preunlock_path.read_bytes()).hexdigest()}",
                    "links": {"self": preunlock_url},
                }
            ],
        },
    )
    preunlock_hash = hashlib.sha256(preunlock_path.read_bytes()).hexdigest()
    preunlock_evidence = {
        "schema_version": "1.0",
        "kind": "exactkan_acs_preunlock_zenodo_evidence",
        "provider": "Zenodo",
        "zenodo_record_id": 202,
        "zenodo_doi": "10.5281/zenodo.202",
        "record_api_url": "https://zenodo.org/api/records/202",
        "published_utc": second_time,
        "publication_date": "2026-08-18",
        "preunlock_manifest_sha256": preunlock_hash,
        "attached_manifest_sha256": preunlock_hash,
        "attached_manifest_size": preunlock_path.stat().st_size,
        "attachment_filename": "acs_preunlock_seal_manifest.json",
        "attachment_url_sha256": hashlib.sha256(
            preunlock_url.encode("utf-8")
        ).hexdigest(),
        "attachment_provider_checksum": f"sha256:{preunlock_hash}",
        "api_snapshot_filename": preunlock_api_path.name,
        "api_response_sha256": hashlib.sha256(preunlock_api_path.read_bytes()).hexdigest(),
        "api_response_size": preunlock_api_path.stat().st_size,
        "creator_name": "Rafael Asorey Cacheda",
        "creator_orcid": "https://orcid.org/0000-0003-0722-4181",
        "relation_is_supplement_to": "10.5281/zenodo.21533619",
        "license": "CC0-1.0",
        "access": "public",
        "verification_transport": "official_network",
    }
    preunlock_evidence_path = write(
        "preunlock_evidence/acs_preunlock_zenodo_evidence.json",
        preunlock_evidence,
    )
    token_unsigned = {
        "schema_version": "1.0",
        "kind": "one_way_test_release",
        "created_utc": second_time,
        "synthetic_smoke": False,
        "protocol_raw_sha256": protocol_hash,
        "protocol_canonical_seal_sha256": protocol_hash,
        "registered_training_seeds": [],
        "artifact_sha256": {},
        "published_preunlock_seal": {
            "manifest_sha256": preunlock_hash,
            "public_evidence_sha256": hashlib.sha256(
                preunlock_evidence_path.read_bytes()
            ).hexdigest(),
            "checkpoint_manifest_sha256": "a" * 64,
            "checkpoint_set_sha256": "b" * 64,
            "ingestion_manifest_sha256": "c" * 64,
            "ledger_snapshot_head_sha256": "d" * 64,
            "evidence_ledger_entry_sha256": "e" * 64,
        },
    }
    token = dict(token_unsigned)
    token["token_sha256"] = hashlib.sha256(
        json.dumps(
            token_unsigned,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    token_path = write("test_release_token.json", token)
    inputs = {
        "frozen_protocol.json": frozen,
        "acs_initial_seal_manifest.json": seal_path,
        "acs_initial_zenodo_evidence.json": initial_evidence_path,
        "acs_initial_zenodo_record.json": initial_api_path,
        "acs_preunlock_seal_manifest.json": preunlock_path,
        "preunlock_evidence/acs_preunlock_zenodo_evidence.json": (
            preunlock_evidence_path
        ),
        "preunlock_evidence/acs_preunlock_zenodo_record.json": preunlock_api_path,
        "test_release_token.json": token_path,
    }
    timeline = release_api._validated_public_seal_timeline(inputs, protocol)
    assert timeline["status"] == "verified_public_sequence"

    canonical_preunlock_api = json.loads(
        preunlock_api_path.read_text(encoding="utf-8")
    )

    def rewrite_preunlock_chain(
        evidence_payload: dict[str, object],
        api_payload: dict[str, object],
    ) -> None:
        write("preunlock_evidence/acs_preunlock_zenodo_record.json", api_payload)
        evidence_payload["api_response_sha256"] = hashlib.sha256(
            preunlock_api_path.read_bytes()
        ).hexdigest()
        evidence_payload["api_response_size"] = preunlock_api_path.stat().st_size
        write(
            "preunlock_evidence/acs_preunlock_zenodo_evidence.json",
            evidence_payload,
        )
        token_unsigned["published_preunlock_seal"][
            "public_evidence_sha256"
        ] = hashlib.sha256(preunlock_evidence_path.read_bytes()).hexdigest()
        refreshed_token = dict(token_unsigned)
        refreshed_token["token_sha256"] = hashlib.sha256(
            json.dumps(
                token_unsigned,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        write("test_release_token.json", refreshed_token)

    wrong_preunlock_orcid = copy.deepcopy(preunlock_evidence)
    wrong_preunlock_orcid["creator_orcid"] = (
        "https://orcid.org/0000-0000-0000-0000"
    )
    rewrite_preunlock_chain(wrong_preunlock_orcid, canonical_preunlock_api)
    with pytest.raises(ReleaseValidationError, match="identity/policy differs"):
        release_api._validated_public_seal_timeline(inputs, protocol)

    wrong_preunlock_relation = copy.deepcopy(preunlock_evidence)
    wrong_preunlock_relation["relation_is_supplement_to"] = "10.9999/fake"
    rewrite_preunlock_chain(wrong_preunlock_relation, canonical_preunlock_api)
    with pytest.raises(ReleaseValidationError, match="identity/policy differs"):
        release_api._validated_public_seal_timeline(inputs, protocol)

    missing_api_metadata = copy.deepcopy(canonical_preunlock_api)
    missing_api_metadata.pop("metadata")
    rewrite_preunlock_chain(copy.deepcopy(preunlock_evidence), missing_api_metadata)
    with pytest.raises(ReleaseValidationError, match="API metadata is missing"):
        release_api._validated_public_seal_timeline(inputs, protocol)

    rewrite_preunlock_chain(
        copy.deepcopy(preunlock_evidence),
        canonical_preunlock_api,
    )

    wrong_orcid = copy.deepcopy(initial_evidence)
    wrong_orcid["creator_orcid"] = "https://orcid.org/0000-0000-0000-0000"
    write("acs_initial_zenodo_evidence.json", wrong_orcid)
    with pytest.raises(ReleaseValidationError, match="identity/policy differs"):
        release_api._validated_public_seal_timeline(inputs, protocol)

    initial_evidence["attachments"][0]["filename"] = "frozen_protocol.json"
    write("acs_initial_zenodo_evidence.json", initial_evidence)
    with pytest.raises(ReleaseValidationError, match="allowlist differs"):
        release_api._validated_public_seal_timeline(inputs, protocol)
