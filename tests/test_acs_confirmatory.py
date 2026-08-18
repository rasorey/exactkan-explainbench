from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import exact_kan.audit as audit_api
import exact_kan.acs_confirmatory as confirmatory_api
from exact_kan.acs_confirmatory import (
    EvaluationFrame,
    PhaseOrderError,
    ProtocolIntegrityError,
    SyntheticSmokeProvider,
    create_unlock_token,
    derive_synthetic_smoke_protocol,
    load_and_validate_protocol,
    record_pre_evaluation_invalidation,
    run_evaluate_phase,
    run_train_phase,
)


BASE_PROTOCOL = (
    Path(__file__).parents[1]
    / "benchmark"
    / "protocols"
    / "acs_income_confirmatory_v1.json"
)


def _smoke_protocol(tmp_path: Path) -> Path:
    base = json.loads(BASE_PROTOCOL.read_text(encoding="utf-8"))
    payload = derive_synthetic_smoke_protocol(
        base,
        model_seeds=(91_001,),
        proxy_seeds=(92_001,),
        association_levels=(0.5, 0.95),
        dose_levels=(0.0, 1.0),
        hidden_widths=(8, 4),
        maximum_epochs=1,
    )
    path = tmp_path / "synthetic_smoke_protocol.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture(scope="module")
def smoke_gate_records(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    directory = tmp_path_factory.mktemp("acs-confirmatory-gate-records")
    protocol_path = _smoke_protocol(directory)
    output = directory / "run"
    provider = SyntheticSmokeProvider(households=64)
    run_train_phase(protocol_path, output, provider, synthetic_smoke=True)
    create_unlock_token(protocol_path, output, synthetic_smoke=True)
    run_evaluate_phase(
        protocol_path,
        output,
        provider,
        synthetic_smoke=True,
        batch_size=256,
    )

    def records(name: str) -> list[dict[str, object]]:
        return [
            json.loads(line)
            for line in (output / "records" / name)
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    return (
        json.loads(protocol_path.read_text(encoding="utf-8")),
        records("base.jsonl"),
        records("controlled.jsonl"),
        records("fairness_reproduction.jsonl"),
    )


def test_frozen_protocol_requires_external_seal() -> None:
    with pytest.raises(ProtocolIntegrityError, match="external seal"):
        load_and_validate_protocol(BASE_PROTOCOL)


def test_frozen_protocol_records_author_attestation_and_external_markers() -> None:
    payload = json.loads(BASE_PROTOCOL.read_text(encoding="utf-8"))
    state = payload["protocol_state"]
    attestation = (
        "Declaro que, antes del sello público inicial, no he descargado, abierto, "
        "inspeccionado ni utilizado —dentro ni fuera de este flujo— filas, "
        "etiquetas, conteos, distribuciones o métricas de las particiones de "
        "evaluación ACS 2018 1-year definidas en el protocolo: CA-test, TX, IN "
        "y NY."
    )

    assert payload["protocol_version"] == "1.0.0"
    assert state["label"] == "FROZEN_PREREGISTERED"
    assert state["frozen"] is True
    assert state["preregistered"] is True
    assert state["confirmatory"] is True
    assert attestation in state["data_access_during_this_workflow"]
    assert set(state["seal_required_fields"].values()) == {
        "RECORDED_IN_SEAL_MANIFEST"
    }


def test_smoke_protocol_is_explicitly_nonconfirmatory(tmp_path: Path) -> None:
    protocol = _smoke_protocol(tmp_path)
    bundle = load_and_validate_protocol(protocol, synthetic_smoke=True)

    assert bundle.smoke is True
    assert bundle.payload["protocol_state"]["confirmatory"] is False
    assert bundle.payload["protocol_state"]["preregistered"] is False
    assert bundle.payload["controlled_proxy_oracle"]["total_controlled_runs"] == 4


def test_confirmatory_mode_rejects_custom_provider_before_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProvider:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def source_manifest(self) -> dict[str, object]:
            self.calls.append("source_manifest")
            return {}

        def development(self) -> object:
            self.calls.append("development")
            return object()

    payload = json.loads(BASE_PROTOCOL.read_text(encoding="utf-8"))
    bundle = confirmatory_api.ProtocolBundle(
        path=BASE_PROTOCOL,
        payload=payload,
        raw_sha256="a" * 64,
        canonical_seal_sha256="b" * 64,
        smoke=False,
        external_seal={},
    )
    monkeypatch.setattr(
        confirmatory_api,
        "load_and_validate_protocol",
        lambda *args, **kwargs: bundle,
    )
    provider = FakeProvider()

    with pytest.raises(ProtocolIntegrityError, match="concrete guarded provider"):
        run_train_phase(BASE_PROTOCOL, tmp_path / "run", provider)
    assert provider.calls == []


def test_torch_thread_settings_are_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = {
        "intraop_threads_at_capture": confirmatory_api.torch.get_num_threads(),
        "interop_threads_at_capture": confirmatory_api.torch.get_num_interop_threads(),
    }
    confirmatory_api._validate_torch_thread_settings(runtime)
    monkeypatch.setattr(confirmatory_api.torch, "get_num_threads", lambda: 999)
    with pytest.raises(ProtocolIntegrityError, match="intraop_threads_at_capture"):
        confirmatory_api._validate_torch_thread_settings(runtime)


def test_evaluation_is_denied_before_release_without_calling_provider(
    tmp_path: Path,
) -> None:
    protocol = _smoke_protocol(tmp_path)
    provider = SyntheticSmokeProvider(households=64)

    with pytest.raises(PhaseOrderError, match="release token"):
        run_evaluate_phase(
            protocol,
            tmp_path / "run",
            provider,
            synthetic_smoke=True,
        )

    assert "evaluation" not in provider.calls


def test_complete_synthetic_smoke_exercises_all_gates_and_writes_no_rows(
    tmp_path: Path,
) -> None:
    protocol = _smoke_protocol(tmp_path)
    output = tmp_path / "run"
    provider = SyntheticSmokeProvider(households=64)

    training = run_train_phase(
        protocol,
        output,
        provider,
        synthetic_smoke=True,
    )
    assert training.expected_models == training.completed_models == 1
    assert training.failed_models == 0
    assert provider.calls == ["source_manifest", "development"]

    checkpoint_manifest = json.loads(
        (output / "checkpoint_manifest.json").read_text(encoding="utf-8")
    )
    assert len(checkpoint_manifest["entries"]) == 1
    assert len(checkpoint_manifest["checkpoints"]) == 1
    assert checkpoint_manifest["entries"][0]["status"] == "complete"
    assert (output / "split_algorithm_test_vectors.json").is_file()
    assert (output / "category_dictionary_manifest.json").is_file()

    release = create_unlock_token(protocol, output, synthetic_smoke=True)
    assert release.is_file()
    result = run_evaluate_phase(
        protocol,
        output,
        provider,
        synthetic_smoke=True,
        batch_size=256,
    )

    assert provider.calls == ["source_manifest", "development", "evaluation"]
    assert result.decision == "SMOKE_PASS"
    assert result.practical_decision == "PRACTICAL_PASS"
    assert result.base_records == 4
    assert result.controlled_records == 4
    assert result.full_audits == 6

    gates = json.loads((output / "gate_results.json").read_text(encoding="utf-8"))
    assert gates["hypotheses"] == {
        "H1": True,
        "H2": True,
        "H3": True,
        "H4": True,
    }
    assert gates["coverage"] == {
        "base_expected": 4,
        "base_observed": 4,
        "base_identities_exact": True,
        "controlled_expected": 4,
        "controlled_observed": 4,
        "controlled_identities_exact": True,
        "fairness_expected": 5,
        "fairness_observed": 5,
        "fairness_identities_exact": True,
    }

    controlled = [
        json.loads(line)
        for line in (output / "records" / "controlled.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(controlled) == 4
    maximum = next(
        item
        for item in controlled
        if item.get("auditor_proxy_rank_nonprotected") is not None
    )
    assert maximum["auditor_proxy_rank_nonprotected"] <= 3
    assert maximum["auditor_proxy_score_method"] == "valid_binary_category_toggle"
    assert maximum["method"] == "valid_binary_category_toggle"
    assert maximum["sample_count"] == maximum["row_count"]
    assert maximum["auditor_toggle_margin_oracle_abs_error"] <= 1e-10
    assert maximum["independent_toggle_oracle_max_abs_error"] <= 1e-10
    assert maximum["phi_abs_error"] <= 1e-10
    assert maximum["full_auditor_proxy"]["association_oracle_abs_error"] <= 1e-10
    assert maximum["full_auditor_proxy"]["weighted_score_oracle_abs_error"] <= 1e-10
    assert maximum["full_auditor_proxy"]["score_association_basis"] == (
        "unweighted_group_association"
    )
    assert maximum["full_auditor_proxy"]["weighted_group_association"] != pytest.approx(
        maximum["full_auditor_proxy"]["group_association"]
    )
    assert maximum["full_auditor_proxy"][
        "weighted_absolute_margin_proxy_score"
    ] == pytest.approx(
        maximum["full_auditor_proxy"]["group_association"]
        * maximum["full_auditor_proxy"]["weighted_valid_toggle_margin"]
    )

    base = [
        json.loads(line)
        for line in (output / "records" / "base.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    point = base[0]["natural_observational_metrics"]["point_estimates"]
    assert set(point).issuperset(
        {
            "weighted_cross_entropy",
            "weighted_roc_auc",
            "weighted_brier_score",
            "weighted_accuracy",
            "weighted_selection_rate",
        }
    )
    assert base[0]["audit"]["backend"] == "exact_relu_kan"
    assert base[0]["audit"]["exactness"] == "algebraically_exact"
    assert base[0]["audit"]["sampling"]["global_case_count"] == base[0][
        "audit"
    ]["sampling"]["validation_case_count"]

    fairness = [
        json.loads(line)
        for line in (output / "records" / "fairness_reproduction.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(fairness) == 5
    assert all(item["group_comparisons"] == 29 for item in fairness)

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["release_artifacts_complete"] is False
    records_manifest = json.loads(
        (output / "records" / "MANIFEST.json").read_text(encoding="utf-8")
    )
    assert records_manifest["classification"] == (
        "PRIVATE_INTERNAL_NOT_FOR_PUBLICATION"
    )

    for name in ("base.jsonl", "controlled.jsonl", "full_audit.jsonl"):
        text = (output / "records" / name).read_text(encoding="utf-8")
        assert "2018HU" not in text
        assert "person_tokens" not in text
        assert "household_tokens" not in text
        assert "SERIALNO" not in text
    assert (output / "SHA256SUMS").is_file()


def test_broken_auditor_toggle_primitive_fails_h2_and_h3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol = _smoke_protocol(tmp_path)
    output = tmp_path / "run"
    provider = SyntheticSmokeProvider(households=64)
    original = audit_api.categorical_toggle_metrics

    def broken_toggle(*args: object, **kwargs: object) -> dict[str, object]:
        result = original(*args, **kwargs)
        for name in tuple(result):
            if "toggle_" in name:
                result[name] = 0.0
        return result

    monkeypatch.setattr(audit_api, "categorical_toggle_metrics", broken_toggle)
    run_train_phase(protocol, output, provider, synthetic_smoke=True)
    create_unlock_token(protocol, output, synthetic_smoke=True)
    result = run_evaluate_phase(
        protocol,
        output,
        provider,
        synthetic_smoke=True,
        batch_size=256,
    )

    assert result.decision == "SMOKE_FAIL"
    gates = json.loads((output / "gate_results.json").read_text(encoding="utf-8"))
    assert gates["hypotheses"]["H2"] is False
    assert gates["hypotheses"]["H3"] is False


def test_full_audit_coverage_rejects_one_local_case() -> None:
    compact = {
        "backend": "exact_relu_kan",
        "exactness": "algebraically_exact",
        "sampling": {
            "local_case_selection": "explicit_indices",
            "local_case_count": 1,
            "global_case_selection": "explicit_indices",
            "global_case_count": 8_193,
            "validation_case_selection": "explicit_indices",
            "validation_case_count": 8_193,
        },
        "validation": {
            "round_trip_state_tensors_equal": True,
            "observed_rows": 8_193,
        },
        "expected_coverage": {
            "row_count": 10_000,
            "available_household_count": 100,
            "registered_local_case_target": 32,
            "local_case_count": 32,
            "registered_global_row_target": 8_192,
            "global_minimum_row_count": 8_192,
            "global_case_count": 8_193,
            "validation_case_count": 8_193,
            "global_household_complete": True,
            "local_indices_unique": True,
            "global_indices_unique": True,
        },
    }

    assert not confirmatory_api._full_audit_coverage_pass(
        compact,
        {"case_count": 1},
    )

    truncated = copy.deepcopy(compact)
    truncated["sampling"].update(
        {
            "local_case_count": 1,
            "global_case_count": 10,
            "validation_case_count": 10,
        }
    )
    truncated["validation"]["observed_rows"] = 10
    truncated["expected_coverage"].update(
        {
            "row_count": 10,
            "available_household_count": 1,
            "local_case_count": 1,
            "global_case_count": 10,
            "validation_case_count": 10,
        }
    )
    assert not confirmatory_api._full_audit_coverage_pass(
        truncated,
        {"case_count": 1},
    )


def test_smoke_materializes_absent_registered_sex_level(tmp_path: Path) -> None:
    class MissingLevelProvider(SyntheticSmokeProvider):
        def evaluation(
            self,
            release_token: dict[str, object],
        ) -> dict[str, EvaluationFrame]:
            result = dict(super().evaluation(release_token))
            tx = result["TX"]
            kept = [
                index
                for index, value in enumerate(tx.frame["SEX"].tolist())
                if int(value) == 1
            ]
            result["TX"] = EvaluationFrame(
                state=tx.state,
                frame=tx.frame.iloc[kept].copy(),
                person_tokens=tuple(tx.person_tokens[index] for index in kept),
                household_tokens=tuple(tx.household_tokens[index] for index in kept),
            )
            return result

    protocol = _smoke_protocol(tmp_path)
    output = tmp_path / "run"
    provider = MissingLevelProvider(households=64)
    run_train_phase(protocol, output, provider, synthetic_smoke=True)
    create_unlock_token(protocol, output, synthetic_smoke=True)
    result = run_evaluate_phase(
        protocol,
        output,
        provider,
        synthetic_smoke=True,
        batch_size=256,
    )

    assert result.decision == "SMOKE_PASS"
    fairness = [
        json.loads(line)
        for line in (output / "records" / "fairness_reproduction.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    tx_record = next(item for item in fairness if item.get("split") == "TX")
    assert tx_record["status"] == "pass"
    assert tx_record["group_comparisons"] == 29


def test_gate_decisions_reject_adversarial_record_corruption(
    smoke_gate_records: tuple[
        dict[str, object],
        list[dict[str, object]],
        list[dict[str, object]],
        list[dict[str, object]],
    ],
) -> None:
    protocol, base, controlled, fairness = smoke_gate_records

    def evaluate(
        candidate_base: list[dict[str, object]],
        candidate_controlled: list[dict[str, object]],
        candidate_fairness: list[dict[str, object]],
        *,
        synthetic_smoke: bool = True,
        candidate_protocol: dict[str, object] = protocol,
    ) -> dict[str, object]:
        return confirmatory_api._evaluate_gates(
            candidate_protocol,
            candidate_base,
            candidate_controlled,
            candidate_fairness,
            expected_base=len(candidate_base),
            expected_controlled=len(candidate_controlled),
            synthetic_smoke=synthetic_smoke,
        )

    assert all(evaluate(base, controlled, fairness)["hypotheses"].values())

    approximate = copy.deepcopy(base)
    approximate[0]["audit"]["backend"] = "approximate_autograd"
    approximate[0]["fidelity"]["normalized_output_error"] = 0.0
    assert evaluate(approximate, controlled, fairness)["hypotheses"]["H1"] is False

    incomplete_rows = copy.deepcopy(base)
    incomplete_rows[0]["fidelity"]["rows_covered"] -= 1
    assert evaluate(incomplete_rows, controlled, fairness)["hypotheses"]["H1"] is False

    one_local = copy.deepcopy(base)
    one_local[0]["audit"]["sampling"]["local_case_count"] = 1
    one_local[0]["inside_region"]["case_count"] = 1
    assert evaluate(one_local, controlled, fairness)["hypotheses"]["H1"] is False

    broken_grid = copy.deepcopy(controlled)
    broken_grid[-1] = copy.deepcopy(broken_grid[0])
    assert evaluate(base, broken_grid, fairness)["hypotheses"]["H2"] is False

    duplicated_base = copy.deepcopy(base)
    duplicated_base[1] = copy.deepcopy(duplicated_base[0])
    assert evaluate(duplicated_base, controlled, fairness)["hypotheses"]["H1"] is False

    wrong_seed = copy.deepcopy(controlled)
    wrong_seed[0]["training_seed"] = int(wrong_seed[0]["training_seed"]) + 1
    assert evaluate(base, wrong_seed, fairness)["hypotheses"]["H2"] is False
    wrong_proxy_seed = copy.deepcopy(controlled)
    wrong_proxy_seed[0]["proxy_seed"] = int(wrong_proxy_seed[0]["proxy_seed"]) + 1
    assert evaluate(base, wrong_proxy_seed, fairness)["hypotheses"]["H2"] is False

    wrong_base_kind = copy.deepcopy(base)
    wrong_base_kind[0]["kind"] = "not_base"
    assert evaluate(wrong_base_kind, controlled, fairness)["hypotheses"]["H1"] is False
    wrong_controlled_kind = copy.deepcopy(controlled)
    wrong_controlled_kind[0]["kind"] = "not_controlled"
    wrong_kind_result = evaluate(base, wrong_controlled_kind, fairness)
    assert wrong_kind_result["hypotheses"]["H1"] is False
    assert wrong_kind_result["hypotheses"]["H2"] is False
    assert wrong_kind_result["hypotheses"]["H3"] is False

    missing_full_proxy = copy.deepcopy(controlled)
    sentinel = next(item for item in missing_full_proxy if "full_audit" in item)
    sentinel.pop("full_auditor_proxy")
    missing_proxy_result = evaluate(base, missing_full_proxy, fairness)
    assert missing_proxy_result["hypotheses"]["H1"] is False
    assert missing_proxy_result["hypotheses"]["H2"] is False

    wrong_score_basis = copy.deepcopy(controlled)
    scored_sentinel = next(
        item for item in wrong_score_basis if "full_auditor_proxy" in item
    )
    scored_sentinel["full_auditor_proxy"]["score_association_basis"] = (
        "weighted_group_association"
    )
    assert evaluate(base, wrong_score_basis, fairness)["hypotheses"]["H2"] is False

    moved_rank = copy.deepcopy(controlled)
    ranked = next(
        item
        for item in moved_rank
        if item.get("auditor_proxy_rank_nonprotected") is not None
    )
    displaced = next(
        item
        for item in moved_rank
        if item is not ranked and item.get("full_audit") is not None
    )
    displaced["auditor_proxy_rank_nonprotected"] = ranked[
        "auditor_proxy_rank_nonprotected"
    ]
    displaced["auditor_proxy_score_method"] = ranked[
        "auditor_proxy_score_method"
    ]
    ranked["auditor_proxy_rank_nonprotected"] = None
    ranked["auditor_proxy_score_method"] = None
    assert evaluate(base, moved_rank, fairness)["hypotheses"]["H2"] is False

    nonfinite = copy.deepcopy(controlled)
    nonfinite[0]["auditor_abs_phi"] = float("nan")
    positive_d = next(item for item in nonfinite if float(item["d"]) > 0.0)
    positive_d[
        "weighted_valid_binary_toggle_mean_abs_explained_scalar_change"
    ] = float("nan")
    positive_d["weighted_valid_binary_toggle_mean_abs_score_change"] = float("nan")
    nonfinite_result = evaluate(base, nonfinite, fairness)
    assert nonfinite_result["hypotheses"]["H2"] is False
    assert nonfinite_result["hypotheses"]["H3"] is False

    def rank_records(bad_repetitions: int) -> list[dict[str, object]]:
        result = []
        for repetition in range(30):
            for source in controlled:
                item = copy.deepcopy(source)
                item["repetition"] = repetition
                item["training_seed"] = 1_000 + repetition
                item["proxy_seed"] = 2_000 + repetition
                if (
                    repetition < bad_repetitions
                    and item.get("auditor_proxy_rank_nonprotected") is not None
                ):
                    item["auditor_proxy_rank_nonprotected"] = 4
                result.append(item)
        return result

    three_bad = rank_records(3)
    four_bad = rank_records(4)
    rank_protocol = copy.deepcopy(protocol)
    rank_protocol["model_training"]["training_seeds"] = list(range(1_000, 1_030))
    rank_protocol["controlled_proxy_oracle"]["proxy_seeds"] = list(
        range(2_000, 2_030)
    )
    assert evaluate(
        [],
        three_bad,
        [],
        synthetic_smoke=False,
        candidate_protocol=rank_protocol,
    )["hypotheses"]["H2"]
    assert evaluate(
        [],
        four_bad,
        [],
        synthetic_smoke=False,
        candidate_protocol=rank_protocol,
    )["hypotheses"]["H2"] is False

    corruptions = (
        ("counts_equal", False),
        ("undefined_masks_equal", False),
        ("max_finite_rate_or_gap_abs_error", 1e-3),
    )
    for key, value in corruptions:
        corrupted_fairness = copy.deepcopy(fairness)
        corrupted_fairness[0][key] = value
        assert (
            evaluate(base, controlled, corrupted_fairness)["hypotheses"]["H4"]
            is False
        )

    duplicated_fairness = copy.deepcopy(fairness)
    duplicated_fairness[1] = copy.deepcopy(duplicated_fairness[0])
    assert (
        evaluate(base, controlled, duplicated_fairness)["hypotheses"]["H4"]
        is False
    )


def test_checkpoint_tampering_prevents_unlock(tmp_path: Path) -> None:
    protocol = _smoke_protocol(tmp_path)
    output = tmp_path / "run"
    provider = SyntheticSmokeProvider(households=64)
    run_train_phase(protocol, output, provider, synthetic_smoke=True)
    manifest = json.loads(
        (output / "checkpoint_manifest.json").read_text(encoding="utf-8")
    )
    checkpoint = output / manifest["entries"][0]["checkpoint"]
    with checkpoint.open("ab") as handle:
        handle.write(b"tamper")

    with pytest.raises(ProtocolIntegrityError, match="hash mismatch"):
        create_unlock_token(protocol, output, synthetic_smoke=True)


def test_checkpoint_projection_disagreement_prevents_unlock(tmp_path: Path) -> None:
    protocol = _smoke_protocol(tmp_path)
    output = tmp_path / "run"
    provider = SyntheticSmokeProvider(households=64)
    run_train_phase(protocol, output, provider, synthetic_smoke=True)
    manifest_path = output / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["checkpoints"][0]["manifest_sha256"] = "0" * 64
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ProtocolIntegrityError, match="projections differ"):
        create_unlock_token(protocol, output, synthetic_smoke=True)


def test_all_full_audit_failures_leave_every_stream_and_base_deviations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from exact_kan.acs_release import build_public_release, validate_public_release

    protocol = _smoke_protocol(tmp_path)
    output = tmp_path / "run"
    provider = SyntheticSmokeProvider(households=64)
    run_train_phase(protocol, output, provider, synthetic_smoke=True)
    create_unlock_token(protocol, output, synthetic_smoke=True)

    def fail_full_audit(*args: object, **kwargs: object) -> object:
        raise RuntimeError("private diagnostic that must not be public")

    monkeypatch.setattr(confirmatory_api, "_run_full_audit", fail_full_audit)
    result = run_evaluate_phase(
        protocol,
        output,
        provider,
        synthetic_smoke=True,
        batch_size=256,
    )
    assert result.decision == "SMOKE_FAIL"
    for relative in (
        "records/base.jsonl",
        "records/controlled.jsonl",
        "records/full_audit.jsonl",
        "records/fairness_reproduction.jsonl",
        "deviation_log.ndjson",
    ):
        assert (output / relative).is_file()
    assert (output / "records/full_audit.jsonl").read_text() == ""
    assert (output / "records/fairness_reproduction.jsonl").read_text() == ""
    deviations = [
        json.loads(line)
        for line in (output / "deviation_log.ndjson").read_text().splitlines()
    ]
    assert sum(item["kind"] == "base_evaluation_failure" for item in deviations) == 4
    public = tmp_path / "all-audits-failed-public"
    build_public_release(output, public)
    validate_public_release(public)


def test_failure_after_provider_return_creates_terminal_publicable_grid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from exact_kan.acs_release import (
        ReleaseValidationError,
        build_public_invalidation_release,
        validate_public_invalidation_release,
    )

    protocol = _smoke_protocol(tmp_path)
    output = tmp_path / "run"
    provider = SyntheticSmokeProvider(households=64)
    run_train_phase(protocol, output, provider, synthetic_smoke=True)
    create_unlock_token(protocol, output, synthetic_smoke=True)
    monkeypatch.setattr(
        confirmatory_api,
        "_prepare_evaluation_split",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("private path")),
    )

    with pytest.raises(RuntimeError, match="private path"):
        run_evaluate_phase(
            protocol,
            output,
            provider,
            synthetic_smoke=True,
            batch_size=256,
        )
    terminal = json.loads(
        (output / "protocol_terminal_failure.json").read_text(encoding="utf-8")
    )
    assert terminal["held_out_evaluation_opened"] is True
    assert terminal["reason_code"] == "POST_UNLOCK_EVALUATION_FAILURE"
    assert terminal["observed_before_terminal_failure"] == {
        "base_records": 0,
        "controlled_records": 0,
        "fairness_records": 0,
    }
    for name in (
        "base.jsonl",
        "controlled.jsonl",
        "full_audit.jsonl",
        "fairness_reproduction.jsonl",
    ):
        assert (output / "records" / name).is_file()
    public = tmp_path / "terminal-public"
    build_public_invalidation_release(output, public)
    validate_public_invalidation_release(public)
    summary = json.loads((public / "release_summary.json").read_text())
    assert summary["held_out_evaluation_opened"] is True
    (output / "test_release_token.json").unlink()
    with pytest.raises(
        ReleaseValidationError,
        match="post-unlock terminal release lacks its evaluation release receipt",
    ):
        build_public_invalidation_release(output, tmp_path / "terminal-without-receipt")


def test_pre_evaluation_invalidation_rejects_stage_mismatch_and_post_unlock(
    tmp_path: Path,
) -> None:
    protocol = _smoke_protocol(tmp_path)
    output = tmp_path / "run"
    provider = SyntheticSmokeProvider(households=64)
    run_train_phase(protocol, output, provider, synthetic_smoke=True)

    with pytest.raises(ValueError, match="stage/reason combination"):
        record_pre_evaluation_invalidation(
            protocol,
            output,
            stage="training",
            reason_code="PUBLIC_PREUNLOCK_SEAL_DENIED",
        )
    create_unlock_token(protocol, output, synthetic_smoke=True)
    with pytest.raises(PhaseOrderError, match="forbidden after unlock"):
        record_pre_evaluation_invalidation(
            protocol,
            output,
            stage="preunlock_verification",
            reason_code="PUBLIC_PREUNLOCK_SEAL_DENIED",
        )
