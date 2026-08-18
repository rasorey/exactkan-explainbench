from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from exact_kan import (
    AuditConfig,
    audit_model,
    categorical_group_association,
    categorical_toggle_metrics,
    write_audit_json,
)


def _biased_relu_model() -> nn.Sequential:
    dtype = torch.float64
    first = nn.Linear(3, 3, dtype=dtype)
    second = nn.Linear(3, 1, dtype=dtype)
    with torch.no_grad():
        first.weight.copy_(torch.eye(3, dtype=dtype))
        first.bias.copy_(torch.tensor([1.0, 0.2, 1.0], dtype=dtype))
        second.weight.copy_(torch.tensor([[1.5, 2.5, 0.1]], dtype=dtype))
        second.bias.fill_(-2.2)
    return nn.Sequential(first, nn.ReLU(), second).eval()


def _audit_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(71)
    merit = torch.randn(80, generator=generator, dtype=torch.float64)
    group = (torch.arange(80) % 2).long()
    proxy = group.double() + 0.08 * torch.randn(
        80, generator=generator, dtype=torch.float64
    )
    noise = torch.randn(80, generator=generator, dtype=torch.float64)
    inputs = torch.stack((merit, proxy, noise), dim=1)
    targets = (merit > 0).long()
    return inputs, targets, group


def test_exact_auditor_runs_all_sections_and_is_json_safe() -> None:
    inputs, targets, group = _audit_data()
    model = _biased_relu_model()
    result = audit_model(
        model,
        inputs,
        feature_names=("merito", "proxy_grupo", "ruido"),
        targets=targets,
        sensitive_features={"grupo": group},
        config=AuditConfig(
            local_samples=6,
            max_global_samples=80,
            max_validation_samples=40,
            bootstrap_replicates=30,
            top_features=3,
        ),
    )

    assert result.summary["backend"] == "exact_relu_kan"
    assert result.summary["exactness"] == "algebraically_exact"
    assert result.summary["explanation_fidelity_status"] == ("exacta_y_validada")
    assert result.summary["predictive_evaluation_status"] == (
        "disponible_con_etiquetas_binarias"
    )
    assert result.summary["fairness_evidence_level"] == (
        "observacional_con_etiquetas_y_subgrupos"
    )
    assert result.summary["target_encoding"] == ("binary_indicator_as_supplied")
    assert result.summary["target_positive_rate"] == float(
        targets.double().mean().item()
    )
    assert result.validation["round_trip_state_tensors_equal"]
    assert result.validation["path_completeness_max_abs_error"] < 1e-10
    assert result.local_explanations["case_count"] == 6
    assert result.local_explanations["exact"]
    assert result.fairness is not None
    assert result.fairness["status"] == "observational_subgroup_audit"
    group_report = result.fairness["intersectional"]["groups"][0]
    assert group_report["positives"] + group_report["negatives"] == group_report["n"]
    assert (
        group_report["wilson_intervals"]["metrics"]["selection_rate"]["denominator"]
        == group_report["n"]
    )
    assert result.fairness["bootstrap"]["is_parity_test"] is False
    assert result.proxies is not None
    assert result.proxies["method"] == "association_times_direct_baseline_intervention"
    top_proxy = result.proxies["attributes"][0]["top_input_candidates"][0]
    assert top_proxy["feature_name"] == "proxy_grupo"
    assert top_proxy["baseline_intervention_mean_abs_score_change"] > 0.0
    assert top_proxy["baseline_intervention_mean_abs_explained_scalar_change"] > 0.0

    serialized = result.to_dict()
    json.dumps(serialized, allow_nan=False)


def test_auditor_separates_weighted_and_unweighted_fairness_reports() -> None:
    inputs, targets, group = _audit_data()
    weights = torch.linspace(0.1, 8.0, len(inputs), dtype=torch.float64)
    result = audit_model(
        _biased_relu_model(),
        inputs,
        feature_names=("merito", "proxy_grupo", "ruido"),
        targets=targets,
        sample_weight=weights,
        sensitive_features={"grupo": group},
        config=AuditConfig(
            local_samples=3,
            max_global_samples=80,
            max_validation_samples=20,
            bootstrap_replicates=12,
            top_features=3,
        ),
    )

    weighting = result.summary["sample_weighting"]
    assert weighting["applied"] is True
    assert weighting["weight_sum"] == pytest.approx(float(weights.sum().item()))
    assert 0.0 < weighting["effective_sample_size"] < len(inputs)
    predictive = result.summary["predictive_metrics"]
    assert predictive["primary_estimand"] == "sample_weighted"
    assert predictive["weighted"]["sample_weighted"] is True
    assert predictive["unweighted"]["sample_weighted"] is False
    assert predictive["wilson_intervals"]["available"] is False

    assert result.fairness is not None
    fairness = result.fairness
    assert fairness["primary_estimand"] == "sample_weighted"
    assert fairness["weighted"] == {
        key: fairness[key]
        for key in (
            "attribute_names",
            "overall",
            "overall_wilson",
            "intersectional",
            "marginal",
            "bootstrap",
        )
    }
    assert fairness["unweighted"]["overall"]["sample_weighted"] is False
    assert fairness["overall"]["n"] == len(inputs)
    assert fairness["overall"]["weight_sum"] == pytest.approx(
        float(weights.sum().item())
    )
    assert fairness["overall_wilson"]["available"] is False
    assert fairness["unweighted"]["overall_wilson"]["available"] is True
    assert fairness["bootstrap"]["sample_weighted"] is True
    assert fairness["bootstrap"]["estimand"] == ("sample-weighted empirical mean")
    assert fairness["bootstrap"]["resampling_method"] == (
        "uniform case-resampling bootstrap with fixed row weights"
    )
    assert any(
        "preselección de proxies permanecen sin ponderar" in warning
        for warning in result.warnings
    )
    assert result.proxies is not None
    proxy_weighting = result.proxies["weighting"]
    assert proxy_weighting["applied"] is True
    assert proxy_weighting["weight_sum"] > 0.0
    proxy_candidate = result.proxies["attributes"][0]["top_input_candidates"][0]
    assert "weighted_group_association" in proxy_candidate
    assert "weighted_absolute_margin_proxy_score" in proxy_candidate
    json.dumps(result.to_dict(), allow_nan=False)


def test_auditor_validates_sample_weights_before_running() -> None:
    inputs, targets, _ = _audit_data()
    invalid_cases = (
        (torch.ones(len(inputs), 1), ValueError, "one-dimensional"),
        (torch.ones(len(inputs) - 1), ValueError, "one value per input row"),
        (torch.zeros(len(inputs)), ValueError, "positive sum"),
        (-torch.ones(len(inputs)), ValueError, "non-negative"),
    )
    for weights, error_type, message in invalid_cases:
        with pytest.raises(error_type, match=message):
            audit_model(
                _biased_relu_model(),
                inputs,
                targets=targets,
                sample_weight=weights,
                config=AuditConfig(local_samples=2, bootstrap_replicates=0),
            )


def test_auditor_uses_margin_for_two_logits_and_restores_training() -> None:
    dtype = torch.float64
    model = nn.Sequential(
        nn.Linear(2, 4, dtype=dtype),
        nn.ReLU(),
        nn.Linear(4, 2, dtype=dtype),
    )
    model.train()
    model[0].eval()
    training_states_before = [module.training for module in model.modules()]
    inputs = torch.randn(16, 2, dtype=dtype)

    result = audit_model(
        model,
        inputs,
        config=AuditConfig(
            local_samples=3,
            bootstrap_replicates=0,
            top_features=2,
        ),
    )

    assert [module.training for module in model.modules()] == (training_states_before)
    assert result.summary["backend"] == "exact_relu_kan"
    assert result.summary["explained_scalar"] == "logit[1] - logit[0]"


def test_auditor_rejects_ambiguous_multiclass_target() -> None:
    model = nn.Sequential(
        nn.Linear(2, 4, dtype=torch.float64),
        nn.ReLU(),
        nn.Linear(4, 3, dtype=torch.float64),
    ).eval()

    try:
        audit_model(
            model,
            torch.randn(8, 2, dtype=torch.float64),
            config=AuditConfig(
                output_index=0,
                positive_class_index=1,
                local_samples=2,
                bootstrap_replicates=0,
            ),
        )
    except ValueError as error:
        assert "multiclass model" in str(error)
    else:
        raise AssertionError(
            "a multiclass score must be wrapped as an explicit scalar target"
        )


def test_binary_nonmargin_explanation_must_match_audited_class() -> None:
    model = nn.Sequential(nn.Linear(2, 2, dtype=torch.float64)).eval()

    try:
        audit_model(
            model,
            torch.randn(8, 2, dtype=torch.float64),
            config=AuditConfig(
                output_index=0,
                positive_class_index=1,
                explain_binary_margin=False,
                local_samples=2,
                bootstrap_replicates=0,
            ),
        )
    except ValueError as error:
        assert "ambiguous binary target" in str(error)
    else:
        raise AssertionError(
            "the explained output must match the class used by the audit"
        )


def test_class_zero_targets_are_recoded_to_the_audited_positive_indicator() -> None:
    dtype = torch.float64
    model = nn.Sequential(nn.Linear(1, 2, dtype=dtype)).eval()
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[-1.0], [1.0]], dtype=dtype))
        model[0].bias.zero_()
    inputs = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]], dtype=dtype)
    class_ids = torch.tensor([0, 0, 1, 1])
    groups = torch.tensor([0, 1, 0, 1])

    result = audit_model(
        model,
        inputs,
        targets=class_ids,
        sensitive_features={"grupo": groups},
        config=AuditConfig(
            positive_class_index=0,
            local_samples=4,
            max_global_samples=4,
            max_validation_samples=4,
            bootstrap_replicates=0,
        ),
    )

    assert result.summary["explained_scalar"] == "logit[0] - logit[1]"
    assert result.summary["target_encoding"] == ("class_id_equals_positive_class_index")
    assert result.summary["target_positive_rate"] == 0.5
    assert result.summary["predictive_evaluation_status"] == (
        "disponible_con_etiquetas_binarias"
    )
    assert result.fairness is not None
    assert result.fairness["overall"]["accuracy"] == 1.0
    for case in result.local_explanations["cases"]:
        expected = int(class_ids[case["sample_index"]].item() == 0)
        assert case["target"] == expected


def test_boundary_ambiguity_degrades_technical_status() -> None:
    dtype = torch.float64
    model = nn.Sequential(
        nn.Linear(1, 1, dtype=dtype),
        nn.ReLU(),
        nn.Linear(1, 1, dtype=dtype),
    ).eval()
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.zero_()
        model[2].weight.fill_(1.0)
        model[2].bias.zero_()

    result = audit_model(
        model,
        torch.tensor([[0.0], [1.0]], dtype=dtype),
        baseline=torch.tensor([0.0], dtype=dtype),
        config=AuditConfig(
            local_samples=2,
            max_global_samples=2,
            max_validation_samples=2,
            bootstrap_replicates=0,
            boundary_policy="zero",
        ),
    )

    assert result.validation["positive_measure_boundary_segments"] > 0
    assert result.summary["technical_status"] == "exacto_con_ambiguedad_de_frontera"
    assert result.summary["explanation_fidelity_status"] == (
        "exacta_bajo_convencion_de_frontera"
    )
    assert not result.local_explanations["exact"]
    assert any(
        "no existe un gradiente ambiente ordinario único" in warning
        for warning in result.warnings
    )


def test_generic_backend_is_labelled_and_reports_numerical_completeness() -> None:
    torch.manual_seed(79)
    model = nn.Sequential(
        nn.Linear(2, 4, dtype=torch.float64),
        nn.Tanh(),
        nn.Linear(4, 1, dtype=torch.float64),
    ).eval()
    inputs = torch.randn(20, 2, dtype=torch.float64)
    result = audit_model(
        model,
        inputs,
        config=AuditConfig(
            local_samples=4,
            approximate_ig_steps=256,
            approximate_ig_step_batch=32,
            bootstrap_replicates=0,
            top_features=2,
        ),
    )

    assert result.summary["backend"] == "autograd_numerical_path"
    assert not result.validation["algebraic_equivalence"]
    assert not result.validation["path_integral_exact"]
    assert result.summary["explanation_fidelity_status"] == (
        "aproximada_por_integracion_numerica"
    )
    assert result.summary["predictive_evaluation_status"] == (
        "no_disponible_sin_etiquetas"
    )
    assert result.summary["fairness_evidence_level"] == (
        "no_evaluada_sin_atributos_sensibles"
    )
    assert result.validation["path_completeness_max_abs_error"] < 1e-5
    assert any("integración numérica" in warning for warning in result.warnings)


def test_fairness_without_targets_is_explicitly_partial() -> None:
    inputs, _, group = _audit_data()
    result = audit_model(
        _biased_relu_model(),
        inputs,
        sensitive_features={"grupo": group},
        config=AuditConfig(
            local_samples=2,
            bootstrap_replicates=0,
            top_features=2,
        ),
    )

    assert result.fairness is not None
    assert result.fairness["status"] == "partial_without_targets"
    assert "selection_rate_gap" in result.fairness
    partial_group = result.fairness["intersectional"]["groups"][0]
    assert (
        partial_group["wilson_intervals"]["metrics"]["selection_rate"]["denominator"]
        == partial_group["n"]
    )
    assert result.summary["predictive_evaluation_status"] == (
        "no_disponible_sin_etiquetas"
    )
    assert result.summary["fairness_evidence_level"] == (
        "descriptiva_solo_diferencias_de_seleccion"
    )


def test_predictive_metrics_do_not_require_sensitive_attributes() -> None:
    inputs, targets, _ = _audit_data()
    result = audit_model(
        _biased_relu_model(),
        inputs,
        targets=targets,
        config=AuditConfig(
            local_samples=2,
            bootstrap_replicates=0,
            top_features=2,
        ),
    )

    assert result.fairness is None
    assert result.summary["accuracy"] is not None
    assert result.summary["predictive_metrics"]["n"] == len(inputs)
    assert (
        result.summary["predictive_metrics"]["wilson_intervals"]["method"]
        == "wilson_score"
    )


def test_auditor_rejects_unbinned_high_cardinality_sensitive_values() -> None:
    inputs, targets, _ = _audit_data()
    continuous_identifier = torch.arange(len(inputs), dtype=torch.float64)

    try:
        audit_model(
            _biased_relu_model(),
            inputs,
            targets=targets,
            sensitive_features={"identificador": continuous_identifier},
            config=AuditConfig(
                local_samples=2,
                bootstrap_replicates=0,
                max_sensitive_categories=10,
            ),
        )
    except ValueError as error:
        assert "Bin continuous attributes" in str(error)
    else:
        raise AssertionError("high-cardinality sensitive values must be binned")


def test_write_audit_json_refuses_silent_overwrite(tmp_path: Path) -> None:
    inputs, _, _ = _audit_data()
    result = audit_model(
        _biased_relu_model(),
        inputs[:8],
        config=AuditConfig(
            local_samples=2,
            bootstrap_replicates=0,
            top_features=2,
        ),
    )
    destination = tmp_path / "audit.json"

    assert write_audit_json(result, destination) == destination
    json.loads(destination.read_text(encoding="utf-8"))
    try:
        write_audit_json(result, destination)
    except FileExistsError:
        pass
    else:
        raise AssertionError("write_audit_json should protect existing reports")


def test_explicit_local_indices_are_preserved_independently_of_labels() -> None:
    inputs, targets, group = _audit_data()
    selected = torch.tensor([17, 3, 61], dtype=torch.long)

    result = audit_model(
        _biased_relu_model(),
        inputs,
        targets=targets,
        sensitive_features={"grupo": group},
        local_indices=selected,
        config=AuditConfig(
            local_samples=1,
            bootstrap_replicates=0,
            proxy_report_limit=3,
        ),
    )

    assert result.summary["local_case_selection"] == "explicit_indices"
    assert result.summary["local_case_indices"] == selected.tolist()
    assert [
        case["sample_index"] for case in result.local_explanations["cases"]
    ] == selected.tolist()
    assert result.proxies is not None
    assert len(result.proxies["attributes"][0]["top_input_candidates"]) == 3


def test_explicit_global_and_validation_indices_are_preserved() -> None:
    inputs, targets, group = _audit_data()
    global_rows = torch.tensor([1, 4, 7, 12], dtype=torch.long)
    validation_rows = torch.tensor([2, 9, 18], dtype=torch.long)
    result = audit_model(
        _biased_relu_model(),
        inputs,
        targets=targets,
        sensitive_features={"group": group},
        global_indices=global_rows,
        validation_indices=validation_rows,
        config=AuditConfig(
            local_samples=2,
            max_global_samples=1,
            max_validation_samples=1,
            bootstrap_replicates=0,
        ),
    )

    assert result.summary["global_case_selection"] == "explicit_indices"
    assert result.summary["global_case_count"] == len(global_rows)
    assert result.summary["validation_case_selection"] == "explicit_indices"
    assert result.summary["validation_case_count"] == len(validation_rows)
    assert result.validation["observed_rows"] == len(validation_rows)


def test_explicit_local_indices_reject_invalid_rows() -> None:
    inputs, _, _ = _audit_data()
    for invalid, error_type in (
        (torch.tensor([1.5]), TypeError),
        (torch.tensor([2, 2]), ValueError),
        (torch.tensor([len(inputs)]), IndexError),
    ):
        try:
            audit_model(
                _biased_relu_model(),
                inputs,
                local_indices=invalid,
                config=AuditConfig(
                    local_samples=1,
                    bootstrap_replicates=0,
                ),
            )
        except error_type:
            pass
        else:
            raise AssertionError("invalid explicit local indices must fail")


def _linear_model(weights: list[float]) -> nn.Sequential:
    layer = nn.Linear(len(weights), 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([weights], dtype=torch.float64))
    return nn.Sequential(layer).eval()


def test_grouped_attributions_sum_signed_members_before_absolute_value() -> None:
    categories = torch.tensor([0, 1, 2, 1, 0, 2], dtype=torch.long)
    one_hot = torch.nn.functional.one_hot(categories, num_classes=3).double()
    inputs = torch.cat((one_hot, torch.zeros(len(one_hot), 1)), dim=1)
    baseline = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    result = audit_model(
        _linear_model([1.0, 1.0, 1.0, 0.0]),
        inputs,
        feature_names=("cat_a", "cat_b", "cat_c", "numeric"),
        feature_groups={"category": (0, 1, 2)},
        baseline=baseline,
        local_indices=torch.arange(len(inputs)),
        config=AuditConfig(
            local_samples=1,
            max_global_samples=len(inputs),
            max_validation_samples=len(inputs),
            bootstrap_replicates=0,
            top_features=4,
        ),
    )

    grouped = result.grouped_explanations
    assert grouped is not None
    assert grouped["coverage"] == {
        "declared_group_count": 1,
        "declared_feature_count": 3,
        "implicit_singleton_count": 1,
        "effective_group_count": 2,
        "effective_partition_covers_all_features": True,
    }
    category = next(
        row for row in grouped["global"]["groups"] if row["name"] == "category"
    )
    # Every valid category has the same model value. Relative to category A,
    # two dummy attributions can be non-zero but cancel exactly as a group.
    assert category["mean_abs_centered_contribution"] == pytest.approx(0.0)
    individual_abs_sum = sum(
        row["mean_abs_centered_contribution"]
        for row in result.global_explanation["features"][:3]
    )
    assert individual_abs_sum > 0.0
    assert grouped["global"]["partition_sum_max_abs_error"] < 1e-12
    assert grouped["local"]["integrated_gradients_partition_sum_max_abs_error"] < 1e-12
    for case in grouped["local"]["cases"]:
        category_row = next(row for row in case["groups"] if row["name"] == "category")
        assert category_row["integrated_gradient"] == pytest.approx(0.0)

    permutation = torch.tensor([2, 0, 1, 3])
    permuted = audit_model(
        _linear_model([1.0, 1.0, 1.0, 0.0]),
        inputs[:, permutation],
        feature_names=("cat_c", "cat_a", "cat_b", "numeric"),
        feature_groups={"category": (0, 1, 2)},
        baseline=baseline[permutation],
        local_indices=torch.arange(len(inputs)),
        config=AuditConfig(
            local_samples=1,
            max_global_samples=len(inputs),
            max_validation_samples=len(inputs),
            bootstrap_replicates=0,
            top_features=4,
        ),
    )
    assert permuted.grouped_explanations is not None
    permuted_category = next(
        row
        for row in permuted.grouped_explanations["global"]["groups"]
        if row["name"] == "category"
    )
    assert permuted_category["mean_abs_centered_contribution"] == pytest.approx(
        category["mean_abs_centered_contribution"]
    )
    json.dumps(result.to_dict(), allow_nan=False)


def test_grouped_partition_is_preserved_by_generic_backend() -> None:
    torch.manual_seed(902)
    model = nn.Sequential(
        nn.Linear(3, 4, dtype=torch.float64),
        nn.Tanh(),
        nn.Linear(4, 1, dtype=torch.float64),
    ).eval()
    inputs = torch.randn(12, 3, dtype=torch.float64)
    result = audit_model(
        model,
        inputs,
        feature_groups={"paired": (0, 1)},
        local_indices=(0, 4, 8),
        config=AuditConfig(
            local_samples=1,
            max_global_samples=len(inputs),
            approximate_ig_steps=64,
            approximate_ig_step_batch=16,
            bootstrap_replicates=0,
            top_features=3,
        ),
    )

    assert result.summary["backend"] == "autograd_numerical_path"
    assert result.grouped_explanations is not None
    assert result.grouped_explanations["global"]["partition_sum_max_abs_error"] < 1e-12
    assert (
        result.grouped_explanations["local"][
            "integrated_gradients_partition_sum_max_abs_error"
        ]
        < 1e-12
    )


def test_grouped_one_hot_proxy_uses_cramers_v_and_valid_joint_intervention() -> None:
    categories = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long).repeat(4)
    inputs = torch.nn.functional.one_hot(categories, num_classes=3).double()
    result = audit_model(
        _linear_model([0.0, 1.0, 2.0]),
        inputs,
        feature_names=("job_a", "job_b", "job_c"),
        feature_groups={"job": (0, 1, 2)},
        sensitive_features={"protected": categories},
        config=AuditConfig(
            local_samples=3,
            max_global_samples=len(inputs),
            max_validation_samples=len(inputs),
            max_proxy_samples=len(inputs),
            max_proxy_features=1,
            proxy_report_limit=1,
            bootstrap_replicates=0,
            top_features=3,
        ),
    )

    assert result.proxies is not None
    candidate = result.proxies["attributes"][0]["top_input_candidates"][0]
    assert candidate["feature_name"] == "job"
    assert candidate["feature_indices"] == [0, 1, 2]
    assert candidate["unit_type"] == "categorical_one_hot_group"
    assert candidate["association_measure"] == "cramers_v"
    assert candidate["group_association"] == pytest.approx(1.0)
    assert sum(candidate["baseline_intervention_values"]) == pytest.approx(1.0)
    assert candidate["baseline_intervention_source"] == (
        "modal_observed_category_due_to_invalid_audit_baseline"
    )
    # The modal tie resolves to category zero. Jointly moving [a,b,c] to that
    # valid row changes scalar logits by 0, 1, or 2, whose mean is exactly one.
    assert candidate[
        "baseline_intervention_mean_abs_explained_scalar_change"
    ] == pytest.approx(1.0)


def test_lightweight_categorical_association_matches_proxy_screen() -> None:
    categories = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long).repeat(3)
    block = torch.nn.functional.one_hot(categories, num_classes=3).double()
    measured = categorical_group_association(block, categories)
    weighted = categorical_group_association(
        block,
        categories,
        sample_weight=torch.linspace(1.0, 3.0, len(block)),
    )

    assert measured == pytest.approx(1.0)
    assert weighted == pytest.approx(1.0)
    with pytest.raises(ValueError, match="valid one-hot"):
        categorical_group_association(block + 0.1, categories)


def test_lightweight_categorical_toggle_matches_proxy_screen() -> None:
    categories = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    inputs = torch.nn.functional.one_hot(categories, num_classes=2).double()
    sample_weight = torch.tensor([9.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    model = _linear_model([0.0, 2.0])
    config = AuditConfig(
        local_samples=2,
        max_global_samples=len(inputs),
        max_validation_samples=len(inputs),
        max_proxy_samples=len(inputs),
        max_proxy_features=1,
        proxy_report_limit=1,
        bootstrap_replicates=0,
        top_features=2,
    )
    measured = categorical_toggle_metrics(
        model,
        inputs,
        (0, 1),
        sample_weight=sample_weight,
        config=config,
    )
    result = audit_model(
        model,
        inputs,
        feature_names=("proxy_0", "proxy_1"),
        feature_groups={"proxy": (0, 1)},
        sample_weight=sample_weight,
        sensitive_features={"protected": categories},
        config=config,
    )

    assert measured["method"] == "valid_binary_category_toggle"
    assert measured[
        "valid_binary_toggle_mean_abs_explained_scalar_change"
    ] == pytest.approx(2.0)
    assert measured[
        "weighted_valid_binary_toggle_mean_abs_explained_scalar_change"
    ] == pytest.approx(2.0)
    assert result.proxies is not None
    candidate = result.proxies["attributes"][0]["top_input_candidates"][0]
    for key in (
        "valid_binary_toggle_mean_abs_score_change",
        "valid_binary_toggle_decision_flip_rate",
        "valid_binary_toggle_mean_abs_explained_scalar_change",
        "weighted_valid_binary_toggle_mean_abs_score_change",
        "weighted_valid_binary_toggle_decision_flip_rate",
        "weighted_valid_binary_toggle_mean_abs_explained_scalar_change",
    ):
        assert candidate[key] == pytest.approx(measured[key])


def test_categorical_toggle_is_strict_and_restores_module_modes() -> None:
    inputs = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64
    )
    model = nn.Sequential(
        nn.Linear(2, 2, dtype=torch.float64),
        nn.ReLU(),
        nn.Linear(2, 1, dtype=torch.float64),
    )
    model.train()
    model[1].eval()
    before = tuple(module.training for module in model.modules())
    categorical_toggle_metrics(model, inputs, (0, 1))
    assert tuple(module.training for module in model.modules()) == before

    with pytest.raises(ValueError, match="complete binary one-hot"):
        categorical_toggle_metrics(model, inputs + 0.1, (0, 1))
    with pytest.raises(ValueError, match="exactly two columns"):
        categorical_toggle_metrics(model, inputs, (0,))


def test_grouped_proxy_reports_weighted_absolute_margin_score() -> None:
    categories = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    inputs = torch.nn.functional.one_hot(categories, num_classes=2).double()
    sample_weight = torch.tensor([9.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    result = audit_model(
        _linear_model([0.0, 2.0]),
        inputs,
        feature_names=("proxy_0", "proxy_1"),
        feature_groups={"proxy": (0, 1)},
        baseline=torch.tensor([1.0, 0.0], dtype=torch.float64),
        sample_weight=sample_weight,
        sensitive_features={"protected": categories},
        config=AuditConfig(
            local_samples=2,
            max_global_samples=len(inputs),
            max_validation_samples=len(inputs),
            max_proxy_samples=len(inputs),
            max_proxy_features=1,
            proxy_report_limit=1,
            bootstrap_replicates=0,
            top_features=2,
        ),
    )

    assert result.proxies is not None
    candidate = result.proxies["attributes"][0]["top_input_candidates"][0]
    assert candidate["group_association"] == pytest.approx(1.0)
    assert candidate["weighted_group_association"] == pytest.approx(1.0)
    assert candidate[
        "baseline_intervention_mean_abs_explained_scalar_change"
    ] == pytest.approx(1.0)
    assert candidate[
        "weighted_baseline_intervention_mean_abs_explained_scalar_change"
    ] == pytest.approx(1.0 / 3.0)
    assert candidate[
        "valid_binary_toggle_mean_abs_explained_scalar_change"
    ] == pytest.approx(2.0)
    assert candidate[
        "weighted_valid_binary_toggle_mean_abs_explained_scalar_change"
    ] == pytest.approx(2.0)
    assert candidate["absolute_margin_proxy_score_method"] == (
        "valid_binary_category_toggle"
    )
    assert candidate["absolute_margin_proxy_score"] == pytest.approx(2.0)
    assert candidate["weighted_absolute_margin_proxy_score"] == pytest.approx(
        2.0
    )


def test_forced_proxy_group_bypasses_preselection_and_report_limits() -> None:
    protected = torch.tensor([0, 1, 0, 1], dtype=torch.long).repeat(8)
    independent_category = torch.tensor([0, 0, 1, 1], dtype=torch.long).repeat(8)
    planted_one_hot = torch.nn.functional.one_hot(
        independent_category, num_classes=2
    ).double()
    inputs = torch.column_stack(
        (
            protected.double(),
            torch.zeros(len(protected), dtype=torch.float64),
            planted_one_hot,
        )
    )
    result = audit_model(
        _linear_model([0.0, 0.0, 0.0, 3.0]),
        inputs,
        feature_names=("obvious", "noise", "plant_0", "plant_1"),
        feature_groups={"planted": (2, 3)},
        sensitive_features={"protected": protected},
        forced_proxy_feature_indices=(2,),
        forced_proxy_group_names=("planted",),
        config=AuditConfig(
            local_samples=2,
            max_proxy_samples=len(inputs),
            max_proxy_features=1,
            proxy_report_limit=1,
            bootstrap_replicates=0,
            top_features=4,
        ),
    )

    assert result.proxies is not None
    assert result.proxies["evaluated_unit_count"] == 2
    assert result.proxies["forced_evaluated_units"] == ["planted"]
    reported = result.proxies["attributes"][0]["top_input_candidates"]
    assert len(reported) == 2
    planted = next(row for row in reported if row["feature_name"] == "planted")
    assert planted["forced_evaluation"] is True
    assert planted["association_measure"] == "cramers_v"
    assert planted["group_association"] == pytest.approx(0.0)
    assert planted["baseline_intervention_mean_abs_explained_scalar_change"] > 0.0


@pytest.mark.parametrize(
    ("groups", "error_type", "message"),
    [
        ({"a": (0, 1), "b": (1, 2)}, ValueError, "must not overlap"),
        ({"a": (0, 0)}, ValueError, "duplicate index"),
        ({"a": (4,)}, IndexError, "outside the input matrix"),
        ({"a": (1.5,)}, TypeError, "must be integers"),
        ({"": (0,)}, ValueError, "nonempty strings"),
    ],
)
def test_feature_group_validation_is_strict(
    groups: dict[str, tuple[object, ...]],
    error_type: type[Exception],
    message: str,
) -> None:
    inputs = torch.zeros(4, 4, dtype=torch.float64)
    with pytest.raises(error_type, match=message):
        audit_model(
            _linear_model([0.0, 0.0, 0.0, 0.0]),
            inputs,
            feature_groups=groups,  # type: ignore[arg-type]
            config=AuditConfig(local_samples=1, bootstrap_replicates=0),
        )
