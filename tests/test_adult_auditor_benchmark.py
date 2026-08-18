from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from exact_kan import AuditConfig, audit_model
from exact_kan.adult_auditor_benchmark import (
    _evaluate_h2,
    _fixed_local_indices,
    _independent_fairness_check,
    _read_protocol,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_V1 = (
    PROJECT_ROOT
    / "benchmark/protocols/auditor_scientific_validation_pilot_v0.1.json"
)
PROTOCOL_V2 = (
    PROJECT_ROOT
    / "benchmark/protocols/auditor_scientific_validation_pilot_v0.2.json"
)


def test_fixed_local_indices_match_the_frozen_protocol() -> None:
    assert _fixed_local_indices(9045, 12).tolist() == [
        0,
        822,
        1644,
        2466,
        3288,
        4110,
        4933,
        5755,
        6577,
        7399,
        8221,
        9044,
    ]


def test_post_hoc_protocol_is_a_verified_overlay_without_mutating_v1() -> None:
    version_one = _read_protocol(PROTOCOL_V1)
    version_two = _read_protocol(PROTOCOL_V2)

    assert version_one["protocol_version"] == "0.1.0"
    assert version_one["protocol_state"]["label"] == "DEVELOPMENT/EXPLORATORY"
    assert version_two["protocol_version"] == "0.2.0"
    assert version_two["protocol_state"]["label"] == (
        "DEVELOPMENT/EXPLORATORY_POST_HOC"
    )
    assert version_two["amendment"]["observed_v0_1"]["overall_decision"] == (
        "PILOT_FAIL"
    )
    assert version_two["source"] == version_one["source"]
    gates = version_two["hypotheses"][
        "H2_proxy_association_times_use_controls"
    ]["per_seed_gates"]
    assert "C11_explained_scalar_effect_abs_error_lte" in gates
    assert "C11_normalized_direct_intervention_gte" not in gates


def _control_records(protocol: dict, *, normalized: float) -> list[dict]:
    records = []
    for seed in protocol["synthetic_proxy_generation"]["pilot_seeds"]:
        for association, dose, eta, scalar, score, rank in (
            ("independent", 0.0, 0.0, 0.0, 0.0, 12),
            ("high_association", 0.0, 0.9, 0.0, 0.0, 12),
            ("independent", 1.0, 0.0, 1.0, 0.0, 12),
            ("high_association", 1.0, 0.9, 1.0, 0.2, 2),
        ):
            records.append(
                {
                    "association_id": association,
                    "dose": dose,
                    "seed": seed,
                    "analytic_injection_margin_max_abs_error": 0.0,
                    "proxy": {
                        "group_association_eta": eta,
                        "baseline_intervention_mean_abs_score_change": (
                            0.0 if dose == 0.0 else 0.05
                        ),
                        "baseline_intervention_mean_abs_explained_scalar_change": (
                            scalar
                        ),
                        "normalized_direct_intervention": normalized,
                        "proxy_candidate_score": score,
                        "rank_among_non_protected_inputs": rank,
                    },
                }
            )
    return records


def test_h2_post_hoc_gate_uses_absolute_functional_effect() -> None:
    protocol = _read_protocol(PROTOCOL_V2)
    result = _evaluate_h2(
        protocol,
        _control_records(protocol, normalized=0.215),
        failed=0,
    )

    assert result["passed"]
    assert result["exact_control_pass_count"] == 5
    assert result["empirical_control_pass_count"] == 5


def test_h2_v1_result_is_not_relabelled_after_the_amendment() -> None:
    protocol = _read_protocol(PROTOCOL_V1)
    result = _evaluate_h2(
        protocol,
        _control_records(protocol, normalized=0.215),
        failed=0,
    )

    assert not result["passed"]
    assert result["exact_control_pass_count"] == 5
    assert result["empirical_control_pass_count"] == 0


def test_independent_fairness_recalculation_matches_auditor() -> None:
    dtype = torch.float64
    model = nn.Sequential(
        nn.Linear(2, 4, dtype=dtype),
        nn.ReLU(),
        nn.Linear(4, 2, dtype=dtype),
    ).eval()
    generator = torch.Generator().manual_seed(91)
    inputs = torch.randn(64, 2, generator=generator, dtype=dtype)
    targets = (inputs[:, 0] + 0.2 * inputs[:, 1] > 0).long()
    sensitive = {
        "a": (torch.arange(64) % 2).long(),
        "b": ((torch.arange(64) // 2) % 2).long(),
    }
    result = audit_model(
        model,
        inputs,
        targets=targets,
        sensitive_features=sensitive,
        local_indices=torch.tensor([0, 21, 42, 63]),
        config=AuditConfig(
            top_features=2,
            local_samples=4,
            bootstrap_replicates=0,
            max_proxy_samples=64,
            proxy_report_limit=2,
        ),
    )
    with torch.no_grad():
        logits = model(inputs)
    check = _independent_fairness_check(result, logits, targets, sensitive)

    assert check["integer_count_mismatch_count"] == 0
    assert check["undefined_metric_pattern_mismatch_count"] == 0
    assert check["finite_point_metric_max_abs_error"] < 1e-15
    assert check["finite_gap_metric_max_abs_error"] < 1e-15
