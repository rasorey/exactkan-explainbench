from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from exact_kan.fairness import (
    BinaryMetrics,
    audit_binary_subgroups,
    binary_wilson_intervals,
    bootstrap_binary_subgroups,
    compute_binary_metrics,
    compute_binary_wilson_intervals,
    effective_sample_size,
    make_intersectional_groups,
    wilson_score_interval,
)


def test_binary_metrics_from_scores_match_confusion_matrix() -> None:
    metrics = compute_binary_metrics(
        np.array([1, 1, 0, 0]),
        y_score=np.array([0.9, 0.4, 0.7, 0.1]),
    )

    assert metrics.n == 4
    assert metrics.prevalence == 0.5
    assert metrics.selection_rate == 0.5
    assert metrics.accuracy == 0.5
    assert metrics.tpr == 0.5
    assert metrics.fnr == 0.5
    assert metrics.fpr == 0.5
    assert metrics.tnr == 0.5
    assert metrics.ppv == 0.5
    assert metrics.npv == 0.5
    assert metrics.brier == pytest.approx(0.2175)
    assert metrics.positives == 2
    assert metrics.negatives == 2
    assert metrics.selected == 2
    assert metrics.rejected == 2
    assert metrics.true_positives == 1
    assert metrics.false_positives == 1
    assert metrics.true_negatives == 1
    assert metrics.false_negatives == 1


def test_weighted_binary_metrics_use_weights_and_keep_raw_counts() -> None:
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.4, 0.7, 0.1])
    weights = np.array([1.0, 3.0, 2.0, 4.0])
    metrics = compute_binary_metrics(
        labels,
        y_score=scores,
        sample_weight=weights,
    )

    assert metrics.sample_weighted
    assert metrics.n == 4
    assert metrics.weight_sum == 10.0
    assert metrics.effective_sample_size == pytest.approx(100.0 / 30.0)
    assert metrics.prevalence == pytest.approx(0.4)
    assert metrics.selection_rate == pytest.approx(0.3)
    assert metrics.accuracy == pytest.approx(0.5)
    assert metrics.tpr == pytest.approx(0.25)
    assert metrics.fnr == pytest.approx(0.75)
    assert metrics.fpr == pytest.approx(1.0 / 3.0)
    assert metrics.tnr == pytest.approx(2.0 / 3.0)
    assert metrics.ppv == pytest.approx(1.0 / 3.0)
    assert metrics.npv == pytest.approx(4.0 / 7.0)
    assert metrics.brier == pytest.approx(0.211)
    assert metrics.positive_weight == 4.0
    assert metrics.negative_weight == 6.0
    assert metrics.true_positive_weight == 1.0
    assert metrics.false_negative_weight == 3.0
    assert metrics.false_positive_weight == 2.0
    assert metrics.true_negative_weight == 4.0
    assert metrics.positives == 2
    assert metrics.negatives == 2
    assert metrics.true_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.false_positives == 1
    assert metrics.true_negatives == 1

    scaled = compute_binary_metrics(
        labels,
        y_score=scores,
        sample_weight=weights * 100.0,
    )
    for name in (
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
    ):
        assert getattr(scaled, name) == pytest.approx(getattr(metrics, name))
    assert scaled.effective_sample_size == pytest.approx(
        metrics.effective_sample_size
    )
    assert effective_sample_size(weights) == pytest.approx(100.0 / 30.0)


@pytest.mark.parametrize(
    ("weights", "error", "message"),
    [
        ([[1.0, 2.0]], ValueError, "one-dimensional"),
        ([1.0], ValueError, "same length"),
        ([1.0, float("nan")], ValueError, "finite"),
        ([1.0, float("inf")], ValueError, "finite"),
        ([1.0, -1.0], ValueError, "non-negative"),
        ([0.0, 0.0], ValueError, "positive sum"),
        ([True, False], TypeError, "real numeric"),
    ],
)
def test_sample_weight_validation_is_strict(
    weights: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        compute_binary_metrics(
            [0, 1],
            y_pred=[0, 1],
            sample_weight=weights,  # type: ignore[arg-type]
        )


def test_zero_denominators_are_nan_and_hard_predictions_have_no_brier() -> None:
    metrics = compute_binary_metrics([0, 0, 0], y_pred=torch.tensor([0, 0, 0]))

    assert metrics.prevalence == 0.0
    assert metrics.selection_rate == 0.0
    assert metrics.accuracy == 1.0
    assert math.isnan(metrics.tpr)
    assert math.isnan(metrics.fnr)
    assert metrics.fpr == 0.0
    assert metrics.tnr == 1.0
    assert math.isnan(metrics.ppv)
    assert metrics.npv == 1.0
    assert math.isnan(metrics.brier)


def test_intersectional_groups_accept_torch_and_mapping_columns() -> None:
    groups = make_intersectional_groups(
        {
            "sex": torch.tensor([0, 0, 1, 1]),
            "age_band": np.array(["young", "old", "young", "old"]),
        }
    )

    assert groups == (
        (0, "young"),
        (0, "old"),
        (1, "young"),
        (1, "old"),
    )


def test_subgroup_audit_preserves_first_seen_order_and_computes_disparity() -> None:
    audit = audit_binary_subgroups(
        y_true=torch.tensor([1, 0, 1, 0, 1, 0]),
        y_score=torch.tensor([0.9, 0.2, 0.8, 0.7, 0.6, 0.1]),
        sensitive_features={
            "sex": torch.tensor([0, 0, 1, 1, 0, 1]),
            "region": np.array(["N", "N", "S", "S", "N", "S"]),
        },
        disparity_metrics=("selection_rate", "tpr"),
    )

    assert audit.attribute_names == ("sex", "region")
    assert tuple(group.group for group in audit.groups) == (
        (0, "N"),
        (1, "S"),
    )
    assert audit.group((0, "N")).n == 3
    assert audit.group((0, "N")).selection_rate == pytest.approx(2 / 3)
    assert audit.group((1, "S")).selection_rate == pytest.approx(2 / 3)
    assert audit.disparity("selection_rate").gap == 0.0
    assert audit.disparity("selection_rate").ratio == 1.0
    assert audit.disparity("tpr").valid_groups == 2


def test_zero_maximum_produces_nan_disparity_ratio() -> None:
    audit = audit_binary_subgroups(
        [0, 1, 0, 1],
        ["a", "a", "b", "b"],
        y_pred=[0, 0, 0, 0],
        disparity_metrics=("selection_rate", "ppv"),
    )

    selection = audit.disparity("selection_rate")
    assert selection.minimum == 0.0
    assert selection.maximum == 0.0
    assert selection.gap == 0.0
    assert math.isnan(selection.ratio)

    ppv = audit.disparity("ppv")
    assert ppv.valid_groups == 0
    assert math.isnan(ppv.minimum)
    assert math.isnan(ppv.maximum)
    assert math.isnan(ppv.gap)
    assert math.isnan(ppv.ratio)


def test_bootstrap_is_reproducible_and_keeps_undefined_intervals_nan() -> None:
    kwargs = dict(
        y_true=np.array([1, 0, 1, 0, 1, 0, 1, 0]),
        y_score=np.array([0.9, 0.2, 0.8, 0.4, 0.7, 0.3, 0.6, 0.1]),
        sensitive_features=np.array([0, 0, 0, 0, 1, 1, 1, 1]),
        disparity_metrics=("selection_rate", "ppv"),
        n_resamples=80,
        seed=1234,
    )

    first = bootstrap_binary_subgroups(**kwargs)
    second = bootstrap_binary_subgroups(**kwargs)

    assert first.overall == second.overall
    assert len(first.groups) == len(second.groups)
    for first_group, second_group in zip(first.groups, second.groups):
        assert first_group.group == second_group.group
        for name in first_group.intervals:
            left = first_group.intervals[name]
            right = second_group.intervals[name]
            assert left.valid_resamples == right.valid_resamples
            assert np.allclose(
                [left.estimate, left.lower, left.upper],
                [right.estimate, right.lower, right.upper],
                equal_nan=True,
            )
    assert first.n_resamples == 80
    selection = first.overall["selection_rate"]
    assert selection.valid_resamples == 80
    assert selection.lower <= selection.estimate <= selection.upper
    assert first.group((0,)).intervals["accuracy"].valid_resamples == 80
    assert first.disparity("selection_rate").gap.valid_resamples == 80

    no_positive_predictions = bootstrap_binary_subgroups(
        [0, 1, 0, 1],
        [0, 0, 1, 1],
        y_pred=[0, 0, 0, 0],
        disparity_metrics=("ppv",),
        n_resamples=20,
        seed=9,
    )
    ppv = no_positive_predictions.overall["ppv"]
    assert math.isnan(ppv.estimate)
    assert math.isnan(ppv.lower)
    assert math.isnan(ppv.upper)
    assert ppv.valid_resamples == 0


def test_weighted_subgroups_keep_zero_weight_groups_and_weighted_disparities() -> None:
    audit = audit_binary_subgroups(
        y_true=[1, 0, 1, 0],
        sensitive_features=["a", "a", "b", "b"],
        y_pred=[1, 0, 0, 1],
        sample_weight=[1.0, 1.0, 0.0, 0.0],
        disparity_metrics=("accuracy", "selection_rate"),
    )

    assert audit.overall.accuracy == 1.0
    assert audit.overall.n == 4
    assert audit.overall.weight_sum == 2.0
    assert audit.group(("a",)).n == 2
    assert audit.group(("a",)).accuracy == 1.0
    zero_weight_group = audit.group(("b",))
    assert zero_weight_group.n == 2
    assert zero_weight_group.weight_sum == 0.0
    assert zero_weight_group.effective_sample_size == 0.0
    assert math.isnan(zero_weight_group.accuracy)
    assert audit.disparity("accuracy").valid_groups == 1
    assert audit.disparity("accuracy").gap == 0.0


def test_weighted_bootstrap_is_reproducible_and_declares_estimand() -> None:
    kwargs = dict(
        y_true=[1, 0, 1, 0, 1, 0],
        sensitive_features=[0, 0, 0, 1, 1, 1],
        y_score=[0.9, 0.6, 0.7, 0.2, 0.8, 0.3],
        sample_weight=[1.0, 5.0, 2.0, 4.0, 3.0, 1.0],
        disparity_metrics=("accuracy", "selection_rate"),
        n_resamples=60,
        seed=91,
    )
    first = bootstrap_binary_subgroups(**kwargs)
    second = bootstrap_binary_subgroups(**kwargs)

    assert first.overall == second.overall
    assert len(first.groups) == len(second.groups)
    for first_group, second_group in zip(first.groups, second.groups):
        assert first_group.group == second_group.group
        for name in first_group.intervals:
            left = first_group.intervals[name]
            right = second_group.intervals[name]
            assert left.valid_resamples == right.valid_resamples
            assert np.allclose(
                [left.estimate, left.lower, left.upper],
                [right.estimate, right.lower, right.upper],
                equal_nan=True,
            )
    assert first.sample_weighted
    assert first.estimand == "sample-weighted empirical mean"
    assert first.resampling_method == (
        "uniform case-resampling bootstrap with fixed row weights"
    )
    assert first.point_estimate.overall.weight_sum == 16.0
    assert first.overall["accuracy"].valid_resamples == 60
    assert first.disparity("selection_rate").gap.valid_resamples == 60


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"y_true": [0, 2], "y_pred": [0, 1]}, "y_true"),
        ({"y_true": [0, 1], "y_score": [0.2, 1.2]}, "[0, 1]"),
        ({"y_true": [0, 1], "y_pred": [0]}, "same length"),
    ],
)
def test_binary_metric_input_validation(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_binary_metrics(**kwargs)  # type: ignore[arg-type]


def test_sensitive_feature_length_and_bootstrap_options_are_validated() -> None:
    with pytest.raises(ValueError, match="one row per sample"):
        audit_binary_subgroups([0, 1], ["only-one"], y_pred=[0, 1])

    with pytest.raises(ValueError, match="positive"):
        bootstrap_binary_subgroups([0, 1], [0, 1], y_pred=[0, 1], n_resamples=0)

    with pytest.raises(ValueError, match="between 0 and 1"):
        bootstrap_binary_subgroups(
            [0, 1],
            [0, 1],
            y_pred=[0, 1],
            confidence_level=1.0,
        )


def test_wilson_intervals_use_each_metrics_actual_denominator() -> None:
    metrics = compute_binary_metrics([1, 1, 1, 0, 0], y_pred=[1, 0, 1, 1, 0])
    report = binary_wilson_intervals(metrics)

    expected_supports = {
        "prevalence": (3, 5),
        "selection_rate": (3, 5),
        "accuracy": (3, 5),
        "tpr": (2, 3),
        "fnr": (1, 3),
        "fpr": (1, 2),
        "tnr": (1, 2),
        "ppv": (2, 3),
        "npv": (1, 2),
    }
    assert set(report.intervals) == set(expected_supports)
    assert "brier" not in report.intervals
    for name, (numerator, denominator) in expected_supports.items():
        interval = report.interval(name)
        assert interval.numerator == numerator
        assert interval.denominator == denominator
        assert interval.estimate == pytest.approx(numerator / denominator)
        assert interval.lower <= interval.estimate <= interval.upper
    with pytest.raises(KeyError, match="Brier"):
        report.interval("brier")


def test_wilson_is_explicitly_unavailable_for_weighted_estimates() -> None:
    metrics = compute_binary_metrics(
        [1, 0, 1],
        y_pred=[1, 1, 0],
        sample_weight=[0.5, 2.0, 8.0],
    )
    report = binary_wilson_intervals(metrics)
    serialized = report.as_dict()

    assert not report.available
    assert report.intervals == {}
    assert serialized["method"] == (
        "not_available_for_sample_weighted_estimates"
    )
    assert serialized["available"] is False
    assert "integer Bernoulli" in serialized["reason"]
    assert serialized["metrics"] == {}
    with pytest.raises(ValueError, match="weighted"):
        report.interval("accuracy")
    json.dumps(serialized, allow_nan=False)


def test_wilson_boundary_rates_do_not_claim_zero_width_certainty() -> None:
    all_failures = wilson_score_interval(0, 1)
    all_successes = wilson_score_interval(1, 1)

    assert all_failures.estimate == 0.0
    assert all_failures.lower == 0.0
    assert all_failures.upper == pytest.approx(0.7934506856)
    assert all_successes.estimate == 1.0
    assert all_successes.lower == pytest.approx(0.2065493144)
    assert all_successes.upper == 1.0

    larger_zero_rate = wilson_score_interval(0, 20)
    assert larger_zero_rate.lower == 0.0
    assert 0.0 < larger_zero_rate.upper < all_failures.upper


def test_wilson_complementary_rates_have_complementary_bounds() -> None:
    report = compute_binary_wilson_intervals([1, 1, 1, 0, 0], y_pred=[1, 0, 1, 1, 0])

    tpr = report.interval("tpr")
    fnr = report.interval("fnr")
    fpr = report.interval("fpr")
    tnr = report.interval("tnr")
    assert fnr.lower == pytest.approx(1.0 - tpr.upper)
    assert fnr.upper == pytest.approx(1.0 - tpr.lower)
    assert tnr.lower == pytest.approx(1.0 - fpr.upper)
    assert tnr.upper == pytest.approx(1.0 - fpr.lower)


def test_undefined_wilson_interval_is_strict_json_serializable() -> None:
    report = compute_binary_wilson_intervals([], y_pred=[])
    serialized = report.as_dict()

    assert serialized["method"] == "wilson_score"
    assert serialized["metrics"]["prevalence"]["estimate"] is None
    assert serialized["metrics"]["tpr"]["lower"] is None
    assert serialized["metrics"]["ppv"]["upper"] is None
    json.dumps(serialized, allow_nan=False)


@pytest.mark.parametrize(
    ("numerator", "denominator", "error"),
    [
        (-1, 2, ValueError),
        (3, 2, ValueError),
        (True, 2, TypeError),
    ],
)
def test_wilson_support_validation(
    numerator: int, denominator: int, error: type[Exception]
) -> None:
    with pytest.raises(error):
        wilson_score_interval(numerator, denominator)


def test_legacy_binary_metrics_construction_keeps_default_supports() -> None:
    nan = float("nan")
    metrics = BinaryMetrics(
        n=0,
        prevalence=nan,
        selection_rate=nan,
        accuracy=nan,
        tpr=nan,
        fnr=nan,
        fpr=nan,
        tnr=nan,
        ppv=nan,
        npv=nan,
        brier=nan,
    )

    assert metrics.positives == 0
    assert metrics.true_positives == 0
    assert binary_wilson_intervals(metrics).interval("accuracy").denominator == 0
