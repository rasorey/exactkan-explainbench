"""Architecture-independent binary subgroup fairness diagnostics.

The functions in this module accept NumPy arrays, PyTorch tensors, or ordinary
Python sequences.  Computation is performed on detached CPU NumPy arrays and
the reports contain plain Python values, which makes them easy to serialize.

The reported gaps and ratios are descriptive diagnostics, not certificates of
fairness.  A gap is ``max(group metric) - min(group metric)`` and a ratio is
``min(group metric) / max(group metric)``.  Undefined rates and ratios are
represented by ``NaN`` rather than silently replacing a zero denominator.

Optional sample weights define finite-population weighted means.  Raw row and
confusion-matrix counts are always retained alongside weighted support totals,
the sum of weights, and Kish's effective sample size.  Wilson intervals are
not reported for weighted estimates: arbitrary weights are not integer
Bernoulli trials.  The weighted bootstrap instead resamples observed rows and
carries each sampled row's fixed weight into the statistic.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
from torch import Tensor


ArrayLike = Union[np.ndarray, Tensor, Sequence[Any]]
SensitiveFeatures = Union[ArrayLike, Mapping[str, ArrayLike]]
GroupKey = tuple[Any, ...]

BINARY_METRIC_NAMES = (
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

WILSON_METRIC_NAMES = (
    "prevalence",
    "selection_rate",
    "accuracy",
    "tpr",
    "fnr",
    "fpr",
    "tnr",
    "ppv",
    "npv",
)


@dataclass(frozen=True)
class BinaryMetrics:
    """Binary classification metrics for one population.

    ``Brier`` is ``NaN`` when probability scores were not supplied.  Every
    conditional rate is ``NaN`` when its conditioning set is empty.
    """

    n: int
    prevalence: float
    selection_rate: float
    accuracy: float
    tpr: float
    fnr: float
    fpr: float
    tnr: float
    ppv: float
    npv: float
    brier: float
    # Defaults preserve construction compatibility for callers that created
    # BinaryMetrics directly before support counts were exposed.  Reports
    # returned by this module always populate every count explicitly.
    positives: int = 0
    negatives: int = 0
    selected: int = 0
    rejected: int = 0
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0

    # Weight diagnostics are appended with defaults to preserve construction
    # compatibility.  Metric values use these weights only when
    # ``sample_weighted`` is true; raw integer supports above never change.
    sample_weighted: bool = False
    weight_sum: float = 0.0
    effective_sample_size: float = 0.0
    positive_weight: float = 0.0
    negative_weight: float = 0.0
    selected_weight: float = 0.0
    rejected_weight: float = 0.0
    true_positive_weight: float = 0.0
    false_positive_weight: float = 0.0
    true_negative_weight: float = 0.0
    false_negative_weight: float = 0.0

    def as_dict(self) -> dict[str, Union[bool, int, float]]:
        """Return metrics in a stable, serialization-friendly order."""

        return {
            "n": self.n,
            "prevalence": self.prevalence,
            "selection_rate": self.selection_rate,
            "accuracy": self.accuracy,
            "tpr": self.tpr,
            "fnr": self.fnr,
            "fpr": self.fpr,
            "tnr": self.tnr,
            "ppv": self.ppv,
            "npv": self.npv,
            "brier": self.brier,
            "positives": self.positives,
            "negatives": self.negatives,
            "selected": self.selected,
            "rejected": self.rejected,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "true_negatives": self.true_negatives,
            "false_negatives": self.false_negatives,
            "sample_weighted": self.sample_weighted,
            "weight_sum": self.weight_sum,
            "effective_sample_size": self.effective_sample_size,
            "positive_weight": self.positive_weight,
            "negative_weight": self.negative_weight,
            "selected_weight": self.selected_weight,
            "rejected_weight": self.rejected_weight,
            "true_positive_weight": self.true_positive_weight,
            "false_positive_weight": self.false_positive_weight,
            "true_negative_weight": self.true_negative_weight,
            "false_negative_weight": self.false_negative_weight,
        }


@dataclass(frozen=True)
class SubgroupMetrics(BinaryMetrics):
    """Binary metrics associated with one intersectional group."""

    group: GroupKey = ()


@dataclass(frozen=True)
class MetricDisparity:
    """Observed range and symmetric min/max ratio for one metric."""

    metric: str
    minimum: float
    maximum: float
    gap: float
    ratio: float
    minimum_group: Optional[GroupKey]
    maximum_group: Optional[GroupKey]
    valid_groups: int


@dataclass(frozen=True)
class BinaryFairnessAudit:
    """Point estimates for an overall population and its subgroups."""

    attribute_names: tuple[str, ...]
    overall: BinaryMetrics
    groups: tuple[SubgroupMetrics, ...]
    disparities: tuple[MetricDisparity, ...]

    def disparity(self, metric: str) -> MetricDisparity:
        """Return the disparity report for ``metric``."""

        for item in self.disparities:
            if item.metric == metric:
                return item
        raise KeyError(metric)

    def group(self, key: Sequence[Any]) -> SubgroupMetrics:
        """Return metrics for an intersectional group key."""

        normalized = tuple(_normalize_group_value(value) for value in key)
        for item in self.groups:
            if item.group == normalized:
                return item
        raise KeyError(normalized)


@dataclass(frozen=True)
class BootstrapInterval:
    """Percentile bootstrap interval for one scalar estimate."""

    estimate: float
    lower: float
    upper: float
    confidence_level: float
    valid_resamples: int


@dataclass(frozen=True)
class SubgroupBootstrapIntervals:
    """Bootstrap intervals for all metrics of one subgroup."""

    group: GroupKey
    intervals: Mapping[str, BootstrapInterval]


@dataclass(frozen=True)
class DisparityBootstrapIntervals:
    """Bootstrap intervals for the gap and ratio of one metric."""

    metric: str
    gap: BootstrapInterval
    ratio: BootstrapInterval


@dataclass(frozen=True)
class BootstrapFairnessAudit:
    """Point estimates and reproducible percentile bootstrap intervals."""

    point_estimate: BinaryFairnessAudit
    overall: Mapping[str, BootstrapInterval]
    groups: tuple[SubgroupBootstrapIntervals, ...]
    disparities: tuple[DisparityBootstrapIntervals, ...]
    n_resamples: int
    confidence_level: float
    seed: int
    stratified: bool
    sample_weighted: bool = False
    estimand: str = "unweighted empirical row mean"
    resampling_method: str = "uniform row bootstrap"

    def group(self, key: Sequence[Any]) -> SubgroupBootstrapIntervals:
        """Return bootstrap intervals for an intersectional group key."""

        normalized = tuple(_normalize_group_value(value) for value in key)
        for item in self.groups:
            if item.group == normalized:
                return item
        raise KeyError(normalized)

    def disparity(self, metric: str) -> DisparityBootstrapIntervals:
        """Return bootstrap intervals for one disparity metric."""

        for item in self.disparities:
            if item.metric == metric:
                return item
        raise KeyError(metric)


@dataclass(frozen=True)
class WilsonInterval:
    """Wilson score interval for one observed binomial proportion."""

    estimate: float
    lower: float
    upper: float
    confidence_level: float
    numerator: int
    denominator: int

    def as_dict(self) -> dict[str, Any]:
        """Return a strict-JSON-compatible representation."""

        return {
            "estimate": _finite_or_none(self.estimate),
            "lower": _finite_or_none(self.lower),
            "upper": _finite_or_none(self.upper),
            "confidence_level": self.confidence_level,
            "numerator": self.numerator,
            "denominator": self.denominator,
        }


@dataclass(frozen=True)
class BinaryWilsonIntervals:
    """Wilson intervals using each binary metric's conditioning support."""

    confidence_level: float
    intervals: Mapping[str, WilsonInterval]
    available: bool = True
    reason: Optional[str] = None

    def interval(self, metric: str) -> WilsonInterval:
        """Return the Wilson interval for one supported metric."""

        if not self.available:
            raise ValueError(
                self.reason
                or "Wilson intervals are not available for this metric report"
            )

        try:
            return self.intervals[metric]
        except KeyError as error:
            if metric == "brier":
                raise KeyError("Brier is not a binomial proportion") from error
            raise

    def as_dict(self) -> dict[str, Any]:
        """Return a strict-JSON-compatible report."""

        report: dict[str, Any] = {
            "method": (
                "wilson_score"
                if self.available
                else "not_available_for_sample_weighted_estimates"
            ),
            "available": self.available,
            "confidence_level": self.confidence_level,
            "metrics": {
                name: interval.as_dict() for name, interval in self.intervals.items()
            },
        }
        if self.reason is not None:
            report["reason"] = self.reason
        return report


def compute_binary_metrics(
    y_true: ArrayLike,
    *,
    y_score: Optional[ArrayLike] = None,
    y_pred: Optional[ArrayLike] = None,
    sample_weight: Optional[ArrayLike] = None,
    threshold: float = 0.5,
) -> BinaryMetrics:
    """Compute binary metrics from labels and predictions or probabilities.

    If ``y_pred`` is omitted, predictions are obtained by thresholding
    ``y_score`` with ``score >= threshold``.  Supplying ``y_pred`` without a
    score is supported, but the Brier score is then undefined and reported as
    ``NaN``.  Probability scores must lie in ``[0, 1]``.  When supplied,
    ``sample_weight`` must be one-dimensional, finite, non-negative, and have
    positive finite sum.  All reported rates and Brier then use weighted
    means, while ``n`` and the confusion supports remain raw row counts.
    """

    labels = _as_1d_array(y_true, "y_true")
    _validate_binary(labels, "y_true")
    scores = _prepare_scores(y_score, len(labels))
    predictions = _prepare_predictions(y_pred, scores, len(labels), threshold)
    weights = _prepare_sample_weight(sample_weight, len(labels))
    return _metrics_from_arrays(
        labels,
        predictions,
        scores,
        weights,
        sample_weighted=weights is not None,
    )


def wilson_score_interval(
    numerator: int,
    denominator: int,
    *,
    confidence_level: float = 0.95,
) -> WilsonInterval:
    """Compute a two-sided Wilson score interval for a proportion.

    The interval is undefined when ``denominator`` is zero; in that case its
    estimate and bounds are ``NaN`` while the observed supports remain zero.
    ``as_dict()`` converts those undefined values to ``None`` for strict JSON.
    """

    numerator = _validate_nonnegative_integer(numerator, "numerator")
    denominator = _validate_nonnegative_integer(denominator, "denominator")
    if numerator > denominator:
        raise ValueError("numerator cannot exceed denominator")
    _validate_confidence_level(confidence_level)
    if denominator == 0:
        nan = float("nan")
        return WilsonInterval(
            estimate=nan,
            lower=nan,
            upper=nan,
            confidence_level=float(confidence_level),
            numerator=numerator,
            denominator=denominator,
        )

    proportion = numerator / denominator
    z_value = NormalDist().inv_cdf(0.5 + float(confidence_level) / 2.0)
    z_squared = z_value * z_value
    scale = 1.0 + z_squared / denominator
    center = (proportion + z_squared / (2.0 * denominator)) / scale
    half_width = (
        z_value
        / scale
        * math.sqrt(
            proportion * (1.0 - proportion) / denominator
            + z_squared / (4.0 * denominator * denominator)
        )
    )
    return WilsonInterval(
        estimate=float(proportion),
        lower=max(0.0, float(center - half_width)),
        upper=min(1.0, float(center + half_width)),
        confidence_level=float(confidence_level),
        numerator=numerator,
        denominator=denominator,
    )


def binary_wilson_intervals(
    metrics: BinaryMetrics,
    *,
    confidence_level: float = 0.95,
) -> BinaryWilsonIntervals:
    """Compute Wilson intervals from a :class:`BinaryMetrics` report.

    Each metric uses its actual conditioning support.  For example, TPR and
    FNR use the number of observed positives, while PPV uses the number of
    selected samples.  Brier is deliberately excluded because it is a mean
    squared probabilistic loss, not a binomial proportion.
    """

    if not isinstance(metrics, BinaryMetrics):
        raise TypeError("metrics must be a BinaryMetrics instance")
    _validate_confidence_level(confidence_level)
    if metrics.sample_weighted:
        return BinaryWilsonIntervals(
            confidence_level=float(confidence_level),
            intervals={},
            available=False,
            reason=(
                "Wilson score intervals require unweighted integer Bernoulli "
                "trials. Sample-weighted estimates must use a documented "
                "weighted bootstrap or design-specific replicate weights."
            ),
        )
    _validate_binary_supports(metrics)
    successes_and_trials = {
        "prevalence": (metrics.positives, metrics.n),
        "selection_rate": (metrics.selected, metrics.n),
        "accuracy": (
            metrics.true_positives + metrics.true_negatives,
            metrics.n,
        ),
        "tpr": (metrics.true_positives, metrics.positives),
        "fnr": (metrics.false_negatives, metrics.positives),
        "fpr": (metrics.false_positives, metrics.negatives),
        "tnr": (metrics.true_negatives, metrics.negatives),
        "ppv": (metrics.true_positives, metrics.selected),
        "npv": (metrics.true_negatives, metrics.rejected),
    }
    intervals = {
        name: wilson_score_interval(
            numerator,
            denominator,
            confidence_level=confidence_level,
        )
        for name, (numerator, denominator) in successes_and_trials.items()
    }
    return BinaryWilsonIntervals(
        confidence_level=float(confidence_level), intervals=intervals
    )


def compute_binary_wilson_intervals(
    y_true: ArrayLike,
    *,
    y_score: Optional[ArrayLike] = None,
    y_pred: Optional[ArrayLike] = None,
    sample_weight: Optional[ArrayLike] = None,
    threshold: float = 0.5,
    confidence_level: float = 0.95,
) -> BinaryWilsonIntervals:
    """Compute binary metrics and their Wilson intervals in one call."""

    metrics = compute_binary_metrics(
        y_true,
        y_score=y_score,
        y_pred=y_pred,
        sample_weight=sample_weight,
        threshold=threshold,
    )
    return binary_wilson_intervals(metrics, confidence_level=confidence_level)


def make_intersectional_groups(
    sensitive_features: SensitiveFeatures,
    *,
    attribute_names: Optional[Sequence[str]] = None,
) -> tuple[GroupKey, ...]:
    """Create one hashable intersectional group key per sample.

    ``sensitive_features`` may be an ``(n,)``/``(n, k)`` array or a mapping
    from attribute name to one-dimensional arrays.  Mapping insertion order is
    preserved.  Missing scalar values are normalized to the literal
    ``"<missing>"`` so all missing values form one group.
    """

    matrix, _ = _prepare_sensitive_features(sensitive_features, attribute_names)
    return _keys_from_matrix(matrix)


def effective_sample_size(sample_weight: ArrayLike) -> float:
    """Return Kish's effective sample size for finite non-negative weights.

    The result is ``(sum(w) ** 2) / sum(w ** 2)`` evaluated in a numerically
    stable normalized form.  It measures weight concentration; it is reported
    as a diagnostic and is not substituted for an integer Wilson denominator.
    """

    weights = _prepare_sample_weight(sample_weight, expected_length=None)
    assert weights is not None  # ``sample_weight`` is required by this API.
    return _kish_effective_sample_size(weights)


def compute_subgroup_metrics(
    y_true: ArrayLike,
    sensitive_features: SensitiveFeatures,
    *,
    y_score: Optional[ArrayLike] = None,
    y_pred: Optional[ArrayLike] = None,
    sample_weight: Optional[ArrayLike] = None,
    threshold: float = 0.5,
    attribute_names: Optional[Sequence[str]] = None,
) -> tuple[SubgroupMetrics, ...]:
    """Compute metrics for every observed intersectional subgroup."""

    audit = audit_binary_subgroups(
        y_true,
        sensitive_features,
        y_score=y_score,
        y_pred=y_pred,
        sample_weight=sample_weight,
        threshold=threshold,
        attribute_names=attribute_names,
        disparity_metrics=(),
    )
    return audit.groups


def compute_metric_disparities(
    groups: Sequence[SubgroupMetrics],
    *,
    metric_names: Sequence[str] = BINARY_METRIC_NAMES,
) -> tuple[MetricDisparity, ...]:
    """Compute gaps and min/max ratios across subgroup point estimates.

    Groups with an undefined value for a particular metric are excluded for
    that metric.  If no group has a finite value, the extrema, gap, and ratio
    are all ``NaN``.  A zero maximum makes the ratio undefined.
    """

    names = _validate_metric_names(metric_names)
    results: list[MetricDisparity] = []
    for name in names:
        finite = [
            (group.group, float(getattr(group, name)))
            for group in groups
            if np.isfinite(float(getattr(group, name)))
        ]
        if not finite:
            results.append(
                MetricDisparity(
                    metric=name,
                    minimum=float("nan"),
                    maximum=float("nan"),
                    gap=float("nan"),
                    ratio=float("nan"),
                    minimum_group=None,
                    maximum_group=None,
                    valid_groups=0,
                )
            )
            continue

        minimum_group, minimum = min(finite, key=lambda item: item[1])
        maximum_group, maximum = max(finite, key=lambda item: item[1])
        ratio = _safe_divide(minimum, maximum)
        results.append(
            MetricDisparity(
                metric=name,
                minimum=minimum,
                maximum=maximum,
                gap=maximum - minimum,
                ratio=ratio,
                minimum_group=minimum_group,
                maximum_group=maximum_group,
                valid_groups=len(finite),
            )
        )
    return tuple(results)


def audit_binary_subgroups(
    y_true: ArrayLike,
    sensitive_features: SensitiveFeatures,
    *,
    y_score: Optional[ArrayLike] = None,
    y_pred: Optional[ArrayLike] = None,
    sample_weight: Optional[ArrayLike] = None,
    threshold: float = 0.5,
    attribute_names: Optional[Sequence[str]] = None,
    disparity_metrics: Sequence[str] = BINARY_METRIC_NAMES,
) -> BinaryFairnessAudit:
    """Audit overall and intersectional binary performance.

    Sample weights define the weighted empirical population whose metric gaps
    are compared.  Observed groups containing rows with zero total weight are
    retained, but their weighted rates are undefined.
    """

    labels = _as_1d_array(y_true, "y_true")
    _validate_binary(labels, "y_true")
    scores = _prepare_scores(y_score, len(labels))
    predictions = _prepare_predictions(y_pred, scores, len(labels), threshold)
    weights = _prepare_sample_weight(sample_weight, len(labels))
    matrix, names = _prepare_sensitive_features(sensitive_features, attribute_names)
    if len(matrix) != len(labels):
        raise ValueError("sensitive_features must contain one row per sample")
    metric_names = _validate_metric_names(disparity_metrics)
    keys = _keys_from_matrix(matrix)
    group_order = _unique_in_order(keys)
    return _audit_prepared(
        labels,
        predictions,
        scores,
        keys,
        names,
        metric_names,
        group_order,
        weights,
        sample_weighted=weights is not None,
    )


def bootstrap_binary_subgroups(
    y_true: ArrayLike,
    sensitive_features: SensitiveFeatures,
    *,
    y_score: Optional[ArrayLike] = None,
    y_pred: Optional[ArrayLike] = None,
    sample_weight: Optional[ArrayLike] = None,
    threshold: float = 0.5,
    attribute_names: Optional[Sequence[str]] = None,
    disparity_metrics: Sequence[str] = BINARY_METRIC_NAMES,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 0,
    stratified: bool = True,
) -> BootstrapFairnessAudit:
    """Bootstrap the complete subgroup audit using percentile intervals.

    With ``stratified=True`` (the default), rows are redrawn uniformly within
    each observed intersectional group, preserving raw group sizes.  If sample
    weights are supplied, the weight attached to each sampled row is carried
    into every replicate.  Thus the estimand is the sample-weighted empirical
    mean and this is a case-resampling bootstrap conditional on the supplied
    weights; it is not a design-based survey variance estimator.  Survey
    analyses should use their official replicate weights when available.

    The random generator is local to this function and initialized with
    ``seed``; repeated calls with identical inputs and options therefore return
    the same intervals.
    """

    if isinstance(n_resamples, bool) or not isinstance(n_resamples, (int, np.integer)):
        raise TypeError("n_resamples must be an integer")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")

    labels = _as_1d_array(y_true, "y_true")
    _validate_binary(labels, "y_true")
    if len(labels) == 0:
        raise ValueError("bootstrap requires at least one sample")
    scores = _prepare_scores(y_score, len(labels))
    predictions = _prepare_predictions(y_pred, scores, len(labels), threshold)
    weights = _prepare_sample_weight(sample_weight, len(labels))
    matrix, names = _prepare_sensitive_features(sensitive_features, attribute_names)
    if len(matrix) != len(labels):
        raise ValueError("sensitive_features must contain one row per sample")
    metric_names = _validate_metric_names(disparity_metrics)
    keys = _keys_from_matrix(matrix)
    group_order = _unique_in_order(keys)
    point = _audit_prepared(
        labels,
        predictions,
        scores,
        keys,
        names,
        metric_names,
        group_order,
        weights,
        sample_weighted=weights is not None,
    )

    overall_samples = {
        name: np.full(n_resamples, np.nan, dtype=np.float64)
        for name in BINARY_METRIC_NAMES
    }
    group_samples = {
        key: {
            name: np.full(n_resamples, np.nan, dtype=np.float64)
            for name in BINARY_METRIC_NAMES
        }
        for key in group_order
    }
    disparity_samples = {
        name: {
            "gap": np.full(n_resamples, np.nan, dtype=np.float64),
            "ratio": np.full(n_resamples, np.nan, dtype=np.float64),
        }
        for name in metric_names
    }

    rng = np.random.default_rng(int(seed))
    group_indices = {
        key: np.asarray(
            [index for index, observed in enumerate(keys) if observed == key],
            dtype=np.int64,
        )
        for key in group_order
    }
    for replicate in range(n_resamples):
        if stratified:
            chunks = [
                rng.choice(indices, size=len(indices), replace=True)
                for indices in group_indices.values()
            ]
            sample_indices = np.concatenate(chunks)
        else:
            sample_indices = rng.integers(
                0, len(labels), size=len(labels), dtype=np.int64
            )

        sampled_keys = tuple(keys[index] for index in sample_indices)
        replicate_audit = _audit_prepared(
            labels[sample_indices],
            predictions[sample_indices],
            None if scores is None else scores[sample_indices],
            sampled_keys,
            names,
            metric_names,
            group_order,
            None if weights is None else weights[sample_indices],
            sample_weighted=weights is not None,
        )
        for name in BINARY_METRIC_NAMES:
            overall_samples[name][replicate] = float(
                getattr(replicate_audit.overall, name)
            )
        by_group = {item.group: item for item in replicate_audit.groups}
        for key in group_order:
            item = by_group[key]
            for name in BINARY_METRIC_NAMES:
                group_samples[key][name][replicate] = float(getattr(item, name))
        for disparity in replicate_audit.disparities:
            disparity_samples[disparity.metric]["gap"][replicate] = disparity.gap
            disparity_samples[disparity.metric]["ratio"][replicate] = disparity.ratio

    overall_intervals = {
        name: _percentile_interval(
            float(getattr(point.overall, name)),
            values,
            confidence_level,
        )
        for name, values in overall_samples.items()
    }
    point_groups = {item.group: item for item in point.groups}
    subgroup_intervals = tuple(
        SubgroupBootstrapIntervals(
            group=key,
            intervals={
                name: _percentile_interval(
                    float(getattr(point_groups[key], name)),
                    values,
                    confidence_level,
                )
                for name, values in group_samples[key].items()
            },
        )
        for key in group_order
    )
    point_disparities = {item.metric: item for item in point.disparities}
    disparity_intervals = tuple(
        DisparityBootstrapIntervals(
            metric=name,
            gap=_percentile_interval(
                point_disparities[name].gap,
                disparity_samples[name]["gap"],
                confidence_level,
            ),
            ratio=_percentile_interval(
                point_disparities[name].ratio,
                disparity_samples[name]["ratio"],
                confidence_level,
            ),
        )
        for name in metric_names
    )
    return BootstrapFairnessAudit(
        point_estimate=point,
        overall=overall_intervals,
        groups=subgroup_intervals,
        disparities=disparity_intervals,
        n_resamples=int(n_resamples),
        confidence_level=float(confidence_level),
        seed=int(seed),
        stratified=bool(stratified),
        sample_weighted=weights is not None,
        estimand=(
            "sample-weighted empirical mean"
            if weights is not None
            else "unweighted empirical row mean"
        ),
        resampling_method=(
            "uniform case-resampling bootstrap with fixed row weights"
            if weights is not None
            else "uniform case-resampling bootstrap"
        ),
    )


# Short aliases for callers that prefer noun-style function names.
binary_metrics = compute_binary_metrics
subgroup_metrics = compute_subgroup_metrics


def _metrics_from_arrays(
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: Optional[np.ndarray],
    weights: Optional[np.ndarray] = None,
    *,
    sample_weighted: bool = False,
) -> BinaryMetrics:
    n = len(labels)
    if weights is not None and len(weights) != n:
        raise ValueError("sample_weight must have the same length as y_true")
    if n == 0:
        nan = float("nan")
        return BinaryMetrics(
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
            positives=0,
            negatives=0,
            selected=0,
            rejected=0,
            true_positives=0,
            false_positives=0,
            true_negatives=0,
            false_negatives=0,
            sample_weighted=sample_weighted,
            weight_sum=0.0,
            effective_sample_size=0.0,
            positive_weight=0.0,
            negative_weight=0.0,
            selected_weight=0.0,
            rejected_weight=0.0,
            true_positive_weight=0.0,
            false_positive_weight=0.0,
            true_negative_weight=0.0,
            false_negative_weight=0.0,
        )

    positive = labels == 1
    negative = ~positive
    predicted_positive = predictions == 1
    predicted_negative = ~predicted_positive
    true_positive = int(np.count_nonzero(positive & predicted_positive))
    false_negative = int(np.count_nonzero(positive & predicted_negative))
    false_positive = int(np.count_nonzero(negative & predicted_positive))
    true_negative = int(np.count_nonzero(negative & predicted_negative))
    actual_positive = true_positive + false_negative
    actual_negative = false_positive + true_negative
    selected = true_positive + false_positive
    rejected = true_negative + false_negative

    metric_weights = (
        np.ones(n, dtype=np.float64) if weights is None else weights
    )
    weight_sum = float(np.sum(metric_weights, dtype=np.float64))
    true_positive_weight = _weight_sum(metric_weights, positive & predicted_positive)
    false_negative_weight = _weight_sum(metric_weights, positive & predicted_negative)
    false_positive_weight = _weight_sum(metric_weights, negative & predicted_positive)
    true_negative_weight = _weight_sum(metric_weights, negative & predicted_negative)
    positive_weight = true_positive_weight + false_negative_weight
    negative_weight = false_positive_weight + true_negative_weight
    selected_weight = true_positive_weight + false_positive_weight
    rejected_weight = true_negative_weight + false_negative_weight
    brier = (
        _weighted_mean(
            np.square(scores - labels.astype(np.float64)),
            metric_weights,
        )
        if scores is not None and weight_sum > 0.0
        else float("nan")
    )
    return BinaryMetrics(
        n=n,
        prevalence=_safe_divide(positive_weight, weight_sum),
        selection_rate=_safe_divide(selected_weight, weight_sum),
        accuracy=_safe_divide(
            true_positive_weight + true_negative_weight,
            weight_sum,
        ),
        tpr=_safe_divide(true_positive_weight, positive_weight),
        fnr=_safe_divide(false_negative_weight, positive_weight),
        fpr=_safe_divide(false_positive_weight, negative_weight),
        tnr=_safe_divide(true_negative_weight, negative_weight),
        ppv=_safe_divide(true_positive_weight, selected_weight),
        npv=_safe_divide(true_negative_weight, rejected_weight),
        brier=brier,
        positives=actual_positive,
        negatives=actual_negative,
        selected=selected,
        rejected=rejected,
        true_positives=true_positive,
        false_positives=false_positive,
        true_negatives=true_negative,
        false_negatives=false_negative,
        sample_weighted=sample_weighted,
        weight_sum=weight_sum,
        effective_sample_size=_kish_effective_sample_size(metric_weights),
        positive_weight=positive_weight,
        negative_weight=negative_weight,
        selected_weight=selected_weight,
        rejected_weight=rejected_weight,
        true_positive_weight=true_positive_weight,
        false_positive_weight=false_positive_weight,
        true_negative_weight=true_negative_weight,
        false_negative_weight=false_negative_weight,
    )


def _audit_prepared(
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: Optional[np.ndarray],
    keys: tuple[GroupKey, ...],
    attribute_names: tuple[str, ...],
    metric_names: tuple[str, ...],
    group_order: tuple[GroupKey, ...],
    weights: Optional[np.ndarray] = None,
    *,
    sample_weighted: bool = False,
) -> BinaryFairnessAudit:
    overall = _metrics_from_arrays(
        labels,
        predictions,
        scores,
        weights,
        sample_weighted=sample_weighted,
    )
    groups: list[SubgroupMetrics] = []
    for key in group_order:
        mask = np.fromiter(
            (observed == key for observed in keys),
            dtype=np.bool_,
            count=len(keys),
        )
        metrics = _metrics_from_arrays(
            labels[mask],
            predictions[mask],
            None if scores is None else scores[mask],
            None if weights is None else weights[mask],
            sample_weighted=sample_weighted,
        )
        groups.append(SubgroupMetrics(group=key, **metrics.as_dict()))
    disparities = compute_metric_disparities(groups, metric_names=metric_names)
    return BinaryFairnessAudit(
        attribute_names=attribute_names,
        overall=overall,
        groups=tuple(groups),
        disparities=disparities,
    )


def _prepare_scores(
    y_score: Optional[ArrayLike], expected_length: int
) -> Optional[np.ndarray]:
    if y_score is None:
        return None
    scores = _as_1d_array(y_score, "y_score").astype(np.float64, copy=False)
    if len(scores) != expected_length:
        raise ValueError("y_score must have the same length as y_true")
    if not np.all(np.isfinite(scores)):
        raise ValueError("y_score must contain only finite values")
    if np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("y_score must contain probabilities in [0, 1]")
    return scores


def _prepare_sample_weight(
    sample_weight: Optional[ArrayLike],
    expected_length: Optional[int],
) -> Optional[np.ndarray]:
    if sample_weight is None:
        return None
    raw = _to_numpy(sample_weight)
    if raw.ndim != 1:
        raise ValueError("sample_weight must be one-dimensional")
    if expected_length is not None and len(raw) != expected_length:
        raise ValueError("sample_weight must have the same length as y_true")
    if raw.dtype.kind not in "iuf":
        raise TypeError("sample_weight must contain real numeric values")
    weights = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(weights)):
        raise ValueError("sample_weight must contain only finite values")
    if np.any(weights < 0.0):
        raise ValueError("sample_weight must be non-negative")
    weight_sum = float(np.sum(weights, dtype=np.float64))
    if not math.isfinite(weight_sum):
        raise ValueError("sample_weight must have a finite sum")
    if weight_sum <= 0.0:
        raise ValueError("sample_weight must have a positive sum")
    return weights


def _prepare_predictions(
    y_pred: Optional[ArrayLike],
    scores: Optional[np.ndarray],
    expected_length: int,
    threshold: float,
) -> np.ndarray:
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and in [0, 1]")
    if y_pred is None:
        if scores is None:
            raise ValueError("either y_pred or y_score must be supplied")
        return (scores >= threshold).astype(np.int8)
    predictions = _as_1d_array(y_pred, "y_pred")
    if len(predictions) != expected_length:
        raise ValueError("y_pred must have the same length as y_true")
    _validate_binary(predictions, "y_pred")
    return predictions.astype(np.int8, copy=False)


def _prepare_sensitive_features(
    sensitive_features: SensitiveFeatures,
    attribute_names: Optional[Sequence[str]],
) -> tuple[np.ndarray, tuple[str, ...]]:
    if isinstance(sensitive_features, Mapping):
        if not sensitive_features:
            raise ValueError("sensitive_features mapping cannot be empty")
        mapping_names = tuple(str(name) for name in sensitive_features)
        columns = [
            _as_1d_array(values, "sensitive_features[%r]" % name)
            for name, values in sensitive_features.items()
        ]
        lengths = {len(column) for column in columns}
        if len(lengths) != 1:
            raise ValueError("all sensitive feature columns must have the same length")
        matrix = np.empty((len(columns[0]), len(columns)), dtype=object)
        for index, column in enumerate(columns):
            matrix[:, index] = column
        if attribute_names is not None:
            supplied = tuple(str(name) for name in attribute_names)
            if supplied != mapping_names:
                raise ValueError("attribute_names must match mapping keys and order")
        names = mapping_names
    else:
        raw = _to_numpy(sensitive_features)
        if raw.ndim == 1:
            matrix = raw.reshape(-1, 1).astype(object, copy=False)
        elif raw.ndim == 2:
            matrix = raw.astype(object, copy=False)
        else:
            raise ValueError("sensitive_features must be one- or two-dimensional")
        width = matrix.shape[1]
        if width == 0:
            raise ValueError("sensitive_features must contain at least one attribute")
        names = (
            tuple(str(name) for name in attribute_names)
            if attribute_names is not None
            else tuple("attribute_%d" % index for index in range(width))
        )
    if len(names) != matrix.shape[1]:
        raise ValueError(
            "attribute_names must match the number of sensitive attributes"
        )
    if len(set(names)) != len(names):
        raise ValueError("attribute_names must be unique")
    return matrix, names


def _keys_from_matrix(matrix: np.ndarray) -> tuple[GroupKey, ...]:
    return tuple(
        tuple(_normalize_group_value(value) for value in row) for row in matrix
    )


def _normalize_group_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    try:
        if bool(np.isscalar(value)) and bool(np.isnan(value)):
            return "<missing>"
    except (TypeError, ValueError):
        pass
    try:
        hash(value)
    except TypeError as error:
        raise ValueError(
            "sensitive feature values must be scalar and hashable"
        ) from error
    return value


def _unique_in_order(keys: Sequence[GroupKey]) -> tuple[GroupKey, ...]:
    return tuple(dict.fromkeys(keys))


def _as_1d_array(values: ArrayLike, name: str) -> np.ndarray:
    array = _to_numpy(values)
    if array.ndim != 1:
        raise ValueError("%s must be one-dimensional" % name)
    return array


def _to_numpy(values: ArrayLike) -> np.ndarray:
    if isinstance(values, Tensor):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def _validate_binary(values: np.ndarray, name: str) -> None:
    try:
        valid = np.logical_or(values == 0, values == 1)
    except (TypeError, ValueError) as error:
        raise ValueError("%s must contain only 0 and 1" % name) from error
    if not np.all(valid):
        raise ValueError("%s must contain only 0 and 1" % name)


def _validate_metric_names(names: Sequence[str]) -> tuple[str, ...]:
    normalized = tuple(names)
    unknown = [name for name in normalized if name not in BINARY_METRIC_NAMES]
    if unknown:
        raise ValueError("unknown binary metric(s): %s" % ", ".join(unknown))
    if len(set(normalized)) != len(normalized):
        raise ValueError("metric names must be unique")
    return normalized


def _safe_divide(numerator: Union[int, float], denominator: Union[int, float]) -> float:
    if denominator == 0:
        return float("nan")
    return float(numerator / denominator)


def _weight_sum(weights: np.ndarray, mask: np.ndarray) -> float:
    return float(np.sum(weights[mask], dtype=np.float64))


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    weight_sum = float(np.sum(weights, dtype=np.float64))
    if weight_sum <= 0.0:
        return float("nan")
    # Normalize first so large, but finite, weight scales do not overflow the
    # numerator and do not alter the estimand.
    normalized = weights / weight_sum
    return float(np.sum(normalized * values, dtype=np.float64))


def _kish_effective_sample_size(weights: np.ndarray) -> float:
    weight_sum = float(np.sum(weights, dtype=np.float64))
    if weight_sum <= 0.0:
        return 0.0
    normalized = weights / weight_sum
    squared_sum = float(np.sum(np.square(normalized), dtype=np.float64))
    return 0.0 if squared_sum == 0.0 else float(1.0 / squared_sum)


def _validate_nonnegative_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("%s must be an integer" % name)
    normalized = int(value)
    if normalized < 0:
        raise ValueError("%s must be non-negative" % name)
    return normalized


def _validate_confidence_level(confidence_level: float) -> None:
    if isinstance(confidence_level, bool) or not isinstance(
        confidence_level, (int, float, np.integer, np.floating)
    ):
        raise TypeError("confidence_level must be a real number")
    if not math.isfinite(float(confidence_level)) or not (
        0.0 < float(confidence_level) < 1.0
    ):
        raise ValueError("confidence_level must be between 0 and 1")


def _validate_binary_supports(metrics: BinaryMetrics) -> None:
    count_names = (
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
    counts = {
        name: _validate_nonnegative_integer(getattr(metrics, name), name)
        for name in count_names
    }
    consistent = (
        counts["positives"] + counts["negatives"] == counts["n"]
        and counts["selected"] + counts["rejected"] == counts["n"]
        and counts["true_positives"] + counts["false_negatives"] == counts["positives"]
        and counts["false_positives"] + counts["true_negatives"] == counts["negatives"]
        and counts["true_positives"] + counts["false_positives"] == counts["selected"]
        and counts["true_negatives"] + counts["false_negatives"] == counts["rejected"]
    )
    if not consistent:
        raise ValueError("BinaryMetrics support counts are inconsistent")


def _finite_or_none(value: float) -> Optional[float]:
    return float(value) if math.isfinite(float(value)) else None


def _percentile_interval(
    estimate: float,
    samples: np.ndarray,
    confidence_level: float,
) -> BootstrapInterval:
    finite = samples[np.isfinite(samples)]
    if len(finite) == 0:
        lower = upper = float("nan")
    else:
        tail = (1.0 - confidence_level) / 2.0
        lower, upper = np.quantile(finite, [tail, 1.0 - tail])
        lower = float(lower)
        upper = float(upper)
    return BootstrapInterval(
        estimate=float(estimate),
        lower=lower,
        upper=upper,
        confidence_level=float(confidence_level),
        valid_resamples=len(finite),
    )


__all__ = [
    "BINARY_METRIC_NAMES",
    "WILSON_METRIC_NAMES",
    "BinaryFairnessAudit",
    "BinaryMetrics",
    "BinaryWilsonIntervals",
    "BootstrapFairnessAudit",
    "BootstrapInterval",
    "DisparityBootstrapIntervals",
    "MetricDisparity",
    "SubgroupBootstrapIntervals",
    "SubgroupMetrics",
    "WilsonInterval",
    "audit_binary_subgroups",
    "binary_metrics",
    "bootstrap_binary_subgroups",
    "binary_wilson_intervals",
    "compute_binary_metrics",
    "compute_binary_wilson_intervals",
    "compute_metric_disparities",
    "compute_subgroup_metrics",
    "effective_sample_size",
    "make_intersectional_groups",
    "subgroup_metrics",
    "wilson_score_interval",
]
