"""Fast, auditable explanations for pretrained PyTorch models.

The exact backend targets ``Linear, ReLU, ..., Linear`` models.  It compiles
the model to the canonical piecewise-linear KAN representation and reuses the
project's algebraic region and path explainers.  Other differentiable PyTorch
models fall back to a clearly labelled autograd backend with numerical path
integration.

The module deliberately separates three questions:

* what the function does locally and along a specified path;
* how its observed behaviour differs across supplied groups;
* which inputs or internal coordinates are *candidates* for protected-attribute
  proxies.

The last two require representative data and contextual judgement.  They are
diagnostics, not a certificate of fairness or causality.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import torch
from torch import Tensor, nn

from .conversion import kan_to_mlp, mlp_to_kan
from .explain import explain_global_features, local_affine_explanation
from .path_explain import explain_relu_kan_paths_exact
from .regions import certify_affine_regions
from .verification import compare_models


PathLike = Union[str, Path]


@dataclass(frozen=True)
class AuditConfig:
    """Configuration for :func:`audit_model`.

    ``outputs_are_logits`` controls conversion to binary probabilities for the
    behavioural audit.  It never changes the scalar function being explained.
    With two logit outputs and ``explain_binary_margin=True``, that scalar is
    the positive logit minus the other logit.  Otherwise ``output_index`` must
    select the same output as ``positive_class_index``.  Multiclass models must
    be wrapped in an explicit scalar one-vs-rest target before auditing.
    """

    output_index: int = 0
    positive_class_index: int = 1
    classification_threshold: float = 0.5
    outputs_are_logits: bool = True
    explain_binary_margin: bool = True
    baseline_strategy: str = "median"
    top_features: int = 10
    local_samples: int = 12
    max_global_samples: int = 4096
    max_validation_samples: int = 512
    approximate_ig_steps: int = 128
    approximate_ig_step_batch: int = 32
    max_path_intervals: int = 100_000
    boundary_policy: str = "zero"
    bootstrap_replicates: int = 1000
    confidence_level: float = 0.95
    min_group_size_warning: int = 30
    min_condition_support_warning: int = 20
    max_sensitive_categories: int = 50
    max_intersectional_groups: int = 100
    max_proxy_samples: int = 1024
    max_proxy_features: int = 100
    proxy_report_limit: int = 10
    seed: int = 20_260_817

    def __post_init__(self) -> None:
        integer_fields = {
            "output_index": self.output_index,
            "positive_class_index": self.positive_class_index,
            "top_features": self.top_features,
            "local_samples": self.local_samples,
            "max_global_samples": self.max_global_samples,
            "max_validation_samples": self.max_validation_samples,
            "approximate_ig_steps": self.approximate_ig_steps,
            "approximate_ig_step_batch": self.approximate_ig_step_batch,
            "max_path_intervals": self.max_path_intervals,
            "bootstrap_replicates": self.bootstrap_replicates,
            "min_group_size_warning": self.min_group_size_warning,
            "min_condition_support_warning": self.min_condition_support_warning,
            "max_sensitive_categories": self.max_sensitive_categories,
            "max_intersectional_groups": self.max_intersectional_groups,
            "max_proxy_samples": self.max_proxy_samples,
            "max_proxy_features": self.max_proxy_features,
            "proxy_report_limit": self.proxy_report_limit,
            "seed": self.seed,
        }
        for name, value in integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if self.output_index < 0 or self.positive_class_index < 0:
            raise ValueError("output indices must be non-negative")
        for name in (
            "top_features",
            "local_samples",
            "max_global_samples",
            "max_validation_samples",
            "approximate_ig_steps",
            "approximate_ig_step_batch",
            "max_path_intervals",
            "min_group_size_warning",
            "min_condition_support_warning",
            "max_sensitive_categories",
            "max_intersectional_groups",
            "max_proxy_samples",
            "max_proxy_features",
            "proxy_report_limit",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.bootstrap_replicates < 0:
            raise ValueError("bootstrap_replicates must be non-negative")
        if not 0.0 < self.classification_threshold < 1.0:
            raise ValueError("classification_threshold must be in (0, 1)")
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be in (0, 1)")
        if self.baseline_strategy not in {"zero", "mean", "median"}:
            raise ValueError("baseline_strategy must be 'zero', 'mean', or 'median'")
        if self.boundary_policy not in {"raise", "zero"}:
            raise ValueError("boundary_policy must be 'raise' or 'zero'")


@dataclass(frozen=True)
class AuditResult:
    """Serializable result returned by :func:`audit_model`."""

    schema_version: str
    created_utc: str
    summary: Mapping[str, Any]
    global_explanation: Mapping[str, Any]
    local_explanations: Mapping[str, Any]
    fairness: Optional[Mapping[str, Any]]
    proxies: Optional[Mapping[str, Any]]
    validation: Mapping[str, Any]
    warnings: tuple[str, ...]
    timings_seconds: Mapping[str, float]
    grouped_explanations: Optional[Mapping[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary using report section names."""

        return _json_compatible(
            {
                "schema_version": self.schema_version,
                "created_utc": self.created_utc,
                "summary": dict(self.summary),
                "global": dict(self.global_explanation),
                "local": dict(self.local_explanations),
                "grouped_explanations": (
                    None
                    if self.grouped_explanations is None
                    else dict(self.grouped_explanations)
                ),
                "fairness": (None if self.fairness is None else dict(self.fairness)),
                "proxies": (None if self.proxies is None else dict(self.proxies)),
                "validation": dict(self.validation),
                "warnings": list(self.warnings),
                "timings_seconds": dict(self.timings_seconds),
            }
        )


@dataclass(frozen=True)
class _FeatureUnit:
    """One intervention/explanation unit after resolving declared groups."""

    name: str
    indices: tuple[int, ...]
    declared: bool


class _ScalarOutput(nn.Module):
    """Select one model output or a binary logit margin."""

    def __init__(
        self,
        model: nn.Module,
        output_index: int,
        other_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.output_index = output_index
        self.other_index = other_index

    def forward(self, inputs: Tensor) -> Tensor:
        outputs = _as_output_matrix(self.model(inputs))
        selected = outputs[:, self.output_index]
        if self.other_index is not None:
            selected = selected - outputs[:, self.other_index]
        return selected.unsqueeze(-1)


def audit_model(
    model: nn.Module,
    inputs: Tensor,
    *,
    feature_names: Optional[Sequence[str]] = None,
    feature_groups: Optional[Mapping[str, Sequence[int]]] = None,
    baseline: Optional[Tensor] = None,
    targets: Optional[Tensor] = None,
    sample_weight: Optional[Tensor] = None,
    sensitive_features: Optional[Mapping[str, Tensor]] = None,
    local_indices: Optional[Union[Tensor, Sequence[int]]] = None,
    global_indices: Optional[Union[Tensor, Sequence[int]]] = None,
    validation_indices: Optional[Union[Tensor, Sequence[int]]] = None,
    forced_proxy_feature_indices: Optional[Union[Tensor, Sequence[int]]] = None,
    forced_proxy_group_names: Optional[Sequence[str]] = None,
    config: Optional[AuditConfig] = None,
) -> AuditResult:
    """Audit a pretrained model without retraining it.

    Args:
        model: A PyTorch module whose first dimension is the sample dimension.
            The current behavioural audit accepts one scalar output or exactly
            two class outputs; multiclass callers must supply a scalar wrapper.
        inputs: A two-dimensional floating tensor ``(samples, features)``.
        feature_names: Human-readable feature names.
        feature_groups: Optional, possibly partial mapping from a semantic
            feature name to unique input-column indices. Declared groups may
            not overlap. Uncovered columns remain implicit singleton groups.
            A multi-column binary block with exactly one active column per
            row (or at most one for drop-first encoding) is treated as one
            categorical feature: its attributions are summed before taking
            absolute values and its proxy intervention changes the whole
            block to one valid encoded category.
        baseline: Optional one-dimensional explanation reference.
        targets: Optional binary ground-truth labels used by the behavioural
            fairness audit. For two class outputs these are class IDs ``0/1``
            and are recoded as ``target == positive_class_index``. For a
            scalar output they are already the positive indicator and are
            preserved unchanged.
        sample_weight: Optional one-dimensional, finite, non-negative sample
            weights with positive sum. They affect predictive and subgroup
            metrics and are also reported as a secondary, sample-weighted
            view of proxy association and intervention magnitude. Explanation
            case selection, global attribution, and proxy preselection remain
            row-based. Reports retain the unweighted estimates.
        sensitive_features: Mapping from protected-attribute name to a
            one-dimensional vector of group labels.  These labels are used for
            evaluation only; they are never added to the model input.
        local_indices: Optional fixed row indices for the local explanations.
            Supplying them makes case selection independent of labels and
            model errors.  When omitted, representative cases are selected
            deterministically from the observed scores and labels.
        global_indices: Optional fixed rows for the global explanation. When
            omitted, a deterministic row subsample obeying
            ``max_global_samples`` is used.
        validation_indices: Optional fixed rows for exactness validation.
            When omitted, a deterministic row subsample obeying
            ``max_validation_samples`` is used.
        forced_proxy_feature_indices: Optional input-column indices whose
            effective units must be screened even when association-based
            preselection reaches ``max_proxy_features``. An index inside a
            declared group forces that whole group, never one dummy column.
        forced_proxy_group_names: Optional declared group names that must be
            screened and retained in each protected-attribute candidate list.
        config: Audit limits and modelling choices.

    The function first attempts the exact ReLU/KAN backend.  Failure to match
    the exact architecture is not swallowed as an analysis failure: it selects
    the approximate autograd backend and records the reason in ``warnings``.
    """

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    _validate_inputs(inputs)
    settings = AuditConfig() if config is None else config
    names = _feature_names(inputs.shape[1], feature_names)
    declared_groups = _prepare_feature_groups(
        feature_groups,
        feature_count=inputs.shape[1],
    )
    feature_units = _feature_units(
        declared_groups,
        feature_names=names,
        feature_count=inputs.shape[1],
    )
    forced_unit_names = _prepare_forced_proxy_units(
        forced_proxy_feature_indices,
        forced_proxy_group_names,
        declared_groups=declared_groups,
        feature_units=feature_units,
        feature_count=inputs.shape[1],
    )
    protected = _prepare_sensitive_features(
        sensitive_features,
        sample_count=inputs.shape[0],
        max_categories=settings.max_sensitive_categories,
        max_intersectional_groups=settings.max_intersectional_groups,
    )
    labels = _prepare_targets(targets, sample_count=inputs.shape[0])
    weights = _prepare_sample_weight(sample_weight, sample_count=inputs.shape[0])
    working_inputs, input_warning = _align_inputs_to_model(model, inputs)
    reference = _prepare_baseline(working_inputs, baseline, settings.baseline_strategy)
    warnings: list[str] = []
    if input_warning is not None:
        warnings.append(input_warning)
    warnings.append(
        "La referencia de atribución es una elección analítica; cambiarla "
        "puede cambiar las contribuciones sin cambiar el modelo."
    )

    training_states = tuple((module, module.training) for module in model.modules())
    started = time.perf_counter()
    timings: dict[str, float] = {}
    try:
        model.eval()
        prediction_started = time.perf_counter()
        with torch.no_grad():
            raw_outputs = _as_output_matrix(model(working_inputs))
        _validate_finite_outputs(raw_outputs)
        scores, predictions = _binary_predictions(
            raw_outputs,
            positive_class_index=settings.positive_class_index,
            threshold=settings.classification_threshold,
            outputs_are_logits=settings.outputs_are_logits,
        )
        labels, target_encoding = _encode_targets_for_outputs(
            labels,
            output_count=raw_outputs.shape[1],
            positive_class_index=settings.positive_class_index,
        )
        timings["prediction"] = time.perf_counter() - prediction_started

        explanation_model, explained_index, explained_scalar = (
            _prepare_explanation_model(model, raw_outputs, settings)
        )

        backend_started = time.perf_counter()
        exact_kan = None
        exact_reason: Optional[str] = None
        try:
            if not isinstance(explanation_model, nn.Sequential):
                raise TypeError("the selected scalar model is not Sequential")
            exact_kan = mlp_to_kan(explanation_model)
            backend = "exact_relu_kan"
            exactness = "algebraically_exact"
        except (TypeError, ValueError) as error:
            backend = "autograd_numerical_path"
            exactness = "local_derivatives_exact_path_integral_approximate"
            exact_reason = str(error)
            warnings.append(
                "La arquitectura no pertenece al subconjunto ReLU exacto; "
                "se usa autograd e integración numérica: " + str(error)
            )
        timings["backend_selection"] = time.perf_counter() - backend_started

        if local_indices is None:
            selected_indices = _representative_indices(
                scores.detach().cpu(),
                None if labels is None else labels.detach().cpu(),
                settings.local_samples,
                threshold=settings.classification_threshold,
            )
            local_case_selection = "deterministic_representative_cases"
        else:
            selected_indices = _prepare_local_indices(
                local_indices,
                sample_count=len(working_inputs),
            )
            local_case_selection = "explicit_indices"
        if global_indices is None:
            selected_global_indices = _deterministic_subsample(
                len(working_inputs), settings.max_global_samples, settings.seed
            )
            global_case_selection = "deterministic_row_subsample"
        else:
            selected_global_indices = _prepare_row_indices(
                global_indices,
                sample_count=len(working_inputs),
                name="global_indices",
            )
            global_case_selection = "explicit_indices"
        if validation_indices is None:
            selected_validation_indices = _deterministic_subsample(
                len(working_inputs), settings.max_validation_samples, settings.seed
            )
            validation_case_selection = "deterministic_row_subsample"
        else:
            selected_validation_indices = _prepare_row_indices(
                validation_indices,
                sample_count=len(working_inputs),
                name="validation_indices",
            )
            validation_case_selection = "explicit_indices"

        explanation_started = time.perf_counter()
        if exact_kan is not None:
            global_report, local_report, grouped_report, validation = (
                _audit_exact_backend(
                    explanation_model,
                    exact_kan,
                    working_inputs,
                    names,
                    reference,
                    explained_index,
                    selected_indices,
                    selected_global_indices,
                    selected_validation_indices,
                    raw_outputs,
                    scores,
                    predictions,
                    labels,
                    settings,
                    feature_units if declared_groups is not None else None,
                    declared_group_count=(
                        0 if declared_groups is None else len(declared_groups)
                    ),
                    declared_feature_count=(
                        0
                        if declared_groups is None
                        else sum(len(indices) for indices in declared_groups.values())
                    ),
                )
            )
        else:
            global_report, local_report, grouped_report, validation = (
                _audit_generic_backend(
                    explanation_model,
                    working_inputs,
                    names,
                    reference,
                    selected_indices,
                    selected_global_indices,
                    raw_outputs,
                    scores,
                    predictions,
                    labels,
                    settings,
                    feature_units if declared_groups is not None else None,
                    declared_group_count=(
                        0 if declared_groups is None else len(declared_groups)
                    ),
                    declared_feature_count=(
                        0
                        if declared_groups is None
                        else sum(len(indices) for indices in declared_groups.values())
                    ),
                )
            )
        timings["explanations"] = time.perf_counter() - explanation_started

        boundary_segments = int(validation.get("positive_measure_boundary_segments", 0))
        if boundary_segments:
            warnings.append(
                "La trayectoria sigue una frontera ReLU durante un intervalo "
                "de longitud positiva. La atribución aplica explícitamente "
                "la convención de subgradiente indicada por boundary_policy; "
                "no existe un gradiente ambiente ordinario único en ese tramo."
            )

        fairness_started = time.perf_counter()
        predictive_metrics = _predictive_metrics_report(
            labels,
            scores.detach().cpu(),
            predictions.detach().cpu(),
            weights,
            settings,
        )
        fairness_report = _fairness_report(
            labels,
            scores.detach().cpu(),
            predictions.detach().cpu(),
            protected,
            weights,
            settings,
        )
        timings["fairness"] = time.perf_counter() - fairness_started

        proxy_started = time.perf_counter()
        proxy_report = _proxy_report(
            model,
            working_inputs,
            reference,
            names,
            protected,
            weights,
            global_report,
            settings,
            feature_units=feature_units,
            grouped_report=grouped_report,
            forced_unit_names=forced_unit_names,
        )
        timings["proxy_screen"] = time.perf_counter() - proxy_started

        if protected is None:
            warnings.append(
                "No se proporcionaron atributos protegidos: no se ejecutó "
                "la auditoría de subgrupos ni el cribado de proxies."
            )
        elif labels is None:
            warnings.append(
                "Sin etiquetas reales solo pueden medirse diferencias de "
                "selección; no pueden estimarse diferencias de error."
            )
        if proxy_report is not None:
            warnings.append(
                "Los proxies señalados combinan asociación e intervención "
                "directa al baseline; son candidatos heurísticos, no pruebas "
                "causales ni de discriminación."
            )
        if weights is not None:
            warnings.append(
                "Los pesos muestrales se aplican a las métricas predictivas y "
                "de subgrupos, y se ofrece una vista ponderada secundaria del "
                "cribado de proxies. La selección de casos, las atribuciones "
                "globales y la preselección de proxies permanecen sin ponderar."
            )

        timings["total"] = time.perf_counter() - started
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        trainable_count = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        key_findings = _key_findings(
            backend,
            global_report,
            fairness_report,
            proxy_report,
            validation,
        )
        numerical_tolerance = float(validation.get("absolute_tolerance", 1e-9))
        exact_core_validated = (
            backend == "exact_relu_kan"
            and bool(validation.get("round_trip_state_tensors_equal"))
            and float(validation.get("path_completeness_max_abs_error", 1.0))
            <= numerical_tolerance
        )
        if exact_core_validated and boundary_segments == 0:
            technical_status = "exacto_y_validado"
            explanation_fidelity_status = "exacta_y_validada"
        elif exact_core_validated:
            technical_status = "exacto_con_ambiguedad_de_frontera"
            explanation_fidelity_status = "exacta_bajo_convencion_de_frontera"
        else:
            technical_status = "aproximado_o_requiere_revision"
            explanation_fidelity_status = (
                "aproximada_por_integracion_numerica"
                if backend != "exact_relu_kan"
                else "equivalencia_exacta_con_validacion_pendiente"
            )
        predictive_evaluation_status = (
            "disponible_con_etiquetas_binarias"
            if labels is not None
            else "no_disponible_sin_etiquetas"
        )
        if protected is None:
            fairness_evidence_level = "no_evaluada_sin_atributos_sensibles"
        elif labels is None:
            fairness_evidence_level = "descriptiva_solo_diferencias_de_seleccion"
        else:
            fairness_evidence_level = "observacional_con_etiquetas_y_subgrupos"
        unweighted_prediction_positive_rate = float(predictions.double().mean().item())
        weighted_prediction_positive_rate = _weighted_tensor_mean(
            predictions.double(), weights
        )
        unweighted_target_positive_rate = (
            None if labels is None else float(labels.double().mean().item())
        )
        weighted_target_positive_rate = (
            None if labels is None else _weighted_tensor_mean(labels.double(), weights)
        )
        summary = {
            "technical_status": technical_status,
            "explanation_fidelity_status": explanation_fidelity_status,
            "predictive_evaluation_status": predictive_evaluation_status,
            "fairness_evidence_level": fairness_evidence_level,
            "key_findings": key_findings,
            "model_class": type(model).__name__,
            "parameter_count": parameter_count,
            "trainable_parameter_count": trainable_count,
            "sample_count": int(working_inputs.shape[0]),
            "feature_count": int(working_inputs.shape[1]),
            "output_count": int(raw_outputs.shape[1]),
            "backend": backend,
            "exactness": exactness,
            "exact_backend_rejection_reason": exact_reason,
            "explained_scalar": explained_scalar,
            "baseline_strategy": (
                "explicit" if baseline is not None else settings.baseline_strategy
            ),
            "baseline": reference.detach().cpu().tolist(),
            "local_case_selection": local_case_selection,
            "local_case_indices": selected_indices.tolist(),
            "global_case_selection": global_case_selection,
            "global_case_count": int(selected_global_indices.numel()),
            "validation_case_selection": validation_case_selection,
            "validation_case_count": int(selected_validation_indices.numel()),
            "classification_threshold": settings.classification_threshold,
            "positive_class_index": settings.positive_class_index,
            "target_encoding": target_encoding,
            "prediction_positive_rate": weighted_prediction_positive_rate,
            "target_positive_rate": weighted_target_positive_rate,
            "unweighted_prediction_positive_rate": (
                unweighted_prediction_positive_rate
            ),
            "unweighted_target_positive_rate": unweighted_target_positive_rate,
            "sample_weighting": _sample_weight_summary(weights, len(predictions)),
            "accuracy": (
                None if predictive_metrics is None else predictive_metrics["accuracy"]
            ),
            "brier": (
                None if predictive_metrics is None else predictive_metrics["brier"]
            ),
            "predictive_metrics": predictive_metrics,
            "protected_attributes": ([] if protected is None else list(protected)),
            "feature_grouping": _feature_grouping_summary(
                declared_groups,
                feature_count=len(names),
            ),
            "scope": (
                "La explicación describe el comportamiento del modelo en los "
                "datos suministrados; no establece causalidad social."
            ),
        }
        return AuditResult(
            schema_version="exact-kan-audit-0.1.0",
            created_utc=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            summary=summary,
            global_explanation=global_report,
            local_explanations=local_report,
            fairness=fairness_report,
            proxies=proxy_report,
            validation=validation,
            warnings=tuple(warnings),
            timings_seconds=timings,
            grouped_explanations=grouped_report,
        )
    finally:
        # ``Module.train(mode)`` recursively overwrites every descendant.  An
        # audit must instead restore heterogeneous train/eval configurations
        # exactly as supplied by the caller.
        for module, was_training in training_states:
            module.training = was_training


def write_audit_json(
    result: AuditResult,
    path: PathLike,
    *,
    overwrite: bool = False,
) -> Path:
    """Write an audit result atomically as UTF-8 JSON."""

    destination = Path(path)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


def categorical_group_association(
    encoded_categories: Tensor,
    protected_groups: Tensor,
    *,
    sample_weight: Optional[Tensor] = None,
) -> float:
    """Measure Cramer's V using the exact proxy-screen primitive.

    This lightweight public entry point lets large registered benchmarks
    validate every categorical association cell without running unrelated
    explanation sections. Full one-hot and drop-first encodings are accepted;
    malformed, non-finite, or length-mismatched inputs fail explicitly.
    """

    block = torch.as_tensor(encoded_categories).detach().cpu()
    if block.ndim != 2 or block.shape[0] == 0:
        raise ValueError(
            "encoded_categories must be a nonempty two-dimensional tensor"
        )
    if not block.is_floating_point():
        block = block.double()
    if not torch.isfinite(block).all():
        raise ValueError("encoded_categories must contain only finite values")
    groups = torch.as_tensor(protected_groups).detach().cpu().reshape(-1)
    if groups.shape != (len(block),):
        raise ValueError("protected_groups must contain one value per row")
    if groups.is_floating_point() and not torch.isfinite(groups).all():
        raise ValueError("protected_groups must contain only finite values")
    encoding = _one_hot_encoding(block.double())
    if encoding is None:
        raise ValueError("encoded_categories must be a valid one-hot block")
    weights = _prepare_sample_weight(sample_weight, sample_count=len(block))
    categories = _decode_one_hot(block.double(), encoding)
    return _cramers_v(categories, groups, sample_weight=weights)


def categorical_toggle_metrics(
    model: nn.Module,
    inputs: Tensor,
    feature_indices: Sequence[int],
    *,
    sample_weight: Optional[Tensor] = None,
    config: Optional[AuditConfig] = None,
) -> dict[str, Any]:
    """Measure the auditor's valid toggle for a binary one-hot feature.

    This is the lightweight public form of the same intervention used by the
    proxy report.  It changes ``[1, 0]`` to ``[0, 1]`` and vice versa for
    every row, so it never creates an invalid one-hot record.  Both the model
    score and the scalar selected for explanation are reported; with two
    logits and ``explain_binary_margin=True`` the latter is the logit margin.

    The helper is intentionally independent of attribution computation so a
    registered factorial benchmark can measure every cell without running a
    full local/global explanation.  It preserves every module's incoming
    train/eval state.
    """

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    _validate_inputs(inputs)
    settings = AuditConfig() if config is None else config
    if not isinstance(settings, AuditConfig):
        raise TypeError("config must be an AuditConfig")
    if isinstance(feature_indices, (str, bytes)):
        raise TypeError("feature_indices must contain exactly two integers")
    indices = tuple(feature_indices)
    if len(indices) != 2:
        raise ValueError("binary categorical toggle requires exactly two columns")
    if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
        raise TypeError("feature_indices must contain exactly two integers")
    if len(set(indices)) != 2:
        raise ValueError("feature_indices must be unique")
    if any(index < 0 or index >= inputs.shape[1] for index in indices):
        raise IndexError("feature_indices contain an out-of-range column")

    weights = _prepare_sample_weight(sample_weight, sample_count=len(inputs))
    working_inputs, _ = _align_inputs_to_model(model, inputs)
    device_indices = torch.tensor(
        indices,
        dtype=torch.long,
        device=working_inputs.device,
    )
    block = working_inputs.index_select(1, device_indices)
    if _one_hot_encoding(block.detach().cpu().double()) != "one_hot_full":
        raise ValueError(
            "the selected columns must be a complete binary one-hot block"
        )

    training_states = tuple((module, module.training) for module in model.modules())
    try:
        model.eval()
        with torch.no_grad():
            original_outputs = _as_output_matrix(model(working_inputs))
            _validate_finite_outputs(original_outputs)
            output_count = original_outputs.shape[1]
            if output_count not in {1, 2}:
                raise ValueError(
                    "categorical toggle metrics accept one scalar output or "
                    "exactly two class outputs"
                )
            if settings.output_index >= output_count:
                raise IndexError("output_index is outside the model output")
            if output_count == 2:
                if settings.positive_class_index >= output_count:
                    raise IndexError(
                        "positive_class_index is outside the model output"
                    )
                if settings.explain_binary_margin and not settings.outputs_are_logits:
                    raise ValueError(
                        "explain_binary_margin requires two logit outputs"
                    )
                if (
                    not settings.explain_binary_margin
                    and settings.output_index != settings.positive_class_index
                ):
                    raise ValueError(
                        "output_index must equal positive_class_index when the "
                        "binary margin is not explained"
                    )

            original_explained = _explained_values_for_proxy(
                original_outputs, settings
            )
            original_scores, original_predictions = _binary_predictions(
                original_outputs,
                positive_class_index=settings.positive_class_index,
                threshold=settings.classification_threshold,
                outputs_are_logits=settings.outputs_are_logits,
            )
            toggled = working_inputs.clone()
            toggled[:, device_indices] = block.flip(dims=(1,))
            toggled_outputs = _as_output_matrix(model(toggled))
            _validate_finite_outputs(toggled_outputs)
            if toggled_outputs.shape != original_outputs.shape:
                raise ValueError("model output shape changed after category toggle")
            toggled_explained = _explained_values_for_proxy(
                toggled_outputs, settings
            )
            toggled_scores, toggled_predictions = _binary_predictions(
                toggled_outputs,
                positive_class_index=settings.positive_class_index,
                threshold=settings.classification_threshold,
                outputs_are_logits=settings.outputs_are_logits,
            )
    finally:
        for module, was_training in training_states:
            module.training = was_training

    score_change = (toggled_scores - original_scores).abs()
    decision_flip = (toggled_predictions != original_predictions).double()
    explained_change = (toggled_explained - original_explained).abs()
    return {
        "method": "valid_binary_category_toggle",
        "sample_count": int(len(working_inputs)),
        "feature_indices": list(indices),
        "valid_binary_toggle_mean_abs_score_change": _weighted_tensor_mean(
            score_change, None
        ),
        "valid_binary_toggle_decision_flip_rate": _weighted_tensor_mean(
            decision_flip, None
        ),
        "valid_binary_toggle_mean_abs_explained_scalar_change": (
            _weighted_tensor_mean(explained_change, None)
        ),
        "weighted_valid_binary_toggle_mean_abs_score_change": (
            _weighted_tensor_mean(score_change, weights)
        ),
        "weighted_valid_binary_toggle_decision_flip_rate": (
            _weighted_tensor_mean(decision_flip, weights)
        ),
        "weighted_valid_binary_toggle_mean_abs_explained_scalar_change": (
            _weighted_tensor_mean(explained_change, weights)
        ),
    }


def _audit_exact_backend(
    explanation_model: nn.Sequential,
    kan: nn.Module,
    inputs: Tensor,
    feature_names: Sequence[str],
    baseline: Tensor,
    explained_index: int,
    selected_indices: Tensor,
    global_indices: Tensor,
    validation_indices: Tensor,
    raw_outputs: Tensor,
    scores: Tensor,
    predictions: Tensor,
    labels: Optional[Tensor],
    config: AuditConfig,
    feature_units: Optional[Sequence[_FeatureUnit]],
    *,
    declared_group_count: int,
    declared_feature_count: int,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    Optional[dict[str, Any]],
    dict[str, Any],
]:
    # ``kan`` is kept as nn.Module in the signature to avoid importing the
    # concrete class solely for typing.  The compiler guarantees its type.
    global_inputs = inputs.index_select(0, global_indices.to(inputs.device))
    global_explanation = explain_global_features(
        kan,  # type: ignore[arg-type]
        global_inputs,
        feature_names,
        output_index=explained_index,
        baseline=baseline,
    )
    global_report = _global_from_feature_summaries(
        global_explanation.features,
        global_explanation.sample_count,
        config.top_features,
        method="exact_local_affine_aggregation",
    )

    selected_device = selected_indices.to(inputs.device)
    local_inputs = inputs.index_select(0, selected_device)
    local = local_affine_explanation(
        kan,  # type: ignore[arg-type]
        local_inputs,
        output_index=explained_index,
        baseline=baseline,
    )
    path = explain_relu_kan_paths_exact(
        kan,  # type: ignore[arg-type]
        local_inputs,
        [explained_index],
        baseline=baseline,
        boundary_policy=config.boundary_policy,
        max_intervals=config.max_path_intervals,
    )
    region = certify_affine_regions(kan, local_inputs)  # type: ignore[arg-type]
    local_report = _local_report(
        selected_indices,
        local_inputs,
        feature_names,
        local.coefficients,
        local.centered_contributions,
        path.integrated_gradients[:, 0, :],
        path.path_breakpoints,
        path.interval_counts,
        region.certified_radius(2),
        region.boundary_counts(atol=0.0),
        raw_outputs,
        scores,
        predictions,
        labels,
        config.top_features,
        exact=not path.has_boundary_segments,
    )
    local_report["boundary_policy"] = config.boundary_policy
    local_report["positive_measure_boundary_segments"] = int(
        path.boundary_hidden_unit_segments.sum().item()
    )

    grouped_report = None
    if feature_units is not None:
        # Grouping cannot be reconstructed from per-column absolute summaries:
        # cancellation within a row must happen before ``abs`` and averaging.
        global_local = local_affine_explanation(
            kan,  # type: ignore[arg-type]
            global_inputs,
            output_index=explained_index,
            baseline=baseline,
        )
        grouped_report = _grouped_explanations(
            feature_units,
            feature_names,
            global_local.centered_contributions,
            local.centered_contributions,
            path.integrated_gradients[:, 0, :],
            selected_indices,
            top_groups=config.top_features,
            declared_group_count=declared_group_count,
            declared_feature_count=declared_feature_count,
        )

    validation_inputs = inputs.index_select(0, validation_indices.to(inputs.device))
    equivalence = compare_models(
        explanation_model,
        kan,  # type: ignore[arg-type]
        validation_inputs,
    )
    round_trip = kan_to_mlp(kan)  # type: ignore[arg-type]
    round_trip_equal, mismatches = _state_dict_equal(explanation_model, round_trip)
    validation = {
        "algebraic_equivalence": True,
        "absolute_tolerance": (
            1e-10
            if inputs.dtype == torch.float64
            else 1e-5
            if inputs.dtype == torch.float32
            else 1e-3
        ),
        "observed_rows": int(validation_inputs.shape[0]),
        "output_max_abs_error": equivalence.output_max_abs_error,
        "output_max_rel_error": equivalence.output_max_rel_error,
        "input_vjp_max_abs_error": equivalence.input_vjp_max_abs_error,
        "input_vjp_max_rel_error": equivalence.input_vjp_max_rel_error,
        "round_trip_state_tensors_equal": round_trip_equal,
        "round_trip_mismatched_keys": mismatches,
        "local_reconstruction_max_abs_error": local.max_reconstruction_error,
        "path_completeness_max_abs_error": path.max_path_completeness_error,
        "positive_measure_boundary_segments": int(
            path.boundary_hidden_unit_segments.sum().item()
        ),
        "explanation_invariance_check": (
            "La función y los IG exactos deben coincidir entre la MLP y su "
            "KAN canónica; las importancias internas de aristas no tienen esa "
            "garantía."
        ),
    }
    return global_report, local_report, grouped_report, validation


def _audit_generic_backend(
    explanation_model: nn.Module,
    inputs: Tensor,
    feature_names: Sequence[str],
    baseline: Tensor,
    selected_indices: Tensor,
    global_indices: Tensor,
    raw_outputs: Tensor,
    scores: Tensor,
    predictions: Tensor,
    labels: Optional[Tensor],
    config: AuditConfig,
    feature_units: Optional[Sequence[_FeatureUnit]],
    *,
    declared_group_count: int,
    declared_feature_count: int,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    Optional[dict[str, Any]],
    dict[str, Any],
]:
    global_inputs = inputs.index_select(0, global_indices.to(inputs.device))
    global_coefficients, global_values = _input_gradients(
        explanation_model, global_inputs
    )
    global_contributions = global_coefficients * (global_inputs - baseline)
    global_report = _global_from_tensors(
        feature_names,
        global_coefficients,
        global_contributions,
        config.top_features,
        method="autograd_local_aggregation",
    )

    selected_device = selected_indices.to(inputs.device)
    local_inputs = inputs.index_select(0, selected_device)
    coefficients, local_values = _input_gradients(explanation_model, local_inputs)
    contributions = coefficients * (local_inputs - baseline)
    integrated_gradients = _approximate_integrated_gradients(
        explanation_model,
        local_inputs,
        baseline,
        steps=config.approximate_ig_steps,
        step_batch=config.approximate_ig_step_batch,
    )
    with torch.no_grad():
        baseline_values = explanation_model(baseline.unsqueeze(0)).reshape(-1)[0]
    completeness = (
        integrated_gradients.sum(dim=-1) - (local_values - baseline_values)
    ).abs()
    local_report = _local_report(
        selected_indices,
        local_inputs,
        feature_names,
        coefficients,
        contributions,
        integrated_gradients,
        tuple(() for _ in range(len(local_inputs))),
        torch.full(
            (len(local_inputs),),
            -1,
            dtype=torch.long,
            device=local_inputs.device,
        ),
        torch.full(
            (len(local_inputs),),
            float("nan"),
            dtype=local_inputs.dtype,
            device=local_inputs.device,
        ),
        torch.full(
            (len(local_inputs),),
            -1,
            dtype=torch.long,
            device=local_inputs.device,
        ),
        raw_outputs,
        scores,
        predictions,
        labels,
        config.top_features,
        exact=False,
    )
    grouped_report = None
    if feature_units is not None:
        grouped_report = _grouped_explanations(
            feature_units,
            feature_names,
            global_contributions,
            contributions,
            integrated_gradients,
            selected_indices,
            top_groups=config.top_features,
            declared_group_count=declared_group_count,
            declared_feature_count=declared_feature_count,
        )
    validation = {
        "algebraic_equivalence": False,
        "local_derivatives_via_autograd": True,
        "path_integral_exact": False,
        "approximate_ig_steps": config.approximate_ig_steps,
        "path_completeness_max_abs_error": float(completeness.max().item()),
        "path_completeness_mean_abs_error": float(completeness.mean().item()),
        "region_certificate_available": False,
        "warning": (
            "La completitud numérica no convierte una explicación aproximada "
            "en una demostración de equivalencia global."
        ),
    }
    return global_report, local_report, grouped_report, validation


def _prepare_explanation_model(
    model: nn.Module,
    outputs: Tensor,
    config: AuditConfig,
) -> tuple[nn.Module, int, str]:
    output_count = outputs.shape[1]
    if output_count > 2:
        raise ValueError(
            "the current binary audit accepts one scalar output or exactly "
            "two class outputs; wrap a multiclass model in an explicit scalar "
            "one-vs-rest target before auditing it"
        )
    if config.positive_class_index >= output_count and output_count > 1:
        raise IndexError("positive_class_index is outside the model output")
    if config.output_index >= output_count:
        raise IndexError("output_index is outside the model output")

    if output_count == 2 and config.explain_binary_margin:
        if not config.outputs_are_logits:
            raise ValueError(
                "explain_binary_margin requires two logit outputs; for "
                "probability outputs set explain_binary_margin=False and "
                "output_index=positive_class_index"
            )
        positive = config.positive_class_index
        other = 1 - positive
        if isinstance(model, nn.Sequential):
            modules = list(model.children())
            if modules and isinstance(modules[-1], nn.Linear):
                copied = copy.deepcopy(model)
                copied_modules = list(copied.children())
                final = copied_modules[-1]
                if not isinstance(final, nn.Linear):
                    raise AssertionError("deepcopy changed final module")
                margin = nn.Linear(
                    final.in_features,
                    1,
                    bias=final.bias is not None,
                    device=final.weight.device,
                    dtype=final.weight.dtype,
                )
                with torch.no_grad():
                    margin.weight.copy_(final.weight[positive] - final.weight[other])
                    if margin.bias is not None:
                        if final.bias is None:
                            raise AssertionError("validated bias above")
                        margin.bias.copy_(final.bias[positive] - final.bias[other])
                copied_modules[-1] = margin
                scalar = nn.Sequential(*copied_modules).eval()
                return scalar, 0, f"logit[{positive}] - logit[{other}]"
        return (
            _ScalarOutput(model, positive, other).eval(),
            0,
            f"logit[{positive}] - logit[{other}]",
        )

    if output_count == 2 and config.output_index != config.positive_class_index:
        raise ValueError(
            "ambiguous binary target: when explain_binary_margin=False, "
            "output_index must equal positive_class_index so explanations "
            "and subgroup metrics describe the same model output"
        )

    if isinstance(model, nn.Sequential):
        modules = list(model.children())
        if modules and isinstance(modules[-1], nn.Linear):
            if output_count == 1:
                return copy.deepcopy(model).eval(), 0, "output[0]"
            copied = copy.deepcopy(model)
            copied_modules = list(copied.children())
            final = copied_modules[-1]
            if not isinstance(final, nn.Linear):
                raise AssertionError("deepcopy changed final module")
            selected = nn.Linear(
                final.in_features,
                1,
                bias=final.bias is not None,
                device=final.weight.device,
                dtype=final.weight.dtype,
            )
            with torch.no_grad():
                selected.weight.copy_(final.weight[config.output_index])
                if selected.bias is not None:
                    if final.bias is None:
                        raise AssertionError("validated bias above")
                    selected.bias.copy_(final.bias[config.output_index])
            copied_modules[-1] = selected
            return (
                nn.Sequential(*copied_modules).eval(),
                0,
                f"output[{config.output_index}]",
            )

    return (
        _ScalarOutput(model, config.output_index).eval(),
        0,
        f"output[{config.output_index}]",
    )


def _binary_predictions(
    outputs: Tensor,
    *,
    positive_class_index: int,
    threshold: float,
    outputs_are_logits: bool,
) -> tuple[Tensor, Tensor]:
    if outputs.shape[1] == 1:
        values = outputs[:, 0]
        scores = torch.sigmoid(values) if outputs_are_logits else values
    else:
        if not 0 <= positive_class_index < outputs.shape[1]:
            raise IndexError(
                "positive_class_index is outside the model output dimension"
            )
        if outputs_are_logits:
            scores = torch.softmax(outputs, dim=-1)[:, positive_class_index]
        else:
            scores = outputs[:, positive_class_index]
    if not torch.isfinite(scores).all():
        raise ValueError("prediction scores contain non-finite values")
    if not outputs_are_logits and (torch.any(scores < 0) or torch.any(scores > 1)):
        raise ValueError(
            "probability outputs must be in [0, 1] when outputs_are_logits=False"
        )
    return scores, (scores >= threshold).long()


def _input_gradients(model: nn.Module, inputs: Tensor) -> tuple[Tensor, Tensor]:
    differentiated = inputs.detach().clone().requires_grad_(True)
    values = _as_output_matrix(model(differentiated))
    if values.shape[1] != 1:
        raise ValueError("the explanation model must have one scalar output")
    gradients = torch.autograd.grad(values[:, 0].sum(), differentiated)[0]
    return gradients.detach(), values[:, 0].detach()


def _approximate_integrated_gradients(
    model: nn.Module,
    inputs: Tensor,
    baseline: Tensor,
    *,
    steps: int,
    step_batch: int,
) -> Tensor:
    direction = inputs - baseline
    accumulated = torch.zeros_like(inputs)
    # Midpoint integration avoids evaluating non-differentiable endpoints and
    # is deterministic.  It remains explicitly approximate.
    alphas = (
        torch.arange(steps, device=inputs.device, dtype=inputs.dtype) + 0.5
    ) / steps
    for start in range(0, steps, step_batch):
        chunk = alphas[start : start + step_batch]
        points = baseline.view(1, 1, -1) + chunk.view(1, -1, 1) * direction.unsqueeze(1)
        flat = points.reshape(-1, inputs.shape[1]).requires_grad_(True)
        values = _as_output_matrix(model(flat))
        if values.shape[1] != 1:
            raise ValueError("the explanation model must have one scalar output")
        gradients = torch.autograd.grad(values[:, 0].sum(), flat)[0]
        accumulated += gradients.reshape(len(inputs), len(chunk), inputs.shape[1]).sum(
            dim=1
        )
    return direction * (accumulated / steps)


def _global_from_feature_summaries(
    summaries: Sequence[Any],
    sample_count: int,
    top_features: int,
    *,
    method: str,
) -> dict[str, Any]:
    features = [
        {
            "index": int(item.index),
            "name": str(item.name),
            "mean_local_coefficient": float(item.mean_local_coefficient),
            "mean_abs_local_coefficient": float(item.mean_abs_local_coefficient),
            "mean_centered_contribution": float(item.mean_centered_contribution),
            "mean_abs_centered_contribution": float(
                item.mean_abs_centered_contribution
            ),
        }
        for item in summaries
    ]
    return _rank_global_features(features, sample_count, top_features, method)


def _global_from_tensors(
    feature_names: Sequence[str],
    coefficients: Tensor,
    contributions: Tensor,
    top_features: int,
    *,
    method: str,
) -> dict[str, Any]:
    features = []
    for index, name in enumerate(feature_names):
        features.append(
            {
                "index": index,
                "name": name,
                "mean_local_coefficient": float(coefficients[:, index].mean().item()),
                "mean_abs_local_coefficient": float(
                    coefficients[:, index].abs().mean().item()
                ),
                "mean_centered_contribution": float(
                    contributions[:, index].mean().item()
                ),
                "mean_abs_centered_contribution": float(
                    contributions[:, index].abs().mean().item()
                ),
            }
        )
    return _rank_global_features(features, len(coefficients), top_features, method)


def _rank_global_features(
    features: list[dict[str, Any]],
    sample_count: int,
    top_features: int,
    method: str,
) -> dict[str, Any]:
    by_contribution = sorted(
        features,
        key=lambda item: item["mean_abs_centered_contribution"],
        reverse=True,
    )
    by_sensitivity = sorted(
        features,
        key=lambda item: item["mean_abs_local_coefficient"],
        reverse=True,
    )
    return {
        "method": method,
        "sample_count": int(sample_count),
        "features": features,
        "top_by_contribution": by_contribution[:top_features],
        "top_by_sensitivity": by_sensitivity[:top_features],
        "interpretation": (
            "La contribución combina escala de entrada y sensibilidad local; "
            "la sensibilidad por sí sola no mide frecuencia ni causalidad."
        ),
    }


def _grouped_explanations(
    feature_units: Sequence[_FeatureUnit],
    feature_names: Sequence[str],
    global_contributions: Tensor,
    local_contributions: Tensor,
    local_integrated_gradients: Tensor,
    local_indices: Tensor,
    *,
    top_groups: int,
    declared_group_count: int,
    declared_feature_count: int,
) -> dict[str, Any]:
    """Aggregate signed per-row attributions into semantic feature units.

    The order is essential: columns in a group are summed for every row and
    only then is an absolute value taken.  Summing already absolute
    per-column importances would count cancelling dummy-coordinate effects as
    if they reinforced one another and is therefore deliberately not used.
    """

    global_rows: list[dict[str, Any]] = []
    grouped_global_columns: list[Tensor] = []
    grouped_local_contributions: list[Tensor] = []
    grouped_local_ig: list[Tensor] = []
    for unit in feature_units:
        device_indices = torch.tensor(
            unit.indices,
            dtype=torch.long,
            device=global_contributions.device,
        )
        per_row = global_contributions.index_select(1, device_indices).sum(dim=1)
        local_device_indices = device_indices.to(local_contributions.device)
        local_contribution = local_contributions.index_select(
            1, local_device_indices
        ).sum(dim=1)
        local_ig_indices = device_indices.to(local_integrated_gradients.device)
        local_ig = local_integrated_gradients.index_select(1, local_ig_indices).sum(
            dim=1
        )
        grouped_global_columns.append(per_row)
        grouped_local_contributions.append(local_contribution)
        grouped_local_ig.append(local_ig)
        global_rows.append(
            {
                "name": unit.name,
                "feature_indices": list(unit.indices),
                "feature_names": [feature_names[index] for index in unit.indices],
                "declared_group": unit.declared,
                "mean_centered_contribution": float(per_row.mean().item()),
                "mean_abs_centered_contribution": float(per_row.abs().mean().item()),
            }
        )

    ranked = sorted(
        global_rows,
        key=lambda item: item["mean_abs_centered_contribution"],
        reverse=True,
    )
    global_matrix = torch.stack(grouped_global_columns, dim=1)
    global_total_error = (
        global_matrix.sum(dim=1) - global_contributions.sum(dim=1)
    ).abs()

    local_contribution_matrix = torch.stack(grouped_local_contributions, dim=1)
    local_ig_matrix = torch.stack(grouped_local_ig, dim=1)
    local_contribution_error = (
        local_contribution_matrix.sum(dim=1) - local_contributions.sum(dim=1)
    ).abs()
    local_ig_error = (
        local_ig_matrix.sum(dim=1) - local_integrated_gradients.sum(dim=1)
    ).abs()
    local_cases = []
    cpu_indices = local_indices.detach().long().cpu()
    for row, original_index_tensor in enumerate(cpu_indices):
        groups = []
        for column, unit in enumerate(feature_units):
            groups.append(
                {
                    "name": unit.name,
                    "feature_indices": list(unit.indices),
                    "declared_group": unit.declared,
                    "centered_local_contribution": float(
                        local_contribution_matrix[row, column].item()
                    ),
                    "integrated_gradient": float(local_ig_matrix[row, column].item()),
                }
            )
        top = sorted(
            groups,
            key=lambda item: abs(float(item["integrated_gradient"])),
            reverse=True,
        )[:top_groups]
        local_cases.append(
            {
                "sample_index": int(original_index_tensor.item()),
                "groups": groups,
                "top_groups_by_abs_integrated_gradient": top,
                "grouped_ig_sum": float(local_ig_matrix[row].sum().item()),
            }
        )

    return {
        "method": "signed_per_row_sum_then_absolute_aggregation",
        "aggregation_rule": (
            "For each row, signed member contributions or integrated gradients "
            "are summed within the feature group before any absolute value or "
            "dataset mean is computed."
        ),
        "coverage": {
            "declared_group_count": declared_group_count,
            "declared_feature_count": declared_feature_count,
            "implicit_singleton_count": sum(
                1 for unit in feature_units if not unit.declared
            ),
            "effective_group_count": len(feature_units),
            "effective_partition_covers_all_features": True,
        },
        "global": {
            "sample_count": int(global_contributions.shape[0]),
            "groups": global_rows,
            "top_by_contribution": ranked[:top_groups],
            "partition_sum_max_abs_error": float(global_total_error.max().item()),
        },
        "local": {
            "case_count": len(local_cases),
            "cases": local_cases,
            "centered_contribution_partition_sum_max_abs_error": float(
                local_contribution_error.max().item()
            ),
            "integrated_gradients_partition_sum_max_abs_error": float(
                local_ig_error.max().item()
            ),
        },
    }


def _local_report(
    indices: Tensor,
    inputs: Tensor,
    feature_names: Sequence[str],
    coefficients: Tensor,
    contributions: Tensor,
    integrated_gradients: Tensor,
    path_breakpoints: Sequence[Sequence[float]],
    interval_counts: Tensor,
    radii: Tensor,
    boundary_counts: Tensor,
    raw_outputs: Tensor,
    scores: Tensor,
    predictions: Tensor,
    labels: Optional[Tensor],
    top_features: int,
    *,
    exact: bool,
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    cpu_indices = indices.detach().long().cpu()
    for position, original_index_tensor in enumerate(cpu_indices):
        original_index = int(original_index_tensor.item())
        ranking = torch.argsort(integrated_gradients[position].abs(), descending=True)[
            :top_features
        ]
        feature_rows = []
        for feature_index_tensor in ranking.detach().cpu():
            feature_index = int(feature_index_tensor.item())
            feature_rows.append(
                {
                    "index": feature_index,
                    "name": feature_names[feature_index],
                    "value": float(inputs[position, feature_index].item()),
                    "local_coefficient": float(
                        coefficients[position, feature_index].item()
                    ),
                    "centered_local_contribution": float(
                        contributions[position, feature_index].item()
                    ),
                    "integrated_gradient": float(
                        integrated_gradients[position, feature_index].item()
                    ),
                }
            )
        radius_value = float(radii[position].item())
        cases.append(
            {
                "sample_index": original_index,
                "score": float(scores[original_index].item()),
                "predicted_label": int(predictions[original_index].item()),
                "target": (
                    None if labels is None else int(labels[original_index].item())
                ),
                "raw_outputs": raw_outputs[original_index].detach().cpu().tolist(),
                "top_features": feature_rows,
                "ig_sum": float(integrated_gradients[position].sum().item()),
                "path_breakpoints": [
                    float(value) for value in path_breakpoints[position]
                ],
                "path_interval_count": int(interval_counts[position].item()),
                "certified_l2_radius": (
                    None if math.isnan(radius_value) else radius_value
                ),
                "active_boundary_count": int(boundary_counts[position].item()),
            }
        )
    return {
        "exact": exact,
        "selection_rule": (
            "errores, casos próximos al umbral, extremos de score y relleno "
            "determinista"
        ),
        "case_count": len(cases),
        "cases": cases,
    }


def _fairness_report(
    labels: Optional[Tensor],
    scores: Tensor,
    predictions: Tensor,
    sensitive_features: Optional[Mapping[str, Tensor]],
    sample_weight: Optional[Tensor],
    config: AuditConfig,
) -> Optional[dict[str, Any]]:
    if sensitive_features is None:
        return None
    if labels is None:
        return _selection_only_fairness(
            scores,
            predictions,
            sensitive_features,
            sample_weight,
            config,
        )

    from .fairness import (
        audit_binary_subgroups,
        binary_wilson_intervals,
        bootstrap_binary_subgroups,
    )

    def build_payload(
        active_weight: Optional[Tensor],
        *,
        include_bootstrap: bool,
    ) -> dict[str, Any]:
        intersectional = audit_binary_subgroups(
            labels,
            sensitive_features,
            y_score=scores,
            y_pred=predictions,
            sample_weight=active_weight,
            threshold=config.classification_threshold,
        )
        marginal = {}
        for name, values in sensitive_features.items():
            marginal[name] = _serialize_fairness_point(
                audit_binary_subgroups(
                    labels,
                    {name: values},
                    y_score=scores,
                    y_pred=predictions,
                    sample_weight=active_weight,
                    threshold=config.classification_threshold,
                ),
                confidence_level=config.confidence_level,
                min_group_size=config.min_group_size_warning,
                min_condition_support=config.min_condition_support_warning,
            )

        bootstrap = None
        if include_bootstrap and config.bootstrap_replicates:
            bootstrap = bootstrap_binary_subgroups(
                labels,
                sensitive_features,
                y_score=scores,
                y_pred=predictions,
                sample_weight=active_weight,
                threshold=config.classification_threshold,
                n_resamples=config.bootstrap_replicates,
                confidence_level=config.confidence_level,
                seed=config.seed,
                stratified=True,
            )
        return {
            "attribute_names": list(intersectional.attribute_names),
            "overall": intersectional.overall.as_dict(),
            "overall_wilson": binary_wilson_intervals(
                intersectional.overall,
                confidence_level=config.confidence_level,
            ).as_dict(),
            "intersectional": _serialize_fairness_point(
                intersectional,
                confidence_level=config.confidence_level,
                min_group_size=config.min_group_size_warning,
                min_condition_support=config.min_condition_support_warning,
            ),
            "marginal": marginal,
            "bootstrap": (
                None if bootstrap is None else _serialize_fairness_bootstrap(bootstrap)
            ),
        }

    primary = build_payload(sample_weight, include_bootstrap=True)
    report = {
        "status": "observational_subgroup_audit",
        "primary_estimand": (
            "sample_weighted" if sample_weight is not None else "unweighted"
        ),
        "weighting": _sample_weight_summary(sample_weight, len(predictions)),
        **primary,
        "limitations": [
            "Las diferencias observadas no establecen causalidad ni injusticia.",
            "Las métricas dependen del umbral, la muestra y el contexto de daño.",
            "La ausencia de diferencia en esta muestra no certifica equidad.",
            "Los gaps y ratios son extremos descriptivos, no contrastes de paridad.",
            "El bootstrap percentil describe variación por remuestreo de esta muestra; no incorpora incertidumbre del entrenamiento ni corrige comparaciones múltiples.",
        ],
    }
    if sample_weight is not None:
        report["weighted"] = primary
        report["unweighted"] = build_payload(None, include_bootstrap=False)
        report["limitations"].append(
            "El bootstrap ponderado remuestrea filas y conserva sus pesos; no "
            "sustituye los pesos replicados de un diseño muestral complejo."
        )
    return report


def _predictive_metrics_report(
    labels: Optional[Tensor],
    scores: Tensor,
    predictions: Tensor,
    sample_weight: Optional[Tensor],
    config: AuditConfig,
) -> Optional[dict[str, Any]]:
    if labels is None:
        return None
    from .fairness import binary_wilson_intervals, compute_binary_metrics

    def serialize(active_weight: Optional[Tensor]) -> dict[str, Any]:
        metrics = compute_binary_metrics(
            labels,
            y_score=scores,
            y_pred=predictions,
            sample_weight=active_weight,
            threshold=config.classification_threshold,
        )
        return {
            **metrics.as_dict(),
            "wilson_intervals": binary_wilson_intervals(
                metrics, confidence_level=config.confidence_level
            ).as_dict(),
        }

    primary = serialize(sample_weight)
    report = {
        **primary,
        "primary_estimand": (
            "sample_weighted" if sample_weight is not None else "unweighted"
        ),
        "weighting": _sample_weight_summary(sample_weight, len(predictions)),
    }
    if sample_weight is not None:
        report["weighted"] = primary
        report["unweighted"] = serialize(None)
    return report


def _serialize_fairness_point(
    audit: Any,
    *,
    confidence_level: float,
    min_group_size: int,
    min_condition_support: int,
) -> dict[str, Any]:
    from .fairness import binary_wilson_intervals

    return {
        "attribute_names": list(audit.attribute_names),
        "overall": audit.overall.as_dict(),
        "overall_wilson": binary_wilson_intervals(
            audit.overall, confidence_level=confidence_level
        ).as_dict(),
        "groups": [
            {
                "group": list(group.group),
                **group.as_dict(),
                "wilson_intervals": binary_wilson_intervals(
                    group, confidence_level=confidence_level
                ).as_dict(),
                "support_flags": _group_support_flags(
                    group,
                    min_group_size=min_group_size,
                    min_condition_support=min_condition_support,
                ),
            }
            for group in audit.groups
        ],
        "disparities": [
            {
                "metric": item.metric,
                "minimum": item.minimum,
                "maximum": item.maximum,
                "gap": item.gap,
                "ratio": item.ratio,
                "minimum_group": (
                    None if item.minimum_group is None else list(item.minimum_group)
                ),
                "maximum_group": (
                    None if item.maximum_group is None else list(item.maximum_group)
                ),
                "valid_groups": item.valid_groups,
            }
            for item in audit.disparities
        ],
    }


def _serialize_interval(interval: Any) -> dict[str, Any]:
    return {
        "estimate": interval.estimate,
        "lower": interval.lower,
        "upper": interval.upper,
        "confidence_level": interval.confidence_level,
        "valid_resamples": interval.valid_resamples,
    }


def _serialize_fairness_bootstrap(audit: Any) -> dict[str, Any]:
    return {
        "method": "percentile_bootstrap_descriptive",
        "sample_weighted": bool(getattr(audit, "sample_weighted", False)),
        "estimand": getattr(
            audit,
            "estimand",
            "unweighted empirical row mean",
        ),
        "resampling_method": getattr(
            audit,
            "resampling_method",
            "uniform case-resampling bootstrap",
        ),
        "is_parity_test": False,
        "interpretation": (
            "Resume la variación al remuestrear la muestra observada; no es "
            "un contraste de igualdad entre grupos."
        ),
        "n_resamples": audit.n_resamples,
        "confidence_level": audit.confidence_level,
        "seed": audit.seed,
        "stratified": audit.stratified,
        "overall": {
            name: _serialize_interval(interval)
            for name, interval in audit.overall.items()
        },
        "groups": [
            {
                "group": list(group.group),
                "intervals": {
                    name: _serialize_interval(interval)
                    for name, interval in group.intervals.items()
                },
            }
            for group in audit.groups
        ],
        "disparities": [
            {
                "metric": disparity.metric,
                "gap": _serialize_interval(disparity.gap),
                "ratio": _serialize_interval(disparity.ratio),
            }
            for disparity in audit.disparities
        ],
    }


def _group_support_flags(
    metrics: Any,
    *,
    min_group_size: int,
    min_condition_support: int,
) -> list[str]:
    flags = []
    if int(metrics.n) < min_group_size:
        flags.append(f"grupo_pequeno:n={int(metrics.n)}<{min_group_size}")
    if bool(getattr(metrics, "sample_weighted", False)):
        effective_n = float(getattr(metrics, "effective_sample_size", 0.0))
        if effective_n < min_group_size:
            flags.append(
                f"effective_sample_size_bajo:n_eff={effective_n:.6g}<{min_group_size}"
            )
    for name in ("positives", "negatives", "selected", "rejected"):
        support = int(getattr(metrics, name))
        if support < min_condition_support:
            flags.append(f"soporte_bajo:{name}={support}<{min_condition_support}")
    return flags


def _selection_only_fairness(
    scores: Tensor,
    predictions: Tensor,
    sensitive_features: Mapping[str, Tensor],
    sample_weight: Optional[Tensor],
    config: AuditConfig,
) -> dict[str, Any]:
    from .fairness import make_intersectional_groups, wilson_score_interval

    def summarize(
        keys: Sequence[tuple[Any, ...]],
        attribute_names: Sequence[str],
        active_weight: Optional[Tensor],
    ) -> dict[str, Any]:
        order: list[tuple[Any, ...]] = []
        for key in keys:
            if key not in order:
                order.append(key)
        groups = []
        for key in order:
            mask = torch.tensor([observed == key for observed in keys])
            n = int(mask.sum().item())
            selected = int(predictions[mask].sum().item())
            group_weights = (
                torch.ones(n, dtype=torch.float64)
                if active_weight is None
                else active_weight[mask].double()
            )
            weight_sum = float(group_weights.sum().item())
            selected_weight = float(
                (group_weights * predictions[mask].double()).sum().item()
            )
            selection_rate = (
                selected_weight / weight_sum if weight_sum > 0.0 else float("nan")
            )
            mean_score = (
                float((group_weights * scores[mask].double() / weight_sum).sum().item())
                if weight_sum > 0.0
                else float("nan")
            )
            effective_n = _kish_effective_sample_size_tensor(group_weights)
            if active_weight is None:
                interval_report = {
                    "method": "wilson_score",
                    "available": True,
                    "confidence_level": config.confidence_level,
                    "metrics": {
                        "selection_rate": wilson_score_interval(
                            selected,
                            n,
                            confidence_level=config.confidence_level,
                        ).as_dict()
                    },
                }
            else:
                interval_report = {
                    "method": "not_available_for_sample_weighted_estimates",
                    "available": False,
                    "confidence_level": config.confidence_level,
                    "reason": (
                        "Wilson score intervals require unweighted integer "
                        "Bernoulli trials; use the documented weighted bootstrap."
                    ),
                    "metrics": {},
                }
            support_flags = (
                [f"grupo_pequeno:n={n}<{config.min_group_size_warning}"]
                if n < config.min_group_size_warning
                else []
            )
            if (
                active_weight is not None
                and effective_n < config.min_group_size_warning
            ):
                support_flags.append(
                    "effective_sample_size_bajo:"
                    f"n_eff={effective_n:.6g}<{config.min_group_size_warning}"
                )
            groups.append(
                {
                    "group": list(key),
                    "n": n,
                    "selected": selected,
                    "rejected": n - selected,
                    "sample_weighted": active_weight is not None,
                    "weight_sum": weight_sum,
                    "effective_sample_size": effective_n,
                    "selected_weight": selected_weight,
                    "rejected_weight": weight_sum - selected_weight,
                    "selection_rate": selection_rate,
                    "mean_score": mean_score,
                    "wilson_intervals": interval_report,
                    "support_flags": support_flags,
                }
            )
        selection_rates = [
            float(group["selection_rate"])
            for group in groups
            if math.isfinite(float(group["selection_rate"]))
        ]
        return {
            "attribute_names": list(attribute_names),
            "groups": groups,
            "selection_rate_gap": (
                max(selection_rates) - min(selection_rates)
                if selection_rates
                else float("nan")
            ),
        }

    keys = make_intersectional_groups(sensitive_features)

    def build_payload(active_weight: Optional[Tensor]) -> dict[str, Any]:
        intersectional = summarize(
            keys,
            list(sensitive_features),
            active_weight,
        )
        marginal = {
            name: summarize(
                make_intersectional_groups({name: values}),
                [name],
                active_weight,
            )
            for name, values in sensitive_features.items()
        }
        return {
            "attribute_names": list(sensitive_features),
            "intersectional": intersectional,
            "marginal": marginal,
            "selection_rate_gap": intersectional["selection_rate_gap"],
        }

    primary = build_payload(sample_weight)
    report = {
        "status": "partial_without_targets",
        "primary_estimand": (
            "sample_weighted" if sample_weight is not None else "unweighted"
        ),
        "weighting": _sample_weight_summary(sample_weight, len(predictions)),
        **primary,
        "limitations": [
            "Sin etiquetas no se pueden calcular TPR, FPR, FNR ni calibración.",
            "Una diferencia de selección no demuestra por sí sola discriminación.",
        ],
    }
    if sample_weight is not None:
        report["weighted"] = primary
        report["unweighted"] = build_payload(None)
    return report


def _proxy_report(
    model: nn.Module,
    inputs: Tensor,
    baseline: Tensor,
    feature_names: Sequence[str],
    sensitive_features: Optional[Mapping[str, Tensor]],
    sample_weight: Optional[Tensor],
    global_report: Mapping[str, Any],
    config: AuditConfig,
    *,
    feature_units: Sequence[_FeatureUnit],
    grouped_report: Optional[Mapping[str, Any]],
    forced_unit_names: frozenset[str],
) -> Optional[dict[str, Any]]:
    if sensitive_features is None:
        return None

    observed_by_index = {
        int(item["index"]): float(item["mean_abs_centered_contribution"])
        for item in global_report["features"]
    }
    observed_by_unit: dict[str, float] = {}
    if grouped_report is not None:
        grouped_global = grouped_report.get("global")
        if isinstance(grouped_global, Mapping):
            records = grouped_global.get("groups")
            if isinstance(records, Sequence):
                observed_by_unit = {
                    str(item["name"]): float(item["mean_abs_centered_contribution"])
                    for item in records
                    if isinstance(item, Mapping)
                    and "name" in item
                    and "mean_abs_centered_contribution" in item
                }
    sample_indices = _deterministic_subsample(
        len(inputs), config.max_proxy_samples, config.seed + 1
    )
    device_indices = sample_indices.to(inputs.device)
    probe_inputs = inputs.index_select(0, device_indices)
    protected_probe = {
        name: values.index_select(0, sample_indices)
        for name, values in sensitive_features.items()
    }
    probe_weight = (
        None
        if sample_weight is None
        else sample_weight.index_select(0, sample_indices).double()
    )

    unit_metadata = {
        unit.name: _proxy_unit_metadata(unit, inputs, baseline)
        for unit in feature_units
    }
    association_by_attribute: dict[str, dict[str, float]] = {}
    weighted_association_by_attribute: dict[str, dict[str, float]] = {}
    for attribute_name, groups in protected_probe.items():
        association_by_attribute[attribute_name] = {
            unit.name: _feature_unit_association(
                unit,
                probe_inputs,
                groups,
                unit_metadata[unit.name],
            )
            for unit in feature_units
        }
        if probe_weight is not None:
            weighted_association_by_attribute[attribute_name] = {
                unit.name: _feature_unit_association(
                    unit,
                    probe_inputs,
                    groups,
                    unit_metadata[unit.name],
                    sample_weight=probe_weight,
                )
                for unit in feature_units
            }
    maximum_association = {
        unit.name: max(
            association_by_attribute[name][unit.name]
            for name in association_by_attribute
        )
        for unit in feature_units
    }
    ranked_units = sorted(
        feature_units,
        key=lambda unit: (-maximum_association[unit.name], unit.indices, unit.name),
    )
    selected_names = {unit.name for unit in ranked_units[: config.max_proxy_features]}
    selected_names.update(forced_unit_names)
    evaluated_units = [unit for unit in ranked_units if unit.name in selected_names]

    with torch.no_grad():
        original_outputs = _as_output_matrix(model(probe_inputs))
        original_explained_values = _explained_values_for_proxy(
            original_outputs, config
        )
        original_scores, original_predictions = _binary_predictions(
            original_outputs,
            positive_class_index=config.positive_class_index,
            threshold=config.classification_threshold,
            outputs_are_logits=config.outputs_are_logits,
        )
        intervention_effects: dict[str, dict[str, Optional[float]]] = {}
        for unit in evaluated_units:
            intervened = probe_inputs.clone()
            metadata = unit_metadata[unit.name]
            indices = torch.tensor(
                unit.indices,
                dtype=torch.long,
                device=intervened.device,
            )
            intervention = metadata["intervention_baseline_tensor"].to(
                device=intervened.device,
                dtype=intervened.dtype,
            )
            intervened[:, indices] = intervention
            intervened_outputs = _as_output_matrix(model(intervened))
            intervened_explained_values = _explained_values_for_proxy(
                intervened_outputs, config
            )
            intervened_scores, intervened_predictions = _binary_predictions(
                intervened_outputs,
                positive_class_index=config.positive_class_index,
                threshold=config.classification_threshold,
                outputs_are_logits=config.outputs_are_logits,
            )
            score_changes = (intervened_scores - original_scores).abs()
            decision_flips = (
                intervened_predictions != original_predictions
            ).double()
            explained_changes = (
                intervened_explained_values - original_explained_values
            ).abs()
            effects: dict[str, Optional[float]] = {
                "score": _weighted_tensor_mean(score_changes, None),
                "flip": _weighted_tensor_mean(decision_flips, None),
                "explained": _weighted_tensor_mean(explained_changes, None),
                "weighted_score": _weighted_tensor_mean(
                    score_changes, probe_weight
                ),
                "weighted_flip": _weighted_tensor_mean(
                    decision_flips, probe_weight
                ),
                "weighted_explained": _weighted_tensor_mean(
                    explained_changes, probe_weight
                ),
                "toggle_score": None,
                "toggle_flip": None,
                "toggle_explained": None,
                "weighted_toggle_score": None,
                "weighted_toggle_flip": None,
                "weighted_toggle_explained": None,
            }
            if (
                metadata["categorical_encoding"] == "one_hot_full"
                and len(unit.indices) == 2
            ):
                toggle = categorical_toggle_metrics(
                    model,
                    probe_inputs,
                    unit.indices,
                    sample_weight=probe_weight,
                    config=config,
                )
                effects.update(
                    {
                        "toggle_score": toggle[
                            "valid_binary_toggle_mean_abs_score_change"
                        ],
                        "toggle_flip": toggle[
                            "valid_binary_toggle_decision_flip_rate"
                        ],
                        "toggle_explained": toggle[
                            "valid_binary_toggle_mean_abs_explained_scalar_change"
                        ],
                        "weighted_toggle_score": toggle[
                            "weighted_valid_binary_toggle_mean_abs_score_change"
                        ],
                        "weighted_toggle_flip": toggle[
                            "weighted_valid_binary_toggle_decision_flip_rate"
                        ],
                        "weighted_toggle_explained": toggle[
                            "weighted_valid_binary_toggle_mean_abs_explained_scalar_change"
                        ],
                    }
                )
            intervention_effects[unit.name] = effects
    maximum_effect = max(
        (float(row["score"]) for row in intervention_effects.values()), default=0.0
    )
    attributes = []
    for attribute_name, groups in protected_probe.items():
        candidates = []
        for unit in evaluated_units:
            metadata = unit_metadata[unit.name]
            association = association_by_attribute[attribute_name][unit.name]
            weighted_association = (
                weighted_association_by_attribute.get(attribute_name, {}).get(
                    unit.name
                )
            )
            effects = intervention_effects[unit.name]
            effect = float(effects["score"])
            flip_rate = float(effects["flip"])
            explained_effect = float(effects["explained"])
            toggle_explained_effect = effects["toggle_explained"]
            use_effect = (
                explained_effect
                if toggle_explained_effect is None
                else float(toggle_explained_effect)
            )
            normalized_effect = (
                0.0 if maximum_effect == 0.0 else effect / maximum_effect
            )
            candidate = {
                "feature_name": unit.name,
                "feature_indices": list(unit.indices),
                "feature_names": [feature_names[index] for index in unit.indices],
                "declared_group": unit.declared,
                "unit_type": metadata["unit_type"],
                "association_measure": metadata["association_measure"],
                "group_association": association,
                "mean_abs_centered_contribution": observed_by_unit.get(
                    unit.name,
                    observed_by_index.get(unit.indices[0], 0.0),
                ),
                "baseline_intervention_values": metadata[
                    "intervention_baseline_values"
                ],
                "baseline_intervention_source": metadata[
                    "intervention_baseline_source"
                ],
                "baseline_intervention_mean_abs_score_change": effect,
                "baseline_intervention_decision_flip_rate": flip_rate,
                "baseline_intervention_mean_abs_explained_scalar_change": (
                    explained_effect
                ),
                "normalized_direct_intervention": normalized_effect,
                "proxy_candidate_score": association * normalized_effect,
                "absolute_margin_proxy_score": association * use_effect,
                "absolute_margin_proxy_score_method": (
                    "joint_baseline_intervention"
                    if toggle_explained_effect is None
                    else "valid_binary_category_toggle"
                ),
                "forced_evaluation": unit.name in forced_unit_names,
            }
            if toggle_explained_effect is not None:
                candidate.update(
                    {
                        "valid_binary_toggle_mean_abs_score_change": effects[
                            "toggle_score"
                        ],
                        "valid_binary_toggle_decision_flip_rate": effects[
                            "toggle_flip"
                        ],
                        "valid_binary_toggle_mean_abs_explained_scalar_change": (
                            toggle_explained_effect
                        ),
                    }
                )
            if probe_weight is not None:
                weighted_use_effect = (
                    effects["weighted_explained"]
                    if effects["weighted_toggle_explained"] is None
                    else effects["weighted_toggle_explained"]
                )
                candidate.update(
                    {
                        "weighted_group_association": weighted_association,
                        "weighted_baseline_intervention_mean_abs_score_change": effects[
                            "weighted_score"
                        ],
                        "weighted_baseline_intervention_decision_flip_rate": effects[
                            "weighted_flip"
                        ],
                        "weighted_baseline_intervention_mean_abs_explained_scalar_change": effects[
                            "weighted_explained"
                        ],
                        "weighted_absolute_margin_proxy_score": (
                            association * float(weighted_use_effect)
                        ),
                        "weighted_absolute_margin_proxy_score_association_basis": (
                            "unweighted_group_association"
                        ),
                    }
                )
                if effects["weighted_toggle_explained"] is not None:
                    candidate.update(
                        {
                            "weighted_valid_binary_toggle_mean_abs_score_change": effects[
                                "weighted_toggle_score"
                            ],
                            "weighted_valid_binary_toggle_decision_flip_rate": effects[
                                "weighted_toggle_flip"
                            ],
                            "weighted_valid_binary_toggle_mean_abs_explained_scalar_change": effects[
                                "weighted_toggle_explained"
                            ],
                        }
                    )
            if len(unit.indices) == 1:
                # Preserve the original scalar-candidate schema for callers
                # that do not supply semantic feature groups.
                candidate["feature_index"] = unit.indices[0]
                candidate["group_association_eta"] = association
            elif metadata["categorical_encoding"] is None:
                candidate["group_association_eta"] = association
            if metadata["categorical_encoding"] is not None:
                candidate["categorical_encoding"] = metadata["categorical_encoding"]
                candidate["decoded_category_count"] = metadata["decoded_category_count"]
            candidates.append(candidate)
        candidates.sort(key=lambda item: item["proxy_candidate_score"], reverse=True)
        top_candidates = candidates[: min(config.proxy_report_limit, len(candidates))]
        reported_names = {str(item["feature_name"]) for item in top_candidates}
        for candidate in candidates:
            if (
                bool(candidate["forced_evaluation"])
                and str(candidate["feature_name"]) not in reported_names
            ):
                top_candidates.append(candidate)
                reported_names.add(str(candidate["feature_name"]))
        attributes.append(
            {
                "attribute": attribute_name,
                "group_count": int(torch.unique(groups).numel()),
                "top_input_candidates": top_candidates,
            }
        )
    evaluated_feature_indices = {
        index for unit in evaluated_units for index in unit.indices
    }
    grouping_supplied = any(
        unit.declared and len(unit.indices) > 1 for unit in feature_units
    )
    return {
        "method": (
            "association_times_joint_baseline_intervention"
            if grouping_supplied
            else "association_times_direct_baseline_intervention"
        ),
        "evaluated_sample_count": int(len(probe_inputs)),
        "weighting": _sample_weight_summary(probe_weight, len(probe_inputs)),
        "evaluated_feature_count": len(evaluated_feature_indices),
        "omitted_feature_count": len(feature_names) - len(evaluated_feature_indices),
        "evaluated_unit_count": len(evaluated_units),
        "omitted_unit_count": len(feature_units) - len(evaluated_units),
        "forced_evaluated_units": sorted(forced_unit_names),
        "feature_selection_rule": (
            "All effective feature units when within the configured limit; "
            "otherwise the units with greatest marginal association with any "
            "protected attribute, plus every explicitly forced unit. Forced "
            "units are retained in the report even beyond proxy_report_limit."
        ),
        "association_measures": {
            "cramers_v": (
                "Categorical one-hot blocks are first decoded to one category "
                "per row. Cramer's V is sqrt(chi-square / "
                "(n * min(rows - 1, columns - 1))) on the observed "
                "candidate-by-protected contingency table."
            ),
            "correlation_ratio_eta": (
                "Numeric singleton features use the correlation ratio eta: "
                "sqrt(between-group sum of squares / total sum of squares)."
            ),
            "maximum_correlation_ratio_eta_across_columns": (
                "Non-categorical multicolumn groups use the maximum marginal "
                "correlation-ratio eta across their member columns; this does "
                "not claim multivariate association completeness."
            ),
            "weighted_secondary_view": (
                "When sample weights are supplied, weighted_group_association "
                "uses weighted contingency cells for Cramer's V or weighted "
                "within/between sums of squares for eta. It is descriptive "
                "and does not change row-based proxy preselection."
            ),
        },
        "absolute_score_definition": (
            "group_association multiplied by the mean absolute change of the "
            "explained scalar. For complete binary one-hot blocks the change "
            "is the valid category toggle; otherwise it is the joint baseline "
            "intervention. The weighted score keeps the primary unweighted "
            "association and weights only the intervention effect."
        ),
        "attributes": attributes,
        "limitations": [
            "La asociación no demuestra que una característica sea un proxy causal.",
            "Sustituir una unidad por el baseline es una intervención directa sobre el modelo, no un contrafactual causal del mundo.",
            "Los bloques one-hot se intervienen conjuntamente con una categoría codificada válida; las unidades numéricas pueden aun salir de la distribución de datos.",
            "Para un bloque binario one-hot completo se informa además el cambio válido entre sus dos categorías; para otros bloques el score absoluto usa la sustitución conjunta por el baseline.",
            "La asociación marginal puede omitir proxies multivariados o interseccionales.",
            "El score está normalizado dentro de esta ejecución y no es comparable entre modelos o conjuntos de evaluación.",
            "La preselección y el ranking principal son no ponderados; los campos weighted_* son una vista descriptiva secundaria con los pesos suministrados.",
            "Los pesos muestrales no sustituyen los replicate weights ni incorporan por sí solos el diseño complejo de encuesta.",
            "La legitimidad del uso exige contexto normativo y un modelo causal apropiado.",
        ],
    }


def _proxy_unit_metadata(
    unit: _FeatureUnit,
    inputs: Tensor,
    baseline: Tensor,
) -> dict[str, Any]:
    """Classify a unit and choose a valid joint intervention value."""

    indices = torch.tensor(unit.indices, dtype=torch.long, device=inputs.device)
    block = inputs.index_select(1, indices).detach().cpu().double()
    reference = baseline.index_select(0, indices.to(baseline.device)).detach().cpu()
    categorical_encoding = _one_hot_encoding(block)
    if categorical_encoding is None:
        association_measure = (
            "correlation_ratio_eta"
            if len(unit.indices) == 1
            else "maximum_correlation_ratio_eta_across_columns"
        )
        return {
            "unit_type": (
                "numeric_singleton"
                if len(unit.indices) == 1
                else "numeric_multicolumn_group"
            ),
            "association_measure": association_measure,
            "categorical_encoding": None,
            "decoded_category_count": None,
            "intervention_baseline_tensor": reference,
            "intervention_baseline_values": reference.tolist(),
            "intervention_baseline_source": "audit_baseline",
        }

    decoded = _decode_one_hot(block, categorical_encoding)
    valid_reference = _is_valid_one_hot_vector(reference.double(), categorical_encoding)
    if valid_reference:
        intervention = reference.double().round()
        source = "audit_baseline_valid_category"
    else:
        category_count = int(decoded.max().item()) + 1
        counts = torch.bincount(decoded, minlength=category_count)
        # ``argmax`` resolves ties to the smallest decoded category, making
        # this data-derived fallback deterministic.
        modal_category = int(torch.argmax(counts).item())
        intervention = _encode_one_hot_category(
            modal_category,
            width=len(unit.indices),
            encoding=categorical_encoding,
        )
        source = "modal_observed_category_due_to_invalid_audit_baseline"
    return {
        "unit_type": "categorical_one_hot_group",
        "association_measure": "cramers_v",
        "categorical_encoding": categorical_encoding,
        "decoded_category_count": int(torch.unique(decoded).numel()),
        "intervention_baseline_tensor": intervention,
        "intervention_baseline_values": intervention.tolist(),
        "intervention_baseline_source": source,
    }


def _feature_unit_association(
    unit: _FeatureUnit,
    probe_inputs: Tensor,
    protected_groups: Tensor,
    metadata: Mapping[str, Any],
    *,
    sample_weight: Optional[Tensor] = None,
) -> float:
    indices = torch.tensor(
        unit.indices,
        dtype=torch.long,
        device=probe_inputs.device,
    )
    block = probe_inputs.index_select(1, indices).detach().cpu().double()
    encoding = metadata["categorical_encoding"]
    if isinstance(encoding, str):
        categories = _decode_one_hot(block, encoding)
        return _cramers_v(
            categories,
            protected_groups,
            sample_weight=sample_weight,
        )
    etas = [
        _correlation_ratio(
            block[:, column],
            protected_groups,
            sample_weight=sample_weight,
        )
        for column in range(block.shape[1])
    ]
    return max(etas, default=0.0)


def _one_hot_encoding(block: Tensor, *, atol: float = 1e-8) -> Optional[str]:
    """Return the categorical encoding represented by a binary block."""

    if block.ndim != 2 or block.shape[1] < 2 or block.shape[0] == 0:
        return None
    rounded = block.round()
    if not torch.allclose(block, rounded, atol=atol, rtol=0.0):
        return None
    if not torch.all((rounded == 0.0) | (rounded == 1.0)):
        return None
    row_sums = rounded.sum(dim=1)
    if torch.all(row_sums == 1.0):
        return "one_hot_full"
    if torch.all((row_sums == 0.0) | (row_sums == 1.0)):
        return "one_hot_drop_first"
    return None


def _decode_one_hot(block: Tensor, encoding: str) -> Tensor:
    rounded = block.round().long()
    if encoding == "one_hot_full":
        return torch.argmax(rounded, dim=1)
    if encoding == "one_hot_drop_first":
        active = torch.argmax(rounded, dim=1) + 1
        return torch.where(rounded.sum(dim=1) == 0, 0, active)
    raise ValueError(f"unsupported categorical encoding {encoding!r}")


def _is_valid_one_hot_vector(values: Tensor, encoding: str) -> bool:
    if values.ndim != 1:
        return False
    rounded = values.round()
    if not torch.allclose(values, rounded, atol=1e-8, rtol=0.0):
        return False
    if not torch.all((rounded == 0.0) | (rounded == 1.0)):
        return False
    total = int(rounded.sum().item())
    if encoding == "one_hot_full":
        return total == 1
    if encoding == "one_hot_drop_first":
        return total in {0, 1}
    return False


def _encode_one_hot_category(
    category: int,
    *,
    width: int,
    encoding: str,
) -> Tensor:
    result = torch.zeros(width, dtype=torch.float64)
    if encoding == "one_hot_full":
        if not 0 <= category < width:
            raise IndexError("one-hot category is outside the encoded block")
        result[category] = 1.0
        return result
    if encoding == "one_hot_drop_first":
        if not 0 <= category <= width:
            raise IndexError("drop-first category is outside the encoded block")
        if category:
            result[category - 1] = 1.0
        return result
    raise ValueError(f"unsupported categorical encoding {encoding!r}")


def _explained_values_for_proxy(outputs: Tensor, config: AuditConfig) -> Tensor:
    if outputs.shape[1] == 1:
        return outputs[:, 0]
    if outputs.shape[1] == 2 and config.explain_binary_margin:
        positive = config.positive_class_index
        return outputs[:, positive] - outputs[:, 1 - positive]
    return outputs[:, config.output_index]


def _key_findings(
    backend: str,
    global_report: Mapping[str, Any],
    fairness: Optional[Mapping[str, Any]],
    proxies: Optional[Mapping[str, Any]],
    validation: Mapping[str, Any],
) -> list[str]:
    findings = []
    if backend == "exact_relu_kan":
        findings.append(
            "La red pertenece al alcance exacto ReLU–KAN y el análisis no "
            "requiere reentrenamiento."
        )
    else:
        findings.append(
            "La red se analizó con el backend aproximado; los IG dependen de "
            "la resolución numérica elegida."
        )
    top = global_report.get("top_by_contribution")
    if _is_nonempty_sequence(top) and isinstance(top[0], Mapping):
        findings.append(
            "Mayor dependencia funcional observada: "
            f"{top[0].get('name', 'característica desconocida')}."
        )
    if fairness is not None:
        intersectional = fairness.get("intersectional")
        if isinstance(intersectional, Mapping):
            disparities = intersectional.get("disparities")
            if _is_nonempty_sequence(disparities):
                for item in disparities:
                    if (
                        isinstance(item, Mapping)
                        and item.get("metric") == "selection_rate"
                        and isinstance(item.get("gap"), (int, float))
                    ):
                        findings.append(
                            "Diferencia máxima observada en tasa de selección: "
                            f"{float(item['gap']):.3f}."
                        )
                        break
        elif isinstance(fairness.get("selection_rate_gap"), (int, float)):
            findings.append(
                "Diferencia máxima observada en tasa de selección: "
                f"{float(fairness['selection_rate_gap']):.3f}."
            )
    if proxies is not None:
        attributes = proxies.get("attributes")
        if _is_nonempty_sequence(attributes) and isinstance(attributes[0], Mapping):
            candidates = attributes[0].get("top_input_candidates")
            if _is_nonempty_sequence(candidates) and isinstance(candidates[0], Mapping):
                score = float(candidates[0].get("proxy_candidate_score", 0.0))
                if score > 0.0:
                    findings.append(
                        "Candidato heurístico a proxy mejor clasificado: "
                        f"{candidates[0].get('feature_name', 'desconocido')} "
                        f"(score {score:.3f})."
                    )
                else:
                    findings.append(
                        "El cribado heurístico no observó señal conjunta de "
                        "asociación e influencia directa."
                    )
    tolerance = float(validation.get("absolute_tolerance", 1e-9))
    validated = (
        bool(validation.get("algebraic_equivalence"))
        and bool(validation.get("round_trip_state_tensors_equal"))
        and float(validation.get("path_completeness_max_abs_error", 1.0)) <= tolerance
    )
    if validated and not int(validation.get("positive_measure_boundary_segments", 0)):
        findings.append(
            "La conversión, el round-trip y los IG superaron los controles "
            "de equivalencia y completitud declarados."
        )
    elif validated:
        findings.append(
            "La conversión y el round-trip son exactos; los IG dependen de "
            "la convención declarada para una trayectoria sobre frontera."
        )
    return findings


def _is_nonempty_sequence(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and bool(value)


def _correlation_ratio(
    values: Tensor,
    groups: Tensor,
    *,
    sample_weight: Optional[Tensor] = None,
) -> float:
    values = values.reshape(-1).double()
    groups = groups.reshape(-1)
    weights = (
        torch.ones_like(values)
        if sample_weight is None
        else sample_weight.detach().cpu().reshape(-1).double()
    )
    if weights.numel() != values.numel():
        raise ValueError("association sample weights must have equal length")
    finite = torch.isfinite(values)
    if not finite.all():
        values = values[finite]
        groups = groups[finite]
        weights = weights[finite]
    if values.numel() == 0:
        return float("nan")
    weight_sum = weights.sum()
    if weight_sum <= 0:
        return float("nan")
    mean = (weights * values).sum() / weight_sum
    total = (weights * (values - mean) ** 2).sum()
    if total == 0:
        return 0.0
    between = values.new_zeros(())
    for group in torch.unique(groups):
        selected = groups == group
        group_weight = weights[selected].sum()
        if group_weight > 0:
            group_mean = (weights[selected] * values[selected]).sum() / group_weight
            between += group_weight * (group_mean - mean) ** 2
    return float(torch.sqrt((between / total).clamp(0, 1)).item())


def _cramers_v(
    categories: Tensor,
    groups: Tensor,
    *,
    sample_weight: Optional[Tensor] = None,
) -> float:
    """Compute uncorrected Cramér's V for two categorical variables.

    The measure is ``sqrt(chi2 / (n * min(r - 1, c - 1)))`` over the observed
    contingency table. It is invariant to category labels and column order,
    unlike treating individual one-hot coordinates as unrelated scalars.
    Degenerate one-category tables return zero.
    """

    categories = categories.detach().cpu().reshape(-1)
    groups = groups.detach().cpu().reshape(-1)
    if categories.numel() != groups.numel():
        raise ValueError("categorical association inputs must have equal length")
    if categories.numel() == 0:
        return 0.0
    weights = (
        torch.ones(categories.numel(), dtype=torch.float64)
        if sample_weight is None
        else sample_weight.detach().cpu().reshape(-1).double()
    )
    if weights.numel() != categories.numel():
        raise ValueError("association sample weights must have equal length")
    if weights.sum() <= 0:
        return float("nan")
    _, category_codes = torch.unique(categories, sorted=True, return_inverse=True)
    _, group_codes = torch.unique(groups, sorted=True, return_inverse=True)
    row_count = int(category_codes.max().item()) + 1
    column_count = int(group_codes.max().item()) + 1
    denominator_dimension = min(row_count - 1, column_count - 1)
    if denominator_dimension <= 0:
        return 0.0
    flat = category_codes.long() * column_count + group_codes.long()
    observed = torch.bincount(
        flat,
        weights=weights,
        minlength=row_count * column_count,
    ).reshape(row_count, column_count)
    sample_count = float(observed.sum().item())
    row_totals = observed.sum(dim=1, keepdim=True)
    column_totals = observed.sum(dim=0, keepdim=True)
    expected = row_totals @ column_totals / sample_count
    positive = expected > 0
    chi_squared = torch.where(
        positive,
        torch.square(observed - expected)
        / expected.clamp_min(torch.finfo(expected.dtype).tiny),
        torch.zeros_like(expected),
    ).sum()
    value = torch.sqrt(
        (chi_squared / (sample_count * denominator_dimension)).clamp(0.0, 1.0)
    )
    return float(value.item())


def _representative_indices(
    scores: Tensor,
    targets: Optional[Tensor],
    limit: int,
    *,
    threshold: float,
) -> Tensor:
    candidates: list[int] = []

    def add(sequence: Sequence[int]) -> None:
        for index in sequence:
            if index not in candidates:
                candidates.append(index)
            if len(candidates) >= limit:
                return

    predictions = (scores >= threshold).long()
    if targets is not None:
        errors = torch.nonzero(predictions != targets.long(), as_tuple=False)
        add(errors.reshape(-1).tolist())
    uncertainty = torch.argsort((scores - threshold).abs()).tolist()
    add(uncertainty)
    add(torch.argsort(scores).tolist())
    add(torch.argsort(scores, descending=True).tolist())
    if len(candidates) < limit:
        add(list(range(len(scores))))
    return torch.tensor(candidates[:limit], dtype=torch.long)


def _prepare_local_indices(
    indices: Union[Tensor, Sequence[int]],
    *,
    sample_count: int,
) -> Tensor:
    return _prepare_row_indices(
        indices,
        sample_count=sample_count,
        name="local_indices",
    )


def _prepare_row_indices(
    indices: Union[Tensor, Sequence[int]],
    *,
    sample_count: int,
    name: str,
) -> Tensor:
    materialized = torch.as_tensor(indices).detach().cpu()
    if materialized.ndim != 1 or materialized.numel() == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional sequence")
    if materialized.dtype == torch.bool or materialized.is_floating_point():
        raise TypeError(f"{name} must contain integers")
    materialized = materialized.to(dtype=torch.long)
    if torch.any(materialized < 0) or torch.any(materialized >= sample_count):
        raise IndexError(f"{name} contains a row outside the input matrix")
    if torch.unique(materialized).numel() != materialized.numel():
        raise ValueError(f"{name} must not contain duplicates")
    return materialized


def _deterministic_subsample(count: int, limit: int, seed: int) -> Tensor:
    if count <= limit:
        return torch.arange(count, dtype=torch.long)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randperm(count, generator=generator)[:limit]


def _prepare_baseline(
    inputs: Tensor,
    baseline: Optional[Tensor],
    strategy: str,
) -> Tensor:
    if baseline is not None:
        reference = baseline.to(device=inputs.device, dtype=inputs.dtype)
        if reference.shape != (inputs.shape[1],):
            raise ValueError("baseline must have shape (features,)")
    elif strategy == "zero":
        reference = torch.zeros(
            inputs.shape[1], device=inputs.device, dtype=inputs.dtype
        )
    elif strategy == "mean":
        reference = inputs.mean(dim=0)
    else:
        reference = inputs.median(dim=0).values
    if not torch.isfinite(reference).all():
        raise ValueError("baseline must contain finite values")
    return reference.detach()


def _feature_names(width: int, names: Optional[Sequence[str]]) -> tuple[str, ...]:
    if names is None:
        return tuple(f"x{index}" for index in range(width))
    if len(names) != width:
        raise ValueError("feature_names must match the input width")
    normalized = tuple(str(name) for name in names)
    if len(set(normalized)) != len(normalized):
        raise ValueError("feature_names must be unique")
    return normalized


def _prepare_targets(
    targets: Optional[Tensor], *, sample_count: int
) -> Optional[Tensor]:
    if targets is None:
        return None
    materialized = torch.as_tensor(targets).detach().cpu().reshape(-1)
    if materialized.shape != (sample_count,):
        raise ValueError("targets must contain one value per input row")
    if not torch.all((materialized == 0) | (materialized == 1)):
        raise ValueError("the current fairness audit requires binary targets")
    return materialized.long()


def _prepare_sample_weight(
    sample_weight: Optional[Tensor], *, sample_count: int
) -> Optional[Tensor]:
    if sample_weight is None:
        return None
    materialized = torch.as_tensor(sample_weight).detach().cpu()
    if materialized.ndim != 1:
        raise ValueError("sample_weight must be one-dimensional")
    if materialized.shape != (sample_count,):
        raise ValueError("sample_weight must contain one value per input row")
    if materialized.dtype == torch.bool or materialized.is_complex():
        raise TypeError("sample_weight must contain real numeric values")
    weights = materialized.to(dtype=torch.float64)
    if not torch.isfinite(weights).all():
        raise ValueError("sample_weight must contain only finite values")
    if torch.any(weights < 0.0):
        raise ValueError("sample_weight must be non-negative")
    weight_sum = float(weights.sum().item())
    if not math.isfinite(weight_sum):
        raise ValueError("sample_weight must have a finite sum")
    if weight_sum <= 0.0:
        raise ValueError("sample_weight must have a positive sum")
    return weights


def _kish_effective_sample_size_tensor(weights: Tensor) -> float:
    weights = weights.double().reshape(-1)
    weight_sum = float(weights.sum().item())
    if weight_sum <= 0.0:
        return 0.0
    normalized = weights / weight_sum
    squared_sum = float(torch.square(normalized).sum().item())
    return 0.0 if squared_sum == 0.0 else 1.0 / squared_sum


def _sample_weight_summary(
    sample_weight: Optional[Tensor], sample_count: int
) -> dict[str, Any]:
    if sample_weight is None:
        return {
            "applied": False,
            "primary_estimand": "unweighted empirical row mean",
            "sample_count": sample_count,
            "weight_sum": float(sample_count),
            "effective_sample_size": float(sample_count),
            "zero_weight_count": 0,
            "minimum_weight": (1.0 if sample_count else None),
            "maximum_weight": (1.0 if sample_count else None),
        }
    weights = sample_weight.double().reshape(-1)
    return {
        "applied": True,
        "primary_estimand": "sample-weighted empirical mean",
        "sample_count": sample_count,
        "weight_sum": float(weights.sum().item()),
        "effective_sample_size": _kish_effective_sample_size_tensor(weights),
        "zero_weight_count": int(torch.count_nonzero(weights == 0.0).item()),
        "minimum_weight": float(weights.min().item()),
        "maximum_weight": float(weights.max().item()),
    }


def _weighted_tensor_mean(values: Tensor, sample_weight: Optional[Tensor]) -> float:
    values = values.detach().cpu().double().reshape(-1)
    if sample_weight is None:
        return float(values.mean().item())
    weights = sample_weight.detach().cpu().double().reshape(-1)
    if weights.numel() != values.numel():
        raise ValueError("sample weights and values must have equal length")
    weight_sum = weights.sum()
    if weight_sum <= 0:
        return float("nan")
    return float(((weights / weight_sum) * values).sum().item())


def _encode_targets_for_outputs(
    targets: Optional[Tensor],
    *,
    output_count: int,
    positive_class_index: int,
) -> tuple[Optional[Tensor], str]:
    """Express labels as the positive indicator used by the binary audit."""

    if targets is None:
        return None, "not_provided"
    if output_count == 2:
        return (
            (targets == positive_class_index).long(),
            "class_id_equals_positive_class_index",
        )
    return targets, "binary_indicator_as_supplied"


def _prepare_feature_groups(
    feature_groups: Optional[Mapping[str, Sequence[int]]],
    *,
    feature_count: int,
) -> Optional[dict[str, tuple[int, ...]]]:
    """Validate a possibly partial, non-overlapping feature grouping."""

    if feature_groups is None:
        return None
    if not isinstance(feature_groups, Mapping):
        raise TypeError("feature_groups must be a mapping from names to indices")
    if not feature_groups:
        raise ValueError("feature_groups must not be empty when supplied")

    result: dict[str, tuple[int, ...]] = {}
    owners: dict[int, str] = {}
    for raw_name, raw_indices in feature_groups.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("feature group names must be nonempty strings")
        name = raw_name
        if isinstance(raw_indices, Tensor):
            materialized = raw_indices.detach().cpu()
            if materialized.ndim != 1:
                raise ValueError(
                    f"feature group {name!r} indices must be one-dimensional"
                )
            if materialized.dtype == torch.bool or materialized.is_floating_point():
                raise TypeError(f"feature group {name!r} indices must be integers")
            values = materialized.tolist()
        else:
            if isinstance(raw_indices, (str, bytes)) or not isinstance(
                raw_indices, Sequence
            ):
                raise TypeError(
                    f"feature group {name!r} indices must be an integer sequence"
                )
            values = list(raw_indices)
        if not values:
            raise ValueError(f"feature group {name!r} must contain at least one index")

        indices: list[int] = []
        local_seen: set[int] = set()
        for value in values:
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"feature group {name!r} indices must be integers")
            index = int(value)
            if not 0 <= index < feature_count:
                raise IndexError(
                    f"feature group {name!r} contains index {index} outside "
                    "the input matrix"
                )
            if index in local_seen:
                raise ValueError(
                    f"feature group {name!r} contains duplicate index {index}"
                )
            if index in owners:
                raise ValueError(
                    f"feature index {index} appears in both {owners[index]!r} "
                    f"and {name!r}; declared groups must not overlap"
                )
            local_seen.add(index)
            owners[index] = name
            indices.append(index)
        result[name] = tuple(indices)
    return result


def _feature_units(
    declared_groups: Optional[Mapping[str, tuple[int, ...]]],
    *,
    feature_names: Sequence[str],
    feature_count: int,
) -> tuple[_FeatureUnit, ...]:
    """Complete a partial grouping with deterministic singleton units."""

    units: list[_FeatureUnit] = []
    grouped: set[int] = set()
    unit_names: set[str] = set()
    if declared_groups is not None:
        for name, indices in declared_groups.items():
            units.append(_FeatureUnit(name=name, indices=indices, declared=True))
            grouped.update(indices)
            unit_names.add(name)
    for index in range(feature_count):
        if index not in grouped:
            if feature_names[index] in unit_names:
                raise ValueError(
                    f"feature group name {feature_names[index]!r} collides with "
                    "an uncovered singleton feature name"
                )
            units.append(
                _FeatureUnit(
                    name=feature_names[index],
                    indices=(index,),
                    declared=False,
                )
            )
            unit_names.add(feature_names[index])
    return tuple(units)


def _prepare_forced_proxy_units(
    forced_feature_indices: Optional[Union[Tensor, Sequence[int]]],
    forced_group_names: Optional[Sequence[str]],
    *,
    declared_groups: Optional[Mapping[str, tuple[int, ...]]],
    feature_units: Sequence[_FeatureUnit],
    feature_count: int,
) -> frozenset[str]:
    """Resolve forced columns/groups to their effective intervention units."""

    index_to_unit = {
        index: unit.name for unit in feature_units for index in unit.indices
    }
    forced: set[str] = set()
    if forced_feature_indices is not None:
        if isinstance(forced_feature_indices, Tensor):
            materialized = forced_feature_indices.detach().cpu()
            if materialized.ndim != 1:
                raise ValueError("forced_proxy_feature_indices must be one-dimensional")
            if materialized.dtype == torch.bool or materialized.is_floating_point():
                raise TypeError(
                    "forced_proxy_feature_indices must contain only integers"
                )
            values = materialized.tolist()
        else:
            if isinstance(forced_feature_indices, (str, bytes)) or not isinstance(
                forced_feature_indices, Sequence
            ):
                raise TypeError(
                    "forced_proxy_feature_indices must be an integer sequence"
                )
            values = list(forced_feature_indices)
        seen_indices: set[int] = set()
        for value in values:
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(
                    "forced_proxy_feature_indices must contain only integers"
                )
            index = int(value)
            if not 0 <= index < feature_count:
                raise IndexError(
                    "forced_proxy_feature_indices contains an index outside "
                    "the input matrix"
                )
            if index in seen_indices:
                raise ValueError(
                    "forced_proxy_feature_indices must not contain duplicates"
                )
            seen_indices.add(index)
            forced.add(index_to_unit[index])

    if forced_group_names is not None:
        if isinstance(forced_group_names, (str, bytes)) or not isinstance(
            forced_group_names, Sequence
        ):
            raise TypeError("forced_proxy_group_names must be a string sequence")
        group_name_values = list(forced_group_names)
        if group_name_values and declared_groups is None:
            raise ValueError(
                "forced_proxy_group_names requires feature_groups to be supplied"
            )
        seen_names: set[str] = set()
        for value in group_name_values:
            if not isinstance(value, str) or not value:
                raise TypeError(
                    "forced_proxy_group_names must contain nonempty strings"
                )
            if declared_groups is None or value not in declared_groups:
                raise KeyError(f"unknown forced proxy feature group {value!r}")
            if value in seen_names:
                raise ValueError("forced_proxy_group_names must not contain duplicates")
            seen_names.add(value)
            forced.add(value)
    return frozenset(forced)


def _feature_grouping_summary(
    declared_groups: Optional[Mapping[str, tuple[int, ...]]],
    *,
    feature_count: int,
) -> dict[str, Any]:
    if declared_groups is None:
        return {
            "supplied": False,
            "declared_group_count": 0,
            "declared_feature_count": 0,
            "declared_groups_form_complete_partition": False,
        }
    declared_feature_count = sum(len(indices) for indices in declared_groups.values())
    return {
        "supplied": True,
        "declared_group_count": len(declared_groups),
        "declared_feature_count": declared_feature_count,
        "declared_groups_form_complete_partition": (
            declared_feature_count == feature_count
        ),
        "implicit_singleton_count": feature_count - declared_feature_count,
    }


def _prepare_sensitive_features(
    sensitive: Optional[Mapping[str, Tensor]],
    *,
    sample_count: int,
    max_categories: int,
    max_intersectional_groups: int,
) -> Optional[dict[str, Tensor]]:
    if sensitive is None:
        return None
    if not sensitive:
        raise ValueError("sensitive_features must not be empty")
    result = {}
    for name, values in sensitive.items():
        if not str(name):
            raise ValueError("sensitive feature names must not be empty")
        tensor = torch.as_tensor(values).detach().cpu().reshape(-1)
        if tensor.shape != (sample_count,):
            raise ValueError(f"sensitive feature {name!r} must have one value per row")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"sensitive feature {name!r} contains a non-finite value")
        category_count = int(torch.unique(tensor).numel())
        if category_count > max_categories:
            raise ValueError(
                f"sensitive feature {name!r} has {category_count} categories; "
                f"the configured limit is {max_categories}. Bin continuous "
                "attributes using a predeclared rule before auditing."
            )
        result[str(name)] = tensor
    intersections = torch.stack(tuple(result.values()), dim=1)
    intersection_count = int(torch.unique(intersections, dim=0).shape[0])
    if intersection_count > max_intersectional_groups:
        raise ValueError(
            f"sensitive attributes produce {intersection_count} observed "
            f"intersectional groups; the configured limit is "
            f"{max_intersectional_groups}. Reduce or pre-register the grouping."
        )
    return result


def _align_inputs_to_model(
    model: nn.Module, inputs: Tensor
) -> tuple[Tensor, Optional[str]]:
    parameter = next(model.parameters(), None)
    if parameter is None:
        return inputs.detach(), None
    aligned = inputs.to(device=parameter.device, dtype=parameter.dtype)
    if aligned.device != inputs.device or aligned.dtype != inputs.dtype:
        return (
            aligned.detach(),
            "Las entradas se convirtieron al dispositivo y dtype del modelo "
            f"({parameter.device}, {parameter.dtype}).",
        )
    return aligned.detach(), None


def _validate_inputs(inputs: Tensor) -> None:
    if not isinstance(inputs, Tensor):
        raise TypeError("inputs must be a torch.Tensor")
    if inputs.ndim != 2 or inputs.shape[0] == 0 or inputs.shape[1] == 0:
        raise ValueError("inputs must have shape (nonempty_batch, features)")
    if not inputs.is_floating_point():
        raise TypeError("inputs must use a floating dtype")
    if not torch.isfinite(inputs).all():
        raise ValueError("inputs must contain finite values")


def _as_output_matrix(outputs: Tensor) -> Tensor:
    if not isinstance(outputs, Tensor):
        raise TypeError("model output must be a torch.Tensor")
    if outputs.ndim == 1:
        return outputs.unsqueeze(-1)
    if outputs.ndim != 2:
        raise ValueError("model output must have shape (batch,) or (batch, outputs)")
    return outputs


def _validate_finite_outputs(outputs: Tensor) -> None:
    if outputs.shape[0] == 0 or outputs.shape[1] == 0:
        raise ValueError("model output must be nonempty")
    if not outputs.is_floating_point():
        raise TypeError("model outputs must use a floating dtype")
    if not torch.isfinite(outputs).all():
        raise ValueError("model outputs contain non-finite values")


def _state_dict_equal(first: nn.Module, second: nn.Module) -> tuple[bool, list[str]]:
    first_state = first.state_dict()
    second_state = second.state_dict()
    mismatches = []
    for key in sorted(set(first_state) | set(second_state)):
        if key not in first_state or key not in second_state:
            mismatches.append(key)
        elif not torch.equal(first_state[key], second_state[key]):
            mismatches.append(key)
    return not mismatches, mismatches


def _json_compatible(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_compatible(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


__all__ = [
    "AuditConfig",
    "AuditResult",
    "audit_model",
    "categorical_group_association",
    "categorical_toggle_metrics",
    "write_audit_json",
]
