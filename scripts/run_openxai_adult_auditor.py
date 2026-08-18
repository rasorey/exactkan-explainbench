#!/usr/bin/env python3
"""Audit the pinned public OpenXAI Adult ReLU checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from exact_kan import (
    AuditConfig,
    audit_model,
    generate_audit_report,
    load_openxai_adult,
    write_audit_json,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = PROJECT_ROOT / "benchmark/specs/openxai_adult_ann.json"
DEFAULT_CACHE = PROJECT_ROOT / "artifacts/cache/openxai-adult"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts/openxai-adult-auditor-v0.1.0"
LOCAL_CASE_COUNT = 12
SEED = 20_260_818


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the pinned OpenXAI Adult 13-100-100-2 ReLU checkpoint "
            "with exact ANN-to-KAN explanations and observational subgroup "
            "diagnostics."
        )
    )
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require every pinned source file to exist in --cache-dir.",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=1000,
        help="Descriptive fairness bootstrap replicates (default: 1000).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing audit, report, and provenance file.",
    )
    return parser.parse_args()


def _fixed_local_indices(sample_count: int) -> Tensor:
    if sample_count < LOCAL_CASE_COUNT:
        raise ValueError(
            f"OpenXAI Adult test split needs at least {LOCAL_CASE_COUNT} rows"
        )
    indices = torch.floor(
        torch.linspace(
            0,
            sample_count - 1,
            steps=LOCAL_CASE_COUNT,
            dtype=torch.float64,
        )
    ).long()
    if torch.unique(indices).numel() != LOCAL_CASE_COUNT:
        raise RuntimeError("fixed local-case construction produced duplicates")
    return indices


def _classification_summary(
    model: nn.Module,
    inputs: Tensor,
    targets: Tensor,
) -> dict[str, Any]:
    with torch.no_grad():
        logits = model(inputs)
    if logits.ndim != 2 or logits.shape != (len(targets), 2):
        raise ValueError("OpenXAI Adult model must return two logits per row")
    predictions = logits.argmax(dim=1).cpu()
    labels = targets.long().cpu()
    correct = int((predictions == labels).sum().item())
    return {
        "accuracy": correct / len(labels),
        "correct": correct,
        "sample_count": len(labels),
        "predicted_positive_count": int(predictions.sum().item()),
        "predictions": predictions,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _provenance_payload(
    *,
    spec_path: Path,
    source_provenance: Mapping[str, Any],
    config: AuditConfig,
    baseline: Tensor,
    local_indices: Tensor,
    primary: Mapping[str, Any],
    upstream: Mapping[str, Any],
) -> dict[str, Any]:
    primary_predictions = primary["predictions"]
    upstream_predictions = upstream["predictions"]
    disagreement_count = int(
        (primary_predictions != upstream_predictions).sum().item()
    )
    sample_count = int(primary["sample_count"])
    return {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "OpenXAI Adult",
        "specification": {
            "path": str(spec_path.resolve()),
            "sha256": _sha256(spec_path),
        },
        "sources": dict(source_provenance),
        "protocol": {
            "evaluation_split": "complete_pinned_test_split",
            "baseline": (
                "featurewise median of the complete primary-scaled "
                "training split"
            ),
            "baseline_values": baseline.detach().cpu().tolist(),
            "local_case_selection": "floor(linspace(0, n_test - 1, 12))",
            "local_case_indices": local_indices.tolist(),
            "audit_config": asdict(config),
            "required_backend": "exact_relu_kan",
        },
        "scaling_comparison": {
            "primary_train_fitted_minmax": {
                key: value
                for key, value in primary.items()
                if key != "predictions"
            },
            "upstream_independently_test_fitted_minmax": {
                key: value
                for key, value in upstream.items()
                if key != "predictions"
            },
            "accuracy_difference_primary_minus_upstream": (
                float(primary["accuracy"]) - float(upstream["accuracy"])
            ),
            "prediction_disagreement_count": disagreement_count,
            "prediction_agreement": 1.0 - disagreement_count / sample_count,
        },
        "observational_cautions": [
            (
                "Las disparidades y asociaciones observadas no demuestran "
                "causalidad, discriminación ni cumplimiento jurídico."
            ),
            (
                "OpenXAI colapsa raza a White/no White y sexo a una "
                "codificación binaria; esos grupos no representan toda la "
                "diversidad de identidades de la población."
            ),
            (
                "Adult procede de datos históricos de Estados Unidos de "
                "1994 y no describe necesariamente poblaciones actuales."
            ),
            (
                "Las métricas de subgrupos son descriptivas y no están "
                "ponderadas por fnlwgt; fnlwgt se conserva como entrada del "
                "checkpoint, no como peso de evaluación."
            ),
            (
                "El análisis primario ajusta MinMax exclusivamente con "
                "train. El escalado ajustado de nuevo con test se conserva "
                "solo como reproducción comparativa del loader upstream."
            ),
            (
                "La identificación de candidatos proxy es un cribado "
                "observacional dependiente de los datos y de la referencia, "
                "no una conclusión causal."
            ),
        ],
    }


def _write_json_atomic(
    payload: Mapping[str, Any],
    path: Path,
    *,
    overwrite: bool,
) -> Path:
    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {destination}")
    serialized = (
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(serialized)
            temporary.flush()
            os.fsync(temporary.fileno())
        if overwrite:
            os.replace(temporary_path, destination)
            temporary_path = None
        else:
            try:
                os.link(temporary_path, destination)
            except FileExistsError as error:
                raise FileExistsError(
                    f"refusing to overwrite {destination}"
                ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return destination


def _ensure_outputs_available(destination: Path, *, overwrite: bool) -> None:
    if overwrite or not destination.exists():
        return
    protected = {
        "audit.json",
        "informe_auditoria.html",
        "provenance.json",
    }
    existing = [
        path
        for path in destination.iterdir()
        if path.name in protected or path.name.startswith("grafico_")
    ]
    if existing:
        names = ", ".join(sorted(path.name for path in existing))
        raise FileExistsError(
            f"refusing to overwrite existing audit artifacts: {names}"
        )


def main() -> None:
    arguments = _parse_args()
    destination = arguments.output_dir.resolve()
    _ensure_outputs_available(destination, overwrite=arguments.overwrite)

    bundle = load_openxai_adult(
        arguments.spec,
        cache_dir=arguments.cache_dir,
        local_files_only=arguments.offline,
        dtype=torch.float64,
    )
    sample_count = len(bundle.test_targets)
    baseline = bundle.train_inputs.median(dim=0).values
    local_indices = _fixed_local_indices(sample_count)
    settings = AuditConfig(
        output_index=0,
        positive_class_index=1,
        classification_threshold=0.5,
        outputs_are_logits=True,
        explain_binary_margin=True,
        baseline_strategy="median",
        top_features=13,
        local_samples=LOCAL_CASE_COUNT,
        max_global_samples=sample_count,
        max_validation_samples=sample_count,
        bootstrap_replicates=arguments.bootstrap_replicates,
        max_proxy_samples=sample_count,
        max_proxy_features=13,
        proxy_report_limit=13,
        seed=SEED,
    )
    result = audit_model(
        bundle.logits_mlp,
        bundle.test_inputs,
        feature_names=bundle.feature_names,
        baseline=baseline,
        targets=bundle.test_targets,
        sensitive_features=bundle.sensitive_test,
        local_indices=local_indices,
        config=settings,
    )
    if result.summary["backend"] != "exact_relu_kan":
        raise RuntimeError(
            "the pinned OpenXAI Adult network did not use the exact backend"
        )

    primary = _classification_summary(
        bundle.logits_mlp,
        bundle.test_inputs,
        bundle.test_targets,
    )
    upstream = _classification_summary(
        bundle.logits_mlp,
        bundle.upstream_scaled_test_inputs,
        bundle.test_targets,
    )
    provenance = _provenance_payload(
        spec_path=arguments.spec,
        source_provenance=bundle.provenance,
        config=settings,
        baseline=baseline,
        local_indices=local_indices,
        primary=primary,
        upstream=upstream,
    )

    json_path = destination / "audit.json"
    provenance_path = destination / "provenance.json"
    write_audit_json(result, json_path, overwrite=arguments.overwrite)
    artifacts = generate_audit_report(
        result.to_dict(),
        destination,
        title=(
            "Auditor Exact-KAN — checkpoint público OpenXAI Adult"
        ),
    )
    _write_json_atomic(
        provenance,
        provenance_path,
        overwrite=arguments.overwrite,
    )

    print(f"JSON: {json_path}")
    print(f"HTML: {artifacts.html_path}")
    print(f"Provenance: {provenance_path}")
    print(f"Backend: {result.summary['backend']}")
    print(
        "Accuracy (train-fitted scaling): "
        f"{float(primary['accuracy']):.6f}"
    )
    print(
        "Accuracy (upstream test-fitted scaling): "
        f"{float(upstream['accuracy']):.6f}"
    )
    print(
        "Aviso: los resultados de subgrupos y proxies son descriptivos y "
        "observacionales; no constituyen evidencia causal o jurídica."
    )


if __name__ == "__main__":
    main()
