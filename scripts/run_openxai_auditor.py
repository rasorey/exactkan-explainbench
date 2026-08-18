#!/usr/bin/env python3
"""Generate the fast-auditor report for the pinned public OpenXAI ANN."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from exact_kan import (
    AuditConfig,
    audit_model,
    generate_audit_report,
    load_openxai_gaussian,
    write_audit_json,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the pinned public OpenXAI Gaussian ReLU checkpoint. "
            "The dataset has no protected attributes, so this run explains "
            "the network but cannot estimate subgroup fairness."
        )
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=PROJECT_ROOT / "benchmark/specs/openxai_gaussian_ann.json",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts/cache/openxai",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts/openxai-auditor-v0.1.0",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--local-samples", type=int, default=12)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = _parse_args()
    destination = arguments.output_dir.resolve()
    json_path = destination / "audit.json"
    html_path = destination / "informe_auditoria.html"
    if not arguments.overwrite and (json_path.exists() or html_path.exists()):
        raise FileExistsError(f"refusing to overwrite existing audit in {destination}")

    bundle = load_openxai_gaussian(
        arguments.spec,
        cache_dir=arguments.cache_dir,
        local_files_only=arguments.local_files_only,
        dtype=torch.float64,
    )
    # The reference is fitted exclusively on the published training split.
    baseline = bundle.train_inputs.median(dim=0).values
    result = audit_model(
        bundle.logits_mlp,
        bundle.test_inputs,
        feature_names=bundle.feature_names,
        baseline=baseline,
        targets=bundle.test_targets,
        config=AuditConfig(
            positive_class_index=1,
            local_samples=arguments.local_samples,
            top_features=10,
            bootstrap_replicates=0,
        ),
    )
    write_audit_json(result, json_path, overwrite=arguments.overwrite)
    artifacts = generate_audit_report(
        result.to_dict(),
        destination,
        title="Auditor Exact-KAN — checkpoint público OpenXAI Gaussian",
    )

    print(f"JSON: {json_path}")
    print(f"HTML: {artifacts.html_path}")
    print(f"Backend: {result.summary['backend']}")
    print(
        "Equivalencia observada (máx. abs.): "
        f"{result.validation['output_max_abs_error']:.3e}"
    )
    print(
        "Aviso: OpenXAI Gaussian no contiene atributos protegidos; "
        "esta ejecución no estima equidad por subgrupos."
    )


if __name__ == "__main__":
    main()
