#!/usr/bin/env python3
"""Run the exploratory OpenXAI Gaussian ANN-to-KAN pilot."""

from __future__ import annotations

import argparse
from pathlib import Path

from exact_kan.openxai_pilot import (
    run_openxai_gaussian_pilot,
    write_pilot_report,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate exact ANN-to-KAN conversion, local explanations, "
            "affine certificates, and metamorphic controls on the pinned "
            "OpenXAI Gaussian checkpoint."
        )
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=(
            PROJECT_ROOT
            / "benchmark/specs/openxai_gaussian_ann.json"
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts/cache/openxai",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "artifacts/openxai-gaussian-pilot-v0.2.1/report.json"
        ),
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--region-directions", type=int, default=32)
    parser.add_argument("--metamorphic-variants", type=int, default=20)
    parser.add_argument("--profile-samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20_260_724)
    return parser.parse_args()


def main() -> None:
    arguments = _parse_args()
    report = run_openxai_gaussian_pilot(
        arguments.spec,
        cache_dir=arguments.cache_dir,
        local_files_only=arguments.local_files_only,
        bootstrap_replicates=arguments.bootstrap_replicates,
        region_directions=arguments.region_directions,
        metamorphic_variants=arguments.metamorphic_variants,
        profile_samples=arguments.profile_samples,
        seed=arguments.seed,
    )
    digest = write_pilot_report(
        report,
        arguments.output,
        overwrite=arguments.overwrite,
    )
    gates = report["gates"]
    print(f"Report: {arguments.output.resolve()}")
    print(f"SHA-256: {digest}")
    print(
        "Numerical gates: "
        f"{'PASS' if gates['all_numerical_gates_pass'] else 'FAIL'}"
    )
    print(
        "Exploratory H3a pattern: "
        f"{'YES' if gates['feature_recovery_exploratory_h3a_pattern'] else 'NO'}"
    )
    print(
        "Exploratory H3b non-inferiority: "
        f"{'YES' if gates['feature_recovery_exploratory_h3b_noninferiority'] else 'NO'}"
    )


if __name__ == "__main__":
    main()
