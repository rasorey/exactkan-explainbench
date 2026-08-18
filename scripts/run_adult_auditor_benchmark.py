#!/usr/bin/env python3
"""Run the frozen exploratory scientific validation of the Exact-KAN auditor."""

from __future__ import annotations

import argparse
from pathlib import Path

from exact_kan.adult_auditor_benchmark import run_adult_auditor_benchmark


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the DEVELOPMENT/EXPLORATORY OpenXAI Adult auditor pilot. "
            "The fixed protocol controls seeds, doses, metrics and gates."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=(
            PROJECT_ROOT
            / "benchmark/protocols/auditor_scientific_validation_pilot_v0.2.json"
        ),
    )
    parser.add_argument(
        "--source-spec",
        type=Path,
        default=PROJECT_ROOT / "benchmark/specs/openxai_adult_ann.json",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts/cache/openxai-adult",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts/adult-auditor-benchmark-v0.2.0",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require all pinned files to be present in the cache.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = _parse_args()
    artifacts = run_adult_auditor_benchmark(
        arguments.protocol,
        arguments.source_spec,
        cache_dir=arguments.cache_dir,
        output_dir=arguments.output_dir,
        local_files_only=arguments.offline,
        overwrite=arguments.overwrite,
    )
    print(f"Decisión: {artifacts.overall_decision}")
    print(f"Informe: {artifacts.report_path}")
    print(f"Resumen: {artifacts.summary_path}")
    print(f"Registros: {artifacts.results_path}")
    print(f"Checksums: {artifacts.checksum_path}")
    print(
        "Alcance: estudio piloto exploratorio; no es una validación "
        "confirmatoria ni una prueba causal de discriminación."
    )


if __name__ == "__main__":
    main()
