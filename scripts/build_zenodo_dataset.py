#!/usr/bin/env python3
"""Build a local ExactKAN ExplainBench candidate directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exact_kan.dataset_builder import (
    build_t5_explainbench,
    verify_dataset_checksums,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--spec",
        type=Path,
        default=Path(
            "benchmark/specs/"
            "google_t5_efficient_tiny_encoder_ffn0.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/exactkan-explainbench-v0.1.0"
        ),
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require all Hugging Face source files to exist in cache.",
    )
    args = parser.parse_args()

    result = build_t5_explainbench(
        args.spec,
        args.output,
        local_files_only=args.local_files_only,
    )
    checks = verify_dataset_checksums(result.output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(result.output_dir),
                "sample_count": result.sample_count,
                "selected_output_indices": (
                    result.selected_output_indices
                ),
                "source_mlp_max_abs_error": (
                    result.source_mlp_max_abs_error
                ),
                "kan_float64_max_abs_error": (
                    result.kan_float64_max_abs_error
                ),
                "kan_float64_vjp_max_abs_error": (
                    result.kan_float64_vjp_max_abs_error
                ),
                "path_completeness_max_abs_error": (
                    result.path_completeness_max_abs_error
                ),
                "checksums_verified": all(checks.values()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
