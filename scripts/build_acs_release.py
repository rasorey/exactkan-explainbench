#!/usr/bin/env python3
"""Build or validate the aggregate public ACSIncome result package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exact_kan.acs_release import (
    build_public_invalidation_release,
    build_public_release,
    validate_public_invalidation_release,
    validate_public_release,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Genera CSV, Parquet, figuras y HTML públicos desde los agregados "
            "privados del estudio ACSIncome. No abre microdatos ni checkpoints."
        )
    )
    parser.add_argument("--private-run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Valida un paquete público existente indicado por --output.",
    )
    parser.add_argument(
        "--invalidation",
        action="store_true",
        help=(
            "Construye o valida el paquete cerrado PROTOCOL_INVALIDATED, "
            "sin requerir resultados de evaluación."
        ),
    )
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    if arguments.validate_only:
        validator = (
            validate_public_invalidation_release
            if arguments.invalidation
            else validate_public_release
        )
        validator(arguments.output)
        payload = {
            "status": "PUBLIC_RELEASE_VALID",
            "output_dir": str(arguments.output.resolve()),
        }
    else:
        if arguments.private_run is None:
            raise SystemExit("--private-run es obligatorio salvo con --validate-only")
        builder = (
            build_public_invalidation_release
            if arguments.invalidation
            else build_public_release
        )
        result = builder(arguments.private_run, arguments.output)
        payload = {
            "status": "PUBLIC_RELEASE_BUILT",
            "output_dir": str(result.output_dir),
            "artifact_count": result.artifact_count,
            "release_artifacts_complete": result.release_artifacts_complete,
            "pending_artifacts": list(result.pending_artifacts),
            "public_sha256s": str(result.public_sha256s),
        }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
