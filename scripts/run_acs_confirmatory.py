#!/usr/bin/env python3
"""Run the phase-locked ACSIncome confirmation workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from exact_kan.acs_confirmatory import (
    GuardedACSArrayProvider,
    SyntheticSmokeProvider,
    create_unlock_token,
    derive_synthetic_smoke_protocol,
    record_pre_evaluation_invalidation,
    run_evaluate_phase,
    run_train_phase,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Entrena, desbloquea y evalúa el protocolo ACSIncome sin mezclar fases."
        )
    )
    parser.add_argument(
        "phase",
        choices=(
            "train",
            "preunlock-manifest",
            "evaluate",
            "invalidate",
            "synthetic-smoke",
        ),
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("benchmark/protocols/acs_income_confirmatory_v1.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--private-partitions", type=Path)
    parser.add_argument(
        "--ingestion-manifest",
        "--source-manifest",
        dest="ingestion_manifest",
        type=Path,
        help=(
            "Manifiesto canónico de ingestión; --source-manifest se conserva "
            "como alias compatible."
        ),
    )
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--category-dictionary", type=Path)
    parser.add_argument("--environment-manifest", type=Path)
    parser.add_argument("--dependency-lock", type=Path)
    parser.add_argument(
        "--initial-seal-evidence",
        type=Path,
        help="Evidencia JSON verificada del primer depósito público en Zenodo.",
    )
    parser.add_argument(
        "--initial-seal-api-snapshot",
        type=Path,
        help="Respuesta JSON archivada de Zenodo para el primer sello.",
    )
    parser.add_argument(
        "--preunlock-record-id",
        type=int,
        help="ID del registro Zenodo público que contiene el manifiesto pre-unlock.",
    )
    parser.add_argument(
        "--preunlock-evidence-dir",
        type=Path,
        help=(
            "Directorio nuevo donde archivar la respuesta y evidencia verificadas "
            "de Zenodo; por defecto OUTPUT/preunlock_evidence."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=8_192)
    parser.add_argument(
        "--invalidation-stage",
        choices=(
            "protocol_verification",
            "initial_seal_verification",
            "source_prerequisites",
            "training",
            "preunlock_manifest",
            "preunlock_verification",
            "unlock_integrity",
        ),
    )
    parser.add_argument(
        "--invalidation-code",
        choices=(
            "PROTOCOL_INTEGRITY_FAILURE",
            "INITIAL_PUBLIC_SEAL_DENIED",
            "SOURCE_PREREQUISITE_FAILURE",
            "CHECKPOINT_INCOMPLETE",
            "PREUNLOCK_MANIFEST_FAILURE",
            "PUBLIC_PREUNLOCK_SEAL_DENIED",
            "UNLOCK_INTEGRITY_FAILURE",
        ),
    )
    parser.add_argument("--failed-seed", type=int, action="append", default=[])
    return parser


def _guarded_provider(arguments: argparse.Namespace) -> GuardedACSArrayProvider:
    canonical_ledger = arguments.output / "access_log.ndjson"
    ledger = canonical_ledger if arguments.ledger is None else arguments.ledger
    if ledger.resolve() != canonical_ledger.resolve():
        raise SystemExit(
            "--ledger debe ser OUTPUT/access_log.ndjson para conservar una sola cadena"
        )
    required = {
        "--seal": arguments.seal,
        "--private-partitions": arguments.private_partitions,
        "--ingestion-manifest": arguments.ingestion_manifest,
        "--category-dictionary": arguments.category_dictionary,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise SystemExit("Faltan argumentos para ACS real: " + ", ".join(missing))
    return GuardedACSArrayProvider(
        arguments.protocol,
        arguments.seal,
        arguments.private_partitions,
        arguments.ingestion_manifest,
        arguments.output / "checkpoint_manifest.json",
        ledger,
        arguments.category_dictionary,
    )


def _write_smoke_protocol(base: Path, destination: Path) -> Path:
    payload = json.loads(base.read_text(encoding="utf-8"))
    smoke = derive_synthetic_smoke_protocol(payload)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(smoke, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def main() -> None:
    arguments = _parser().parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    result: Any
    if arguments.phase == "invalidate":
        if arguments.invalidation_stage is None or arguments.invalidation_code is None:
            raise SystemExit(
                "invalidate requiere --invalidation-stage y --invalidation-code"
            )
        artifact = record_pre_evaluation_invalidation(
            arguments.protocol,
            arguments.output,
            stage=arguments.invalidation_stage,
            reason_code=arguments.invalidation_code,
            failed_training_seeds=arguments.failed_seed,
        )
        result = {
            "mode": "pre-evaluation-invalidation",
            "decision": "PROTOCOL_INVALIDATED",
            "artifact": str(artifact),
        }
    elif arguments.phase == "synthetic-smoke":
        smoke_protocol = _write_smoke_protocol(
            arguments.protocol,
            arguments.output / "synthetic_smoke_protocol.json",
        )
        provider = SyntheticSmokeProvider()
        training = run_train_phase(
            smoke_protocol,
            arguments.output,
            provider,
            synthetic_smoke=True,
        )
        token = create_unlock_token(
            smoke_protocol,
            arguments.output,
            synthetic_smoke=True,
        )
        evaluation = run_evaluate_phase(
            smoke_protocol,
            arguments.output,
            provider,
            synthetic_smoke=True,
            batch_size=arguments.batch_size,
        )
        result = {
            "mode": "synthetic-smoke",
            "network_access": False,
            "training": training.__dict__,
            "release_token": str(token),
            "evaluation": evaluation.__dict__,
            "provider_calls": provider.calls,
        }
    else:
        provider = _guarded_provider(arguments)
        if arguments.phase == "train":
            runtime_required = {
                "--environment-manifest": arguments.environment_manifest,
                "--dependency-lock": arguments.dependency_lock,
                "--initial-seal-evidence": arguments.initial_seal_evidence,
                "--initial-seal-api-snapshot": (
                    arguments.initial_seal_api_snapshot
                ),
            }
            runtime_missing = [
                name for name, value in runtime_required.items() if value is None
            ]
            if runtime_missing:
                raise SystemExit(
                    "Faltan artefactos sellados de ejecución: "
                    + ", ".join(runtime_missing)
                )
            result = run_train_phase(
                arguments.protocol,
                arguments.output,
                provider,
                seal_manifest_path=arguments.seal,
                environment_manifest_path=arguments.environment_manifest,
                dependency_lock_path=arguments.dependency_lock,
                initial_seal_evidence_path=arguments.initial_seal_evidence,
                initial_seal_api_snapshot_path=(
                    arguments.initial_seal_api_snapshot
                ),
            ).__dict__
        elif arguments.phase == "preunlock-manifest":
            manifest = provider.create_preunlock_manifest(arguments.output)
            result = {
                "mode": "preunlock-manifest",
                "manifest": str(manifest),
                "next_action": (
                    "Publicar este archivo en un registro Zenodo público CC0 "
                    "antes de ejecutar evaluate."
                ),
            }
        else:
            if arguments.preunlock_record_id is None:
                raise SystemExit(
                    "--preunlock-record-id es obligatorio para evaluate confirmatorio"
                )
            evidence_dir = (
                arguments.preunlock_evidence_dir
                if arguments.preunlock_evidence_dir is not None
                else arguments.output / "preunlock_evidence"
            )
            canonical_evidence_dir = arguments.output / "preunlock_evidence"
            if evidence_dir.resolve() != canonical_evidence_dir.resolve():
                raise SystemExit(
                    "--preunlock-evidence-dir debe ser "
                    "OUTPUT/preunlock_evidence para fijar la procedencia pública"
                )
            try:
                public_proof = provider.verify_published_preunlock_seal(
                    arguments.output,
                    zenodo_record_id=arguments.preunlock_record_id,
                    evidence_directory=evidence_dir,
                )
            except Exception:
                if not (arguments.output / "protocol_invalidation.json").exists():
                    record_pre_evaluation_invalidation(
                        arguments.protocol,
                        arguments.output,
                        stage="preunlock_verification",
                        reason_code="PUBLIC_PREUNLOCK_SEAL_DENIED",
                    )
                raise
            try:
                token = create_unlock_token(
                    arguments.protocol,
                    arguments.output,
                    seal_manifest_path=arguments.seal,
                    preunlock_seal=public_proof,
                    ingestion_manifest_path=arguments.ingestion_manifest,
                )
            except Exception:
                if not (arguments.output / "protocol_invalidation.json").exists():
                    record_pre_evaluation_invalidation(
                        arguments.protocol,
                        arguments.output,
                        stage="unlock_integrity",
                        reason_code="UNLOCK_INTEGRITY_FAILURE",
                    )
                raise
            evaluation = run_evaluate_phase(
                arguments.protocol,
                arguments.output,
                provider,
                seal_manifest_path=arguments.seal,
                preunlock_seal=public_proof,
                batch_size=arguments.batch_size,
            )
            result = {
                "mode": "confirmatory-evaluate-after-public-seal",
                "release_token": str(token),
                "preunlock_evidence_directory": str(evidence_dir),
                "evaluation": evaluation.__dict__,
            }
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
