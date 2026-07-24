"""Build a provenance-rich explanation dataset from a public T5 checkpoint."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
from torch import Tensor

from .conversion import mlp_to_kan
from .path_explain import explain_two_layer_relu_paths_exact
from .t5_adapter import (
    capture_encoder_dense_activations,
    extract_dense_relu_dense,
    load_t5_efficient_tiny,
)
from .verification import compare_models


SOURCE_SNAPSHOT_PATHS = (
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "benchmark/CITATION.cff",
    "benchmark/LICENSE",
    "benchmark/corpora/calibration_v1.jsonl",
    "benchmark/specs/google_t5_efficient_tiny_encoder_ffn0.json",
    "benchmark/zenodo_metadata.legacy.template.json",
    "benchmark/zenodo_metadata.template.json",
    "docs/DATASET_SPEC.md",
    "examples/round_trip_demo.py",
    "scripts/build_zenodo_dataset.py",
    "scripts/package_zenodo_dataset.py",
    "src/exact_kan/__init__.py",
    "src/exact_kan/conversion.py",
    "src/exact_kan/dataset_builder.py",
    "src/exact_kan/explain.py",
    "src/exact_kan/layers.py",
    "src/exact_kan/path_explain.py",
    "src/exact_kan/t5_adapter.py",
    "src/exact_kan/verification.py",
    "tests/test_conversion.py",
    "tests/test_dataset_builder.py",
    "tests/test_explain.py",
    "tests/test_path_explain.py",
    "tests/test_t5_adapter.py",
)

FUNDING_ACKNOWLEDGEMENT = (
    "Proyecto PID2023-148214OB-C21 financiado por "
    "MICIU/AEI/10.13039/501100011033 y por FEDER, UE."
)
FUNDING_PROJECT_URL = (
    "https://portalinvestigacion.upct.es/proyectos/921368/detalle"
)


@dataclass(frozen=True)
class DatasetBuildResult:
    """Summary of one completed local dataset build."""

    output_dir: Path
    sample_count: int
    selected_output_indices: tuple[int, ...]
    source_mlp_max_abs_error: float
    kan_float64_max_abs_error: float
    kan_float64_vjp_max_abs_error: float
    path_completeness_max_abs_error: float


def build_t5_explainbench(
    spec_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    project_root: Optional[Union[str, Path]] = None,
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
    token: Optional[Union[str, bool]] = None,
) -> DatasetBuildResult:
    """Build a Zenodo-ready *candidate* without redistributing model weights.

    The target directory must not already exist. Files are first created in a
    sibling temporary directory and moved into place only after checksums and
    consistency reports have been generated.
    """

    spec_path = Path(spec_path).resolve()
    target = Path(output_dir).resolve()
    if target.exists():
        raise FileExistsError(f"output directory already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    if project_root is None:
        root = spec_path.parents[2]
    else:
        root = Path(project_root).resolve()
    spec = _read_json(spec_path)
    _validate_spec(spec)
    corpus_path = Path(spec["calibration"]["corpus"])
    if not corpus_path.is_absolute():
        root_candidate = root / corpus_path
        snapshot_candidate = spec_path.parent.parent / corpus_path
        corpus_path = (
            root_candidate
            if root_candidate.is_file()
            else snapshot_candidate
        )
    corpus = _read_corpus(corpus_path)

    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{target.name}-building-", dir=target.parent
        )
    )
    try:
        result = _build_into(
            staging=staging,
            root=root,
            spec_path=spec_path,
            corpus_path=corpus_path,
            spec=spec,
            corpus=corpus,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
            token=token,
        )
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return DatasetBuildResult(
        output_dir=target,
        sample_count=result.sample_count,
        selected_output_indices=result.selected_output_indices,
        source_mlp_max_abs_error=result.source_mlp_max_abs_error,
        kan_float64_max_abs_error=result.kan_float64_max_abs_error,
        kan_float64_vjp_max_abs_error=(
            result.kan_float64_vjp_max_abs_error
        ),
        path_completeness_max_abs_error=(
            result.path_completeness_max_abs_error
        ),
    )


def verify_dataset_checksums(
    dataset_dir: Union[str, Path],
) -> dict[str, bool]:
    """Verify listed hashes and reject unlisted or unsafe files."""

    root = Path(dataset_dir)
    checksum_path = root / "SHA256SUMS"
    results: dict[str, bool] = {}
    declared: set[str] = set()
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", maxsplit=1)
        relative_path = Path(relative)
        if (
            relative_path.is_absolute()
            or ".." in relative_path.parts
            or relative in declared
        ):
            results[f"invalid:{relative}"] = False
            continue
        declared.add(relative)
        path = root / relative_path
        results[relative] = (
            path.is_file()
            and not path.is_symlink()
            and _sha256_file(path) == digest
        )

    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    }
    for relative in sorted(actual - declared):
        results[f"unlisted:{relative}"] = False
    return results


def _build_into(
    *,
    staging: Path,
    root: Path,
    spec_path: Path,
    corpus_path: Path,
    spec: dict[str, Any],
    corpus: list[dict[str, str]],
    local_files_only: bool,
    cache_dir: Optional[str],
    token: Optional[Union[str, bool]],
) -> DatasetBuildResult:
    source = spec["source"]
    adapter_spec = spec["adapter"]
    calibration_spec = spec["calibration"]
    explanation_spec = spec["explanation"]

    checkpoint = load_t5_efficient_tiny(
        repo_id=source["repo_id"],
        revision=source["revision"],
        token=token,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        device="cpu",
    )
    extraction = extract_dense_relu_dense(
        checkpoint.model,
        stack=adapter_spec["stack"],
        block_index=adapter_spec["block_index"],
    )
    captured = capture_encoder_dense_activations(
        checkpoint.model,
        checkpoint.tokenizer,
        [record["text"] for record in corpus],
        block_index=adapter_spec["block_index"],
        max_length=calibration_spec["max_length"],
    )

    mask = captured.attention_mask.to(torch.bool)
    if not calibration_spec["include_special_tokens"]:
        special_ids = tuple(
            int(item)
            for item in getattr(
                checkpoint.tokenizer, "all_special_ids", ()
            )
        )
        if special_ids:
            special = torch.tensor(
                special_ids,
                device=captured.input_ids.device,
                dtype=captured.input_ids.dtype,
            )
            mask = mask & ~torch.isin(captured.input_ids, special)
    dense_inputs = captured.dense_inputs[mask].detach().cpu()
    source_outputs = captured.dense_outputs[mask].detach().cpu()
    if dense_inputs.shape[0] == 0:
        raise RuntimeError("token filtering removed every captured sample")
    sample_index = _make_sample_index(
        corpus=corpus,
        input_ids=captured.input_ids.detach().cpu(),
        mask=mask.detach().cpu(),
        tokenizer=checkpoint.tokenizer,
    )

    expected_widths = (
        adapter_spec["input_width"],
        adapter_spec["hidden_width"],
        adapter_spec["output_width"],
    )
    if extraction.kan.widths != expected_widths:
        raise RuntimeError(
            f"extracted widths {extraction.kan.widths} do not match "
            f"the spec {expected_widths}"
        )
    if len(sample_index) != dense_inputs.shape[0]:
        raise RuntimeError("sample metadata and activation counts differ")

    with torch.no_grad():
        extracted_outputs = extraction.mlp(dense_inputs)
    source_mlp_max_abs_error = (
        source_outputs - extracted_outputs
    ).abs().max().item()

    mlp64 = copy.deepcopy(extraction.mlp).to(dtype=torch.float64)
    kan64 = mlp_to_kan(mlp64).eval()
    inputs64 = dense_inputs.to(dtype=torch.float64)
    verification_count = min(len(inputs64), 16)
    equivalence = compare_models(
        mlp64, kan64, inputs64[:verification_count]
    )

    target_count = min(
        explanation_spec["target_count"], expected_widths[-1]
    )
    mean_abs_output = source_outputs.abs().mean(dim=0)
    selected_outputs = tuple(
        int(index)
        for index in torch.topk(
            mean_abs_output, k=target_count, sorted=True
        ).indices.tolist()
    )
    baseline = inputs64.mean(dim=0)
    explanation = explain_two_layer_relu_paths_exact(
        kan64,
        inputs64,
        selected_outputs,
        baseline=baseline,
    )

    data_dir = staging / "data"
    input_dir = staging / "inputs"
    license_dir = staging / "licenses"
    script_dir = staging / "scripts"
    software_dir = staging / "software"
    data_dir.mkdir()
    input_dir.mkdir()
    license_dir.mkdir()
    script_dir.mkdir()
    software_dir.mkdir()
    snapshot_spec = copy.deepcopy(spec)
    snapshot_spec["calibration"]["corpus"] = "inputs/calibration.jsonl"
    _write_json(input_dir / "benchmark_spec.json", snapshot_spec)
    shutil.copy2(corpus_path, input_dir / "calibration.jsonl")
    metadata_template = root / "benchmark/zenodo_metadata.template.json"
    if not metadata_template.is_file():
        metadata_template = root / "inputs/zenodo_metadata.template.json"
    shutil.copy2(
        metadata_template,
        input_dir / "zenodo_metadata.template.json",
    )
    legacy_metadata_template = (
        root / "benchmark/zenodo_metadata.legacy.template.json"
    )
    if legacy_metadata_template.is_file():
        shutil.copy2(
            legacy_metadata_template,
            input_dir / "zenodo_metadata.legacy.template.json",
        )
    shutil.copy2(root / "benchmark/LICENSE", staging / "LICENSE")
    shutil.copy2(
        root / "benchmark/CITATION.cff", staging / "CITATION.cff"
    )
    _copy_software_snapshot(
        source_root=root,
        destination=software_dir,
    )
    _write_npz(
        data_dir / "samples.npz",
        inputs=dense_inputs.numpy(),
        source_outputs=source_outputs.numpy(),
        extracted_mlp_outputs=extracted_outputs.numpy(),
    )
    _write_jsonl(data_dir / "sample_index.jsonl", sample_index)
    _write_npz(
        data_dir / "explanations.npz",
        output_indices=np.asarray(selected_outputs, dtype=np.int64),
        baseline=explanation.baseline.cpu().numpy(),
        output_values=explanation.output_values.cpu().numpy(),
        baseline_output_values=(
            explanation.baseline_output_values.cpu().numpy()
        ),
        local_coefficients=(
            explanation.local_coefficients.cpu().numpy()
        ),
        centered_local_contributions=(
            explanation.centered_local_contributions.cpu().numpy()
        ),
        local_residuals=explanation.local_residuals.cpu().numpy(),
        path_average_coefficients=(
            explanation.path_average_coefficients.cpu().numpy()
        ),
        integrated_gradients=(
            explanation.integrated_gradients.cpu().numpy()
        ),
        crossed_hidden_units=(
            explanation.crossed_hidden_units.cpu().numpy()
        ),
        boundary_hidden_units=(
            explanation.boundary_hidden_units.cpu().numpy()
        ),
    )
    _write_json(
        data_dir / "explanation_summary.json",
        _explanation_summary(explanation),
    )

    equivalence_payload = {
        "claim": (
            "The extracted float32 Linear-ReLU-Linear block and its "
            "piecewise-linear KAN encode the same real-valued function."
        ),
        "source_module_vs_extracted_mlp": {
            "sample_count": len(inputs64),
            "output_max_abs_error_float32": source_mlp_max_abs_error,
        },
        "extracted_mlp_vs_kan": {
            "sample_count": verification_count,
            "dtype": "float64",
            **asdict(equivalence),
        },
        "path_explanation": {
            "method": "analytic_straight_line_integrated_gradients",
            "dtype": "float64",
            "baseline": "channel_mean",
            "max_local_reconstruction_error": (
                explanation.max_local_reconstruction_error
            ),
            "max_path_completeness_error": (
                explanation.max_path_completeness_error
            ),
        },
        "limitations": [
            "Numerical tests are diagnostics, not the algebraic proof.",
            "The VJP check uses one deterministic probe, not the full Jacobian.",
            "Float32 KAN evaluation can differ in the last bits because sums are reordered.",
            "At ReLU boundaries a unique derivative need not exist.",
        ],
    }
    _write_json(data_dir / "equivalence_report.json", equivalence_payload)

    source_files = _source_file_manifest(
        repo_id=source["repo_id"],
        revision=checkpoint.resolved_revision,
        filenames=source["files"],
        token=token,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    source_manifest = {
        **source,
        "resolved_revision": checkpoint.resolved_revision,
        "module_path": adapter_spec["module_path"],
        "source_files": source_files,
        "redistributed_in_dataset": False,
        "retrieval_date_utc": datetime.now(timezone.utc).date().isoformat(),
    }
    _write_json(staging / "source_manifest.json", source_manifest)
    _write_json(
        staging / "provenance.json",
        _provenance(
            root=root,
            spec_path=spec_path,
            corpus_path=corpus_path,
            spec=spec,
        ),
    )
    _write_json(
        software_dir / "SOURCE_SNAPSHOT.json",
        {
            "git_commit": _git_output(root, ["rev-parse", "HEAD"]),
            "git_tag": _git_output(
                root,
                ["describe", "--tags", "--exact-match", "HEAD"],
            ),
            "license": "CC0-1.0",
            "snapshot_paths": list(SOURCE_SNAPSHOT_PATHS),
        },
    )
    _write_json(staging / "environment.json", _environment())
    _write_json(staging / "schema.json", _schema())

    metadata = _read_json(metadata_template)
    metadata["_generated_sample_count"] = len(inputs64)
    metadata["_source_revision"] = checkpoint.resolved_revision
    _write_json(staging / "metadata.json", metadata)
    _write_json(
        staging / "zenodo_payload.json",
        {
            key: value
            for key, value in metadata.items()
            if not key.startswith("_")
        },
    )
    (license_dir / "UPSTREAM.md").write_text(
        _upstream_notice(source_manifest), encoding="utf-8"
    )
    (license_dir / "DATA_LICENSE.md").write_text(
        _data_license_notice(), encoding="utf-8"
    )
    (script_dir / "reproduce.py").write_text(
        _reproduction_script(), encoding="utf-8"
    )
    (staging / "README.md").write_text(
        _dataset_readme(
            sample_count=len(inputs64),
            selected_outputs=selected_outputs,
            equivalence_payload=equivalence_payload,
            publication_ready=bool(metadata.get("_publication_ready")),
            doi=metadata.get("_doi"),
        ),
        encoding="utf-8",
    )
    _write_checksums(staging)

    checks = verify_dataset_checksums(staging)
    if not checks or not all(checks.values()):
        failed = [path for path, ok in checks.items() if not ok]
        raise RuntimeError(f"dataset checksum verification failed: {failed}")

    return DatasetBuildResult(
        output_dir=staging,
        sample_count=len(inputs64),
        selected_output_indices=selected_outputs,
        source_mlp_max_abs_error=source_mlp_max_abs_error,
        kan_float64_max_abs_error=equivalence.output_max_abs_error,
        kan_float64_vjp_max_abs_error=(
            equivalence.input_vjp_max_abs_error
        ),
        path_completeness_max_abs_error=(
            explanation.max_path_completeness_error
        ),
    )


def _validate_spec(spec: dict[str, Any]) -> None:
    for section in (
        "source",
        "adapter",
        "calibration",
        "explanation",
        "redistribution",
    ):
        if section not in spec:
            raise ValueError(f"spec is missing section {section!r}")
    redistribution = spec["redistribution"]
    if redistribution.get("include_source_checkpoint") is not False:
        raise ValueError("this builder refuses to redistribute checkpoints")
    if redistribution.get("include_equivalent_kan_parameters") is not False:
        raise ValueError(
            "this builder refuses to redistribute equivalent KAN parameters"
        )
    if spec["source"].get("license") != "Apache-2.0":
        raise ValueError("the initial adapter expects an Apache-2.0 source")
    if spec["adapter"].get("expected_feed_forward_proj") != "relu":
        raise ValueError("the initial adapter requires a ReLU projection")
    if spec["explanation"].get("baseline") != "channel_mean":
        raise ValueError("only the channel_mean baseline is implemented")
    if spec["explanation"].get("target_selection") != (
        "largest_mean_absolute_output"
    ):
        raise ValueError("unsupported target-selection method")
    if int(spec["explanation"].get("target_count", 0)) <= 0:
        raise ValueError("target_count must be positive")


def _read_corpus(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    ids: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            required = {"id", "domain", "text"}
            if not required <= record.keys():
                raise ValueError(
                    f"corpus line {line_number} lacks required fields"
                )
            if record["id"] in ids:
                raise ValueError(f"duplicate corpus id {record['id']!r}")
            if not record["text"].strip():
                raise ValueError(
                    f"empty text at corpus line {line_number}"
                )
            ids.add(record["id"])
            records.append(
                {
                    "id": str(record["id"]),
                    "domain": str(record["domain"]),
                    "text": str(record["text"]),
                }
            )
    if not records:
        raise ValueError("calibration corpus is empty")
    return records


def _make_sample_index(
    *,
    corpus: list[dict[str, str]],
    input_ids: Tensor,
    mask: Tensor,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    index: list[dict[str, Any]] = []
    for sample_number, (row, position) in enumerate(
        torch.nonzero(mask, as_tuple=False).tolist()
    ):
        token_id = int(input_ids[row, position].item())
        convert = getattr(tokenizer, "convert_ids_to_tokens", None)
        token_text = (
            str(convert(token_id))
            if callable(convert)
            else str(token_id)
        )
        index.append(
            {
                "sample_index": sample_number,
                "text_id": corpus[row]["id"],
                "domain": corpus[row]["domain"],
                "token_position": int(position),
                "token_id": token_id,
                "token_text": token_text,
            }
        )
    return index


def _explanation_summary(explanation: Any) -> dict[str, Any]:
    local_abs = explanation.local_coefficients.abs().mean(dim=0)
    ig_abs = explanation.integrated_gradients.abs().mean(dim=0)
    local_signed = explanation.local_coefficients.mean(dim=0)
    ig_signed = explanation.integrated_gradients.mean(dim=0)
    targets: list[dict[str, Any]] = []
    for offset, output_index in enumerate(explanation.output_indices):
        local_order = torch.argsort(
            local_abs[offset], descending=True, stable=True
        )[:20]
        ig_order = torch.argsort(
            ig_abs[offset], descending=True, stable=True
        )[:20]
        targets.append(
            {
                "output_index": output_index,
                "top_local_sensitivity_channels": [
                    {
                        "input_index": int(index),
                        "mean_coefficient": float(
                            local_signed[offset, index]
                        ),
                        "mean_abs_coefficient": float(
                            local_abs[offset, index]
                        ),
                    }
                    for index in local_order.tolist()
                ],
                "top_integrated_gradient_channels": [
                    {
                        "input_index": int(index),
                        "mean_attribution": float(
                            ig_signed[offset, index]
                        ),
                        "mean_abs_attribution": float(
                            ig_abs[offset, index]
                        ),
                    }
                    for index in ig_order.tolist()
                ],
            }
        )
    return {
        "sample_count": int(explanation.inputs.shape[0]),
        "feature_semantics": "transformer_hidden_channels",
        "baseline": "channel_mean",
        "targets": targets,
        "mean_crossed_hidden_units": float(
            explanation.crossed_hidden_units.double().mean()
        ),
        "samples_on_exact_hidden_boundary": int(
            (explanation.boundary_hidden_units > 0).sum()
        ),
        "interpretation_warning": (
            "These are faithful functional attributions in hidden-channel "
            "space, not causal or uniquely semantic explanations."
        ),
    }


def _source_file_manifest(
    *,
    repo_id: str,
    revision: str,
    filenames: list[str],
    token: Optional[Union[str, bool]],
    cache_dir: Optional[str],
    local_files_only: bool,
) -> list[dict[str, Any]]:
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as error:
        raise ImportError(
            "source manifests require huggingface_hub"
        ) from error

    if local_files_only:
        siblings: dict[str, Any] = {}
    else:
        info = HfApi().model_info(
            repo_id,
            revision=revision,
            token=token,
            files_metadata=True,
        )
        siblings = {item.rfilename: item for item in info.siblings}
    records: list[dict[str, Any]] = []
    for filename in filenames:
        sibling = siblings.get(filename)
        if sibling is None and not local_files_only:
            raise RuntimeError(
                f"source file {filename!r} is absent at pinned revision"
            )
        local_path = Path(
            hf_hub_download(
                repo_id,
                filename,
                revision=revision,
                token=token,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        )
        lfs = getattr(sibling, "lfs", None)
        records.append(
            {
                "filename": filename,
                "size_bytes": local_path.stat().st_size,
                "sha256": _sha256_file(local_path),
                "git_blob_id": getattr(sibling, "blob_id", None),
                "lfs_sha256": (
                    getattr(lfs, "sha256", None)
                    if lfs is not None
                    else None
                ),
            }
        )
    return records


def _provenance(
    *,
    root: Path,
    spec_path: Path,
    corpus_path: Path,
    spec: dict[str, Any],
) -> dict[str, Any]:
    commit = _git_output(root, ["rev-parse", "HEAD"])
    tag = _git_output(
        root,
        ["describe", "--tags", "--exact-match", "HEAD"],
    )
    dirty = _git_output(root, ["status", "--porcelain"])
    pipeline_paths = list(
        dict.fromkeys(
            [
                spec_path,
                corpus_path,
                *(root / relative for relative in SOURCE_SNAPSHOT_PATHS),
            ]
        )
    )
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_schema_version": spec["schema_version"],
        "code_git_commit": commit,
        "code_git_tag": tag,
        "code_worktree_dirty": bool(dirty),
        "pipeline_files": [
            {
                "path": _path_label(path, root),
                "sha256": _sha256_file(path),
            }
            for path in pipeline_paths
        ],
        "random_seed": 0,
        "device": "cpu",
        "capture_dtype": "float32",
        "verification_and_explanation_dtype": "float64",
    }


def _environment() -> dict[str, Any]:
    packages: dict[str, str] = {}
    for package in (
        "numpy",
        "torch",
        "transformers",
        "huggingface-hub",
        "sentencepiece",
    ):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "not-installed"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
    }


def _schema() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "sample_axis": (
            "One non-padding, non-special token in corpus and tokenizer order."
        ),
        "samples.npz": {
            "inputs": ["sample", "input_hidden_channel"],
            "source_outputs": ["sample", "output_hidden_channel"],
            "extracted_mlp_outputs": [
                "sample",
                "output_hidden_channel",
            ],
        },
        "explanations.npz": {
            "output_indices": ["selected_output"],
            "baseline": ["input_hidden_channel"],
            "output_values": ["sample", "selected_output"],
            "baseline_output_values": ["sample", "selected_output"],
            "local_coefficients": [
                "sample",
                "selected_output",
                "input_hidden_channel",
            ],
            "centered_local_contributions": [
                "sample",
                "selected_output",
                "input_hidden_channel",
            ],
            "local_residuals": ["sample", "selected_output"],
            "path_average_coefficients": [
                "sample",
                "selected_output",
                "input_hidden_channel",
            ],
            "integrated_gradients": [
                "sample",
                "selected_output",
                "input_hidden_channel",
            ],
            "crossed_hidden_units": ["sample"],
            "boundary_hidden_units": ["sample"],
        },
    }


def _upstream_notice(source_manifest: dict[str, Any]) -> str:
    return f"""# Upstream source notice

The dataset was computed from `{source_manifest['repo_id']}` at immutable
revision `{source_manifest['resolved_revision']}`.

- Model page: {source_manifest['model_url']}
- Pinned revision: {source_manifest['revision_url']}
- Upstream license: {source_manifest['license']}
- Upstream paper: {source_manifest['paper']}

The source checkpoint and functionally equivalent KAN parameters are not
included in this dataset. Reproduction downloads the checkpoint from the
original provider. The upstream license and model card remain authoritative.
"""


def _data_license_notice() -> str:
    return """# Dataset license

The original content of this dataset release is dedicated under Creative
Commons Zero v1.0 Universal (CC0-1.0). This includes the authored calibration
corpus, measured activation and explanation arrays, metadata, documentation,
and reproduction scripts to the extent Rafael Asorey Cacheda holds applicable
copyright or database rights.

CC0 does not relicense third-party material. The upstream checkpoint is not
included; its provenance and Apache-2.0 terms are documented separately in
`UPSTREAM.md`.
"""


def _reproduction_script() -> str:
    return '''#!/usr/bin/env python3
"""Rebuild this snapshot using the bundled ExactKAN source."""

import argparse
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent.parent
SOFTWARE_ROOT = HERE / "software"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SOFTWARE_ROOT / "src"))

from exact_kan.dataset_builder import build_t5_explainbench


parser = argparse.ArgumentParser()
parser.add_argument(
    "--output",
    type=Path,
    default=HERE.parent / f"{HERE.name}-reproduced",
)
parser.add_argument(
    "--local-files-only",
    action="store_true",
    help="Require all upstream checkpoint files to exist in the local cache.",
)
args = parser.parse_args()

build_t5_explainbench(
    HERE / "inputs/benchmark_spec.json",
    args.output,
    project_root=SOFTWARE_ROOT,
    local_files_only=args.local_files_only,
)
'''


def _dataset_readme(
    *,
    sample_count: int,
    selected_outputs: tuple[int, ...],
    equivalence_payload: dict[str, Any],
    publication_ready: bool,
    doi: Optional[str],
) -> str:
    exact = equivalence_payload["extracted_mlp_vs_kan"]
    path = equivalence_payload["path_explanation"]
    release_status = (
        "publication release" if publication_ready else "publication candidate"
    )
    persistent_identifier = (
        f"Version DOI: `https://doi.org/{doi}`."
        if doi
        else "A version DOI has not yet been assigned."
    )
    readiness_note = (
        "`metadata.json` declares `_publication_ready: true`: this snapshot "
        "was built for the immutable tagged release after Zenodo Sandbox "
        "validation and DOI reservation."
        if publication_ready
        else "`metadata.json` declares `_publication_ready: false` until the "
        "snapshot is built from a clean immutable commit and version tag, "
        "validated in Zenodo Sandbox, and assigned its version DOI."
    )
    return f"""# ExactKAN ExplainBench v0.1.0 — {release_status}

This snapshot contains {sample_count} token-level activation records from the
first encoder feed-forward block of the version-pinned public
`google/t5-efficient-tiny` checkpoint. The extracted
`Linear-ReLU-Linear` function was converted algebraically into a
piecewise-linear KAN; no fitting or retraining was used.

Selected output channels: {list(selected_outputs)}.

{persistent_identifier}

## Verification

- float64 MLP→KAN maximum absolute output error:
  `{exact['output_max_abs_error']:.6g}`
- float64 input-VJP maximum absolute error:
  `{exact['input_vjp_max_abs_error']:.6g}`
- exact path-attribution completeness error:
  `{path['max_path_completeness_error']:.6g}`

The numerical checks support the conversion but are not the algebraic proof.
The VJP check uses one fixed probe. Floating-point evaluation can differ in
the final bits because KAN evaluation changes summation order.

## Explanation semantics

`local_coefficients` is the exact local Jacobian row away from ReLU boundaries.
`integrated_gradients` is evaluated analytically along the straight path from
the channel-mean baseline; it uses every hidden-unit crossing and therefore
satisfies completeness without numerical quadrature.

Input features are Transformer hidden channels, not human-named variables.
These explanations are faithful to the function and selected path, but are not
causal, unique, or automatically semantic.

## Creator and license

Creator: Rafael Asorey Cacheda
(`https://orcid.org/0000-0003-0722-4181`,
`rafael.asorey@upct.es`).

Affiliations:

1. Universidad Politécnica de Cartagena member of European University of
   Technology EUT+, Departamento de Tecnologías de la Información y las
   Comunicaciones, Escuela Técnica Superior de Ingeniería de
   Telecomunicación. Campus Muralla del Mar, C/ Doctor Fleming, s/n, 30202
   Cartagena, España.
2. People Oriented Smart Technologies Laboratory (POSTLab), European
   University of Technology, European Union.

The original contents of this release are dedicated under CC0-1.0. The
upstream checkpoint is not included and remains governed by Apache-2.0.

## Funding

{FUNDING_ACKNOWLEDGEMENT}

Project record: `{FUNDING_PROJECT_URL}`.

## Redistribution and reproduction

No upstream checkpoint and no equivalent KAN parameter file is included.
`source_manifest.json` pins all source files by SHA-256. Re-run the repository
builder to download the checkpoint from Hugging Face and regenerate this
snapshot. The exact source snapshot used by the builder is bundled under
`software/` and licensed under CC0-1.0.

{readiness_note}
"""


def _write_npz(path: Path, **arrays: np.ndarray) -> None:
    np.savez_compressed(path, **arrays)


def _copy_software_snapshot(
    *,
    source_root: Path,
    destination: Path,
) -> None:
    for relative in SOURCE_SNAPSHOT_PATHS:
        source = source_root / relative
        if not source.is_file():
            raise FileNotFoundError(
                f"source snapshot file does not exist: {source}"
            )
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for value in values:
            stream.write(
                json.dumps(value, sort_keys=True, ensure_ascii=False)
                + "\n"
            )


def _write_checksums(root: Path) -> None:
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    )
    lines = [
        f"{_sha256_file(path)}  {path.relative_to(root).as_posix()}"
        for path in files
    ]
    (root / "SHA256SUMS").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_output(root: Path, args: list[str]) -> Optional[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None
    value = completed.stdout.strip()
    return value or None


def _path_label(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


__all__ = [
    "DatasetBuildResult",
    "build_t5_explainbench",
    "verify_dataset_checksums",
]
