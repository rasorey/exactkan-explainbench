"""Pinned loader for the public OpenXAI Adult ReLU checkpoint.

The OpenXAI archive contains a preprocessed Adult split and a trained
``13 -> 100 -> 100 -> 2`` ReLU network.  This module keeps the source bytes,
schema and preprocessing choices explicit so that an audit can be reproduced
without executing upstream Python code or unpickling arbitrary objects.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
from torch import Tensor, nn

from .openxai_adapter import (
    MinMaxTransform,
    _binary_margin_mlp,
    _fit_minmax,
    _materialize_source,
    _validate_source_entry,
)


PathLike = Union[str, os.PathLike[str]]

ADULT_FEATURE_NAMES = (
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "sex_Male",
    "workclass_Private",
    "marital-status_Non-Married",
    "occupation_Other",
    "relationship_Non-Husband",
    "race_White",
    "native-country_US",
)


@dataclass(frozen=True)
class OpenXAIAdultBundle:
    """Model, fixed splits and provenance for the OpenXAI Adult benchmark."""

    logits_mlp: nn.Sequential
    margin_mlp: nn.Sequential
    train_raw_inputs: Tensor
    test_raw_inputs: Tensor
    train_inputs: Tensor
    train_targets: Tensor
    test_inputs: Tensor
    test_targets: Tensor
    upstream_scaled_test_inputs: Tensor
    feature_names: tuple[str, ...]
    sensitive_train: dict[str, Tensor]
    sensitive_test: dict[str, Tensor]
    primary_transform: MinMaxTransform
    provenance: dict[str, Any]


def load_openxai_adult(
    spec_path: PathLike,
    *,
    cache_dir: Optional[PathLike] = None,
    local_files_only: bool = False,
    dtype: torch.dtype = torch.float64,
) -> OpenXAIAdultBundle:
    """Load and validate the pinned OpenXAI Adult data and ANN.

    The checkpoint is opened with ``weights_only=True`` and all source files
    must match their pinned byte length and SHA-256.  The primary held-out
    inputs use a transform fitted on the training split.  The independently
    test-fitted transform from the upstream loader is returned only as a
    named reproduction ablation.
    """

    if dtype not in (torch.float32, torch.float64):
        raise TypeError("dtype must be torch.float32 or torch.float64")
    specification = _read_adult_spec(Path(spec_path))
    source = specification["source"]
    files = source["files"]
    resolved_cache = Path(
        cache_dir
        if cache_dir is not None
        else Path.home() / ".cache" / "exact-kan" / "openxai-adult"
    ).expanduser()
    materialized = {
        role: _materialize_source(
            entry,
            resolved_cache,
            local_files_only=local_files_only,
        )
        for role, entry in files.items()
    }

    train_raw, train_targets, train_names = _read_adult_split(
        materialized["train"]
    )
    test_raw, test_targets, test_names = _read_adult_split(
        materialized["test"]
    )
    if train_names != test_names:
        raise ValueError("OpenXAI Adult train and test schemas do not match")
    if train_names != tuple(specification["schema"]["features"]):
        raise ValueError("OpenXAI Adult data do not match the pinned schema")

    train_tensor = torch.from_numpy(train_raw).to(dtype=dtype)
    test_tensor = torch.from_numpy(test_raw).to(dtype=dtype)
    train_labels = torch.from_numpy(train_targets).long()
    test_labels = torch.from_numpy(test_targets).long()
    primary_transform = _fit_minmax(train_tensor)
    upstream_test_transform = _fit_minmax(test_tensor)

    logits_mlp = _load_adult_logits_mlp(
        materialized["checkpoint"],
        specification["model"],
        dtype=dtype,
    )
    margin_mlp = _binary_margin_mlp(logits_mlp)
    sensitive_names = tuple(
        specification["audit"]["protected_attributes"]
    )
    feature_indices = {name: index for index, name in enumerate(train_names)}
    sensitive_train = {
        name: train_tensor[:, feature_indices[name]].long().cpu()
        for name in sensitive_names
    }
    sensitive_test = {
        name: test_tensor[:, feature_indices[name]].long().cpu()
        for name in sensitive_names
    }

    provenance = {
        "project": source["project"],
        "repository": source["repository"],
        "revision": source["revision"],
        "dataset_doi": source["dataset_doi"],
        "dataset_version": source["dataset_version"],
        "dataset_publication_date": source["dataset_publication_date"],
        "dataset_license": source["dataset_license"],
        "upstream_dataset": dict(source["upstream_dataset"]),
        "code_license": source["code_license"],
        "files": {
            role: {
                "path": str(materialized[role]),
                "datafile_id": entry["datafile_id"],
                "size": entry["size"],
                "sha256": entry["sha256"],
            }
            for role, entry in files.items()
        },
        "preprocessing": dict(specification["preprocessing"]),
        "schema_limitations": list(specification["schema"]["limitations"]),
    }
    return OpenXAIAdultBundle(
        logits_mlp=logits_mlp,
        margin_mlp=margin_mlp,
        train_raw_inputs=train_tensor,
        test_raw_inputs=test_tensor,
        train_inputs=primary_transform.transform(train_tensor),
        train_targets=train_labels,
        test_inputs=primary_transform.transform(test_tensor),
        test_targets=test_labels,
        upstream_scaled_test_inputs=upstream_test_transform.transform(test_tensor),
        feature_names=train_names,
        sensitive_train=sensitive_train,
        sensitive_test=sensitive_test,
        primary_transform=primary_transform,
        provenance=provenance,
    )


def _read_adult_spec(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        specification = json.load(handle)
    if specification.get("schema_version") != "1.0":
        raise ValueError("unsupported OpenXAI Adult specification version")
    for section in ("source", "model", "schema", "preprocessing", "audit"):
        if section not in specification:
            raise ValueError(f"OpenXAI Adult specification lacks {section!r}")
    files = specification["source"].get("files", {})
    if set(files) != {"checkpoint", "train", "test"}:
        raise ValueError(
            "OpenXAI Adult specification must define checkpoint, train, and test"
        )
    for entry in files.values():
        _validate_source_entry(entry)
    if tuple(specification["schema"].get("features", ())) != ADULT_FEATURE_NAMES:
        raise ValueError("unexpected OpenXAI Adult feature schema")
    protected = tuple(
        specification["audit"].get("protected_attributes", ())
    )
    if not protected or any(name not in ADULT_FEATURE_NAMES for name in protected):
        raise ValueError("invalid OpenXAI Adult protected attributes")
    return specification


def _read_adult_split(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        try:
            header = next(reader)
        except StopIteration as error:
            raise ValueError(f"empty OpenXAI Adult split: {path}") from error
        if tuple(header[:-1]) != ADULT_FEATURE_NAMES or header[-1] != "income":
            raise ValueError(f"unexpected OpenXAI Adult schema: {header}")
        rows = [row for row in reader]

    expected_width = len(ADULT_FEATURE_NAMES) + 1
    if not rows or any(len(row) != expected_width for row in rows):
        raise ValueError(f"invalid rows in OpenXAI Adult split: {path}")
    matrix = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"non-finite values in OpenXAI Adult split: {path}")
    labels = matrix[:, -1]
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError(f"non-binary labels in OpenXAI Adult split: {path}")
    feature_indices = {name: index for index, name in enumerate(ADULT_FEATURE_NAMES)}
    for name in (
        "sex_Male",
        "workclass_Private",
        "marital-status_Non-Married",
        "occupation_Other",
        "relationship_Non-Husband",
        "race_White",
        "native-country_US",
    ):
        if not np.isin(matrix[:, feature_indices[name]], (0.0, 1.0)).all():
            raise ValueError(f"non-binary values in OpenXAI Adult feature {name}")
    return matrix[:, :-1], labels.astype(np.int64), ADULT_FEATURE_NAMES


def _load_adult_logits_mlp(
    checkpoint_path: Path,
    model_spec: dict[str, Any],
    *,
    dtype: torch.dtype,
) -> nn.Sequential:
    widths = tuple(int(width) for width in model_spec["widths"])
    if widths != (13, 100, 100, 2):
        raise ValueError("unsupported OpenXAI Adult ANN architecture")
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise TypeError("OpenXAI Adult checkpoint must contain a state dictionary")

    modules: list[nn.Module] = []
    for index, (input_width, output_width) in enumerate(
        zip(widths, widths[1:])
    ):
        if index:
            modules.append(nn.ReLU())
        modules.append(nn.Linear(input_width, output_width))
    model = nn.Sequential(*modules)
    prefix = str(model_spec["state_dict_prefix"])
    normalized = {
        key[len(prefix) :]: value
        for key, value in checkpoint.items()
        if isinstance(key, str) and key.startswith(prefix)
    }
    expected_state = model.state_dict()
    expected_source = {f"{prefix}{key}" for key in expected_state}
    if set(checkpoint) != expected_source or set(normalized) != set(expected_state):
        raise ValueError(
            "OpenXAI Adult checkpoint keys do not match the pinned architecture"
        )
    if str(model_spec.get("checkpoint_dtype", "float32")) != "float32":
        raise ValueError("unsupported OpenXAI Adult checkpoint dtype")
    for key, value in normalized.items():
        if (
            not isinstance(value, Tensor)
            or value.dtype != torch.float32
            or value.shape != expected_state[key].shape
            or not torch.isfinite(value).all()
        ):
            raise ValueError(
                "OpenXAI Adult checkpoint tensors do not match the pinned schema"
            )
    if sum(value.numel() for value in normalized.values()) != 11_702:
        raise ValueError("unexpected OpenXAI Adult checkpoint parameter count")
    model.load_state_dict(normalized, strict=True)
    return model.to(dtype=dtype).eval()


__all__ = [
    "ADULT_FEATURE_NAMES",
    "OpenXAIAdultBundle",
    "load_openxai_adult",
]
