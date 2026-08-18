"""Reproducible adapters for pinned public OpenXAI assets."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
from torch import Tensor, nn


PathLike = Union[str, os.PathLike[str]]


@dataclass(frozen=True)
class MinMaxTransform:
    """A train-fitted feature-wise min--max transformation."""

    minimum: Tensor
    maximum: Tensor

    def __post_init__(self) -> None:
        if (
            self.minimum.ndim != 1
            or self.maximum.shape != self.minimum.shape
            or not self.minimum.is_floating_point()
            or self.maximum.dtype != self.minimum.dtype
            or self.maximum.device != self.minimum.device
            or not torch.isfinite(self.minimum).all()
            or not torch.isfinite(self.maximum).all()
            or torch.any(self.maximum <= self.minimum)
        ):
            raise ValueError(
                "minimum and maximum must be finite floating vectors "
                "with strictly positive ranges"
            )

    @property
    def ranges(self) -> Tensor:
        return self.maximum - self.minimum

    def transform(self, inputs: Tensor) -> Tensor:
        """Apply the fixed transform without clipping held-out values."""

        if inputs.shape[-1] != self.minimum.shape[0]:
            raise ValueError("inputs do not match min--max feature width")
        return (inputs - self.minimum) / self.ranges


@dataclass(frozen=True)
class OpenXAIGaussianBundle:
    """Pinned ANN, splits, preprocessing, and local ground truth."""

    logits_mlp: nn.Sequential
    margin_mlp: nn.Sequential
    train_raw_inputs: Tensor
    test_raw_inputs: Tensor
    train_inputs: Tensor
    train_targets: Tensor
    test_inputs: Tensor
    test_targets: Tensor
    upstream_scaled_test_inputs: Tensor
    train_ground_truth_coefficients: Tensor
    test_ground_truth_coefficients: Tensor
    train_relevant_features: Tensor
    test_relevant_features: Tensor
    train_cluster_indices: Tensor
    test_cluster_indices: Tensor
    feature_names: tuple[str, ...]
    primary_transform: MinMaxTransform
    provenance: dict[str, Any]


def load_openxai_gaussian(
    spec_path: PathLike,
    *,
    cache_dir: Optional[PathLike] = None,
    local_files_only: bool = False,
    dtype: torch.dtype = torch.float64,
) -> OpenXAIGaussianBundle:
    """Load and independently validate the pinned OpenXAI Gaussian pilot.

    Checkpoints are deserialized with ``weights_only=True``. Every downloaded
    byte stream is checked against the size and SHA-256 declared in the spec.
    The returned primary test split uses a train-fitted min--max transform.
    ``upstream_scaled_test_inputs`` preserves the pinned OpenXAI loader's
    split-fitted behavior as an explicit reproduction ablation.
    """

    if dtype not in (torch.float32, torch.float64):
        raise TypeError("dtype must be torch.float32 or torch.float64")
    specification = _read_spec(Path(spec_path))
    source = specification["source"]
    files = source["files"]
    resolved_cache = Path(
        cache_dir
        if cache_dir is not None
        else Path.home() / ".cache" / "exact-kan" / "openxai"
    ).expanduser()

    materialized = {
        role: _materialize_source(
            entry,
            resolved_cache,
            local_files_only=local_files_only,
        )
        for role, entry in files.items()
    }
    train_raw, train_targets, feature_names = _read_tabular_split(
        materialized["train"]
    )
    test_raw, test_targets, test_feature_names = _read_tabular_split(
        materialized["test"]
    )
    if feature_names != test_feature_names:
        raise ValueError("OpenXAI train and test features do not match")

    generator = _reconstruct_gaussian_ground_truth(
        specification["ground_truth"]["parameters"]
    )
    _validate_reconstruction(
        train_raw=train_raw,
        train_targets=train_targets,
        test_raw=test_raw,
        test_targets=test_targets,
        reconstructed=generator,
    )

    train_tensor = torch.from_numpy(train_raw).to(dtype=dtype)
    test_tensor = torch.from_numpy(test_raw).to(dtype=dtype)
    train_targets_tensor = torch.from_numpy(train_targets).long()
    test_targets_tensor = torch.from_numpy(test_targets).long()
    primary_transform = _fit_minmax(train_tensor)
    test_transform = _fit_minmax(test_tensor)
    train_inputs = primary_transform.transform(train_tensor)
    test_inputs = primary_transform.transform(test_tensor)
    upstream_test_inputs = test_transform.transform(test_tensor)

    logits_mlp = _load_logits_mlp(
        materialized["checkpoint"],
        specification["model"],
        dtype=dtype,
    )
    margin_mlp = _binary_margin_mlp(logits_mlp)

    train_indices = generator["train_indices"]
    test_indices = generator["test_indices"]
    raw_coefficients = generator["masked_weights"]
    relevant = generator["masks"].astype(bool)
    scale = primary_transform.ranges.detach().cpu().numpy()
    train_coefficients = torch.from_numpy(
        raw_coefficients[train_indices] * scale
    ).to(dtype=dtype)
    test_coefficients = torch.from_numpy(
        raw_coefficients[test_indices] * scale
    ).to(dtype=dtype)

    provenance = {
        "project": source["project"],
        "repository": source["repository"],
        "revision": source["revision"],
        "dataset_doi": source["dataset_doi"],
        "dataset_version": source.get("dataset_version"),
        "dataset_publication_date": source.get(
            "dataset_publication_date"
        ),
        "dataset_license": source["dataset_license"],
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
        "preprocessing": specification["preprocessing"],
        "ground_truth": specification["ground_truth"],
    }
    return OpenXAIGaussianBundle(
        logits_mlp=logits_mlp,
        margin_mlp=margin_mlp,
        train_raw_inputs=train_tensor,
        test_raw_inputs=test_tensor,
        train_inputs=train_inputs,
        train_targets=train_targets_tensor,
        test_inputs=test_inputs,
        test_targets=test_targets_tensor,
        upstream_scaled_test_inputs=upstream_test_inputs,
        train_ground_truth_coefficients=train_coefficients,
        test_ground_truth_coefficients=test_coefficients,
        train_relevant_features=torch.from_numpy(
            relevant[train_indices]
        ),
        test_relevant_features=torch.from_numpy(
            relevant[test_indices]
        ),
        train_cluster_indices=torch.from_numpy(
            generator["cluster_indices"][train_indices]
        ).long(),
        test_cluster_indices=torch.from_numpy(
            generator["cluster_indices"][test_indices]
        ).long(),
        feature_names=feature_names,
        primary_transform=primary_transform,
        provenance=provenance,
    )


def _read_spec(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        specification = json.load(handle)
    if specification.get("schema_version") != "1.0":
        raise ValueError("unsupported OpenXAI specification version")
    for section in (
        "source",
        "model",
        "preprocessing",
        "ground_truth",
        "pilot",
    ):
        if section not in specification:
            raise ValueError(f"OpenXAI specification lacks {section!r}")
    files = specification["source"].get("files", {})
    if set(files) != {"checkpoint", "train", "test"}:
        raise ValueError(
            "OpenXAI specification must define checkpoint, train, and test"
        )
    for entry in files.values():
        _validate_source_entry(entry)
    return specification


def _validate_source_entry(entry: dict[str, Any]) -> None:
    required = {"datafile_id", "filename", "url", "size", "sha256"}
    if not required <= entry.keys():
        raise ValueError("OpenXAI source entry is incomplete")
    filename = str(entry["filename"])
    if Path(filename).name != filename:
        raise ValueError("OpenXAI source filename must be a basename")
    if int(entry["size"]) <= 0:
        raise ValueError("OpenXAI source size must be positive")
    digest = str(entry["sha256"])
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError("OpenXAI source SHA-256 is invalid")
    if not str(entry["url"]).startswith(
        "https://dataverse.harvard.edu/api/access/datafile/"
    ):
        raise ValueError("OpenXAI source URL must use Harvard Dataverse")


def _materialize_source(
    entry: dict[str, Any],
    cache_dir: Path,
    *,
    local_files_only: bool,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / str(entry["filename"])
    if destination.is_file():
        _verify_source_file(destination, entry)
        return destination
    if local_files_only:
        raise FileNotFoundError(
            f"required cached OpenXAI file is missing: {destination}"
        )

    request = urllib.request.Request(
        str(entry["url"]),
        headers={"User-Agent": "exact-kan-prototype/0.2"},
    )
    temporary_name: Optional[str] = None
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with tempfile.NamedTemporaryFile(
                dir=cache_dir,
                prefix=f".{destination.name}.",
                suffix=".download",
                delete=False,
            ) as temporary:
                temporary_name = temporary.name
                expected_size = int(entry["size"])
                observed_size = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    observed_size += len(chunk)
                    if observed_size > expected_size:
                        raise ValueError(
                            f"download exceeded the pinned size for "
                            f"{destination.name}"
                        )
                    temporary.write(chunk)
        temporary_path = Path(temporary_name)
        _verify_source_file(temporary_path, entry)
        os.replace(temporary_path, destination)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    return destination


def _verify_source_file(path: Path, entry: dict[str, Any]) -> None:
    observed_size = path.stat().st_size
    if observed_size != int(entry["size"]):
        raise ValueError(
            f"size mismatch for {path.name}: "
            f"{observed_size} != {entry['size']}"
        )
    observed_hash = _sha256_file(path)
    if observed_hash != entry["sha256"]:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: "
            f"{observed_hash} != {entry['sha256']}"
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_tabular_split(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        try:
            header = next(reader)
        except StopIteration as error:
            raise ValueError(f"empty OpenXAI split: {path}") from error
        expected_features = tuple(f"gauss_{index}" for index in range(20))
        if tuple(header[:-1]) != expected_features or header[-1] != "target":
            raise ValueError(f"unexpected OpenXAI Gaussian schema: {header}")
        rows = [row for row in reader]

    if not rows or any(len(row) != 21 for row in rows):
        raise ValueError(f"invalid rows in OpenXAI split: {path}")
    matrix = np.asarray(rows, dtype=np.float64)
    inputs = matrix[:, :-1]
    labels = matrix[:, -1]
    if not np.isfinite(matrix).all():
        raise ValueError(f"non-finite values in OpenXAI split: {path}")
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError(f"non-binary labels in OpenXAI split: {path}")
    return inputs, labels.astype(np.int64), expected_features


def _fit_minmax(inputs: Tensor) -> MinMaxTransform:
    if inputs.ndim != 2 or inputs.shape[0] == 0:
        raise ValueError("min--max inputs must be a nonempty matrix")
    minimum = inputs.amin(dim=0)
    maximum = inputs.amax(dim=0)
    if torch.any(maximum <= minimum):
        raise ValueError("min--max transform found a constant feature")
    return MinMaxTransform(minimum=minimum, maximum=maximum)


def _load_logits_mlp(
    checkpoint_path: Path,
    model_spec: dict[str, Any],
    *,
    dtype: torch.dtype,
) -> nn.Sequential:
    widths = tuple(int(width) for width in model_spec["widths"])
    if widths != (20, 100, 100, 2):
        raise ValueError("unsupported OpenXAI Gaussian ANN architecture")
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise TypeError("OpenXAI checkpoint must contain a state dictionary")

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
    expected = set(model.state_dict())
    expected_source = {f"{prefix}{key}" for key in expected}
    if set(checkpoint) != expected_source:
        raise ValueError(
            "OpenXAI checkpoint contains unexpected or missing source keys"
        )
    if set(normalized) != expected:
        raise ValueError(
            "OpenXAI checkpoint keys do not match the pinned architecture"
        )
    expected_state = model.state_dict()
    checkpoint_dtype = str(model_spec.get("checkpoint_dtype", "float32"))
    if checkpoint_dtype != "float32":
        raise ValueError("unsupported OpenXAI checkpoint dtype")
    for key, value in normalized.items():
        if (
            not isinstance(value, Tensor)
            or value.dtype != torch.float32
            or value.shape != expected_state[key].shape
            or not torch.isfinite(value).all()
        ):
            raise ValueError(
                "OpenXAI checkpoint tensors do not match the pinned schema"
            )
    parameter_count = sum(value.numel() for value in normalized.values())
    if parameter_count != 12_402:
        raise ValueError("unexpected OpenXAI checkpoint parameter count")
    model.load_state_dict(normalized, strict=True)
    return model.to(dtype=dtype).eval()


def _binary_margin_mlp(logits_mlp: nn.Sequential) -> nn.Sequential:
    modules = list(logits_mlp.children())
    output = modules[-1]
    if not isinstance(output, nn.Linear) or output.out_features != 2:
        raise ValueError("binary margin requires a two-logit output layer")
    margin_output = nn.Linear(
        output.in_features,
        1,
        bias=output.bias is not None,
        device=output.weight.device,
        dtype=output.weight.dtype,
    )
    with torch.no_grad():
        margin_output.weight.copy_(
            output.weight[1:2] - output.weight[0:1]
        )
        if margin_output.bias is not None:
            if output.bias is None:
                raise AssertionError("validated above")
            margin_output.bias.copy_(output.bias[1:2] - output.bias[0:1])
    return nn.Sequential(
        *(copy.deepcopy(module) for module in modules[:-1]),
        margin_output,
    ).eval()


def _reconstruct_gaussian_ground_truth(
    parameters: dict[str, Any],
) -> dict[str, np.ndarray]:
    sample_count = int(parameters["samples_per_cluster"])
    dimensions = int(parameters["dimensions"])
    cluster_count = int(parameters["clusters"])
    distance = float(parameters["distance_to_center"])
    test_fraction = float(parameters["test_fraction"])
    sparsity = float(parameters["sparsity"])
    seed = int(parameters["seed"])
    if (
        sample_count <= 0
        or dimensions <= 0
        or cluster_count <= 0
        or cluster_count > dimensions
        or not 0 < test_fraction < 1
        or not 0 <= sparsity <= 1
    ):
        raise ValueError("invalid OpenXAI Gaussian generator parameters")
    if parameters.get("covariance") != "identity":
        raise ValueError("only identity Gaussian covariance is supported")

    generator = np.random.RandomState(seed)
    weights = generator.uniform(
        float(parameters["upper_weight"]),
        float(parameters["lower_weight"]),
        dimensions,
    )
    data_blocks: list[np.ndarray] = []
    mask_blocks: list[np.ndarray] = []
    coefficient_blocks: list[np.ndarray] = []
    probability_blocks: list[np.ndarray] = []
    cluster_blocks: list[np.ndarray] = []

    for cluster_index in range(cluster_count):
        center = np.zeros(dimensions)
        center[cluster_index] = distance
        mask = np.asarray(
            [
                generator.binomial(n=1, p=sparsity)
                for _ in range(dimensions)
            ]
        )
        data = generator.multivariate_normal(
            center, np.eye(dimensions), sample_count
        )
        coefficients = mask * weights
        logits = data @ coefficients
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        data_blocks.append(data)
        mask_blocks.append(
            np.repeat(mask.reshape(1, -1), sample_count, axis=0)
        )
        coefficient_blocks.append(
            np.repeat(
                coefficients.reshape(1, -1),
                sample_count,
                axis=0,
            )
        )
        probability_blocks.append(probabilities)
        cluster_blocks.append(
            np.full(sample_count, cluster_index, dtype=np.int64)
        )

    data = np.concatenate(data_blocks)
    masks = np.concatenate(mask_blocks)
    masked_weights = np.concatenate(coefficient_blocks)
    probabilities = np.concatenate(probability_blocks)
    cluster_indices = np.concatenate(cluster_blocks)
    thresholds = np.linspace(0.0, 1.0, 1000)
    differences = np.asarray(
        [
            abs(0.5 - float((probabilities > threshold).mean()))
            for threshold in thresholds
        ]
    )
    threshold = thresholds[int(np.argmin(differences))]
    targets = (probabilities > threshold).astype(np.int64)

    total = sample_count * cluster_count
    test_count = int(total * test_fraction)
    all_indices = set(np.arange(total))
    test_set = set(
        generator.choice(total, test_count, replace=False).tolist()
    )
    train_indices = np.asarray(
        sorted(all_indices - test_set), dtype=np.int64
    )
    test_indices = np.asarray(sorted(test_set), dtype=np.int64)
    return {
        "data": data,
        "targets": targets,
        "masks": masks,
        "masked_weights": masked_weights,
        "cluster_indices": cluster_indices,
        "train_indices": train_indices,
        "test_indices": test_indices,
        "threshold": np.asarray(threshold),
    }


def _validate_reconstruction(
    *,
    train_raw: np.ndarray,
    train_targets: np.ndarray,
    test_raw: np.ndarray,
    test_targets: np.ndarray,
    reconstructed: dict[str, np.ndarray],
) -> None:
    train_indices = reconstructed["train_indices"]
    test_indices = reconstructed["test_indices"]
    expected_train = reconstructed["data"][train_indices]
    expected_test = reconstructed["data"][test_indices]
    if train_raw.shape != expected_train.shape:
        raise ValueError("reconstructed OpenXAI train shape does not match")
    if test_raw.shape != expected_test.shape:
        raise ValueError("reconstructed OpenXAI test shape does not match")
    tolerance = 1e-12
    if (
        np.max(np.abs(train_raw - expected_train)) > tolerance
        or np.max(np.abs(test_raw - expected_test)) > tolerance
    ):
        raise ValueError(
            "OpenXAI Gaussian generator does not reproduce source features"
        )
    expected_targets = reconstructed["targets"]
    if not np.array_equal(
        train_targets, expected_targets[train_indices]
    ) or not np.array_equal(
        test_targets, expected_targets[test_indices]
    ):
        raise ValueError(
            "OpenXAI Gaussian generator does not reproduce source labels"
        )


__all__ = [
    "MinMaxTransform",
    "OpenXAIGaussianBundle",
    "load_openxai_gaussian",
]
