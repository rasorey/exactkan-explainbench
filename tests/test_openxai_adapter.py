from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

import exact_kan.openxai_adapter as adapter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PINNED_SPEC = PROJECT_ROOT / "benchmark/specs/openxai_gaussian_ann.json"
PINNED_SPEC_SHA256 = (
    "47a59d2ecd6be0c359545dc3d34347eac1364141a7761d0656cbe2ff18ee3eda"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_spec(path: Path, specification: dict[str, Any]) -> Path:
    path.write_text(
        json.dumps(specification, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _write_tabular_split(
    path: Path,
    inputs: np.ndarray,
    targets: np.ndarray,
) -> None:
    header = [f"gauss_{index}" for index in range(20)] + ["target"]
    lines = ["\t".join(header)]
    for row, target in zip(inputs, targets):
        fields = [repr(float(value)) for value in row]
        lines.append("\t".join(fields + [str(int(target))]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _source_entry(path: Path, datafile_id: int) -> dict[str, Any]:
    return {
        "datafile_id": datafile_id,
        "filename": path.name,
        "url": (
            "https://dataverse.harvard.edu/api/access/datafile/"
            f"{datafile_id}"
        ),
        "size": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _small_generator_parameters() -> dict[str, Any]:
    return {
        "samples_per_cluster": 6,
        "dimensions": 20,
        "clusters": 2,
        "distance_to_center": 5.0,
        "test_fraction": 0.25,
        "upper_weight": 1.0,
        "lower_weight": -1.0,
        "seed": 567,
        "sparsity": 0.5,
        "covariance": "identity",
    }


def _make_local_fixture(
    tmp_path: Path,
) -> tuple[Path, Path, dict[str, np.ndarray], nn.Sequential]:
    cache = tmp_path / "cache"
    cache.mkdir()
    reconstructed = adapter._reconstruct_gaussian_ground_truth(
        _small_generator_parameters()
    )
    train_indices = reconstructed["train_indices"]
    test_indices = reconstructed["test_indices"]

    train_path = cache / "gaussian-train.tab"
    test_path = cache / "gaussian-test.tab"
    _write_tabular_split(
        train_path,
        reconstructed["data"][train_indices],
        reconstructed["targets"][train_indices],
    )
    _write_tabular_split(
        test_path,
        reconstructed["data"][test_indices],
        reconstructed["targets"][test_indices],
    )

    torch.manual_seed(19)
    source_model = nn.Sequential(
        nn.Linear(20, 100),
        nn.ReLU(),
        nn.Linear(100, 100),
        nn.ReLU(),
        nn.Linear(100, 2),
    ).float().eval()
    checkpoint_path = cache / "ann_gaussian.pt"
    torch.save(
        {
            f"network.{key}": value.detach().clone()
            for key, value in source_model.state_dict().items()
        },
        checkpoint_path,
    )

    specification = {
        "schema_version": "1.0",
        "source": {
            "project": "OpenXAI",
            "repository": "https://github.com/AI4LIFE-GROUP/OpenXAI",
            "revision": "a" * 40,
            "dataset_doi": "10.7910/DVN/HIBCFL",
            "dataset_license": "CC0-1.0",
            "code_license": "MIT",
            "files": {
                "checkpoint": _source_entry(checkpoint_path, 1),
                "train": _source_entry(train_path, 2),
                "test": _source_entry(test_path, 3),
            },
        },
        "model": {
            "widths": [20, 100, 100, 2],
            "state_dict_prefix": "network.",
        },
        "preprocessing": {
            "primary": "train_fitted_minmax",
            "upstream_reproduction": "split_fitted_minmax",
        },
        "ground_truth": {
            "method": "deterministic_generator_reconstruction",
            "parameters": _small_generator_parameters(),
        },
        "pilot": {},
    }
    spec_path = _write_spec(tmp_path / "spec.json", specification)
    return spec_path, cache, reconstructed, source_model


def test_pinned_spec_is_structurally_valid_and_immutable() -> None:
    specification = adapter._read_spec(PINNED_SPEC)

    assert _sha256(PINNED_SPEC) == PINNED_SPEC_SHA256
    assert specification["schema_version"] == "1.0"
    assert set(specification["source"]["files"]) == {
        "checkpoint",
        "train",
        "test",
    }
    assert len(specification["source"]["revision"]) == 40
    for source in specification["source"]["files"].values():
        assert Path(source["filename"]).name == source["filename"]
        assert source["size"] > 0
        assert len(source["sha256"]) == 64
        assert source["url"].startswith(
            "https://dataverse.harvard.edu/api/access/datafile/"
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda spec: spec.update(schema_version="2.0"),
            "unsupported",
        ),
        (
            lambda spec: spec.pop("ground_truth"),
            "lacks",
        ),
        (
            lambda spec: spec["source"]["files"].pop("test"),
            "checkpoint, train, and test",
        ),
        (
            lambda spec: spec["source"]["files"]["checkpoint"].update(
                filename="../ann_gaussian.pt"
            ),
            "basename",
        ),
        (
            lambda spec: spec["source"]["files"]["checkpoint"].update(
                sha256="not-a-digest"
            ),
            "SHA-256",
        ),
        (
            lambda spec: spec["source"]["files"]["checkpoint"].update(
                url="http://example.invalid/model.pt"
            ),
            "Harvard Dataverse",
        ),
    ],
)
def test_spec_validation_rejects_unsafe_or_incomplete_metadata(
    tmp_path: Path,
    mutation: Any,
    message: str,
) -> None:
    specification = json.loads(PINNED_SPEC.read_text(encoding="utf-8"))
    mutation(specification)
    path = _write_spec(tmp_path / "invalid.json", specification)

    with pytest.raises(ValueError, match=message):
        adapter._read_spec(path)


def test_train_fitted_minmax_does_not_clip_held_out_values() -> None:
    inputs = torch.tensor(
        [[2.0, -1.0], [4.0, 3.0], [3.0, 1.0]],
        dtype=torch.float64,
    )
    transform = adapter._fit_minmax(inputs)

    torch.testing.assert_close(
        transform.minimum,
        torch.tensor([2.0, -1.0], dtype=torch.float64),
    )
    torch.testing.assert_close(
        transform.maximum,
        torch.tensor([4.0, 3.0], dtype=torch.float64),
    )
    torch.testing.assert_close(
        transform.transform(inputs),
        torch.tensor(
            [[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]],
            dtype=torch.float64,
        ),
    )
    torch.testing.assert_close(
        transform.transform(
            torch.tensor([[1.0, 5.0]], dtype=torch.float64)
        ),
        torch.tensor([[-0.5, 1.5]], dtype=torch.float64),
    )

    with pytest.raises(ValueError, match="feature width"):
        transform.transform(torch.ones(2, 3, dtype=torch.float64))
    with pytest.raises(ValueError, match="constant feature"):
        adapter._fit_minmax(torch.ones(3, 2, dtype=torch.float64))
    with pytest.raises(ValueError, match="nonempty matrix"):
        adapter._fit_minmax(torch.empty(0, 2, dtype=torch.float64))
    with pytest.raises(ValueError, match="strictly positive ranges"):
        adapter.MinMaxTransform(
            minimum=torch.zeros(2, dtype=torch.float64),
            maximum=torch.tensor([1.0, 0.0], dtype=torch.float64),
        )


def test_gaussian_reconstruction_is_deterministic_and_self_validating() -> None:
    parameters = _small_generator_parameters()
    first = adapter._reconstruct_gaussian_ground_truth(parameters)
    second = adapter._reconstruct_gaussian_ground_truth(parameters)

    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    assert first["data"].shape == (12, 20)
    assert first["masks"].shape == (12, 20)
    assert first["train_indices"].shape == (9,)
    assert first["test_indices"].shape == (3,)
    assert not (
        set(first["train_indices"]) & set(first["test_indices"])
    )
    np.testing.assert_array_equal(
        np.sort(
            np.concatenate(
                [first["train_indices"], first["test_indices"]]
            )
        ),
        np.arange(12),
    )
    np.testing.assert_array_equal(
        first["masked_weights"] == 0.0,
        first["masks"] == 0,
    )

    train_indices = first["train_indices"]
    test_indices = first["test_indices"]
    adapter._validate_reconstruction(
        train_raw=first["data"][train_indices],
        train_targets=first["targets"][train_indices],
        test_raw=first["data"][test_indices],
        test_targets=first["targets"][test_indices],
        reconstructed=first,
    )
    corrupted_test = first["data"][test_indices].copy()
    corrupted_test[0, 0] += 1e-6
    with pytest.raises(ValueError, match="does not reproduce source features"):
        adapter._validate_reconstruction(
            train_raw=first["data"][train_indices],
            train_targets=first["targets"][train_indices],
            test_raw=corrupted_test,
            test_targets=first["targets"][test_indices],
            reconstructed=first,
        )

    invalid = copy.deepcopy(parameters)
    invalid["covariance"] = "diagonal"
    with pytest.raises(ValueError, match="identity"):
        adapter._reconstruct_gaussian_ground_truth(invalid)


def test_binary_margin_is_exact_and_does_not_alias_source_parameters() -> None:
    torch.manual_seed(23)
    logits_mlp = nn.Sequential(
        nn.Linear(4, 7),
        nn.ReLU(),
        nn.Linear(7, 2),
    ).double().eval()
    margin_mlp = adapter._binary_margin_mlp(logits_mlp)
    inputs = torch.randn(11, 4, dtype=torch.float64)

    logits = logits_mlp(inputs)
    torch.testing.assert_close(
        margin_mlp(inputs).squeeze(-1),
        logits[:, 1] - logits[:, 0],
        rtol=1e-14,
        atol=1e-14,
    )
    assert margin_mlp.training is False
    assert margin_mlp[0].weight.data_ptr() != (
        logits_mlp[0].weight.data_ptr()
    )

    original_source_weight = logits_mlp[0].weight.detach().clone()
    with torch.no_grad():
        margin_mlp[0].weight.add_(1.0)
    torch.testing.assert_close(logits_mlp[0].weight, original_source_weight)

    with pytest.raises(ValueError, match="two-logit"):
        adapter._binary_margin_mlp(nn.Sequential(nn.Linear(4, 1)))


def test_local_only_missing_or_corrupt_source_never_uses_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network_calls = 0

    def fail_urlopen(*args: Any, **kwargs: Any) -> None:
        nonlocal network_calls
        network_calls += 1
        raise AssertionError("network access was attempted")

    monkeypatch.setattr(adapter.urllib.request, "urlopen", fail_urlopen)
    payload = b"expected"
    entry = {
        "filename": "asset.bin",
        "url": (
            "https://dataverse.harvard.edu/api/access/datafile/123"
        ),
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    cache = tmp_path / "cache"

    with pytest.raises(FileNotFoundError, match="missing"):
        adapter._materialize_source(
            entry,
            cache,
            local_files_only=True,
        )

    (cache / "asset.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        adapter._materialize_source(
            entry,
            cache,
            local_files_only=True,
        )
    assert network_calls == 0


def test_full_local_load_verifies_assets_and_uses_weights_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec_path, cache, reconstructed, source_model = _make_local_fixture(
        tmp_path
    )
    load_calls: list[dict[str, Any]] = []
    original_load = torch.load

    def checked_load(*args: Any, **kwargs: Any) -> Any:
        load_calls.append(kwargs.copy())
        return original_load(*args, **kwargs)

    def fail_urlopen(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("local-only load attempted network access")

    monkeypatch.setattr(adapter.torch, "load", checked_load)
    monkeypatch.setattr(adapter.urllib.request, "urlopen", fail_urlopen)
    bundle = adapter.load_openxai_gaussian(
        spec_path,
        cache_dir=cache,
        local_files_only=True,
        dtype=torch.float64,
    )

    assert load_calls == [
        {"map_location": "cpu", "weights_only": True}
    ]
    assert bundle.train_raw_inputs.shape == (9, 20)
    assert bundle.test_raw_inputs.shape == (3, 20)
    assert bundle.train_inputs.dtype is torch.float64
    assert bundle.logits_mlp.training is False
    assert bundle.margin_mlp.training is False
    assert bundle.feature_names == tuple(
        f"gauss_{index}" for index in range(20)
    )
    torch.testing.assert_close(
        bundle.train_inputs.amin(dim=0),
        torch.zeros(20, dtype=torch.float64),
    )
    torch.testing.assert_close(
        bundle.train_inputs.amax(dim=0),
        torch.ones(20, dtype=torch.float64),
    )
    torch.testing.assert_close(
        bundle.upstream_scaled_test_inputs.amin(dim=0),
        torch.zeros(20, dtype=torch.float64),
    )
    torch.testing.assert_close(
        bundle.upstream_scaled_test_inputs.amax(dim=0),
        torch.ones(20, dtype=torch.float64),
    )

    expected_train = torch.from_numpy(
        reconstructed["data"][reconstructed["train_indices"]]
    )
    expected_test = torch.from_numpy(
        reconstructed["data"][reconstructed["test_indices"]]
    )
    torch.testing.assert_close(
        bundle.train_raw_inputs,
        expected_train,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        bundle.test_raw_inputs,
        expected_test,
        rtol=0.0,
        atol=0.0,
    )

    logits = bundle.logits_mlp(bundle.test_inputs)
    torch.testing.assert_close(
        bundle.margin_mlp(bundle.test_inputs).squeeze(-1),
        logits[:, 1] - logits[:, 0],
        rtol=1e-13,
        atol=1e-13,
    )
    torch.testing.assert_close(
        bundle.logits_mlp(bundle.test_inputs),
        source_model.double()(bundle.test_inputs),
        rtol=0.0,
        atol=0.0,
    )

    expected_coefficients = torch.from_numpy(
        reconstructed["masked_weights"][
            reconstructed["test_indices"]
        ]
    ) * bundle.primary_transform.ranges
    torch.testing.assert_close(
        bundle.test_ground_truth_coefficients,
        expected_coefficients,
    )
    np.testing.assert_array_equal(
        bundle.test_relevant_features.numpy(),
        reconstructed["masks"][
            reconstructed["test_indices"]
        ].astype(bool),
    )
    assert bundle.provenance["files"]["checkpoint"]["path"] == str(
        cache / "ann_gaussian.pt"
    )
