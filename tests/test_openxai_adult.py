from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import torch
from torch import Tensor, nn

import exact_kan.openxai_adapter as source_adapter
import exact_kan.openxai_adult as adult


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PINNED_SPEC = PROJECT_ROOT / "benchmark/specs/openxai_adult_ann.json"
PINNED_SPEC_SHA256 = (
    "28ae67d298b84359aaf039e9ec9d1efd2217dfb82a485fc34a0923a1606032de"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> Path:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return path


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


def _write_adult_split(
    path: Path,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    feature_names: tuple[str, ...] = adult.ADULT_FEATURE_NAMES,
) -> None:
    lines = ["\t".join((*feature_names, "income"))]
    for row, target in zip(inputs, targets):
        fields = [format(float(value), ".17g") for value in row]
        lines.append("\t".join((*fields, str(int(target)))))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fixture_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_inputs = np.asarray(
        [
            [20, 100, 8, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0],
            [40, 200, 12, 1000, 100, 30, 1, 1, 1, 1, 1, 1, 1],
            [30, 150, 10, 500, 50, 20, 0, 1, 0, 1, 0, 1, 0],
            [35, 180, 14, 750, 25, 40, 1, 0, 1, 0, 1, 0, 1],
        ],
        dtype=np.float64,
    )
    test_inputs = np.asarray(
        [
            [10, 50, 6, -100, -10, 5, 0, 0, 0, 0, 0, 0, 0],
            [50, 250, 16, 2000, 150, 50, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=np.float64,
    )
    return (
        train_inputs,
        np.asarray([0, 1, 0, 1], dtype=np.int64),
        test_inputs,
        np.asarray([0, 1], dtype=np.int64),
    )


def _make_local_fixture(
    tmp_path: Path,
    *,
    checkpoint_mutator: Callable[[dict[str, Tensor]], Any] | None = None,
) -> tuple[
    Path,
    Path,
    nn.Sequential,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    cache = tmp_path / "cache"
    cache.mkdir()
    train_inputs, train_targets, test_inputs, test_targets = _fixture_arrays()
    train_path = cache / "adult-train.tab"
    test_path = cache / "adult-test.tab"
    _write_adult_split(train_path, train_inputs, train_targets)
    _write_adult_split(test_path, test_inputs, test_targets)

    torch.manual_seed(417)
    source_model = nn.Sequential(
        nn.Linear(13, 100),
        nn.ReLU(),
        nn.Linear(100, 100),
        nn.ReLU(),
        nn.Linear(100, 2),
    ).float().eval()
    state = {
        f"network.{key}": value.detach().clone()
        for key, value in source_model.state_dict().items()
    }
    payload: Any = state
    if checkpoint_mutator is not None:
        replacement = checkpoint_mutator(state)
        if replacement is not None:
            payload = replacement
    checkpoint_path = cache / "ann_adult.pt"
    torch.save(payload, checkpoint_path)

    specification = json.loads(PINNED_SPEC.read_text(encoding="utf-8"))
    specification["source"]["files"] = {
        "checkpoint": _source_entry(checkpoint_path, 8550958),
        "train": _source_entry(train_path, 8550940),
        "test": _source_entry(test_path, 8550933),
    }
    spec_path = _write_json(tmp_path / "adult-spec.json", specification)
    return (
        spec_path,
        cache,
        source_model,
        (train_inputs, train_targets, test_inputs, test_targets),
    )


def _refresh_source_entry(spec_path: Path, role: str, path: Path) -> None:
    specification = json.loads(spec_path.read_text(encoding="utf-8"))
    previous = specification["source"]["files"][role]
    specification["source"]["files"][role] = _source_entry(
        path,
        int(previous["datafile_id"]),
    )
    _write_json(spec_path, specification)


def test_pinned_spec_is_structurally_valid_and_immutable() -> None:
    specification = adult._read_adult_spec(PINNED_SPEC)

    assert _sha256(PINNED_SPEC) == PINNED_SPEC_SHA256
    assert specification["schema_version"] == "1.0"
    assert specification["source"]["revision"] == (
        "a18288620464250856b55234266a6d1dabb64656"
    )
    assert specification["source"]["dataset_doi"] == "10.7910/DVN/HIBCFL"
    assert specification["source"]["dataset_version"] == "3.0"
    assert specification["source"]["dataset_license"] == "CC0-1.0"
    assert specification["source"]["upstream_dataset"] == {
        "name": "UCI Adult",
        "doi": "10.24432/C5XW20",
        "url": "https://archive.ics.uci.edu/dataset/2/adult",
        "license": "CC-BY-4.0",
    }
    assert tuple(specification["schema"]["features"]) == (
        adult.ADULT_FEATURE_NAMES
    )
    assert specification["model"] == {
        "kind": "binary_relu_mlp",
        "widths": [13, 100, 100, 2],
        "state_dict_prefix": "network.",
        "checkpoint_dtype": "float32",
        "converted_target": "binary_logit_margin",
        "margin_definition": "z_1 - z_0",
        "softmax_policy": "keep_outside_converted_network",
    }
    assert specification["audit"]["protected_attributes"] == [
        "sex_Male",
        "race_White",
    ]

    expected_files = {
        "checkpoint": (
            8550958,
            "ann_adult.pt",
            50231,
            "f54ddf9a3f6c6d3ddfd9c729f611bac4e985ab8c5d326b1ca83e5da296ed0f0d",
        ),
        "train": (
            8550940,
            "adult-train.tab",
            1294463,
            "75eb535c162a4ea39fb327843837bc4d21bf35c57dd7aad01fa12b1666fecad7",
        ),
        "test": (
            8550933,
            "adult-test.tab",
            323905,
            "538730662ec4ca2402491f95ca7ec3309bea4b1cfbb702f9c640e4e90dc8192e",
        ),
    }
    for role, (datafile_id, filename, size, digest) in expected_files.items():
        entry = specification["source"]["files"][role]
        assert (
            entry["datafile_id"],
            entry["filename"],
            entry["size"],
            entry["sha256"],
        ) == (datafile_id, filename, size, digest)
        assert entry["url"] == (
            "https://dataverse.harvard.edu/api/access/datafile/"
            f"{datafile_id}"
        )


def test_full_local_load_is_safe_train_fitted_and_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec_path, cache, source_model, arrays = _make_local_fixture(tmp_path)
    train_raw, train_targets, test_raw, test_targets = arrays
    load_calls: list[dict[str, Any]] = []
    original_load = torch.load

    def checked_load(*args: Any, **kwargs: Any) -> Any:
        load_calls.append(kwargs.copy())
        return original_load(*args, **kwargs)

    def fail_urlopen(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("local-only load attempted network access")

    monkeypatch.setattr(adult.torch, "load", checked_load)
    monkeypatch.setattr(source_adapter.urllib.request, "urlopen", fail_urlopen)
    bundle = adult.load_openxai_adult(
        spec_path,
        cache_dir=cache,
        local_files_only=True,
        dtype=torch.float64,
    )

    assert load_calls == [{"map_location": "cpu", "weights_only": True}]
    assert bundle.feature_names == adult.ADULT_FEATURE_NAMES
    assert bundle.logits_mlp.training is False
    assert bundle.margin_mlp.training is False
    assert bundle.train_inputs.dtype is torch.float64
    torch.testing.assert_close(
        bundle.train_raw_inputs,
        torch.from_numpy(train_raw),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        bundle.test_raw_inputs,
        torch.from_numpy(test_raw),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        bundle.train_targets,
        torch.from_numpy(train_targets),
    )
    torch.testing.assert_close(
        bundle.test_targets,
        torch.from_numpy(test_targets),
    )

    train_tensor = torch.from_numpy(train_raw)
    test_tensor = torch.from_numpy(test_raw)
    expected_test = (
        test_tensor - train_tensor.amin(dim=0)
    ) / (train_tensor.amax(dim=0) - train_tensor.amin(dim=0))
    torch.testing.assert_close(bundle.test_inputs, expected_test)
    torch.testing.assert_close(
        bundle.train_inputs.amin(dim=0),
        torch.zeros(13, dtype=torch.float64),
    )
    torch.testing.assert_close(
        bundle.train_inputs.amax(dim=0),
        torch.ones(13, dtype=torch.float64),
    )
    assert bool(torch.any(bundle.test_inputs < 0.0))
    assert bool(torch.any(bundle.test_inputs > 1.0))
    torch.testing.assert_close(
        bundle.upstream_scaled_test_inputs.amin(dim=0),
        torch.zeros(13, dtype=torch.float64),
    )
    torch.testing.assert_close(
        bundle.upstream_scaled_test_inputs.amax(dim=0),
        torch.ones(13, dtype=torch.float64),
    )
    assert not torch.equal(
        bundle.test_inputs,
        bundle.upstream_scaled_test_inputs,
    )

    sex_index = adult.ADULT_FEATURE_NAMES.index("sex_Male")
    race_index = adult.ADULT_FEATURE_NAMES.index("race_White")
    assert set(bundle.sensitive_train) == {"sex_Male", "race_White"}
    assert set(bundle.sensitive_test) == {"sex_Male", "race_White"}
    torch.testing.assert_close(
        bundle.sensitive_train["sex_Male"],
        torch.from_numpy(train_raw[:, sex_index]).long(),
    )
    torch.testing.assert_close(
        bundle.sensitive_train["race_White"],
        torch.from_numpy(train_raw[:, race_index]).long(),
    )
    torch.testing.assert_close(
        bundle.sensitive_test["sex_Male"],
        torch.from_numpy(test_raw[:, sex_index]).long(),
    )
    torch.testing.assert_close(
        bundle.sensitive_test["race_White"],
        torch.from_numpy(test_raw[:, race_index]).long(),
    )

    expected_logits = source_model.double()(bundle.test_inputs)
    observed_logits = bundle.logits_mlp(bundle.test_inputs)
    torch.testing.assert_close(
        observed_logits,
        expected_logits,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        bundle.margin_mlp(bundle.test_inputs).squeeze(-1),
        observed_logits[:, 1] - observed_logits[:, 0],
        rtol=1e-14,
        atol=1e-14,
    )
    assert bundle.provenance["preprocessing"]["primary"] == (
        "train_fitted_minmax"
    )
    assert bundle.provenance["files"]["checkpoint"]["datafile_id"] == (
        8550958
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda specification: specification["schema"].update(
                features=list(reversed(adult.ADULT_FEATURE_NAMES))
            ),
            "feature schema",
        ),
        (
            lambda specification: specification["audit"].update(
                protected_attributes=["not_a_feature"]
            ),
            "protected attributes",
        ),
        (
            lambda specification: specification["model"].update(
                widths=[13, 99, 100, 2]
            ),
            "architecture",
        ),
    ],
)
def test_rejects_pinned_spec_or_architecture_drift(
    tmp_path: Path,
    mutation: Callable[[dict[str, Any]], None],
    message: str,
) -> None:
    spec_path, cache, _, _ = _make_local_fixture(tmp_path)
    specification = json.loads(spec_path.read_text(encoding="utf-8"))
    mutation(specification)
    _write_json(spec_path, specification)

    with pytest.raises(ValueError, match=message):
        adult.load_openxai_adult(
            spec_path,
            cache_dir=cache,
            local_files_only=True,
        )


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("header", "unexpected OpenXAI Adult schema"),
        ("protected", "non-binary values.*sex_Male"),
        ("target", "non-binary labels"),
    ],
)
def test_rejects_semantically_corrupt_adult_splits(
    tmp_path: Path,
    corruption: str,
    message: str,
) -> None:
    spec_path, cache, _, arrays = _make_local_fixture(tmp_path)
    train_inputs, train_targets, _, _ = arrays
    train_path = cache / "adult-train.tab"

    if corruption == "header":
        invalid_names = ("unexpected_age", *adult.ADULT_FEATURE_NAMES[1:])
        _write_adult_split(
            train_path,
            train_inputs,
            train_targets,
            feature_names=invalid_names,
        )
    elif corruption == "protected":
        corrupted_inputs = train_inputs.copy()
        corrupted_inputs[0, adult.ADULT_FEATURE_NAMES.index("sex_Male")] = 2
        _write_adult_split(train_path, corrupted_inputs, train_targets)
    else:
        corrupted_targets = train_targets.copy()
        corrupted_targets[0] = 2
        _write_adult_split(train_path, train_inputs, corrupted_targets)
    _refresh_source_entry(spec_path, "train", train_path)

    with pytest.raises(ValueError, match=message):
        adult.load_openxai_adult(
            spec_path,
            cache_dir=cache,
            local_files_only=True,
        )


def _drop_checkpoint_key(state: dict[str, Tensor]) -> None:
    state.pop("network.4.bias")


def _break_checkpoint_shape(state: dict[str, Tensor]) -> None:
    state["network.0.weight"] = state["network.0.weight"][:-1]


def _inject_checkpoint_nan(state: dict[str, Tensor]) -> None:
    state["network.2.bias"][0] = torch.nan


@pytest.mark.parametrize(
    ("mutator", "error", "message"),
    [
        (_drop_checkpoint_key, ValueError, "keys do not match"),
        (_break_checkpoint_shape, ValueError, "tensors do not match"),
        (_inject_checkpoint_nan, ValueError, "tensors do not match"),
        (lambda state: [state], TypeError, "state dictionary"),
    ],
)
def test_rejects_semantically_corrupt_checkpoints(
    tmp_path: Path,
    mutator: Callable[[dict[str, Tensor]], Any],
    error: type[Exception],
    message: str,
) -> None:
    spec_path, cache, _, _ = _make_local_fixture(
        tmp_path,
        checkpoint_mutator=mutator,
    )

    with pytest.raises(error, match=message):
        adult.load_openxai_adult(
            spec_path,
            cache_dir=cache,
            local_files_only=True,
        )


def test_rejects_checksum_tampering_before_loading_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec_path, cache, _, _ = _make_local_fixture(tmp_path)
    checkpoint_path = cache / "ann_adult.pt"
    payload = bytearray(checkpoint_path.read_bytes())
    payload[len(payload) // 2] ^= 1
    checkpoint_path.write_bytes(payload)

    def fail_load(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tampered checkpoint was deserialized")

    monkeypatch.setattr(adult.torch, "load", fail_load)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        adult.load_openxai_adult(
            spec_path,
            cache_dir=cache,
            local_files_only=True,
        )
