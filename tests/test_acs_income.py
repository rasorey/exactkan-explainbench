from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import exact_kan.acs_income as acs
from exact_kan.conversion import mlp_to_kan


def _raw_frame(households: int = 80, members: int = 2) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for household in range(households):
        serial = f"2018HU{household + 1:07d}"
        for member in range(members):
            value = household * members + member
            rows.append(
                {
                    "ST": 6,
                    "SERIALNO": serial,
                    "SPORDER": member + 1,
                    "PWGTP": float(1 + value % 7),
                    "AGEP": float(18 + value % 63),
                    "COW": 1 + value % 4,
                    "SCHL": 16 + value % 8,
                    "MAR": 1 + value % 5,
                    "OCCP": 100 + 10 * (value % 12),
                    "POBP": 1 + value % 9,
                    "RELP": value % 6,
                    "WKHP": float(1 + value % 60),
                    "SEX": 1 + value % 2,
                    "RAC1P": 1 + value % 4,
                    "PINCP": 20_000.0 + 50_000.0 * (value % 3 == 0),
                    "EXTRA": "allowed",
                }
            )
    return pd.DataFrame(rows)


def _synthetic_valid_codes() -> dict[str, tuple[int, ...]]:
    return {
        "COW": tuple(range(1, 10)),
        "SCHL": tuple(range(1, 25)),
        "MAR": tuple(range(1, 6)),
        "OCCP": tuple(range(0, 1_001)),
        "POBP": tuple(range(1, 555)),
        "RELP": tuple(range(0, 18)),
        "SEX": (1, 2),
        "RAC1P": tuple(range(1, 10)),
    }


def _preprocessor(**kwargs: Any) -> acs.ACSIncomePreprocessor:
    return acs.ACSIncomePreprocessor(
        valid_category_codes=_synthetic_valid_codes(),
        **kwargs,
    )


def _guarded_arrays(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    inputs_raw = frame.loc[:, list(acs.ACS_INCOME_FEATURES)].to_numpy(dtype=np.float64)
    targets = (frame[acs.ACS_INCOME_TARGET].to_numpy() > 50_000).astype(np.uint8)
    sample_weights = frame[acs.ACS_INCOME_WEIGHT].to_numpy(dtype=np.float64)
    households = tuple(
        f"{int(state):02d}:{str(serial).strip()}"
        for state, serial in zip(frame["ST"], frame["SERIALNO"])
    )
    people = tuple(
        f"{household}:{int(order):03d}"
        for household, order in zip(households, frame["SPORDER"])
    )

    def tokens(prefix: str, values: tuple[str, ...]) -> np.ndarray:
        return np.stack(
            [
                np.frombuffer(
                    hashlib.sha256((prefix + value).encode("utf-8")).digest(),
                    dtype=np.uint8,
                )
                for value in values
            ]
        )

    return (
        inputs_raw,
        targets,
        sample_weights,
        tokens("ACSIncome-person-token-v1|", people),
        tokens("ACSIncome-household-token-v1|", households),
    )


def _split_frames(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split = acs.household_hash_split(
        frame,
    )
    return tuple(
        frame.iloc[list(split.indices(name))].copy()
        for name in ("train", "validation", "test")
    )  # type: ignore[return-value]


def test_raw_schema_requires_household_and_person_weight() -> None:
    frame = _raw_frame(3)
    acs.validate_acs_income_frame(frame)

    with pytest.raises(ValueError, match="SERIALNO"):
        acs.validate_acs_income_frame(frame.drop(columns="SERIALNO"))
    with pytest.raises(ValueError, match="PWGTP"):
        acs.validate_acs_income_frame(frame.drop(columns="PWGTP"))


def test_preprocessor_requires_pinned_category_codes() -> None:
    with pytest.raises(ValueError, match="official dictionary"):
        acs.ACSIncomePreprocessor()


def test_duplicate_person_key_is_rejected() -> None:
    frame = _raw_frame(3)
    frame.loc[1, "SPORDER"] = frame.loc[0, "SPORDER"]

    with pytest.raises(ValueError, match="duplicate person keys"):
        acs.validate_acs_income_frame(frame)


@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        ("PWGTP", 0.0, "greater than or equal to one"),
        ("AGEP", np.inf, "finite"),
        ("COW", 1.5, "integer-valued"),
        ("SERIALNO", "", "registered 2018"),
    ],
)
def test_raw_schema_rejects_invalid_values(column: str, value: Any, match: str) -> None:
    frame = _raw_frame(3)
    if column != "SERIALNO":
        frame[column] = frame[column].astype(float)
    frame.loc[0, column] = value

    with pytest.raises(ValueError, match=match):
        acs.validate_acs_income_frame(frame)


def test_population_filter_matches_official_acs_income_definition() -> None:
    frame = _raw_frame(4, 1)
    frame.loc[0, "AGEP"] = 16
    frame.loc[1, "PINCP"] = 100
    frame.loc[2, "WKHP"] = 0

    mask = acs.acs_income_population_mask(frame)
    filtered = acs.filter_acs_income_population(frame)

    assert mask.tolist() == [False, False, False, True]
    assert filtered.index.tolist() == [3]
    assert filtered is not frame


def test_household_hash_split_is_stable_exact_and_has_no_leakage() -> None:
    frame = _raw_frame()
    split = acs.household_hash_split(frame)
    shuffled = frame.sample(frac=1.0, random_state=17).reset_index(drop=True)
    shuffled_split = acs.household_hash_split(shuffled)

    assignments = dict(split.household_token_assignments)
    assert assignments == dict(shuffled_split.household_token_assignments)
    assert set(split.train_indices).isdisjoint(split.validation_indices)
    assert set(split.train_indices).isdisjoint(split.test_indices)
    assert set(split.validation_indices).isdisjoint(split.test_indices)
    assert sorted(
        (*split.train_indices, *split.validation_indices, *split.test_indices)
    ) == list(range(len(frame)))
    for serial in frame["SERIALNO"].unique():
        household_id = f"06:{serial}"
        household_token = hashlib.sha256(
            f"ACSIncome-household-token-v1|{household_id}".encode("utf-8")
        ).digest()
        row_indices = np.flatnonzero(frame["SERIALNO"].to_numpy() == serial)
        assert {split.row_splits[index] for index in row_indices.tolist()} == {
            assignments[household_token]
        }
    assert all(len(split.indices(name)) > 0 for name in ("train", "validation", "test"))

    first_key = "06:2018HU0000001"
    digest = hashlib.sha256(
        f"ACSIncome-v1|2018|1-Year|CA|{first_key}".encode("utf-8")
    ).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10_000
    expected = (
        "train" if bucket <= 6_999 else "validation" if bucket <= 8_499 else "test"
    )
    first_token = hashlib.sha256(
        f"ACSIncome-household-token-v1|{first_key}".encode("utf-8")
    ).digest()
    assert assignments[first_token] == expected
    assert not hasattr(split, "household_assignments")


def test_household_split_rejects_non_california_rows() -> None:
    frame = _raw_frame()
    frame.loc[0, "ST"] = 48

    with pytest.raises(ValueError, match="California"):
        acs.household_hash_split(frame)


def test_preprocessor_is_weighted_and_fitted_only_once_as_train() -> None:
    frame = _raw_frame(2, 2)
    frame["AGEP"] = [20.0, 30.0, 40.0, 50.0]
    frame["PWGTP"] = [1.0, 1.0, 1.0, 7.0]
    preprocessor = _preprocessor(dtype=torch.float64)

    with pytest.raises(ValueError, match="only be fitted"):
        preprocessor.fit(frame, split_name="validation")
    preprocessor.fit(frame)

    median, mean, scale = preprocessor.numeric_statistics["AGEP"]
    expected_mean = np.average(frame["AGEP"], weights=frame["PWGTP"])
    expected_scale = np.sqrt(
        np.average(
            (frame["AGEP"] - expected_mean) ** 2,
            weights=frame["PWGTP"],
        )
    )
    assert mean == pytest.approx(expected_mean)
    assert scale == pytest.approx(expected_scale)
    assert median == 50.0
    with pytest.raises(RuntimeError, match="already fitted"):
        preprocessor.fit(frame)


def test_preprocessor_layout_and_heldout_values_do_not_refit_state() -> None:
    train_frame, _, test_frame = _split_frames(_raw_frame())
    preprocessor = _preprocessor(dtype=torch.float64).fit(train_frame)
    statistics_before = preprocessor.numeric_statistics
    names_before = preprocessor.feature_names
    heldout = test_frame.copy()
    heldout["AGEP"] = 1_000_000.0

    transformed = preprocessor.transform(heldout)

    assert transformed.shape == (len(heldout), len(names_before))
    assert preprocessor.numeric_statistics == statistics_before
    assert preprocessor.feature_names == names_before
    covered = sorted(
        index for indices in preprocessor.feature_groups.values() for index in indices
    )
    assert covered == list(range(len(names_before)))


def test_unknown_category_activates_explicit_other_column() -> None:
    frame = _raw_frame(5)
    preprocessor = _preprocessor(dtype=torch.float64).fit(frame)
    heldout = frame.iloc[[0]].copy()
    heldout.loc[heldout.index[0], "COW"] = 9

    transformed = preprocessor.transform(heldout)
    cow_indices = list(preprocessor.feature_groups["COW"])

    assert torch.count_nonzero(transformed[:, cow_indices]).item() == 1
    assert transformed[0, cow_indices[-1]].item() == 1.0
    assert preprocessor.feature_names[cow_indices[-1]] == "COW=__UNKNOWN__"
    assert preprocessor.unknown_category_counts(heldout)["COW"] == 1


def test_missing_category_is_distinct_from_unknown() -> None:
    frame = _raw_frame(5)
    preprocessor = _preprocessor(dtype=torch.float64).fit(frame)
    heldout = frame.iloc[[0, 1]].copy()
    heldout["COW"] = [np.nan, 9]

    transformed = preprocessor.transform(heldout)
    group = list(preprocessor.feature_groups["COW"])

    assert transformed[0, group[-2]].item() == 1.0
    assert transformed[0, group[-1]].item() == 0.0
    assert transformed[1, group[-2]].item() == 0.0
    assert transformed[1, group[-1]].item() == 1.0
    assert preprocessor.feature_names[group[-2]] == "COW=__MISSING__"
    assert preprocessor.feature_names[group[-1]] == "COW=__UNKNOWN__"


def test_numeric_missing_uses_median_and_indicator_without_refit() -> None:
    frame = _raw_frame(5)
    preprocessor = _preprocessor(dtype=torch.float64).fit(frame)
    heldout = frame.iloc[[0]].copy()
    heldout.loc[heldout.index[0], "AGEP"] = np.nan

    transformed = preprocessor.transform(heldout)
    group = list(preprocessor.feature_groups["AGEP"])
    median, mean, scale = preprocessor.numeric_statistics["AGEP"]

    assert transformed[0, group[0]].item() == pytest.approx((median - mean) / scale)
    assert transformed[0, group[1]].item() == 1.0


def test_official_code_validation_distinguishes_unseen_from_invalid() -> None:
    frame = _raw_frame(5)
    valid_codes = {
        name: tuple(
            sorted(
                {
                    *(int(value) for value in frame[name].unique()),
                    999,
                }
            )
        )
        for name in acs.ACS_INCOME_CATEGORICAL_FEATURES
    }
    preprocessor = acs.ACSIncomePreprocessor(
        dtype=torch.float64,
        valid_category_codes=valid_codes,
    ).fit(frame)
    heldout = frame.iloc[[0]].copy()
    heldout.loc[heldout.index[0], "COW"] = 999

    transformed = preprocessor.transform(heldout)
    cow_group = list(preprocessor.feature_groups["COW"])

    assert transformed[0, cow_group[-1]].item() == 1.0
    heldout.loc[heldout.index[0], "COW"] = 1_000
    with pytest.raises(ValueError, match="official dictionary"):
        preprocessor.transform(heldout)


def test_local_official_dictionary_parser_uses_only_schema(tmp_path: Path) -> None:
    dictionary = tmp_path / "PUMS_Data_Dictionary_2018.csv"
    rows = ["NAME,RT,C,1,Record type,"]
    for name in acs.ACS_INCOME_CATEGORICAL_FEATURES:
        rows.extend(
            [
                f"NAME,{name},C,2,Description,",
                f"VAL,{name},C,2,b,b,Missing",
                f"VAL,{name},C,2,1,2,Valid range",
            ]
        )
    dictionary.write_text("\n".join(rows) + "\n", encoding="utf-8")

    codes = acs.load_acs_2018_category_codes(dictionary)

    assert codes == {name: (1, 2) for name in acs.ACS_INCOME_CATEGORICAL_FEATURES}


def test_baseline_is_valid_one_hot_with_weighted_training_modes() -> None:
    frame = _raw_frame(5)
    frame.loc[:, "COW"] = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2]
    frame.loc[:, "PWGTP"] = [1, 5, 1, 5, 1, 5, 1, 5, 1, 5]
    preprocessor = _preprocessor(dtype=torch.float64).fit(frame)
    baseline = preprocessor.baseline

    assert preprocessor.categorical_modes["COW"] == 2
    for name in acs.ACS_INCOME_NUMERIC_FEATURES:
        median, mean, scale = preprocessor.numeric_statistics[name]
        group = list(preprocessor.feature_groups[name])
        assert baseline[group[0]].item() == pytest.approx((median - mean) / scale)
        assert baseline[group[1]].item() == 0.0
    for name in acs.ACS_INCOME_CATEGORICAL_FEATURES:
        group = list(preprocessor.feature_groups[name])
        assert torch.sum(baseline[group]).item() == 1.0
        assert baseline[group[-2]].item() == 0.0
        assert baseline[group[-1]].item() == 0.0


def test_acs_income_model_zeros_untrained_other_columns() -> None:
    frame = _raw_frame(5)
    preprocessor = _preprocessor(dtype=torch.float64).fit(frame)

    model = acs.build_acs_income_mlp(
        preprocessor,
        hidden_widths=(7,),
        seed=12,
    )

    first = model[0]
    assert isinstance(first, nn.Linear)
    assert (
        torch.count_nonzero(
            first.weight[:, list(preprocessor.frozen_zero_feature_indices)]
        ).item()
        == 0
    )


def test_sensitive_exclusion_preserves_attributes_for_audit() -> None:
    frame = _raw_frame(8)
    preprocessor = _preprocessor(
        include_sensitive=False,
        dtype=torch.float64,
    ).fit(frame)
    batch = preprocessor.transform_batch(frame)

    assert "SEX" not in preprocessor.feature_groups
    assert "RAC1P" not in preprocessor.feature_groups
    assert not any(
        name.startswith(("SEX=", "RAC1P=")) for name in preprocessor.feature_names
    )
    assert set(batch.protected_attributes) == {"SEX", "RAC1P"}
    assert set(batch.protected_missing_masks) == {"SEX", "RAC1P"}
    assert not any(mask.any().item() for mask in batch.protected_missing_masks.values())
    torch.testing.assert_close(
        batch.protected_attributes["SEX"],
        torch.from_numpy(frame["SEX"].to_numpy()).long(),
    )
    torch.testing.assert_close(
        batch.protected_attributes["RAC1P"],
        torch.from_numpy(frame["RAC1P"].to_numpy()).long(),
    )
    expected_households = tuple(f"06:{value}" for value in frame["SERIALNO"])
    expected_people = tuple(
        f"{household}:{int(order):03d}"
        for household, order in zip(expected_households, frame["SPORDER"])
    )
    expected_household_tokens = torch.tensor(
        [
            list(
                hashlib.sha256(
                    f"ACSIncome-household-token-v1|{value}".encode("utf-8")
                ).digest()
            )
            for value in expected_households
        ],
        dtype=torch.uint8,
    )
    expected_person_tokens = torch.tensor(
        [
            list(
                hashlib.sha256(
                    f"ACSIncome-person-token-v1|{value}".encode("utf-8")
                ).digest()
            )
            for value in expected_people
        ],
        dtype=torch.uint8,
    )
    torch.testing.assert_close(batch.household_tokens, expected_household_tokens)
    torch.testing.assert_close(batch.person_tokens, expected_person_tokens)
    assert batch.person_tokens.shape == (len(frame), 32)
    assert batch.household_tokens.shape == (len(frame), 32)
    assert batch.person_tokens.dtype == torch.uint8
    assert batch.household_tokens.dtype == torch.uint8
    assert not hasattr(batch, "household_ids")


def test_guarded_array_path_matches_dataframe_without_rehashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _raw_frame(8)
    arrays = _guarded_arrays(frame)
    expected = _preprocessor(include_sensitive=False, dtype=torch.float64).fit(frame)
    preprocessor = _preprocessor(include_sensitive=False, dtype=torch.float64)

    def forbidden_hash(*args: Any, **kwargs: Any) -> bytes:
        raise AssertionError("the guarded array path must not hash identifiers")

    monkeypatch.setattr(acs, "_opaque_identifier_token", forbidden_hash)
    preprocessor.fit_from_arrays(
        *arrays,
        feature_names=acs.ACS_INCOME_FEATURES,
        partition="ca_train",
    )
    batch = preprocessor.transform_batch_from_arrays(
        *arrays,
        feature_names=acs.ACS_INCOME_FEATURES,
    )

    assert preprocessor.to_manifest() == expected.to_manifest()
    torch.testing.assert_close(
        batch.inputs,
        expected.transform(frame),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        batch.targets,
        torch.from_numpy(arrays[1]).long(),
    )
    torch.testing.assert_close(
        batch.sample_weights,
        torch.from_numpy(arrays[2]),
    )
    torch.testing.assert_close(batch.person_tokens, torch.from_numpy(arrays[3]))
    torch.testing.assert_close(batch.household_tokens, torch.from_numpy(arrays[4]))
    assert set(batch.protected_attributes) == {"SEX", "RAC1P"}
    assert set(batch.protected_missing_masks) == {"SEX", "RAC1P"}


def test_guarded_array_path_rejects_schema_and_token_corruption() -> None:
    frame = _raw_frame(3)
    inputs, targets, weights, people, households = _guarded_arrays(frame)
    preprocessor = _preprocessor(dtype=torch.float64)

    with pytest.raises(ValueError, match="feature order"):
        preprocessor.fit_from_arrays(
            inputs,
            targets,
            weights,
            people,
            households,
            feature_names=tuple(reversed(acs.ACS_INCOME_FEATURES)),
            partition="ca_train",
        )
    with pytest.raises(ValueError, match="person_tokens must be unique"):
        duplicated_people = people.copy()
        duplicated_people[1] = duplicated_people[0]
        preprocessor.fit_from_arrays(
            inputs,
            targets,
            weights,
            duplicated_people,
            households,
            feature_names=acs.ACS_INCOME_FEATURES,
            partition="ca_train",
        )
    with pytest.raises(TypeError, match="inputs_raw must have dtype float64"):
        preprocessor.fit_from_arrays(
            inputs.astype(np.float32),
            targets,
            weights,
            people,
            households,
            feature_names=acs.ACS_INCOME_FEATURES,
            partition="ca_train",
        )
    with pytest.raises(ValueError, match="only be fitted from ca_train"):
        preprocessor.fit_from_arrays(
            inputs,
            targets,
            weights,
            people,
            households,
            feature_names=acs.ACS_INCOME_FEATURES,
            partition="ca_validation",
        )


def test_preprocessor_manifest_round_trip_is_exact() -> None:
    frame = _raw_frame(10)
    original = _preprocessor(
        include_sensitive=False,
        dtype=torch.float64,
    ).fit(frame)

    restored = acs.ACSIncomePreprocessor.from_manifest(original.to_manifest())

    assert restored.feature_names == original.feature_names
    assert restored.feature_groups == original.feature_groups
    assert restored.numeric_statistics == original.numeric_statistics
    assert restored.categories == original.categories
    assert restored.categorical_modes == original.categorical_modes
    assert restored.unknown_feature_indices == original.unknown_feature_indices
    assert restored.missing_feature_indices == original.missing_feature_indices
    assert restored.frozen_zero_feature_indices == original.frozen_zero_feature_indices
    torch.testing.assert_close(restored.baseline, original.baseline)
    torch.testing.assert_close(
        restored.transform(frame),
        original.transform(frame),
        rtol=0.0,
        atol=0.0,
    )


def test_exact_relu_mlp_is_seeded_and_convertible_without_approximation() -> None:
    frame = _raw_frame(10)
    preprocessor = _preprocessor(dtype=torch.float64).fit(frame)
    first = acs.build_exact_relu_mlp(
        len(preprocessor.feature_names),
        hidden_widths=(12, 6),
        seed=77,
        dtype=torch.float64,
    )
    second = acs.build_exact_relu_mlp(
        len(preprocessor.feature_names),
        hidden_widths=(12, 6),
        seed=77,
        dtype=torch.float64,
    )
    inputs = preprocessor.transform(frame)
    kan = mlp_to_kan(first)

    assert [type(module) for module in first] == [
        nn.Linear,
        nn.ReLU,
        nn.Linear,
        nn.ReLU,
        nn.Linear,
    ]
    for name, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[name])
    for module in first:
        if isinstance(module, nn.Linear):
            assert torch.count_nonzero(module.bias).item() == 0
    torch.testing.assert_close(first(inputs), kan(inputs), rtol=0.0, atol=1e-15)


def test_training_is_deterministic_and_early_stops_on_validation_only() -> None:
    frame = _raw_frame(40)
    train_frame, validation_frame, _ = _split_frames(frame)
    preprocessor = _preprocessor(dtype=torch.float64).fit(train_frame)
    train_batch = preprocessor.transform_batch(train_frame)
    validation_batch = preprocessor.transform_batch(validation_frame)
    source = acs.build_acs_income_mlp(
        preprocessor,
        hidden_widths=(8,),
        seed=91,
    )
    first = copy.deepcopy(source)
    second = copy.deepcopy(source)
    settings = {
        "seed": 123,
        "max_epochs": 20,
        "batch_size": 32,
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "patience": 2,
        "min_delta": 1_000_000.0,
    }

    first_result = acs.train_relu_mlp(first, train_batch, validation_batch, **settings)
    second_result = acs.train_relu_mlp(
        second, train_batch, validation_batch, **settings
    )

    assert "test" not in inspect.signature(acs.train_relu_mlp).parameters
    assert first_result == second_result
    assert first_result.best_epoch == 1
    assert first_result.epochs_ran == 3
    assert first.training is False
    for name, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[name])
    first_layer = first[0]
    assert isinstance(first_layer, nn.Linear)
    assert (
        torch.count_nonzero(
            first_layer.weight[:, list(preprocessor.frozen_zero_feature_indices)]
        ).item()
        == 0
    )


def _two_logit_model() -> nn.Sequential:
    layer = nn.Linear(1, 2, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
    model = nn.Sequential(layer)
    model._acs_frozen_zero_input_indices = ()
    return model


def _weighted_constant_batch(positive_weight: float) -> acs.ACSIncomeBatch:
    return acs.ACSIncomeBatch(
        inputs=torch.zeros((2, 1), dtype=torch.float64),
        targets=torch.tensor([0, 1], dtype=torch.long),
        sample_weights=torch.tensor([1.0, positive_weight], dtype=torch.float64),
        protected_attributes={
            "SEX": torch.tensor([1, 2]),
            "RAC1P": torch.tensor([1, 2]),
        },
        protected_missing_masks={
            "SEX": torch.tensor([False, False]),
            "RAC1P": torch.tensor([False, False]),
        },
        person_tokens=torch.stack(
            [
                torch.full((32,), 1, dtype=torch.uint8),
                torch.full((32,), 2, dtype=torch.uint8),
            ]
        ),
        household_tokens=torch.stack(
            [
                torch.full((32,), 3, dtype=torch.uint8),
                torch.full((32,), 4, dtype=torch.uint8),
            ]
        ),
    )


def _disjoint_validation_copy(batch: acs.ACSIncomeBatch) -> acs.ACSIncomeBatch:
    return acs.ACSIncomeBatch(
        inputs=batch.inputs,
        targets=batch.targets,
        sample_weights=batch.sample_weights,
        protected_attributes=batch.protected_attributes,
        protected_missing_masks=batch.protected_missing_masks,
        person_tokens=batch.person_tokens + 10,
        household_tokens=batch.household_tokens + 10,
    )


def test_training_uses_sample_weights() -> None:
    positive_model = _two_logit_model()
    negative_model = _two_logit_model()
    positive_batch = _weighted_constant_batch(20.0)
    negative_batch = acs.ACSIncomeBatch(
        inputs=positive_batch.inputs,
        targets=positive_batch.targets,
        sample_weights=torch.tensor([20.0, 1.0], dtype=torch.float64),
        protected_attributes=positive_batch.protected_attributes,
        protected_missing_masks=positive_batch.protected_missing_masks,
        person_tokens=positive_batch.person_tokens,
        household_tokens=positive_batch.household_tokens,
    )

    acs.train_relu_mlp(
        positive_model,
        positive_batch,
        _disjoint_validation_copy(positive_batch),
        seed=4,
        max_epochs=30,
        batch_size=2,
        learning_rate=0.1,
        weight_decay=0.0,
        patience=30,
    )
    acs.train_relu_mlp(
        negative_model,
        negative_batch,
        _disjoint_validation_copy(negative_batch),
        seed=4,
        max_epochs=30,
        batch_size=2,
        learning_rate=0.1,
        weight_decay=0.0,
        patience=30,
    )

    with torch.no_grad():
        positive_logits = positive_model(torch.zeros((1, 1), dtype=torch.float64))
        negative_logits = negative_model(torch.zeros((1, 1), dtype=torch.float64))
        assert (positive_logits[0, 1] - positive_logits[0, 0]).item() > 0
        assert (negative_logits[0, 1] - negative_logits[0, 0]).item() < 0


def test_training_rejects_household_leakage_between_train_and_validation() -> None:
    batch = _weighted_constant_batch(2.0)
    validation = _disjoint_validation_copy(batch)
    validation = acs.ACSIncomeBatch(
        inputs=validation.inputs,
        targets=validation.targets,
        sample_weights=validation.sample_weights,
        protected_attributes=validation.protected_attributes,
        protected_missing_masks=validation.protected_missing_masks,
        person_tokens=validation.person_tokens,
        household_tokens=batch.household_tokens,
    )

    with pytest.raises(ValueError, match="household_tokens must be disjoint"):
        acs.train_relu_mlp(
            _two_logit_model(),
            batch,
            validation,
            max_epochs=1,
            batch_size=2,
        )


def test_safe_model_serialization_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _raw_frame(10)
    preprocessor = _preprocessor(
        include_sensitive=False,
        dtype=torch.float64,
    ).fit(frame)
    model = acs.build_acs_income_mlp(
        preprocessor,
        hidden_widths=(7,),
        seed=11,
    ).eval()
    checkpoint = tmp_path / "acs-income.pt"
    manifest_path = acs.save_acs_income_model(
        model,
        preprocessor,
        checkpoint,
        metadata={"development_data": "synthetic"},
    )
    calls: list[dict[str, Any]] = []
    original_load = torch.load

    def checked_load(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs.copy())
        return original_load(*args, **kwargs)

    monkeypatch.setattr(acs.torch, "load", checked_load)
    restored = acs.load_acs_income_model(checkpoint)

    assert manifest_path == checkpoint.with_suffix(".json")
    assert calls == [{"map_location": "cpu", "weights_only": True}]
    assert restored.model.training is False
    assert restored.preprocessor.include_sensitive is False
    assert restored.manifest["checkpoint"]["format"] == (
        "pytorch_state_dict_weights_only"
    )
    inputs = preprocessor.transform(frame)
    torch.testing.assert_close(
        restored.model(inputs), model(inputs), rtol=0.0, atol=0.0
    )


def test_serialization_rejects_checkpoint_or_manifest_tampering(
    tmp_path: Path,
) -> None:
    frame = _raw_frame(5)
    preprocessor = _preprocessor(dtype=torch.float64).fit(frame)
    model = acs.build_acs_income_mlp(
        preprocessor,
        hidden_widths=(5,),
    )
    checkpoint = tmp_path / "model.pt"
    manifest_path = acs.save_acs_income_model(model, preprocessor, checkpoint)
    with checkpoint.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="byte length"):
        acs.load_acs_income_model(checkpoint)

    checkpoint.unlink()
    acs.save_acs_income_model(model, preprocessor, checkpoint)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["model"]["widths"][0] += 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="widths do not match"):
        acs.load_acs_income_model(checkpoint)
