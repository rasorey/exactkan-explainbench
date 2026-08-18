"""Offline preparation and training utilities for Folktables ACSIncome.

This module deliberately does not download data.  It accepts an already
materialized, person-level ACS PUMS data frame and keeps the steps that can
otherwise leak information across splits explicit:

* households are assigned by a stable hash of ``SERIALNO``;
* scaling and categorical vocabularies are fitted on the training split only;
* early stopping receives training and validation batches, never test data;
* survey person weights (``PWGTP``) are used for preprocessing and loss;
* checkpoints contain tensors only and are paired with a hashed JSON manifest.

The feature and target definition follows the official Folktables ACSIncome
task.  ``SERIALNO`` and ``PWGTP`` follow the U.S. Census ACS PUMS schema:

https://github.com/socialfoundations/folktables/blob/ebace19d8065efc43589f0067bf183398eb156b9/folktables/acs.py
https://www.census.gov/programs-surveys/acs/microdata/documentation.html
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


PathLike = Union[str, os.PathLike[str]]

ACS_INCOME_FEATURES = (
    "AGEP",
    "COW",
    "SCHL",
    "MAR",
    "OCCP",
    "POBP",
    "RELP",
    "WKHP",
    "SEX",
    "RAC1P",
)
ACS_INCOME_NUMERIC_FEATURES = ("AGEP", "WKHP")
ACS_INCOME_CATEGORICAL_FEATURES = (
    "COW",
    "SCHL",
    "MAR",
    "OCCP",
    "POBP",
    "RELP",
    "SEX",
    "RAC1P",
)
ACS_INCOME_PROTECTED_ATTRIBUTES = ("SEX", "RAC1P")
ACS_INCOME_TARGET = "PINCP"
ACS_INCOME_WEIGHT = "PWGTP"
ACS_INCOME_HOUSEHOLD = "SERIALNO"
ACS_INCOME_STATE = "ST"
ACS_INCOME_PERSON_ORDER = "SPORDER"
ACS_INCOME_REQUIRED_COLUMNS = (
    ACS_INCOME_STATE,
    ACS_INCOME_HOUSEHOLD,
    ACS_INCOME_PERSON_ORDER,
    ACS_INCOME_WEIGHT,
    *ACS_INCOME_FEATURES,
    ACS_INCOME_TARGET,
)
ACS_INCOME_THRESHOLD = 50_000.0

_PREPROCESSOR_SCHEMA_VERSION = "1.0"
_MODEL_MANIFEST_SCHEMA_VERSION = "1.0"
_SPLIT_NAMES = ("train", "validation", "test")
_CA_SPLIT_PREFIX = "ACSIncome-v1|2018|1-Year|CA|"
_ACS_STATE_FIPS = frozenset(
    {
        1,
        2,
        4,
        5,
        6,
        8,
        9,
        10,
        11,
        12,
        13,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        33,
        34,
        35,
        36,
        37,
        38,
        39,
        40,
        41,
        42,
        44,
        45,
        46,
        47,
        48,
        49,
        50,
        51,
        53,
        54,
        55,
        56,
        72,
    }
)
_SERIALNO_PATTERN = re.compile(r"2018(?:HU|GQ)[0-9]{7}\Z")
_DTYPE_NAMES = {
    torch.float32: "float32",
    torch.float64: "float64",
}
_DTYPES = {value: key for key, value in _DTYPE_NAMES.items()}


@dataclass(frozen=True)
class HouseholdSplit:
    """Positional row indices from a leakage-free household assignment."""

    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    row_splits: tuple[str, ...]
    household_token_assignments: tuple[tuple[bytes, str], ...]
    fractions: tuple[float, float, float]

    def indices(self, split: str) -> tuple[int, ...]:
        """Return positional indices for one named split."""

        if split == "train":
            return self.train_indices
        if split == "validation":
            return self.validation_indices
        if split == "test":
            return self.test_indices
        raise ValueError("split must be 'train', 'validation', or 'test'")


@dataclass(frozen=True)
class ACSIncomeBatch:
    """Model inputs plus labels, survey weights, and audit attributes."""

    inputs: Tensor
    targets: Tensor
    sample_weights: Tensor
    protected_attributes: dict[str, Tensor]
    protected_missing_masks: dict[str, Tensor]
    person_tokens: Tensor
    household_tokens: Tensor


@dataclass(frozen=True)
class TrainingResult:
    """Deterministic training trace and validation-selected epoch."""

    seed: int
    best_epoch: int
    stopped_epoch: int
    training_losses: tuple[float, ...]
    validation_losses: tuple[float, ...]
    learning_rate: float
    weight_decay: float
    batch_size: int
    patience: int
    min_delta: float
    train_weight_mean: float

    @property
    def epochs_ran(self) -> int:
        return len(self.training_losses)

    def to_manifest(self) -> dict[str, Any]:
        """Return a JSON-compatible training summary."""

        return {
            "seed": self.seed,
            "best_epoch": self.best_epoch,
            "stopped_epoch": self.stopped_epoch,
            "epochs_ran": self.epochs_ran,
            "training_losses": list(self.training_losses),
            "validation_losses": list(self.validation_losses),
            "optimizer": "AdamW",
            "optimizer_betas": [0.9, 0.999],
            "optimizer_eps": 1e-8,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "train_weight_mean": self.train_weight_mean,
            "training_weight_definition": "PWGTP / train_weight_mean",
            "selection_metric": "PWGTP-weighted validation cross-entropy",
            "test_data_used_for_selection": False,
        }


@dataclass(frozen=True)
class ACSIncomeModelBundle:
    """Safely restored model, preprocessor, and validated manifest."""

    model: nn.Sequential
    preprocessor: "ACSIncomePreprocessor"
    manifest: dict[str, Any]


def validate_acs_income_frame(
    frame: Any,
    *,
    valid_category_codes: Optional[Mapping[str, Sequence[int]]] = None,
) -> None:
    """Validate the raw columns needed by the offline ACSIncome pipeline.

    Extra columns are allowed. Missing model features are permitted for the
    prespecified encoding, while observed category codes must be integers.
    Census person weights must be at least one and identifiers must match the
    registered 2018 person-file schema.
    """

    columns = _frame_columns(frame)
    if len(columns) != len(set(columns)):
        raise ValueError("ACSIncome frame contains duplicate column names")
    missing = [name for name in ACS_INCOME_REQUIRED_COLUMNS if name not in columns]
    if missing:
        raise ValueError(
            "ACSIncome frame lacks required columns: " + ", ".join(missing)
        )
    if len(frame) == 0:
        raise ValueError("ACSIncome frame must contain at least one row")

    household_ids = _household_ids(frame)
    if len(household_ids) != len(frame):
        raise ValueError("SERIALNO length does not match the frame")

    states = _required_integer_column(frame, ACS_INCOME_STATE)
    if any(int(value) not in _ACS_STATE_FIPS for value in states):
        raise ValueError("ST must contain valid numeric FIPS state codes")
    person_orders = _required_integer_column(frame, ACS_INCOME_PERSON_ORDER)
    if np.any((person_orders < 1) | (person_orders > 20)):
        raise ValueError("SPORDER must contain person numbers from 1 to 20")
    person_keys = _person_keys(frame)
    if len(person_keys) != len(set(person_keys)):
        raise ValueError("ACSIncome frame contains duplicate person keys")

    weights = _finite_numeric_column(frame, ACS_INCOME_WEIGHT)
    if np.any(weights < 1.0):
        raise ValueError(
            "PWGTP must contain person weights greater than or equal to one"
        )

    for name in (*ACS_INCOME_NUMERIC_FEATURES, ACS_INCOME_TARGET):
        _numeric_column_with_missing(frame, name)
    normalized_codes = _normalize_valid_category_codes(valid_category_codes)
    for name in ACS_INCOME_CATEGORICAL_FEATURES:
        categorical = _categorical_column(frame, name)
        if normalized_codes is not None:
            observed = set(
                int(value) for value in categorical.codes[~categorical.missing]
            )
            invalid = sorted(observed - set(normalized_codes[name]))
            if invalid:
                raise ValueError(
                    f"{name} contains codes absent from the official dictionary: "
                    + ", ".join(str(value) for value in invalid[:10])
                )


def acs_income_population_mask(frame: Any) -> np.ndarray:
    """Return the official Folktables ACSIncome adult-filter mask.

    The retained population has age greater than 16, annual income greater
    than 100 dollars, and at least one usual working hour per week.
    """

    validate_acs_income_frame(frame)
    age, _ = _numeric_column_with_missing(frame, "AGEP")
    income, _ = _numeric_column_with_missing(frame, ACS_INCOME_TARGET)
    hours, _ = _numeric_column_with_missing(frame, "WKHP")
    return (age > 16.0) & (income > 100.0) & (hours > 0.0)


def filter_acs_income_population(frame: Any) -> Any:
    """Return a copied data frame containing the ACSIncome population."""

    mask = acs_income_population_mask(frame)
    if not hasattr(frame, "loc"):
        raise TypeError("frame must support pandas-style .loc row selection")
    filtered = frame.loc[mask].copy()
    if len(filtered) == 0:
        raise ValueError("the ACSIncome population filter removed every row")
    return filtered


def load_acs_2018_category_codes(
    dictionary_path: PathLike,
) -> dict[str, tuple[int, ...]]:
    """Read valid ACSIncome codes from the official 2018 PUMS CSV dictionary.

    This function is intentionally local-only.  The caller is responsible for
    obtaining and checksumming ``PUMS_Data_Dictionary_2018.csv`` under the
    protocol's source guard.  Blank ``b`` entries are missing-value markers,
    not numeric categories, and are excluded from the returned code sets.
    """

    path = Path(dictionary_path)
    code_sets = {name: set() for name in ACS_INCOME_CATEGORICAL_FEATURES}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row_number, row in enumerate(reader, start=1):
            if not row:
                continue
            if len(row) < 2 or row[0] != "VAL" or row[1] not in code_sets:
                continue
            if len(row) < 6:
                raise ValueError(
                    f"invalid PUMS dictionary row {row_number}: expected six fields"
                )
            try:
                lower = int(row[4])
                upper = int(row[5])
            except ValueError:
                continue
            if lower > upper or upper - lower > 10_000:
                raise ValueError(
                    f"invalid code interval for {row[1]} at row {row_number}"
                )
            code_sets[row[1]].update(range(lower, upper + 1))
    missing = [name for name, values in code_sets.items() if not values]
    if missing:
        raise ValueError(
            "PUMS dictionary lacks numeric codes for: " + ", ".join(missing)
        )
    return {name: tuple(sorted(values)) for name, values in code_sets.items()}


def household_hash_split(
    frame: Any,
) -> HouseholdSplit:
    """Apply the registered CA household split without label leakage.

    The assignment is independent of row order and Python's randomized hash
    implementation.  SHA-256 is evaluated over the exact registered prefix
    and canonical ``ST:SERIALNO`` key; the first eight bytes are reduced
    modulo 10,000 into buckets 0--6999, 7000--8499, and 8500--9999.
    """

    validate_acs_income_frame(frame)
    if not acs_income_population_mask(frame).all():
        raise ValueError(
            "household split requires an already filtered ACSIncome population"
        )
    states = _required_integer_column(frame, ACS_INCOME_STATE)
    if not np.all(states == 6):
        raise ValueError(
            "the registered household split accepts California (ST=06) only"
        )
    household_ids = _household_keys(frame)
    assignments: dict[str, str] = {}
    for household_id in sorted(set(household_ids)):
        bucket = household_hash_bucket(household_id)
        if bucket <= 6_999:
            split = "train"
        elif bucket <= 8_499:
            split = "validation"
        else:
            split = "test"
        assignments[household_id] = split

    row_splits = tuple(assignments[value] for value in household_ids)
    indices = {
        name: tuple(
            index for index, assigned in enumerate(row_splits) if assigned == name
        )
        for name in _SPLIT_NAMES
    }
    return HouseholdSplit(
        train_indices=indices["train"],
        validation_indices=indices["validation"],
        test_indices=indices["test"],
        row_splits=row_splits,
        household_token_assignments=tuple(
            sorted(
                (
                    _opaque_identifier_token(
                        "ACSIncome-household-token-v1|", household_key
                    ),
                    split,
                )
                for household_key, split in assignments.items()
            )
        ),
        fractions=(0.70, 0.15, 0.15),
    )


class ACSIncomePreprocessor:
    """Survey-weighted standardization and train-fitted one-hot encoding.

    Every categorical group has distinct ``__MISSING__`` and ``__UNKNOWN__``
    columns.  Numeric groups contain the standardized imputed value followed
    by a missing indicator.  :func:`build_acs_income_mlp` initializes every
    zero-support training column to zero and records it for projection during
    optimization.
    """

    def __init__(
        self,
        *,
        include_sensitive: bool = True,
        dtype: torch.dtype = torch.float32,
        valid_category_codes: Optional[Mapping[str, Sequence[int]]] = None,
    ) -> None:
        if not isinstance(include_sensitive, bool):
            raise TypeError("include_sensitive must be a bool")
        if dtype not in _DTYPE_NAMES:
            raise TypeError("dtype must be torch.float32 or torch.float64")
        if valid_category_codes is None:
            raise ValueError(
                "valid_category_codes from the pinned official dictionary are required"
            )
        self.include_sensitive = include_sensitive
        self.dtype = dtype
        normalized_codes = _normalize_valid_category_codes(valid_category_codes)
        if normalized_codes is None:
            raise AssertionError("validated above")
        self._valid_category_codes = normalized_codes
        self._numeric_statistics: dict[str, tuple[float, float, float]] = {}
        self._numeric_missing_observed: dict[str, bool] = {}
        self._categories: dict[str, tuple[int, ...]] = {}
        self._category_modes: dict[str, int] = {}
        self._categorical_missing_observed: dict[str, bool] = {}
        self._feature_names: tuple[str, ...] = ()
        self._feature_groups: dict[str, tuple[int, ...]] = {}
        self._fitted = False

    @property
    def model_features(self) -> tuple[str, ...]:
        if self.include_sensitive:
            return ACS_INCOME_FEATURES
        return tuple(
            name
            for name in ACS_INCOME_FEATURES
            if name not in ACS_INCOME_PROTECTED_ATTRIBUTES
        )

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def feature_names(self) -> tuple[str, ...]:
        self._require_fitted()
        return self._feature_names

    @property
    def feature_groups(self) -> dict[str, tuple[int, ...]]:
        self._require_fitted()
        return dict(self._feature_groups)

    @property
    def numeric_statistics(self) -> dict[str, tuple[float, float, float]]:
        self._require_fitted()
        return dict(self._numeric_statistics)

    @property
    def categories(self) -> dict[str, tuple[int, ...]]:
        self._require_fitted()
        return dict(self._categories)

    @property
    def categorical_modes(self) -> dict[str, int]:
        """Return the PWGTP-weighted training mode of each category group."""

        self._require_fitted()
        return dict(self._category_modes)

    @property
    def valid_category_codes(self) -> dict[str, tuple[int, ...]]:
        """Return the pinned official categorical code sets."""

        return dict(self._valid_category_codes)

    @property
    def unknown_feature_indices(self) -> tuple[int, ...]:
        """Return the explicit ``__UNKNOWN__`` index of every category."""

        self._require_fitted()
        return tuple(self._feature_groups[name][-1] for name in self._categories)

    @property
    def missing_feature_indices(self) -> tuple[int, ...]:
        """Return numeric indicators and categorical ``__MISSING__`` indices."""

        self._require_fitted()
        return tuple(
            self._feature_groups[name][-1]
            if name in ACS_INCOME_NUMERIC_FEATURES
            else self._feature_groups[name][-2]
            for name in self.model_features
        )

    @property
    def frozen_zero_feature_indices(self) -> tuple[int, ...]:
        """Return encoded columns with zero support in the training split."""

        self._require_fitted()
        frozen = list(self.unknown_feature_indices)
        for name in self.model_features:
            if name in ACS_INCOME_NUMERIC_FEATURES:
                observed = self._numeric_missing_observed[name]
                index = self._feature_groups[name][-1]
            else:
                observed = self._categorical_missing_observed[name]
                index = self._feature_groups[name][-2]
            if not observed:
                frozen.append(index)
        return tuple(sorted(frozen))

    @property
    def baseline(self) -> Tensor:
        """Return the valid train baseline used for explanations.

        Numeric coordinates use their weighted training medians transformed by
        the frozen scaler, with missing indicators off.  Each categorical
        block activates exactly the weighted training mode.
        """

        self._require_fitted()
        values = torch.zeros(len(self._feature_names), dtype=self.dtype)
        for name, (median, mean, scale) in self._numeric_statistics.items():
            values[self._feature_groups[name][0]] = (median - mean) / scale
        for name, mode in self._category_modes.items():
            offset = self._categories[name].index(mode)
            values[self._feature_groups[name][offset]] = 1.0
        return values

    def fit(self, frame: Any, *, split_name: str = "train") -> "ACSIncomePreprocessor":
        """Fit preprocessing state, explicitly requiring the training split."""

        if split_name != "train":
            raise ValueError("ACSIncomePreprocessor may only be fitted as 'train'")
        if self._fitted:
            raise RuntimeError("preprocessor is already fitted; create a new instance")
        validate_acs_income_frame(
            frame, valid_category_codes=self._valid_category_codes
        )
        if not acs_income_population_mask(frame).all():
            raise ValueError(
                "preprocessor fit requires an already filtered ACSIncome population"
            )
        weights = _finite_numeric_column(frame, ACS_INCOME_WEIGHT)
        columns = {name: _column_to_numpy(frame, name) for name in ACS_INCOME_FEATURES}
        return self._fit_prevalidated_columns(columns, weights)

    def fit_from_arrays(
        self,
        inputs_raw: np.ndarray,
        targets: np.ndarray,
        sample_weights: np.ndarray,
        person_tokens: np.ndarray,
        household_tokens: np.ndarray,
        *,
        feature_names: Sequence[str],
        partition: str,
    ) -> "ACSIncomePreprocessor":
        """Fit directly from the identifier-free guarded NPZ contract.

        Tokens are validated but neither reconstructed nor rehashed. Targets
        are checked for schema integrity and are not used by preprocessing.
        """

        if partition != "ca_train":
            raise ValueError(
                "guarded ACSIncome preprocessing may only be fitted from ca_train"
            )
        if self._fitted:
            raise RuntimeError("preprocessor is already fitted; create a new instance")
        guarded = _validate_guarded_array_bundle(
            inputs_raw,
            targets,
            sample_weights,
            person_tokens,
            household_tokens,
            feature_names=feature_names,
            valid_category_codes=self._valid_category_codes,
        )
        columns = _feature_columns_from_matrix(guarded.inputs_raw)
        return self._fit_prevalidated_columns(columns, guarded.sample_weights)

    def _fit_prevalidated_columns(
        self,
        columns: Mapping[str, np.ndarray],
        weights: np.ndarray,
    ) -> "ACSIncomePreprocessor":
        weight_sum = math.fsum(float(value) for value in weights)
        if not math.isfinite(weight_sum) or weight_sum <= 0.0:
            raise ValueError("PWGTP has an invalid total weight")

        for name in self.model_features:
            if name in ACS_INCOME_NUMERIC_FEATURES:
                values, missing = _numeric_values_with_missing(columns[name], name)
                median = _weighted_median(values[~missing], weights[~missing])
                imputed = values.copy()
                imputed[missing] = median
                mean = (
                    math.fsum(
                        float(weight) * float(value)
                        for weight, value in zip(weights, imputed)
                    )
                    / weight_sum
                )
                variance = (
                    math.fsum(
                        float(weight) * (float(value) - mean) ** 2
                        for weight, value in zip(weights, imputed)
                    )
                    / weight_sum
                )
                scale = math.sqrt(max(variance, 0.0))
                if scale <= 0.0:
                    raise ValueError(f"{name} has zero weighted training variance")
                self._numeric_statistics[name] = (median, mean, scale)
                self._numeric_missing_observed[name] = bool(missing.any())
            else:
                categorical = _categorical_values(columns[name], name)
                codes = categorical.codes[~categorical.missing]
                code_weights = weights[~categorical.missing]
                if len(codes) == 0:
                    raise ValueError(
                        f"{name} has no observed training category for the baseline"
                    )
                self._categories[name] = tuple(int(value) for value in np.unique(codes))
                weighted_totals = {
                    code: math.fsum(
                        float(weight)
                        for observed, weight in zip(codes, code_weights)
                        if int(observed) == code
                    )
                    for code in self._categories[name]
                }
                self._category_modes[name] = max(
                    self._categories[name],
                    key=lambda code: (weighted_totals[code], -code),
                )
                self._categorical_missing_observed[name] = bool(
                    categorical.missing.any()
                )

        feature_names, feature_groups = _derived_feature_layout(
            self.model_features,
            self._categories,
        )
        self._feature_names = feature_names
        self._feature_groups = feature_groups
        self._fitted = True
        return self

    def transform(self, frame: Any) -> Tensor:
        """Transform rows using only previously fitted training state."""

        self._require_fitted()
        validate_acs_income_frame(
            frame, valid_category_codes=self._valid_category_codes
        )
        columns = {name: _column_to_numpy(frame, name) for name in ACS_INCOME_FEATURES}
        return self._transform_prevalidated_columns(columns)

    def _transform_prevalidated_columns(
        self,
        columns: Mapping[str, np.ndarray],
    ) -> Tensor:
        row_count = len(columns[ACS_INCOME_FEATURES[0]])
        transformed = np.zeros((row_count, len(self._feature_names)), dtype=np.float64)
        for name in self.model_features:
            indices = self._feature_groups[name]
            if name in ACS_INCOME_NUMERIC_FEATURES:
                median, mean, scale = self._numeric_statistics[name]
                values, missing = _numeric_values_with_missing(columns[name], name)
                imputed = values.copy()
                imputed[missing] = median
                transformed[:, indices[0]] = (imputed - mean) / scale
                transformed[:, indices[1]] = missing.astype(np.float64)
                continue

            code_to_offset = {
                code: offset for offset, code in enumerate(self._categories[name])
            }
            categorical = _categorical_values(columns[name], name)
            group_start = indices[0]
            missing_offset = len(self._categories[name])
            unknown_offset = missing_offset + 1
            for row_index, (code, missing) in enumerate(
                zip(categorical.codes, categorical.missing)
            ):
                offset = (
                    missing_offset
                    if bool(missing)
                    else code_to_offset.get(int(code), unknown_offset)
                )
                transformed[row_index, group_start + offset] = 1.0
        return torch.from_numpy(transformed).to(dtype=self.dtype)

    def unknown_category_counts(self, frame: Any) -> dict[str, int]:
        """Count held-out category codes absent from the fitted vocabulary."""

        self._require_fitted()
        validate_acs_income_frame(
            frame, valid_category_codes=self._valid_category_codes
        )
        counts: dict[str, int] = {}
        for name, known_values in self._categories.items():
            categorical = _categorical_column(frame, name)
            counts[name] = int(
                np.count_nonzero(
                    ~categorical.missing
                    & ~np.isin(categorical.codes, np.asarray(known_values))
                )
            )
        return counts

    def transform_batch(self, frame: Any) -> ACSIncomeBatch:
        """Create model tensors while retaining protected audit variables."""

        if not acs_income_population_mask(frame).all():
            raise ValueError(
                "transform_batch requires an already filtered ACSIncome population"
            )
        inputs = self.transform(frame)
        income, income_missing = _numeric_column_with_missing(frame, ACS_INCOME_TARGET)
        if income_missing.any():
            raise ValueError("eligible ACSIncome rows must have observed PINCP")
        targets = torch.from_numpy(
            (income > ACS_INCOME_THRESHOLD).astype(np.int64)
        ).long()
        weights = torch.from_numpy(
            _finite_numeric_column(frame, ACS_INCOME_WEIGHT).copy()
        ).to(dtype=self.dtype)
        protected: dict[str, Tensor] = {}
        protected_missing: dict[str, Tensor] = {}
        for name in ACS_INCOME_PROTECTED_ATTRIBUTES:
            categorical = _categorical_column(frame, name)
            values = categorical.codes.copy()
            values[categorical.missing] = -1
            protected[name] = torch.from_numpy(values).long()
            protected_missing[name] = torch.from_numpy(
                categorical.missing.copy()
            ).bool()
        household_keys = _household_keys(frame)
        person_keys = _person_keys(frame)
        return ACSIncomeBatch(
            inputs=inputs,
            targets=targets,
            sample_weights=weights,
            protected_attributes=protected,
            protected_missing_masks=protected_missing,
            person_tokens=_opaque_identifier_tokens(
                "ACSIncome-person-token-v1|", person_keys
            ),
            household_tokens=_opaque_identifier_tokens(
                "ACSIncome-household-token-v1|", household_keys
            ),
        )

    def transform_batch_from_arrays(
        self,
        inputs_raw: np.ndarray,
        targets: np.ndarray,
        sample_weights: np.ndarray,
        person_tokens: np.ndarray,
        household_tokens: np.ndarray,
        *,
        feature_names: Sequence[str],
    ) -> ACSIncomeBatch:
        """Transform the identifier-free guarded NPZ contract into a batch.

        The opaque 32-byte tokens are copied verbatim.  This path never
        reconstructs clear Census identifiers and never hashes tokens again.
        """

        self._require_fitted()
        guarded = _validate_guarded_array_bundle(
            inputs_raw,
            targets,
            sample_weights,
            person_tokens,
            household_tokens,
            feature_names=feature_names,
            valid_category_codes=self._valid_category_codes,
        )
        columns = _feature_columns_from_matrix(guarded.inputs_raw)
        inputs = self._transform_prevalidated_columns(columns)
        protected: dict[str, Tensor] = {}
        protected_missing: dict[str, Tensor] = {}
        for name in ACS_INCOME_PROTECTED_ATTRIBUTES:
            categorical = _categorical_values(columns[name], name)
            values = categorical.codes.copy()
            values[categorical.missing] = -1
            protected[name] = torch.from_numpy(values).long()
            protected_missing[name] = torch.from_numpy(
                categorical.missing.copy()
            ).bool()
        return ACSIncomeBatch(
            inputs=inputs,
            targets=torch.from_numpy(guarded.targets.copy()).long(),
            sample_weights=torch.from_numpy(guarded.sample_weights.copy()).to(
                dtype=self.dtype
            ),
            protected_attributes=protected,
            protected_missing_masks=protected_missing,
            person_tokens=torch.from_numpy(guarded.person_tokens.copy()),
            household_tokens=torch.from_numpy(guarded.household_tokens.copy()),
        )

    def to_manifest(self) -> dict[str, Any]:
        """Serialize fitted state to a bounded, JSON-compatible structure."""

        self._require_fitted()
        return {
            "schema_version": _PREPROCESSOR_SCHEMA_VERSION,
            "task": "ACSIncome",
            "include_sensitive": self.include_sensitive,
            "protected_attributes_retained_for_audit": list(
                ACS_INCOME_PROTECTED_ATTRIBUTES
            ),
            "model_features": list(self.model_features),
            "numeric_features": [
                name
                for name in self.model_features
                if name in ACS_INCOME_NUMERIC_FEATURES
            ],
            "categorical_features": [
                name
                for name in self.model_features
                if name in ACS_INCOME_CATEGORICAL_FEATURES
            ],
            "numeric_statistics": {
                name: {
                    "weighted_median_imputation": median,
                    "weighted_mean": mean,
                    "weighted_scale": scale,
                    "missing_observed_in_train": self._numeric_missing_observed[name],
                }
                for name, (median, mean, scale) in self._numeric_statistics.items()
            },
            "categories": {
                name: list(values) for name, values in self._categories.items()
            },
            "categorical_modes": dict(self._category_modes),
            "official_category_codes": (
                {
                    name: list(values)
                    for name, values in self._valid_category_codes.items()
                }
            ),
            "official_code_validation": True,
            "categorical_missing_observed_in_train": dict(
                self._categorical_missing_observed
            ),
            "feature_names": list(self._feature_names),
            "feature_groups": {
                name: list(indices) for name, indices in self._feature_groups.items()
            },
            "unknown_feature_indices": list(self.unknown_feature_indices),
            "missing_feature_indices": list(self.missing_feature_indices),
            "frozen_zero_feature_indices": list(self.frozen_zero_feature_indices),
            "dtype": _DTYPE_NAMES[self.dtype],
            "numeric_scaling": (
                "PWGTP-weighted median imputation and standardization fitted on train"
            ),
            "unknown_category_policy": (
                "separate_explicit___MISSING___and___UNKNOWN___one_hot_columns"
            ),
            "baseline": (
                "weighted_numeric_median_and_weighted_categorical_mode_from_train"
            ),
            "target": {"column": ACS_INCOME_TARGET, "threshold_gt": 50_000},
            "population_filter": {
                "AGEP_gt": 16,
                "PINCP_gt": 100,
                "WKHP_gt": 0,
            },
        }

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any]) -> "ACSIncomePreprocessor":
        """Restore and strictly validate preprocessing state from JSON."""

        if not isinstance(manifest, Mapping):
            raise TypeError("preprocessing manifest must be a mapping")
        if manifest.get("schema_version") != _PREPROCESSOR_SCHEMA_VERSION:
            raise ValueError("unsupported ACSIncome preprocessor schema version")
        if manifest.get("task") != "ACSIncome":
            raise ValueError("preprocessing manifest has the wrong task")
        include_sensitive = manifest.get("include_sensitive")
        if not isinstance(include_sensitive, bool):
            raise ValueError("preprocessing include_sensitive must be boolean")
        dtype_name = manifest.get("dtype")
        if dtype_name not in _DTYPES:
            raise ValueError("preprocessing manifest has an unsupported dtype")
        raw_valid_codes = manifest.get("official_category_codes")
        if not isinstance(raw_valid_codes, Mapping):
            raise ValueError("preprocessing official category codes are invalid")
        if manifest.get("official_code_validation") is not True:
            raise ValueError("preprocessing official-code validation flag is invalid")
        instance = cls(
            include_sensitive=include_sensitive,
            dtype=_DTYPES[str(dtype_name)],
            valid_category_codes=raw_valid_codes,
        )
        canonical_valid_codes = {
            name: list(values)
            for name, values in instance._valid_category_codes.items()
        }
        if dict(raw_valid_codes) != canonical_valid_codes:
            raise ValueError("preprocessing official category codes are not canonical")
        if tuple(manifest.get("model_features", ())) != instance.model_features:
            raise ValueError("preprocessing model feature order is invalid")

        raw_statistics = manifest.get("numeric_statistics")
        raw_categories = manifest.get("categories")
        raw_modes = manifest.get("categorical_modes")
        raw_categorical_missing = manifest.get("categorical_missing_observed_in_train")
        if (
            not isinstance(raw_statistics, Mapping)
            or not isinstance(raw_categories, Mapping)
            or not isinstance(raw_modes, Mapping)
            or not isinstance(raw_categorical_missing, Mapping)
        ):
            raise ValueError("preprocessing statistics or categories are invalid")
        expected_numeric = {
            name
            for name in instance.model_features
            if name in ACS_INCOME_NUMERIC_FEATURES
        }
        expected_categorical = set(instance.model_features) - expected_numeric
        if set(raw_statistics) != expected_numeric:
            raise ValueError("preprocessing numeric statistics do not match schema")
        if set(raw_categories) != expected_categorical:
            raise ValueError("preprocessing categories do not match schema")
        if set(raw_modes) != expected_categorical:
            raise ValueError("preprocessing categorical modes do not match schema")
        if set(raw_categorical_missing) != expected_categorical:
            raise ValueError(
                "preprocessing categorical missing flags do not match schema"
            )

        for name in instance.model_features:
            if name in expected_numeric:
                entry = raw_statistics[name]
                if not isinstance(entry, Mapping):
                    raise ValueError(f"invalid numeric statistics for {name}")
                median = _finite_float(
                    entry.get("weighted_median_imputation"), f"{name} median"
                )
                mean = _finite_float(entry.get("weighted_mean"), f"{name} mean")
                scale = _finite_float(entry.get("weighted_scale"), f"{name} scale")
                if scale <= 0.0:
                    raise ValueError(f"{name} scale must be positive")
                missing_observed = entry.get("missing_observed_in_train")
                if not isinstance(missing_observed, bool):
                    raise ValueError(f"invalid numeric missing flag for {name}")
                instance._numeric_statistics[name] = (median, mean, scale)
                instance._numeric_missing_observed[name] = missing_observed
                continue

            values = raw_categories[name]
            if (
                not isinstance(values, list)
                or not values
                or len(values) > 10_000
                or any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in values
                )
                or values != sorted(set(values))
            ):
                raise ValueError(f"invalid category vocabulary for {name}")
            instance._categories[name] = tuple(values)
            mode = raw_modes[name]
            if (
                isinstance(mode, bool)
                or not isinstance(mode, int)
                or mode not in instance._categories[name]
            ):
                raise ValueError(f"invalid categorical mode for {name}")
            instance._category_modes[name] = mode
            missing_observed = raw_categorical_missing[name]
            if not isinstance(missing_observed, bool):
                raise ValueError(f"invalid categorical missing flag for {name}")
            instance._categorical_missing_observed[name] = missing_observed

        names, groups = _derived_feature_layout(
            instance.model_features, instance._categories
        )
        if list(names) != manifest.get("feature_names"):
            raise ValueError("preprocessing feature names are inconsistent")
        serialized_groups = manifest.get("feature_groups")
        expected_groups = {name: list(indices) for name, indices in groups.items()}
        if serialized_groups != expected_groups:
            raise ValueError("preprocessing feature groups are inconsistent")
        instance._feature_names = names
        instance._feature_groups = groups
        instance._fitted = True
        if manifest.get("unknown_feature_indices") != list(
            instance.unknown_feature_indices
        ):
            raise ValueError("preprocessing unknown feature indices are inconsistent")
        if manifest.get("missing_feature_indices") != list(
            instance.missing_feature_indices
        ):
            raise ValueError("preprocessing missing feature indices are inconsistent")
        if manifest.get("frozen_zero_feature_indices") != list(
            instance.frozen_zero_feature_indices
        ):
            raise ValueError("preprocessing frozen-zero indices are inconsistent")
        return instance

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("preprocessor must be fitted on training data first")


def build_exact_relu_mlp(
    input_width: int,
    *,
    hidden_widths: Sequence[int] = (128, 64),
    seed: int = 2_026_090_101,
    dtype: torch.dtype = torch.float32,
    zero_input_indices: Sequence[int] = (),
) -> nn.Sequential:
    """Build a deterministic two-logit ``Linear, ReLU, ..., Linear`` MLP."""

    width = _positive_integer(input_width, "input_width")
    hidden = tuple(
        _positive_integer(value, f"hidden_widths[{index}]")
        for index, value in enumerate(hidden_widths)
    )
    if not hidden:
        raise ValueError("hidden_widths must contain at least one width")
    if len(hidden) > 16 or any(value > 100_000 for value in hidden):
        raise ValueError("hidden architecture is unreasonably large")
    validated_seed = _nonnegative_integer(seed, "seed")
    if dtype not in _DTYPE_NAMES:
        raise TypeError("dtype must be torch.float32 or torch.float64")
    zero_indices = tuple(
        sorted(
            _nonnegative_integer(value, f"zero_input_indices[{index}]")
            for index, value in enumerate(zero_input_indices)
        )
    )
    if len(set(zero_indices)) != len(zero_indices) or any(
        value >= width for value in zero_indices
    ):
        raise ValueError("zero_input_indices must be unique valid input indices")

    widths = (width, *hidden, 2)
    modules: list[nn.Module] = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(validated_seed)
        for index, (source_width, target_width) in enumerate(zip(widths, widths[1:])):
            if index:
                modules.append(nn.ReLU())
            linear = nn.Linear(source_width, target_width, dtype=dtype)
            nn.init.kaiming_uniform_(linear.weight, a=0.0, nonlinearity="relu")
            if linear.bias is None:
                raise AssertionError("ACSIncome Linear layers require bias")
            nn.init.zeros_(linear.bias)
            modules.append(linear)
    model = nn.Sequential(*modules)
    if zero_indices:
        first = model[0]
        if not isinstance(first, nn.Linear):
            raise AssertionError("constructed model must start with Linear")
        with torch.no_grad():
            first.weight[:, list(zero_indices)] = 0.0
    model._acs_frozen_zero_input_indices = zero_indices
    return model


def build_acs_income_mlp(
    preprocessor: ACSIncomePreprocessor,
    *,
    hidden_widths: Sequence[int] = (128, 64),
    seed: int = 2_026_090_101,
) -> nn.Sequential:
    """Build an exact-compatible MLP for a fitted ACSIncome preprocessor.

    First-layer weights attached to encoded columns with zero CA-train support
    start at zero.  The training routine projects them back to exact zero after
    every optimizer step.
    """

    if not isinstance(preprocessor, ACSIncomePreprocessor):
        raise TypeError("preprocessor must be an ACSIncomePreprocessor")
    return build_exact_relu_mlp(
        len(preprocessor.feature_names),
        hidden_widths=hidden_widths,
        seed=seed,
        dtype=preprocessor.dtype,
        zero_input_indices=preprocessor.frozen_zero_feature_indices,
    )


def train_relu_mlp(
    model: nn.Sequential,
    train: ACSIncomeBatch,
    validation: ACSIncomeBatch,
    *,
    seed: int = 2_026_090_101,
    max_epochs: int = 50,
    batch_size: int = 4_096,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    min_delta: float = 1e-5,
) -> TrainingResult:
    """Train deterministically with survey weights and validation-only stop.

    There is intentionally no test-batch parameter.  The best tensor state is
    selected solely by PWGTP-weighted validation cross-entropy and restored
    before returning.  The returned model is in evaluation mode.
    """

    widths = _relu_mlp_widths(model)
    if widths[-1] != 2:
        raise ValueError("ACSIncome binary MLP must have two output logits")
    validated_seed = _nonnegative_integer(seed, "seed")
    epochs = _positive_integer(max_epochs, "max_epochs")
    mini_batch_size = _positive_integer(batch_size, "batch_size")
    stopping_patience = _positive_integer(patience, "patience")
    rate = _finite_float(learning_rate, "learning_rate")
    decay = _finite_float(weight_decay, "weight_decay")
    delta = _finite_float(min_delta, "min_delta")
    if rate <= 0.0:
        raise ValueError("learning_rate must be positive")
    if decay < 0.0:
        raise ValueError("weight_decay must be non-negative")
    if delta < 0.0:
        raise ValueError("min_delta must be non-negative")

    parameter = next(model.parameters())
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("model state contains non-finite values before training")
    _validate_batch(train, widths[0], "train")
    _validate_batch(validation, widths[0], "validation")
    _assert_batches_disjoint(train, validation)
    train_inputs, train_targets, train_weights = _batch_on_model(train, parameter)
    validation_inputs, validation_targets, validation_weights = _batch_on_model(
        validation, parameter
    )
    train_weight_mean = float(torch.mean(train_weights).item())
    normalized_train_weights = train_weights / train_weight_mean
    frozen_indices = _model_frozen_zero_indices(model, widths[0])
    _project_frozen_input_weights(model, frozen_indices)

    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=decay)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(validated_seed)
    best_loss = math.inf
    best_epoch = 0
    best_state = _cpu_state_dict(model)
    stale_epochs = 0
    training_losses: list[float] = []
    validation_losses: list[float] = []

    deterministic_before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        for epoch_index in range(epochs):
            model.train()
            order = torch.randperm(len(train_inputs), generator=generator)
            for start in range(0, len(order), mini_batch_size):
                selected = order[start : start + mini_batch_size].to(
                    device=train_inputs.device
                )
                logits = model(train_inputs.index_select(0, selected))
                targets = train_targets.index_select(0, selected)
                weights = normalized_train_weights.index_select(0, selected)
                losses = F.cross_entropy(logits, targets, reduction="none")
                loss = torch.mean(losses * weights)
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite ACSIncome training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                _project_frozen_input_weights(model, frozen_indices)

            training_loss = _weighted_cross_entropy(
                model,
                train_inputs,
                train_targets,
                train_weights,
                mini_batch_size,
            )
            validation_loss = _weighted_cross_entropy(
                model,
                validation_inputs,
                validation_targets,
                validation_weights,
                mini_batch_size,
            )
            training_losses.append(training_loss)
            validation_losses.append(validation_loss)

            if validation_loss < best_loss - delta:
                best_loss = validation_loss
                best_epoch = epoch_index + 1
                best_state = _cpu_state_dict(model)
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= stopping_patience:
                    break
    finally:
        if not deterministic_before:
            torch.use_deterministic_algorithms(False)

    model.load_state_dict(
        {
            name: value.to(device=parameter.device, dtype=parameter.dtype)
            for name, value in best_state.items()
        },
        strict=True,
    )
    model.eval()
    return TrainingResult(
        seed=validated_seed,
        best_epoch=best_epoch,
        stopped_epoch=len(training_losses),
        training_losses=tuple(training_losses),
        validation_losses=tuple(validation_losses),
        learning_rate=rate,
        weight_decay=decay,
        batch_size=mini_batch_size,
        patience=stopping_patience,
        min_delta=delta,
        train_weight_mean=train_weight_mean,
    )


def save_acs_income_model(
    model: nn.Sequential,
    preprocessor: ACSIncomePreprocessor,
    checkpoint_path: PathLike,
    *,
    manifest_path: Optional[PathLike] = None,
    training: Optional[TrainingResult] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically save tensor-only weights and a checksummed JSON manifest."""

    widths = _relu_mlp_widths(model)
    if widths[-1] != 2:
        raise ValueError("ACSIncome binary MLP must have two output logits")
    preprocessing = preprocessor.to_manifest()
    if widths[0] != len(preprocessor.feature_names):
        raise ValueError("model input width does not match the preprocessor")
    expected_frozen = preprocessor.frozen_zero_feature_indices
    if _model_frozen_zero_indices(model, widths[0]) != expected_frozen:
        raise ValueError("model frozen-zero inputs do not match preprocessing")
    _assert_frozen_input_weights_zero(model, expected_frozen)
    checkpoint = Path(checkpoint_path)
    manifest = (
        Path(manifest_path)
        if manifest_path is not None
        else checkpoint.with_suffix(".json")
    )
    if checkpoint.resolve() == manifest.resolve():
        raise ValueError("checkpoint_path and manifest_path must differ")
    clean_metadata = _json_object(metadata or {}, "metadata")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    state = _cpu_state_dict(model)
    for name, value in state.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"model state tensor {name!r} contains non-finite values")
    _atomic_torch_save(state, checkpoint)
    checkpoint_hash = _sha256_file(checkpoint)
    training_manifest = training.to_manifest() if training is not None else {}
    model_dtype = next(model.parameters()).dtype
    payload = {
        "schema_version": _MODEL_MANIFEST_SCHEMA_VERSION,
        "task": "ACSIncome",
        "model": {
            "kind": "binary_relu_mlp",
            "widths": list(widths),
            "activation": "ReLU",
            "output": "two_logits",
            "dtype": _DTYPE_NAMES[model_dtype],
            "exact_kan_compatible": True,
            "frozen_zero_input_indices": list(expected_frozen),
        },
        "preprocessing": preprocessing,
        "checkpoint": {
            "filename": checkpoint.name,
            "format": "pytorch_state_dict_weights_only",
            "size": checkpoint.stat().st_size,
            "sha256": checkpoint_hash,
        },
        "training": training_manifest,
        "metadata": clean_metadata,
    }
    _atomic_json_save(payload, manifest)
    return manifest


def load_acs_income_model(
    checkpoint_path: PathLike,
    *,
    manifest_path: Optional[PathLike] = None,
) -> ACSIncomeModelBundle:
    """Verify manifest and checksum, then load a tensor-only state dictionary."""

    checkpoint = Path(checkpoint_path)
    manifest_file = (
        Path(manifest_path)
        if manifest_path is not None
        else checkpoint.with_suffix(".json")
    )
    if manifest_file.stat().st_size > 10_000_000:
        raise ValueError("ACSIncome model manifest is unreasonably large")
    with manifest_file.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise TypeError("ACSIncome model manifest must contain a JSON object")
    if manifest.get("schema_version") != _MODEL_MANIFEST_SCHEMA_VERSION:
        raise ValueError("unsupported ACSIncome model manifest version")
    if manifest.get("task") != "ACSIncome":
        raise ValueError("model manifest has the wrong task")

    checkpoint_manifest = manifest.get("checkpoint")
    if not isinstance(checkpoint_manifest, dict):
        raise ValueError("model manifest lacks checkpoint metadata")
    if checkpoint_manifest.get("format") != "pytorch_state_dict_weights_only":
        raise ValueError("unsupported ACSIncome checkpoint format")
    expected_size = _positive_integer(
        checkpoint_manifest.get("size"), "checkpoint size"
    )
    if checkpoint.stat().st_size != expected_size:
        raise ValueError("ACSIncome checkpoint byte length does not match manifest")
    expected_hash = checkpoint_manifest.get("sha256")
    if not _valid_sha256(expected_hash):
        raise ValueError("ACSIncome checkpoint SHA-256 is invalid")
    if _sha256_file(checkpoint) != expected_hash:
        raise ValueError("ACSIncome checkpoint SHA-256 does not match manifest")

    preprocessor = ACSIncomePreprocessor.from_manifest(
        manifest.get("preprocessing", {})
    )
    model_manifest = manifest.get("model")
    if not isinstance(model_manifest, dict):
        raise ValueError("model manifest lacks architecture metadata")
    if (
        model_manifest.get("kind") != "binary_relu_mlp"
        or model_manifest.get("activation") != "ReLU"
        or model_manifest.get("output") != "two_logits"
        or model_manifest.get("exact_kan_compatible") is not True
    ):
        raise ValueError("model manifest architecture is not exact-compatible")
    raw_widths = model_manifest.get("widths")
    if not isinstance(raw_widths, list) or len(raw_widths) < 3:
        raise ValueError("model manifest widths are invalid")
    widths = tuple(
        _positive_integer(value, f"model width {index}")
        for index, value in enumerate(raw_widths)
    )
    if len(widths) > 18 or any(value > 100_000 for value in widths):
        raise ValueError("model manifest architecture is unreasonably large")
    if widths[0] != len(preprocessor.feature_names) or widths[-1] != 2:
        raise ValueError("model manifest widths do not match preprocessing")
    if (
        sum(source * target + target for source, target in zip(widths, widths[1:]))
        > 100_000_000
    ):
        raise ValueError("model manifest parameter count is unreasonably large")
    dtype_name = model_manifest.get("dtype")
    if dtype_name not in _DTYPES or _DTYPES[str(dtype_name)] != preprocessor.dtype:
        raise ValueError("model and preprocessing dtypes do not match")
    frozen_indices = model_manifest.get("frozen_zero_input_indices")
    if frozen_indices != list(preprocessor.frozen_zero_feature_indices):
        raise ValueError("model frozen-zero inputs do not match preprocessing")

    model = build_exact_relu_mlp(
        widths[0],
        hidden_widths=widths[1:-1],
        seed=0,
        dtype=_DTYPES[str(dtype_name)],
        zero_input_indices=preprocessor.frozen_zero_feature_indices,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or any(
        not isinstance(name, str) or not isinstance(value, Tensor)
        for name, value in state.items()
    ):
        raise TypeError("ACSIncome checkpoint must contain only a tensor state dict")
    expected_state = model.state_dict()
    if set(state) != set(expected_state):
        raise ValueError("ACSIncome checkpoint keys do not match architecture")
    for name, expected in expected_state.items():
        value = state[name]
        if (
            value.shape != expected.shape
            or value.dtype != expected.dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError(
                f"ACSIncome checkpoint tensor {name!r} does not match manifest"
            )
    model.load_state_dict(state, strict=True)
    _assert_frozen_input_weights_zero(model, preprocessor.frozen_zero_feature_indices)
    model.eval()
    return ACSIncomeModelBundle(
        model=model,
        preprocessor=preprocessor,
        manifest=manifest,
    )


def _frame_columns(frame: Any) -> tuple[str, ...]:
    if not hasattr(frame, "columns") or not hasattr(frame, "__getitem__"):
        raise TypeError("frame must be a pandas-compatible DataFrame")
    columns = tuple(frame.columns)
    if any(not isinstance(name, str) for name in columns):
        raise TypeError("ACSIncome column names must be strings")
    return columns


def _normalize_valid_category_codes(
    value: Optional[Mapping[str, Sequence[int]]],
) -> Optional[dict[str, tuple[int, ...]]]:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != set(
        ACS_INCOME_CATEGORICAL_FEATURES
    ):
        raise ValueError(
            "valid_category_codes must define every ACSIncome categorical feature"
        )
    normalized: dict[str, tuple[int, ...]] = {}
    for name in ACS_INCOME_CATEGORICAL_FEATURES:
        raw_codes = value[name]
        if isinstance(raw_codes, (str, bytes)):
            raise ValueError(f"valid category codes for {name} are invalid")
        codes = tuple(raw_codes)
        if (
            not codes
            or len(codes) > 10_000
            or any(
                isinstance(code, bool) or not isinstance(code, int) for code in codes
            )
        ):
            raise ValueError(f"valid category codes for {name} are invalid")
        normalized[name] = tuple(sorted(set(codes)))
    return normalized


def _column_to_numpy(frame: Any, name: str) -> np.ndarray:
    column = frame[name]
    if not hasattr(column, "to_numpy"):
        raise TypeError(f"ACSIncome column {name} must support to_numpy()")
    values = np.asarray(column.to_numpy())
    if values.ndim != 1 or len(values) != len(frame):
        raise ValueError(f"ACSIncome column {name} must be one-dimensional")
    return values


def _finite_numeric_column(frame: Any, name: str) -> np.ndarray:
    values, missing = _numeric_column_with_missing(frame, name)
    if missing.any():
        raise ValueError(f"{name} must not contain missing values")
    return values


def _numeric_column_with_missing(
    frame: Any, name: str
) -> tuple[np.ndarray, np.ndarray]:
    return _numeric_values_with_missing(_column_to_numpy(frame, name), name)


def _numeric_values_with_missing(
    raw: np.ndarray, name: str
) -> tuple[np.ndarray, np.ndarray]:
    if raw.ndim != 1:
        raise ValueError(f"ACSIncome column {name} must be one-dimensional")
    values = np.empty(len(raw), dtype=np.float64)
    missing = np.zeros(len(raw), dtype=bool)
    for index, value in enumerate(raw):
        parsed = _parse_optional_number(value, name)
        if parsed is None:
            values[index] = np.nan
            missing[index] = True
        else:
            values[index] = parsed
    return values, missing


@dataclass(frozen=True)
class _CategoricalColumn:
    codes: np.ndarray
    missing: np.ndarray


def _categorical_column(frame: Any, name: str) -> _CategoricalColumn:
    return _categorical_values(_column_to_numpy(frame, name), name)


def _categorical_values(raw: np.ndarray, name: str) -> _CategoricalColumn:
    if raw.ndim != 1:
        raise ValueError(f"ACSIncome column {name} must be one-dimensional")
    codes = np.zeros(len(raw), dtype=np.int64)
    missing = np.zeros(len(raw), dtype=bool)
    limits = np.iinfo(np.int64)
    for index, value in enumerate(raw):
        parsed = _parse_optional_number(value, name)
        if parsed is None:
            missing[index] = True
            continue
        if parsed != round(parsed):
            raise ValueError(f"{name} must contain integer-valued category codes")
        if parsed < limits.min or parsed > limits.max:
            raise ValueError(f"{name} category codes are outside int64 range")
        codes[index] = int(parsed)
    return _CategoricalColumn(codes=codes, missing=missing)


@dataclass(frozen=True)
class _GuardedArrayBundle:
    inputs_raw: np.ndarray
    targets: np.ndarray
    sample_weights: np.ndarray
    person_tokens: np.ndarray
    household_tokens: np.ndarray


def _validate_guarded_array_bundle(
    inputs_raw: np.ndarray,
    targets: np.ndarray,
    sample_weights: np.ndarray,
    person_tokens: np.ndarray,
    household_tokens: np.ndarray,
    *,
    feature_names: Sequence[str],
    valid_category_codes: Mapping[str, Sequence[int]],
) -> _GuardedArrayBundle:
    """Validate and defensively copy the private ACS NPZ array contract."""

    arrays = {
        "inputs_raw": inputs_raw,
        "targets": targets,
        "sample_weights": sample_weights,
        "person_tokens": person_tokens,
        "household_tokens": household_tokens,
    }
    for name, value in arrays.items():
        if not isinstance(value, np.ndarray):
            raise TypeError(f"{name} must be a NumPy array from the guarded NPZ")
    if isinstance(feature_names, (str, bytes)):
        raise TypeError("feature_names must be a sequence of strings")
    try:
        names = tuple(str(value) for value in feature_names)
    except TypeError as error:
        raise TypeError("feature_names must be a sequence of strings") from error
    if names != ACS_INCOME_FEATURES:
        raise ValueError(
            "feature_names must exactly match the registered ACSIncome feature order"
        )

    if inputs_raw.dtype != np.float64:
        raise TypeError("inputs_raw must have dtype float64")
    if inputs_raw.ndim != 2 or inputs_raw.shape[1] != len(ACS_INCOME_FEATURES):
        raise ValueError("inputs_raw must have shape (n, 10)")
    row_count = inputs_raw.shape[0]
    if row_count == 0:
        raise ValueError("guarded ACSIncome arrays must contain at least one row")
    if np.isinf(inputs_raw).any():
        raise ValueError("inputs_raw must not contain infinite values")
    if targets.dtype != np.uint8:
        raise TypeError("targets must have dtype uint8")
    if targets.shape != (row_count,) or np.any(targets > 1):
        raise ValueError("targets must be binary with shape (n,)")
    if sample_weights.dtype != np.float64:
        raise TypeError("sample_weights must have dtype float64")
    if sample_weights.shape != (row_count,):
        raise ValueError("sample_weights must have shape (n,)")
    if np.any(~np.isfinite(sample_weights)) or np.any(sample_weights < 1.0):
        raise ValueError("sample_weights must be finite and at least one")
    for name, tokens in (
        ("person_tokens", person_tokens),
        ("household_tokens", household_tokens),
    ):
        if tokens.dtype != np.uint8 or tokens.shape != (row_count, 32):
            raise ValueError(f"{name} must have dtype uint8 and shape (n, 32)")
    if np.unique(person_tokens, axis=0).shape[0] != row_count:
        raise ValueError("person_tokens must be unique")

    columns = _feature_columns_from_matrix(inputs_raw)
    for name in ACS_INCOME_NUMERIC_FEATURES:
        _numeric_values_with_missing(columns[name], name)
    age, age_missing = _numeric_values_with_missing(columns["AGEP"], "AGEP")
    hours, hours_missing = _numeric_values_with_missing(columns["WKHP"], "WKHP")
    if age_missing.any() or np.any(age <= 16.0):
        raise ValueError("guarded rows must already satisfy AGEP > 16")
    if hours_missing.any() or np.any(hours <= 0.0):
        raise ValueError("guarded rows must already satisfy WKHP > 0")

    normalized_codes = _normalize_valid_category_codes(valid_category_codes)
    if normalized_codes is None:
        raise AssertionError("valid category codes are required")
    for name in ACS_INCOME_CATEGORICAL_FEATURES:
        categorical = _categorical_values(columns[name], name)
        observed = set(int(value) for value in categorical.codes[~categorical.missing])
        invalid = sorted(observed - set(normalized_codes[name]))
        if invalid:
            raise ValueError(
                f"{name} contains codes absent from the official dictionary: "
                + ", ".join(str(value) for value in invalid[:10])
            )

    return _GuardedArrayBundle(
        inputs_raw=np.array(inputs_raw, dtype=np.float64, copy=True, order="C"),
        targets=np.array(targets, dtype=np.uint8, copy=True, order="C"),
        sample_weights=np.array(sample_weights, dtype=np.float64, copy=True, order="C"),
        person_tokens=np.array(person_tokens, dtype=np.uint8, copy=True, order="C"),
        household_tokens=np.array(
            household_tokens, dtype=np.uint8, copy=True, order="C"
        ),
    )


def _feature_columns_from_matrix(
    inputs_raw: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        name: inputs_raw[:, index] for index, name in enumerate(ACS_INCOME_FEATURES)
    }


def _required_integer_column(frame: Any, name: str) -> np.ndarray:
    categorical = _categorical_column(frame, name)
    if categorical.missing.any():
        raise ValueError(f"{name} must not contain missing values")
    return categorical.codes


def _parse_optional_number(value: Any, name: str) -> Optional[float]:
    if value is None or value is np.ma.masked:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in {"nan", "na", "<na>"}:
            return None
        value = stripped
    elif str(value).strip().lower() == "<na>":
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{name} must contain numeric values or missing entries"
        ) from error
    if math.isnan(converted):
        return None
    if not math.isfinite(converted):
        raise ValueError(f"{name} must contain finite values or missing entries")
    return converted


def _household_ids(frame: Any) -> tuple[str, ...]:
    values = _column_to_numpy(frame, ACS_INCOME_HOUSEHOLD)
    household_ids: list[str] = []
    for value in values:
        if not isinstance(value, (str, np.str_)):
            raise ValueError("SERIALNO must contain string identifiers")
        normalized = str(value).strip()
        if _SERIALNO_PATTERN.fullmatch(normalized) is None:
            raise ValueError("SERIALNO must match the registered 2018 PUMS format")
        household_ids.append(normalized)
    return tuple(household_ids)


def _household_keys(frame: Any) -> tuple[str, ...]:
    states = _required_integer_column(frame, ACS_INCOME_STATE)
    return tuple(
        f"{int(state):02d}:{serial}"
        for state, serial in zip(states, _household_ids(frame))
    )


def _person_keys(frame: Any) -> tuple[str, ...]:
    return tuple(
        f"{household}:{int(order):03d}"
        for household, order in zip(
            _household_keys(frame),
            _required_integer_column(frame, ACS_INCOME_PERSON_ORDER),
        )
    )


def _opaque_identifier_token(prefix: str, clear_key: str) -> bytes:
    return hashlib.sha256((prefix + clear_key).encode("utf-8")).digest()


def _opaque_identifier_tokens(prefix: str, clear_keys: Sequence[str]) -> Tensor:
    matrix = np.empty((len(clear_keys), 32), dtype=np.uint8)
    for index, clear_key in enumerate(clear_keys):
        matrix[index] = np.frombuffer(
            _opaque_identifier_token(prefix, clear_key), dtype=np.uint8
        )
    return torch.from_numpy(matrix)


def household_hash_bucket(household_key: str) -> int:
    """Return the registered 0--9999 bucket for a canonical household key."""

    if not isinstance(household_key, str):
        raise TypeError("household_key must be a string")
    if not household_key or household_key.strip() != household_key:
        raise ValueError("household_key must be a nonempty canonical string")
    payload = (_CA_SPLIT_PREFIX + household_key).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    integer = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return integer % 10_000


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0 or values.shape != weights.shape:
        raise ValueError("weighted median requires nonempty aligned values")
    order = np.argsort(values, kind="stable")
    ordered_values = values[order]
    ordered_weights = weights[order]
    cutoff = 0.5 * math.fsum(float(value) for value in ordered_weights)
    cumulative = 0.0
    for value, weight in zip(ordered_values, ordered_weights):
        cumulative += float(weight)
        if cumulative >= cutoff:
            return float(value)
    raise AssertionError("positive finite weights must reach median cutoff")


def _derived_feature_layout(
    model_features: Sequence[str],
    categories: Mapping[str, Sequence[int]],
) -> tuple[tuple[str, ...], dict[str, tuple[int, ...]]]:
    names: list[str] = []
    groups: dict[str, tuple[int, ...]] = {}
    for raw_name in model_features:
        start = len(names)
        if raw_name in ACS_INCOME_NUMERIC_FEATURES:
            names.append(raw_name)
            names.append(f"{raw_name}=__MISSING__")
        else:
            values = categories.get(raw_name)
            if not values:
                raise ValueError(f"no fitted categories for {raw_name}")
            names.extend(f"{raw_name}={value}" for value in values)
            names.append(f"{raw_name}=__MISSING__")
            names.append(f"{raw_name}=__UNKNOWN__")
        groups[raw_name] = tuple(range(start, len(names)))
    return tuple(names), groups


def _relu_mlp_widths(model: nn.Sequential) -> tuple[int, ...]:
    if not isinstance(model, nn.Sequential):
        raise TypeError("model must be an nn.Sequential")
    modules = list(model.children())
    if not modules or len(modules) % 2 == 0:
        raise ValueError("model must be Linear, ReLU, ..., Linear")
    linears: list[nn.Linear] = []
    for index, module in enumerate(modules):
        expected = nn.Linear if index % 2 == 0 else nn.ReLU
        if type(module) is not expected:
            raise TypeError(f"model module {index} must be exactly {expected.__name__}")
        if isinstance(module, nn.Linear):
            if linears and linears[-1].out_features != module.in_features:
                raise ValueError("model Linear widths are incompatible")
            linears.append(module)
    reference = linears[0].weight
    if reference.dtype not in _DTYPE_NAMES:
        raise TypeError("model dtype must be torch.float32 or torch.float64")
    for layer in linears[1:]:
        if layer.weight.dtype != reference.dtype:
            raise TypeError("all model layers must have the same dtype")
        if layer.weight.device != reference.device:
            raise ValueError("all model layers must have the same device")
    return (linears[0].in_features, *(layer.out_features for layer in linears))


def _validate_batch(batch: ACSIncomeBatch, input_width: int, name: str) -> None:
    if not isinstance(batch, ACSIncomeBatch):
        raise TypeError(f"{name} must be an ACSIncomeBatch")
    if (
        batch.inputs.ndim != 2
        or batch.inputs.shape[1] != input_width
        or len(batch.inputs) == 0
    ):
        raise ValueError(f"{name} inputs have an invalid shape")
    if batch.targets.shape != (len(batch.inputs),):
        raise ValueError(f"{name} targets have an invalid shape")
    if batch.sample_weights.shape != (len(batch.inputs),):
        raise ValueError(f"{name} sample weights have an invalid shape")
    for token_name, tokens in (
        ("person_tokens", batch.person_tokens),
        ("household_tokens", batch.household_tokens),
    ):
        if (
            not isinstance(tokens, Tensor)
            or tokens.dtype != torch.uint8
            or tokens.device.type != "cpu"
            or tokens.shape != (len(batch.inputs), 32)
        ):
            raise ValueError(
                f"{name} {token_name} must be CPU uint8 with shape (n, 32)"
            )
    if torch.unique(batch.person_tokens, dim=0).shape[0] != len(batch.inputs):
        raise ValueError(f"{name} person_tokens must be unique")
    if not batch.inputs.is_floating_point():
        raise TypeError(f"{name} inputs must be floating point")
    if batch.targets.dtype != torch.long:
        raise TypeError(f"{name} targets must use torch.long class indices")
    if not batch.sample_weights.is_floating_point():
        raise TypeError(f"{name} sample weights must be floating point")
    if (
        not torch.isfinite(batch.inputs).all()
        or not torch.isfinite(batch.targets).all()
        or not torch.isfinite(batch.sample_weights).all()
    ):
        raise ValueError(f"{name} batch contains non-finite values")
    if not torch.all((batch.targets == 0) | (batch.targets == 1)):
        raise ValueError(f"{name} targets must be binary")
    if torch.any(batch.sample_weights < 1):
        raise ValueError(f"{name} sample weights must be at least one")


def _assert_batches_disjoint(
    train: ACSIncomeBatch,
    validation: ACSIncomeBatch,
) -> None:
    for token_name in ("person_tokens", "household_tokens"):
        train_tokens = getattr(train, token_name)
        validation_tokens = getattr(validation, token_name)
        train_rows = {
            bytes(row.numpy().tobytes()) for row in train_tokens.unbind(dim=0)
        }
        if any(
            bytes(row.numpy().tobytes()) in train_rows
            for row in validation_tokens.unbind(dim=0)
        ):
            raise ValueError(f"train and validation {token_name} must be disjoint")


def _batch_on_model(
    batch: ACSIncomeBatch, parameter: nn.Parameter
) -> tuple[Tensor, Tensor, Tensor]:
    return (
        batch.inputs.to(device=parameter.device, dtype=parameter.dtype),
        batch.targets.to(device=parameter.device, dtype=torch.long),
        batch.sample_weights.to(device=parameter.device, dtype=parameter.dtype),
    )


def _weighted_cross_entropy(
    model: nn.Sequential,
    inputs: Tensor,
    targets: Tensor,
    weights: Tensor,
    batch_size: int,
) -> float:
    model.eval()
    weighted_sum = 0.0
    weight_sum = 0.0
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            stop = min(start + batch_size, len(inputs))
            selected_inputs = inputs[start:stop]
            selected_targets = targets[start:stop]
            selected_weights = weights[start:stop]
            losses = F.cross_entropy(
                model(selected_inputs), selected_targets, reduction="none"
            )
            weighted_sum += float(torch.sum(losses * selected_weights).item())
            weight_sum += float(torch.sum(selected_weights).item())
    result = weighted_sum / weight_sum
    if not math.isfinite(result):
        raise RuntimeError("non-finite ACSIncome evaluation loss")
    return result


def _model_frozen_zero_indices(
    model: nn.Sequential, input_width: int
) -> tuple[int, ...]:
    raw = getattr(model, "_acs_frozen_zero_input_indices", ())
    if not isinstance(raw, tuple) or any(
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value >= input_width
        for value in raw
    ):
        raise ValueError("model has invalid frozen-zero input metadata")
    if tuple(sorted(set(raw))) != raw:
        raise ValueError("model frozen-zero input indices must be sorted and unique")
    return raw


def _project_frozen_input_weights(model: nn.Sequential, indices: Sequence[int]) -> None:
    if not indices:
        return
    first = model[0]
    if not isinstance(first, nn.Linear):
        raise AssertionError("validated ReLU MLP must start with Linear")
    with torch.no_grad():
        first.weight[:, list(indices)] = 0.0


def _assert_frozen_input_weights_zero(
    model: nn.Sequential, indices: Sequence[int]
) -> None:
    if not indices:
        return
    first = model[0]
    if not isinstance(first, nn.Linear):
        raise AssertionError("validated ReLU MLP must start with Linear")
    if torch.count_nonzero(first.weight[:, list(indices)]).item() != 0:
        raise ValueError("model frozen-zero first-layer weights are not exactly zero")


def _cpu_state_dict(model: nn.Sequential) -> dict[str, Tensor]:
    return {
        name: value.detach().to(device="cpu").contiguous().clone()
        for name, value in model.state_dict().items()
    }


def _atomic_torch_save(state: dict[str, Tensor], destination: Path) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(state, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json_save(payload: dict[str, Any], destination: Path) -> None:
    serialized = (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _json_object(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    try:
        serialized = json.dumps(dict(value), allow_nan=False)
        restored = json.loads(serialized)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{name} must contain finite JSON-compatible values"
        ) from error
    if not isinstance(restored, dict):
        raise ValueError(f"{name} must serialize to a JSON object")
    return restored


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite real number")
    try:
        converted = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a finite real number") from error
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


__all__ = [
    "ACS_INCOME_CATEGORICAL_FEATURES",
    "ACS_INCOME_FEATURES",
    "ACS_INCOME_HOUSEHOLD",
    "ACS_INCOME_NUMERIC_FEATURES",
    "ACS_INCOME_PERSON_ORDER",
    "ACS_INCOME_PROTECTED_ATTRIBUTES",
    "ACS_INCOME_REQUIRED_COLUMNS",
    "ACS_INCOME_STATE",
    "ACS_INCOME_TARGET",
    "ACS_INCOME_THRESHOLD",
    "ACS_INCOME_WEIGHT",
    "ACSIncomeBatch",
    "ACSIncomeModelBundle",
    "ACSIncomePreprocessor",
    "HouseholdSplit",
    "TrainingResult",
    "acs_income_population_mask",
    "build_acs_income_mlp",
    "build_exact_relu_mlp",
    "filter_acs_income_population",
    "household_hash_bucket",
    "household_hash_split",
    "load_acs_2018_category_codes",
    "load_acs_income_model",
    "save_acs_income_model",
    "train_relu_mlp",
    "validate_acs_income_frame",
]
