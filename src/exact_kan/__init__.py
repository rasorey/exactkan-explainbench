"""Exact, bidirectional prototypes for ReLU MLPs and piecewise-linear KANs."""

from .conversion import kan_to_mlp, mlp_to_kan
from .dataset_builder import (
    DatasetBuildResult,
    build_t5_explainbench,
    verify_dataset_checksums,
)
from .explain import (
    FeatureSummary,
    GlobalFeatureExplanation,
    LayerTrace,
    LocalAffineExplanation,
    explain_global_features,
    local_affine_explanation,
    trace_kan,
)
from .layers import PiecewiseLinearKAN, PiecewiseLinearKANLayer
from .path_explain import (
    ExactPathExplanation,
    explain_two_layer_relu_paths_exact,
)
from .verification import EquivalenceReport, compare_models

__all__ = [
    "EquivalenceReport",
    "ExactPathExplanation",
    "FeatureSummary",
    "GlobalFeatureExplanation",
    "LayerTrace",
    "LocalAffineExplanation",
    "DatasetBuildResult",
    "PiecewiseLinearKAN",
    "PiecewiseLinearKANLayer",
    "compare_models",
    "build_t5_explainbench",
    "explain_global_features",
    "explain_two_layer_relu_paths_exact",
    "kan_to_mlp",
    "local_affine_explanation",
    "mlp_to_kan",
    "trace_kan",
    "verify_dataset_checksums",
]
