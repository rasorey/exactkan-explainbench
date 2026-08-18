"""Exact, bidirectional prototypes for ReLU MLPs and piecewise-linear KANs."""

from .audit import (
    AuditConfig,
    AuditResult,
    audit_model,
    categorical_group_association,
    categorical_toggle_metrics,
    write_audit_json,
)
from .audit_report import AuditReportArtifacts, generate_audit_report
from .adult_auditor_benchmark import (
    AdultAuditorBenchmarkArtifacts,
    run_adult_auditor_benchmark,
)
from .controlled_proxy import (
    append_ignored_features,
    generate_controlled_proxy,
    generate_hashed_categorical_proxy,
    generate_matched_binary_proxy,
    inject_exact_categorical_margin_channel,
    inject_exact_margin_channel,
)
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
from .fairness import (
    BinaryWilsonIntervals,
    BinaryFairnessAudit,
    BinaryMetrics,
    BootstrapFairnessAudit,
    WilsonInterval,
    audit_binary_subgroups,
    binary_wilson_intervals,
    bootstrap_binary_subgroups,
    compute_binary_metrics,
    compute_binary_wilson_intervals,
    effective_sample_size,
    wilson_score_interval,
)
from .openxai_adapter import (
    MinMaxTransform,
    OpenXAIGaussianBundle,
    load_openxai_gaussian,
)
from .openxai_adult import (
    ADULT_FEATURE_NAMES,
    OpenXAIAdultBundle,
    load_openxai_adult,
)
from .openxai_pilot import (
    run_openxai_gaussian_pilot,
    write_pilot_report,
)
from .path_explain import (
    DeepExactPathExplanation,
    ExactPathExplanation,
    PathBoundaryAmbiguityError,
    explain_relu_kan_paths_exact,
    explain_relu_mlp_paths_exact,
    explain_two_layer_relu_paths_exact,
)
from .regions import (
    AffineRegionCertificate,
    RegionBoundary,
    certify_affine_regions,
)
from .verification import EquivalenceReport, compare_models

__all__ = [
    "AffineRegionCertificate",
    "ADULT_FEATURE_NAMES",
    "AdultAuditorBenchmarkArtifacts",
    "AuditConfig",
    "AuditReportArtifacts",
    "AuditResult",
    "BinaryFairnessAudit",
    "BinaryMetrics",
    "BinaryWilsonIntervals",
    "BootstrapFairnessAudit",
    "EquivalenceReport",
    "DeepExactPathExplanation",
    "ExactPathExplanation",
    "FeatureSummary",
    "GlobalFeatureExplanation",
    "LayerTrace",
    "LocalAffineExplanation",
    "MinMaxTransform",
    "OpenXAIGaussianBundle",
    "OpenXAIAdultBundle",
    "PathBoundaryAmbiguityError",
    "DatasetBuildResult",
    "PiecewiseLinearKAN",
    "PiecewiseLinearKANLayer",
    "RegionBoundary",
    "WilsonInterval",
    "certify_affine_regions",
    "audit_binary_subgroups",
    "audit_model",
    "categorical_group_association",
    "categorical_toggle_metrics",
    "append_ignored_features",
    "binary_wilson_intervals",
    "bootstrap_binary_subgroups",
    "compare_models",
    "compute_binary_metrics",
    "compute_binary_wilson_intervals",
    "effective_sample_size",
    "build_t5_explainbench",
    "explain_global_features",
    "explain_relu_kan_paths_exact",
    "explain_relu_mlp_paths_exact",
    "explain_two_layer_relu_paths_exact",
    "generate_audit_report",
    "generate_controlled_proxy",
    "generate_hashed_categorical_proxy",
    "generate_matched_binary_proxy",
    "inject_exact_categorical_margin_channel",
    "inject_exact_margin_channel",
    "kan_to_mlp",
    "load_openxai_gaussian",
    "load_openxai_adult",
    "local_affine_explanation",
    "mlp_to_kan",
    "run_openxai_gaussian_pilot",
    "run_adult_auditor_benchmark",
    "trace_kan",
    "verify_dataset_checksums",
    "write_audit_json",
    "write_pilot_report",
    "wilson_score_interval",
]
