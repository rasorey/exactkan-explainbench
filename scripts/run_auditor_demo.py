#!/usr/bin/env python3
"""Generate a complete Exact-KAN audit on a planted-bias example."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import Tensor, nn

from exact_kan import (
    AuditConfig,
    audit_model,
    generate_audit_report,
    write_audit_json,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the fast auditor on a deterministic synthetic ReLU model "
            "with a planted protected-group proxy."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts/auditor-demo-v0.1.0",
    )
    parser.add_argument("--samples", type=int, default=1200)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20_260_817)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _dataset(samples: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    if samples < 40:
        raise ValueError("samples must be at least 40")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    group = (torch.arange(samples) % 2).long()
    merit = torch.randn(samples, generator=generator, dtype=torch.float64)
    evidence = torch.randn(samples, generator=generator, dtype=torch.float64)
    proxy = group.double() + 0.12 * torch.randn(
        samples, generator=generator, dtype=torch.float64
    )
    noise_1 = torch.randn(samples, generator=generator, dtype=torch.float64)
    noise_2 = torch.randn(samples, generator=generator, dtype=torch.float64)
    inputs = torch.stack((merit, evidence, proxy, noise_1, noise_2), dim=1)
    # The reference target deliberately excludes both group and proxy.
    targets = (1.4 * merit + 0.7 * evidence > 0).long()
    return inputs, targets, group


def _model() -> nn.Sequential:
    """Return a fixed trained-like model that improperly uses the proxy."""

    dtype = torch.float64
    first = nn.Linear(5, 6, dtype=dtype)
    output = nn.Linear(6, 1, dtype=dtype)
    with torch.no_grad():
        first.weight.zero_()
        first.bias.fill_(1.5)
        # Positive/negative hinges preserve signed evidence over the demo range.
        first.weight[0, 0] = 1.0
        first.weight[1, 0] = -1.0
        first.weight[2, 1] = 1.0
        first.weight[3, 1] = -1.0
        first.weight[4, 2] = 1.0
        first.weight[5, 4] = 1.0
        output.weight.copy_(
            torch.tensor([[1.4, -1.4, 0.7, -0.7, 2.1, 0.05]], dtype=dtype)
        )
        output.bias.fill_(-4.3)
    return nn.Sequential(first, nn.ReLU(), output).eval()


def main() -> None:
    arguments = _parse_args()
    output_dir = arguments.output_dir.resolve()
    json_path = output_dir / "audit.json"
    html_path = output_dir / "informe_auditoria.html"
    if not arguments.overwrite and (json_path.exists() or html_path.exists()):
        raise FileExistsError(f"refusing to overwrite existing audit in {output_dir}")

    inputs, targets, group = _dataset(arguments.samples, arguments.seed)
    result = audit_model(
        _model(),
        inputs,
        feature_names=(
            "mérito",
            "evidencia_relevante",
            "proxy_grupo",
            "ruido_1",
            "ruido_2",
        ),
        targets=targets,
        sensitive_features={"grupo_protegido": group},
        config=AuditConfig(
            local_samples=12,
            top_features=5,
            max_global_samples=arguments.samples,
            max_validation_samples=min(512, arguments.samples),
            bootstrap_replicates=arguments.bootstrap_replicates,
            seed=arguments.seed,
        ),
    )
    write_audit_json(result, json_path, overwrite=arguments.overwrite)
    artifacts = generate_audit_report(
        result.to_dict(),
        output_dir,
        title="Auditor Exact-KAN — demostración con proxy sembrado",
    )

    top_proxy = result.proxies["attributes"][0]["top_input_candidates"][0]
    fairness = result.fairness
    if fairness is None:
        raise AssertionError("the demo must include a fairness audit")
    selection_gap = fairness["intersectional"]["disparities"]
    selection_gap = next(
        item["gap"] for item in selection_gap if item["metric"] == "selection_rate"
    )
    print(f"JSON: {json_path}")
    print(f"HTML: {artifacts.html_path}")
    print(f"Backend: {result.summary['backend']}")
    print(
        "Equivalencia observada (máx. abs.): "
        f"{result.validation['output_max_abs_error']:.3e}"
    )
    print(
        "Completitud IG (máx. abs.): "
        f"{result.validation['path_completeness_max_abs_error']:.3e}"
    )
    print(f"Gap de selección: {selection_gap:.3f}")
    print(
        "Candidato heurístico a proxy mejor clasificado: "
        f"{top_proxy['feature_name']} "
        f"(score={top_proxy['proxy_candidate_score']:.3f})"
    )
    if not artifacts.matplotlib_available:
        print(
            "Aviso: Matplotlib no está instalado; el HTML conserva tablas "
            "completas pero no incluye PNG."
        )


if __name__ == "__main__":
    main()
