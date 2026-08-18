#!/usr/bin/env python3
"""Audit a trusted PyTorch model factory against arrays stored in NPZ."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch import Tensor, nn

from exact_kan import (
    AuditConfig,
    audit_model,
    generate_audit_report,
    write_audit_json,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit a pretrained PyTorch model. The trusted factory must be "
            "specified as package.module:function and return nn.Module."
        )
    )
    parser.add_argument("--model-factory", required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional state_dict checkpoint loaded with weights_only=True.",
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--inputs-key", default="X")
    parser.add_argument("--targets-key")
    parser.add_argument(
        "--sensitive",
        action="append",
        default=[],
        metavar="NAME=NPZ_KEY",
        help="Protected attribute mapping; repeat for intersections.",
    )
    parser.add_argument("--feature-names", type=Path)
    parser.add_argument("--baseline-key")
    parser.add_argument(
        "--baseline-strategy", choices=("zero", "mean", "median"), default="median"
    )
    parser.add_argument("--output-index", type=int, default=0)
    parser.add_argument("--positive-class-index", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--outputs-are-probabilities", action="store_true")
    parser.add_argument("--no-binary-margin", action="store_true")
    parser.add_argument("--local-samples", type=int, default=12)
    parser.add_argument("--top-features", type=int, default=10)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--ig-steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20_260_817)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument(
        "--dtype", choices=("preserve", "float32", "float64"), default="preserve"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--title", default="Informe de auditoría Exact-KAN")
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _load_factory(specification: str) -> Callable[[], nn.Module]:
    if ":" not in specification:
        raise ValueError("model factory must use package.module:function")
    module_name, function_name = specification.rsplit(":", 1)
    if not module_name or not function_name:
        raise ValueError("model factory must use package.module:function")
    working_directory = str(Path.cwd())
    if working_directory not in sys.path:
        sys.path.insert(0, working_directory)
    module = importlib.import_module(module_name)
    factory = getattr(module, function_name, None)
    if not callable(factory):
        raise TypeError(f"{specification!r} does not resolve to a callable")
    return factory


def _unwrap_state_dict(payload: Any) -> Mapping[str, Tensor]:
    if isinstance(payload, Mapping) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint must contain a state_dict mapping")
    if not all(isinstance(key, str) for key in payload):
        raise TypeError("state_dict keys must be strings")
    if not all(isinstance(value, Tensor) for value in payload.values()):
        raise TypeError("state_dict values must be tensors")
    return payload


def _parse_sensitive(specifications: list[str]) -> dict[str, str]:
    result = {}
    for specification in specifications:
        if "=" not in specification:
            raise ValueError("--sensitive must use NAME=NPZ_KEY")
        name, key = specification.split("=", 1)
        if not name or not key:
            raise ValueError("--sensitive must use NAME=NPZ_KEY")
        if name in result:
            raise ValueError(f"duplicate sensitive attribute {name!r}")
        result[name] = key
    return result


def _select_device(name: str, dtype: torch.dtype) -> torch.device:
    if name != "auto":
        device = torch.device(name)
        if name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if name == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        if name == "mps" and dtype == torch.float64:
            raise RuntimeError(
                "MPS does not support float64; use --dtype float32 or --device cpu"
            )
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and dtype != torch.float64:
        return torch.device("mps")
    return torch.device("cpu")


def _load_feature_names(path: Path, width: int) -> list[str]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("feature-names JSON must contain a list of strings")
    if len(value) != width:
        raise ValueError("feature-names length must match input width")
    return value


def main() -> None:
    arguments = _parse_args()
    destination = arguments.output_dir.resolve()
    json_path = destination / "audit.json"
    html_path = destination / "informe_auditoria.html"
    if not arguments.overwrite and (json_path.exists() or html_path.exists()):
        raise FileExistsError(f"refusing to overwrite existing audit in {destination}")

    factory = _load_factory(arguments.model_factory)
    model = factory()
    if not isinstance(model, nn.Module):
        raise TypeError("model factory must return torch.nn.Module")
    if arguments.checkpoint is not None:
        payload = torch.load(
            arguments.checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(_unwrap_state_dict(payload), strict=True)

    if arguments.dtype == "float64":
        model = model.double()
    elif arguments.dtype == "float32":
        model = model.float()
    parameter = next(model.parameters(), None)
    dtype = torch.float64 if parameter is None else parameter.dtype
    device = _select_device(arguments.device, dtype)
    model = model.to(device).eval()

    sensitive_keys = _parse_sensitive(arguments.sensitive)
    with np.load(arguments.data, allow_pickle=False) as archive:
        if arguments.inputs_key not in archive:
            raise KeyError(f"missing inputs key {arguments.inputs_key!r}")
        inputs = torch.as_tensor(
            np.asarray(archive[arguments.inputs_key]), dtype=dtype, device=device
        )
        targets = (
            None
            if arguments.targets_key is None
            else torch.as_tensor(np.asarray(archive[arguments.targets_key]))
        )
        sensitive = {
            name: torch.as_tensor(np.asarray(archive[key]))
            for name, key in sensitive_keys.items()
        }
        baseline = (
            None
            if arguments.baseline_key is None
            else torch.as_tensor(
                np.asarray(archive[arguments.baseline_key]),
                dtype=dtype,
                device=device,
            )
        )

    feature_names = (
        None
        if arguments.feature_names is None
        else _load_feature_names(arguments.feature_names, inputs.shape[1])
    )
    result = audit_model(
        model,
        inputs,
        feature_names=feature_names,
        baseline=baseline,
        targets=targets,
        sensitive_features=sensitive or None,
        config=AuditConfig(
            output_index=arguments.output_index,
            positive_class_index=arguments.positive_class_index,
            classification_threshold=arguments.threshold,
            outputs_are_logits=not arguments.outputs_are_probabilities,
            explain_binary_margin=not arguments.no_binary_margin,
            baseline_strategy=arguments.baseline_strategy,
            top_features=arguments.top_features,
            local_samples=arguments.local_samples,
            approximate_ig_steps=arguments.ig_steps,
            bootstrap_replicates=arguments.bootstrap_replicates,
            seed=arguments.seed,
        ),
    )
    write_audit_json(result, json_path, overwrite=arguments.overwrite)
    artifacts = generate_audit_report(
        result.to_dict(),
        destination,
        title=arguments.title,
        generate_charts=not arguments.no_charts,
    )

    print(f"JSON: {json_path}")
    print(f"HTML: {artifacts.html_path}")
    print(f"Backend: {result.summary['backend']}")
    print(f"Estado técnico: {result.summary['technical_status']}")
    for finding in result.summary["key_findings"]:
        print(f"- {finding}")


if __name__ == "__main__":
    main()
