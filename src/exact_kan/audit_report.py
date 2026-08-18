"""Accessible HTML reports for Exact-KAN interpretation audits.

The module deliberately accepts a plain, JSON-serializable mapping so report
generation stays independent from the experiment that produced the evidence.
Matplotlib is optional: when it cannot be imported, the complete HTML report
is still generated without image references.
"""

from __future__ import annotations

import html
import json
import math
import os
import tempfile
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union
from urllib.parse import urlparse


PathLike = Union[str, os.PathLike[str]]

_SECTION_ORDER = (
    "summary",
    "local",
    "global",
    "fairness",
    "proxies",
    "validation",
    "warnings",
)

_SECTION_LABELS = {
    "summary": "Resumen ejecutivo",
    "local": "Explicación local",
    "global": "Análisis global",
    "fairness": "Equidad",
    "proxies": "Variables proxy",
    "validation": "Validación y fidelidad",
    "warnings": "Advertencias",
    "additional": "Datos adicionales",
}

_FIELD_LABELS = {
    "absolute_tolerance": "Tolerancia absoluta",
    "active_boundary_count": "Fronteras activas",
    "accuracy": "Exactitud",
    "agreement": "Concordancia",
    "algebraic_equivalence": "Equivalencia algebraica",
    "attribute": "Atributo",
    "attribute_names": "Atributos",
    "attributes": "Atributos analizados",
    "attribution": "Atribución",
    "attributions": "Atribuciones",
    "backend": "Motor de análisis",
    "baseline": "Referencia",
    "baseline_strategy": "Estrategia de referencia",
    "bootstrap": "Remuestreo bootstrap",
    "brier": "Puntuación de Brier",
    "case_count": "Casos mostrados",
    "cases": "Casos locales",
    "centered_local_contribution": "Contribución local centrada",
    "class": "Clase",
    "class_name": "Clase",
    "classification_threshold": "Umbral de clasificación",
    "confidence": "Confianza",
    "confidence_level": "Nivel de confianza",
    "count": "Cantidad",
    "coverage": "Cobertura",
    "created_utc": "Fecha de creación (UTC)",
    "description": "Descripción",
    "disparities": "Diferencias entre grupos",
    "difference": "Diferencia",
    "estimate": "Estimación",
    "error": "Error",
    "errors": "Errores",
    "exact": "Explicación exacta",
    "exact_backend_rejection_reason": "Motivo para no usar el motor exacto",
    "exactness": "Tipo de equivalencia",
    "evaluated_feature_count": "Características evaluadas",
    "evaluated_sample_count": "Muestras evaluadas",
    "explained_scalar": "Salida explicada",
    "explanation_fidelity_status": "Estado de fidelidad de la explicación",
    "explanation_invariance_check": "Comprobación de invariancia de la explicación",
    "false_negative_rate": "Tasa de falsos negativos",
    "false_positive_rate": "Tasa de falsos positivos",
    "feature": "Característica",
    "feature_count": "Número de características",
    "feature_index": "Índice de característica",
    "feature_name": "Característica",
    "feature_selection_rule": "Regla de selección de características",
    "features": "Características",
    "fairness_evidence_level": "Nivel de evidencia sobre equidad",
    "fidelity": "Fidelidad",
    "fnr": "Tasa de falsos negativos (FNR)",
    "fpr": "Tasa de falsos positivos (FPR)",
    "gap": "Brecha absoluta",
    "group": "Grupo",
    "group_association_eta": "Asociación con el grupo (eta)",
    "group_association": "Asociación con el grupo",
    "weighted_group_association": "Asociación ponderada con el grupo",
    "group_count": "Número de grupos",
    "groups": "Grupos",
    "ig_sum": "Suma de Integrated Gradients",
    "importance": "Importancia",
    "index": "Índice",
    "input_vjp_max_abs_error": "Error absoluto máximo del VJP de entrada",
    "input_vjp_max_rel_error": "Error relativo máximo del VJP de entrada",
    "integrated_gradient": "Integrated Gradients (IG)",
    "intersectional": "Análisis interseccional",
    "intersectional_note": "Nota sobre el análisis interseccional",
    "is_parity_test": "Es un contraste de paridad",
    "interpretation": "Interpretación",
    "key_findings": "Hallazgos principales",
    "label": "Etiqueta",
    "limitations": "Limitaciones",
    "lower": "Límite inferior",
    "local_coefficient": "Coeficiente local",
    "local_reconstruction_max_abs_error": "Error máximo de reconstrucción local",
    "max_abs_error": "Error absoluto máximo",
    "max_rel_error": "Error relativo máximo",
    "maximum": "Máximo",
    "maximum_group": "Grupo con el máximo",
    "mean": "Media",
    "mean_abs_centered_contribution": "Media de la contribución centrada absoluta",
    "mean_abs_local_coefficient": "Media del coeficiente local absoluto",
    "mean_centered_contribution": "Media de la contribución local centrada",
    "mean_local_coefficient": "Media del coeficiente local",
    "method": "Método",
    "metrics": "Métricas",
    "median": "Mediana",
    "metric": "Métrica",
    "minimum": "Mínimo",
    "minimum_group": "Grupo con el mínimo",
    "model": "Modelo",
    "model_class": "Clase del modelo",
    "name": "Nombre",
    "n": "Tamaño de muestra",
    "negatives": "Casos negativos reales",
    "normalized_influence": "Influencia normalizada",
    "normalized_direct_intervention": "Intervención directa normalizada",
    "npv": "Valor predictivo negativo (NPV)",
    "numerator": "Casos favorables",
    "denominator": "Soporte del denominador",
    "observed_rows": "Filas verificadas",
    "omitted_feature_count": "Características omitidas",
    "output_count": "Número de salidas",
    "output_max_abs_error": "Error absoluto máximo de salida",
    "output_max_rel_error": "Error relativo máximo de salida",
    "overall": "Resultados globales",
    "parameter_count": "Número de parámetros",
    "path_breakpoints": "Puntos de cambio del camino",
    "path_completeness_max_abs_error": "Error máximo de completitud de IG",
    "path_interval_count": "Intervalos del camino",
    "passed": "Superado",
    "positive_class_index": "Clase positiva",
    "positive_measure_boundary_segments": "Segmentos de frontera con medida positiva",
    "positives": "Casos positivos reales",
    "prediction": "Predicción",
    "predictive_evaluation_status": "Estado de evaluación predictiva",
    "predictive_metrics": "Métricas predictivas globales",
    "prediction_positive_rate": "Tasa de predicciones positivas",
    "predicted_label": "Clase predicha",
    "prevalence": "Prevalencia",
    "protected_attributes": "Atributos protegidos",
    "probability": "Probabilidad",
    "proxy": "Variable proxy",
    "proxy_candidate_score": "Score compuesto de proxy",
    "absolute_margin_proxy_score": "Asociación × cambio absoluto del margen",
    "weighted_absolute_margin_proxy_score": (
        "Asociación × cambio absoluto ponderado del margen"
    ),
    "absolute_margin_proxy_score_method": "Intervención usada en el score absoluto",
    "absolute_score_definition": "Definición del score absoluto",
    "weighted_absolute_margin_proxy_score_association_basis": (
        "Base de asociación del score ponderado"
    ),
    "baseline_intervention_mean_abs_explained_scalar_change": (
        "Cambio medio absoluto del escalar explicado al intervenir"
    ),
    "baseline_intervention_mean_abs_score_change": "Cambio absoluto medio al sustituir por la referencia",
    "baseline_intervention_decision_flip_rate": "Tasa de cambio de decisión al sustituir por la referencia",
    "valid_binary_toggle_mean_abs_explained_scalar_change": (
        "Cambio medio absoluto del escalar al alternar la categoría binaria"
    ),
    "valid_binary_toggle_mean_abs_score_change": (
        "Cambio medio absoluto del score al alternar la categoría binaria"
    ),
    "valid_binary_toggle_decision_flip_rate": (
        "Tasa de cambio de decisión al alternar la categoría binaria"
    ),
    "weighted_valid_binary_toggle_mean_abs_explained_scalar_change": (
        "Cambio absoluto ponderado del escalar al alternar la categoría binaria"
    ),
    "weighted_valid_binary_toggle_mean_abs_score_change": (
        "Cambio absoluto ponderado del score al alternar la categoría binaria"
    ),
    "weighted_valid_binary_toggle_decision_flip_rate": (
        "Tasa ponderada de cambio de decisión al alternar la categoría binaria"
    ),
    "raw_outputs": "Salidas brutas",
    "recall": "Sensibilidad",
    "ratio": "Razón mínimo/máximo",
    "round_trip_mismatched_keys": "Tensores diferentes tras el viaje de ida y vuelta",
    "round_trip_state_tensors_equal": "Tensores idénticos tras el viaje de ida y vuelta",
    "sample_id": "Identificador de muestra",
    "sample_index": "Índice de muestra",
    "sample_count": "Tamaño de muestra",
    "schema_version": "Versión del esquema",
    "score": "Puntuación",
    "selection_rate": "Tasa de selección",
    "selection_rule": "Regla de selección de casos",
    "selected": "Casos seleccionados",
    "rejected": "Casos no seleccionados",
    "sensitivity": "Sensibilidad",
    "status": "Estado",
    "support": "Soporte",
    "support_flags": "Avisos de soporte",
    "scope": "Alcance",
    "target": "Clase real",
    "target_encoding": "Codificación de la variable objetivo",
    "target_positive_rate": "Tasa real de casos positivos",
    "technical_status": "Estado técnico",
    "threshold": "Umbral",
    "timings_seconds": "Tiempos de ejecución (segundos)",
    "tnr": "Tasa de verdaderos negativos (TNR)",
    "top_by_contribution": "Orden por contribución",
    "top_by_sensitivity": "Orden por sensibilidad",
    "top_features": "Características principales",
    "top_input_candidates": "Principales candidatos de entrada",
    "tpr": "Tasa de verdaderos positivos (TPR)",
    "trainable_parameter_count": "Parámetros entrenables",
    "true_positives": "Verdaderos positivos",
    "false_positives": "Falsos positivos",
    "true_negatives": "Verdaderos negativos",
    "false_negatives": "Falsos negativos",
    "upper": "Límite superior",
    "valid_groups": "Grupos válidos",
    "valid_resamples": "Remuestras válidas",
    "wilson_intervals": "Intervalos de Wilson",
    "overall_wilson": "Intervalos de Wilson globales",
    "value": "Valor",
    "warning": "Advertencia",
}

_VALUE_LABELS = {
    "algebraically_exact": "Exacta algebraicamente",
    "association_times_direct_baseline_intervention": (
        "Asociación por intervención directa normalizada"
    ),
    "binary_indicator_as_supplied": "Indicador binario suministrado",
    "class_id_equals_positive_class_index": (
        "La clase coincide con el índice de la clase positiva"
    ),
    "exact_relu_kan": "KAN exacta derivada de una red ReLU",
    "exacto_y_validado": "Exacto y validado",
    "not_provided": "No suministrada",
    "observational_subgroup_audit": "Auditoría observacional por subgrupos",
    "percentile_bootstrap_descriptive": "Bootstrap percentil descriptivo",
    "wilson_score": "Intervalo de Wilson",
}

_MAX_CHART_VALUES = 24
_DEFAULT_VALIDATION_TOLERANCE = 1e-12


@dataclass(frozen=True)
class AuditReportArtifacts:
    """Files emitted by :func:`generate_audit_report`."""

    html_path: Path
    chart_paths: tuple[Path, ...]
    matplotlib_available: bool


def generate_audit_report(
    audit: Mapping[str, Any],
    output_dir: PathLike,
    *,
    title: str = "Informe de auditoría de interpretabilidad",
    html_filename: str = "informe_auditoria.html",
    generate_charts: bool = True,
) -> AuditReportArtifacts:
    """Generate an accessible Spanish HTML report and optional PNG charts.

    Parameters
    ----------
    audit:
        JSON-serializable mapping. The recognized top-level sections are
        ``summary``, ``local``, ``global``, ``fairness``, ``proxies``,
        ``validation`` and ``warnings``. Missing sections are rendered as
        explicitly unavailable; additional keys are retained.
    output_dir:
        Directory that will contain the HTML file and all PNG files.
    title:
        Human-readable report title.
    html_filename:
        Basename for the report. Parent traversal and absolute paths are
        rejected so every artifact remains inside ``output_dir``.
    generate_charts:
        If false, skip Matplotlib even when it is installed.

    Returns
    -------
    AuditReportArtifacts
        Absolute paths to the generated artifacts and whether Matplotlib was
        available for this invocation.
    """

    normalized = _normalize_audit(audit)
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")
    _validate_html_filename(html_filename)

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    pyplot = _load_pyplot() if generate_charts else None
    matplotlib_available = pyplot is not None
    chart_paths: list[Path] = []
    charts: dict[str, str] = {}
    if pyplot is not None:
        for section in _SECTION_ORDER:
            if section == "warnings":
                continue
            observations = _section_numeric_observations(
                section,
                normalized.get(section),
                limit=_MAX_CHART_VALUES,
            )
            if not observations:
                continue
            chart_path = destination / f"grafico_{section}.png"
            presentation = _chart_presentation(
                section, normalized.get(section), normalized
            )
            _write_chart(
                pyplot,
                observations,
                chart_path,
                title=presentation["title"],
                x_label=presentation["x_label"],
                unit_interval=presentation["unit_interval"],
                validation_tolerance=presentation["validation_tolerance"],
                intervals=presentation["intervals"],
            )
            chart_paths.append(chart_path)
            charts[section] = chart_path.name

    report_html = build_audit_html(
        normalized,
        title=title.strip(),
        chart_filenames=charts,
        charts_requested=generate_charts,
        matplotlib_available=matplotlib_available,
    )
    html_path = destination / html_filename
    _atomic_write_text(html_path, report_html)
    return AuditReportArtifacts(
        html_path=html_path,
        chart_paths=tuple(chart_paths),
        matplotlib_available=matplotlib_available,
    )


def build_audit_html(
    audit: Mapping[str, Any],
    *,
    title: str = "Informe de auditoría de interpretabilidad",
    chart_filenames: Optional[Mapping[str, str]] = None,
    charts_requested: bool = True,
    matplotlib_available: bool = True,
) -> str:
    """Build the standalone HTML document without writing files.

    ``chart_filenames`` must contain safe basenames relative to the eventual
    HTML file. This helper is useful for testing or embedding the renderer in
    another publication workflow.
    """

    normalized = _normalize_audit(audit)
    charts = dict(chart_filenames or {})
    for section, filename in charts.items():
        if section not in _SECTION_ORDER:
            raise ValueError(f"unknown chart section: {section!r}")
        _validate_relative_asset_name(filename)

    section_links = [
        (
            f"seccion-{section}",
            _SECTION_LABELS[section],
        )
        for section in _SECTION_ORDER
    ]
    additional = {
        key: value for key, value in normalized.items() if key not in _SECTION_ORDER
    }
    if additional:
        section_links.append(("seccion-additional", _SECTION_LABELS["additional"]))

    navigation = "".join(
        f'<li><a href="#{html.escape(anchor)}">{html.escape(label)}</a></li>'
        for anchor, label in section_links
    )
    sections = []
    for section in _SECTION_ORDER:
        sections.append(
            _render_section(
                section,
                normalized.get(section),
                chart_filename=charts.get(section),
                audit=normalized,
            )
        )
    if additional:
        sections.append(
            _render_section(
                "additional",
                additional,
                chart_filename=None,
                audit=normalized,
            )
        )

    chart_notice = ""
    if charts_requested and not matplotlib_available:
        chart_notice = (
            '<p class="notice" role="status">'
            "No se han generado gráficos porque Matplotlib no está "
            "disponible. Todos los datos permanecen accesibles en las "
            "tablas del informe.</p>"
        )
    elif not charts_requested:
        chart_notice = (
            '<p class="notice" role="status">'
            "La generación de gráficos estaba desactivada; todos los datos "
            "se muestran en formato textual.</p>"
        )

    escaped_title = html.escape(title)
    return f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <link rel="icon" href="data:,">
  <title>{escaped_title}</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #17253b;
      --muted: #526273;
      --surface: #ffffff;
      --soft: #eef5f7;
      --line: #b7c7cd;
      --accent: #006b75;
      --accent-dark: #004c54;
      --warning-bg: #fff4ce;
      --warning-border: #8a5b00;
      --focus: #b54100;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--soft);
      color: var(--ink);
      font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
      font-size: 1rem;
      line-height: 1.55;
    }}
    a {{ color: var(--accent-dark); text-decoration-thickness: .12em; }}
    a:focus-visible, summary:focus-visible {{
      outline: .2rem solid var(--focus);
      outline-offset: .2rem;
    }}
    .skip-link {{
      position: absolute;
      left: .75rem;
      top: -5rem;
      z-index: 10;
      padding: .7rem 1rem;
      background: var(--surface);
      border: .15rem solid var(--ink);
    }}
    .skip-link:focus {{ top: .75rem; }}
    header {{
      padding: 2rem max(1rem, calc((100% - 72rem) / 2));
      background: var(--ink);
      color: #ffffff;
    }}
    header h1 {{ max-width: 72rem; margin: 0; font-size: clamp(1.7rem, 4vw, 2.6rem); }}
    nav, main, footer {{ width: min(72rem, calc(100% - 2rem)); margin-inline: auto; }}
    nav {{ padding: 1rem 0; }}
    nav ul {{ display: flex; flex-wrap: wrap; gap: .45rem 1.1rem; padding: 0; list-style: none; }}
    main {{ padding-bottom: 2rem; }}
    section {{
      margin: 1rem 0;
      padding: clamp(1rem, 3vw, 1.6rem);
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: .45rem;
    }}
    section h2 {{ margin-top: 0; color: var(--accent-dark); }}
    .executive-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 17rem), 1fr));
      gap: 1rem;
      margin: 1rem 0;
    }}
    .dimension-card {{ padding: 1rem; border: 1px solid var(--line); border-radius: .4rem; }}
    .dimension-card h3 {{ margin: 0 0 .55rem; font-size: 1.05rem; }}
    .status-line {{ margin: .25rem 0; font-weight: 800; }}
    .status-pass {{ color: #17603a; }}
    .status-review {{ color: #8a3c00; }}
    .status-neutral {{ color: var(--ink); }}
    .signal-list {{ margin: .65rem 0 0; padding-left: 1.25rem; }}
    .warning-section {{ border-left: .45rem solid var(--warning-border); background: var(--warning-bg); }}
    .notice {{ padding: 1rem; background: #e7f1ff; border-left: .35rem solid #235b9b; }}
    .empty {{ color: var(--muted); font-style: italic; }}
    dl {{ margin: 0; }}
    dt {{ margin-top: .75rem; font-weight: 700; }}
    dd {{ margin: .2rem 0 .5rem 1rem; }}
    .audit-details {{ margin-top: 1.25rem; border-top: 1px solid var(--line); padding-top: .8rem; }}
    .audit-details > summary {{ cursor: pointer; color: var(--accent-dark); font-weight: 750; }}
    .audit-details[open] > summary {{ margin-bottom: 1rem; }}
    .table-scroll {{ max-width: 100%; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; margin: .65rem 0; }}
    caption {{ text-align: left; font-weight: 700; padding-bottom: .35rem; }}
    th, td {{ padding: .55rem .65rem; border: 1px solid var(--line); text-align: left; vertical-align: top; }}
    thead th {{ background: #dcebed; }}
    tbody tr:nth-child(even) {{ background: #f6f9fa; }}
    figure {{ margin: 1.25rem 0; }}
    .chart-link {{ display: block; width: fit-content; max-width: 100%; overflow-x: auto; }}
    figure img {{ display: block; width: min(100%, 62rem); height: auto; border: 1px solid var(--line); }}
    figcaption {{ margin-top: .45rem; color: var(--muted); }}
    .mobile-chart-hint {{ display: none; margin: .4rem 0; color: var(--muted); font-size: .92rem; }}
    .scalar-number {{ font-variant-numeric: tabular-nums; }}
    footer {{ padding: 1rem 0 2rem; color: var(--muted); }}
    @media (max-width: 38rem) {{
      dd {{ margin-left: .35rem; }}
      ol, ul {{ padding-left: 1.25rem; }}
      figure img {{ min-width: 43rem; }}
      .mobile-chart-hint {{ display: block; }}
    }}
    @media print {{
      body {{ background: #ffffff; }}
      nav, .skip-link {{ display: none; }}
      section {{ break-inside: avoid; border-color: #777777; }}
      a {{ color: inherit; }}
    }}
  </style>
</head>
<body>
  <a class="skip-link" href="#contenido">Saltar al contenido principal</a>
  <header><h1>{escaped_title}</h1></header>
  <nav aria-label="Secciones del informe"><ul>{navigation}</ul></nav>
  <main id="contenido" tabindex="-1">
    {chart_notice}
    {"".join(sections)}
  </main>
  <footer><p>Informe generado automáticamente a partir de evidencias serializables.</p></footer>
</body>
</html>
"""


def _normalize_audit(audit: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(audit, Mapping):
        raise TypeError("audit must be a mapping")
    try:
        encoded = json.dumps(
            audit,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "audit must be JSON-serializable and contain only finite numbers"
        ) from error
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):
        raise TypeError("audit must serialize to a JSON object")
    return decoded


def _validate_html_filename(filename: str) -> None:
    if not isinstance(filename, str) or not filename:
        raise ValueError("html_filename must be a non-empty basename")
    candidate = Path(filename)
    if candidate.is_absolute() or candidate.name != filename:
        raise ValueError("html_filename must be a basename inside output_dir")
    if candidate.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("html_filename must end in .html or .htm")


def _validate_relative_asset_name(filename: str) -> None:
    if not isinstance(filename, str) or not filename:
        raise ValueError("chart filenames must be non-empty basenames")
    candidate = Path(filename)
    if candidate.is_absolute() or candidate.name != filename:
        raise ValueError("chart filenames must be relative basenames")
    if candidate.suffix.lower() != ".png":
        raise ValueError("chart filenames must end in .png")


def _load_pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        from matplotlib import pyplot
    except Exception:
        return None
    return pyplot


def _numeric_observations(
    value: Any,
    *,
    limit: int,
) -> list[tuple[str, float]]:
    observations: list[tuple[str, float]] = []

    def visit(item: Any, path: tuple[str, ...]) -> None:
        if len(observations) >= limit:
            return
        if isinstance(item, bool) or item is None:
            return
        if isinstance(item, (int, float)):
            number = float(item)
            if math.isfinite(number):
                label = " · ".join(_humanize(part) for part in path)
                observations.append((label or "Valor", number))
            return
        if isinstance(item, Mapping):
            for key, child in item.items():
                visit(child, path + (str(key),))
            return
        if _is_sequence(item):
            for index, child in enumerate(item):
                item_label = _sequence_item_label(child, index)
                visit(child, path + (item_label,))

    visit(value, ())
    return observations


def _section_numeric_observations(
    section: str,
    value: Any,
    *,
    limit: int,
) -> list[tuple[str, float]]:
    """Select comparable, decision-relevant values for known audit schemas.

    The general recursive collector is useful for arbitrary reports, but it
    can mix counts, rates and feature indices on one axis.  These selectors
    keep the generated Exact-KAN charts readable while preserving the generic
    fallback for third-party mappings.
    """

    if not isinstance(value, Mapping):
        return _numeric_observations(value, limit=limit)

    if section == "summary":
        selected = []
        for key, label in (
            ("accuracy", "Exactitud predictiva"),
            ("prediction_positive_rate", "Predicciones positivas"),
            ("target_positive_rate", "Casos positivos reales"),
        ):
            number = value.get(key)
            if isinstance(number, (int, float)) and not isinstance(number, bool):
                selected.append((label, float(number)))
        if selected:
            return selected
        return []

    if section == "global":
        records = value.get("top_by_contribution")
        if _is_sequence(records):
            selected = []
            for record in records:
                if not isinstance(record, Mapping):
                    continue
                name = record.get("name")
                number = record.get("mean_abs_centered_contribution")
                if isinstance(name, str) and isinstance(number, (int, float)):
                    selected.append((name, float(number)))
            if selected:
                return selected[:limit]

    if section == "local":
        cases = value.get("cases")
        if _is_sequence(cases) and cases and isinstance(cases[0], Mapping):
            records = cases[0].get("top_features")
            if _is_sequence(records):
                selected = []
                for record in records:
                    if not isinstance(record, Mapping):
                        continue
                    name = record.get("name")
                    number = record.get("integrated_gradient")
                    if isinstance(name, str) and isinstance(number, (int, float)):
                        selected.append((name, float(number)))
                if selected:
                    return selected[:limit]

    if section == "fairness":
        rows = _fairness_chart_rows(value)
        if rows:
            return [(label, estimate) for label, estimate, _, _ in rows[:limit]]

    if section == "proxies":
        attributes = value.get("attributes")
        if _is_sequence(attributes):
            selected = []
            multiple_attributes = len(attributes) > 1
            for attribute in attributes:
                if not isinstance(attribute, Mapping):
                    continue
                attribute_name = attribute.get("attribute")
                records = attribute.get("top_input_candidates")
                if not _is_sequence(records):
                    continue
                for record in records:
                    if not isinstance(record, Mapping):
                        continue
                    name = record.get("feature_name")
                    number = record.get("proxy_candidate_score")
                    if isinstance(name, str) and isinstance(number, (int, float)):
                        label = (
                            f"{attribute_name}: {name}"
                            if multiple_attributes and isinstance(attribute_name, str)
                            else name
                        )
                        selected.append((label, float(number)))
            if selected:
                return selected[:limit]

    if section == "validation":
        selected = []
        for key, label in (
            ("max_abs_error", "Error absoluto máximo"),
            ("output_max_abs_error", "Salida MLP–KAN"),
            ("input_vjp_max_abs_error", "VJP de entrada"),
            ("local_reconstruction_max_abs_error", "Reconstrucción local"),
            ("path_completeness_max_abs_error", "Completitud IG"),
        ):
            number = value.get(key)
            if isinstance(number, (int, float)) and not isinstance(number, bool):
                selected.append((label, float(number)))
        if selected:
            return selected
        return []

    return _numeric_observations(value, limit=limit)


def _fairness_chart_rows(
    value: Any,
) -> list[tuple[str, float, Optional[float], Optional[float]]]:
    if not isinstance(value, Mapping):
        return []
    intersectional = value.get("intersectional")
    group_container = intersectional if isinstance(intersectional, Mapping) else value
    groups = (
        intersectional.get("groups")
        if isinstance(intersectional, Mapping)
        else value.get("groups")
    )
    if not _is_sequence(groups):
        return []

    attribute_names = group_container.get("attribute_names")
    normalized_names = (
        [str(name) for name in attribute_names]
        if _is_sequence(attribute_names)
        else None
    )
    rows = []
    metric_specs = (
        ("selection_rate", ("selection_rate",), "selección"),
        ("tpr", ("tpr",), "verdaderos positivos (TPR)"),
        ("fpr", ("fpr", "false_positive_rate"), "falsos positivos (FPR)"),
    )
    for record in groups:
        if not isinstance(record, Mapping):
            continue
        group_label = _compact_group_label(
            record.get("group", "grupo"), normalized_names
        )
        support = record.get("n")
        if _is_number(support):
            group_label += f" (n={int(float(support))})"
        wilson = record.get("wilson_intervals")
        metrics = wilson.get("metrics") if isinstance(wilson, Mapping) else None
        for canonical, aliases, label in metric_specs:
            number = next(
                (
                    record.get(alias)
                    for alias in aliases
                    if _is_number(record.get(alias))
                ),
                None,
            )
            if not _is_number(number):
                continue
            lower: Optional[float] = None
            upper: Optional[float] = None
            interval = metrics.get(canonical) if isinstance(metrics, Mapping) else None
            if isinstance(interval, Mapping):
                if _is_number(interval.get("lower")):
                    lower = float(interval["lower"])
                if _is_number(interval.get("upper")):
                    upper = float(interval["upper"])
            rows.append((f"{group_label} · {label}", float(number), lower, upper))
    return rows


def _chart_presentation(
    section: str,
    value: Any,
    audit: Mapping[str, Any],
) -> dict[str, Any]:
    """Return section-specific labels and honest axis constraints."""

    title = _SECTION_LABELS[section]
    x_label = "Valor"
    unit_interval = False
    validation_tolerance: Optional[float] = None
    intervals: Optional[list[Optional[tuple[float, float]]]] = None

    if section == "summary":
        title = "Tasas globales de predicción y realidad"
        x_label = "Proporción (0–1)"
        unit_interval = True
    elif section == "local":
        sample = _first_local_case(value)
        sample_index = sample.get("sample_index") if sample else None
        suffix = (
            f" — caso {sample_index}"
            if sample_index is not None
            else " — primer caso mostrado"
        )
        title = f"Integrated Gradients{suffix}"
        explained = audit.get("summary", {})
        output = (
            explained.get("explained_scalar", "salida explicada")
            if isinstance(explained, Mapping)
            else "salida explicada"
        )
        x_label = f"Atribución IG sobre {output}"
    elif section == "global":
        title = "Importancia global por característica"
        x_label = "Media de |contribución local centrada|"
    elif section == "fairness":
        title = "Tasas observadas por grupo"
        x_label = "Tasa (0–1)"
        unit_interval = True
        intervals = [
            (lower, upper) if lower is not None and upper is not None else None
            for _, _, lower, upper in _fairness_chart_rows(value)
        ][:_MAX_CHART_VALUES]
    elif section == "proxies":
        title = "Score compuesto de candidatos a proxy"
        method = value.get("method") if isinstance(value, Mapping) else None
        x_label = (
            "Score: asociación × intervención directa normalizada (0–1)"
            if method == "association_times_direct_baseline_intervention"
            else "Score (0–1; no es una probabilidad)"
        )
        unit_interval = True
    elif section == "validation":
        validation_tolerance = _validation_tolerance(value)
        title = "Controles numéricos de fidelidad"
        x_label = f"Criterio: error ≤ {_format_number(validation_tolerance)}"

    return {
        "title": title,
        "x_label": x_label,
        "unit_interval": unit_interval,
        "validation_tolerance": validation_tolerance,
        "intervals": intervals,
    }


def _validation_tolerance(value: Any) -> float:
    if isinstance(value, Mapping):
        for key in ("absolute_tolerance", "tolerance", "atol"):
            candidate = value.get(key)
            if (
                isinstance(candidate, (int, float))
                and not isinstance(candidate, bool)
                and math.isfinite(float(candidate))
                and float(candidate) >= 0.0
            ):
                return float(candidate)
    return _DEFAULT_VALIDATION_TOLERANCE


def _first_local_case(value: Any) -> Optional[Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        return None
    cases = value.get("cases")
    if _is_sequence(cases) and cases and isinstance(cases[0], Mapping):
        return cases[0]
    return None


def _compact_group_label(
    value: Any, attribute_names: Optional[Sequence[str]] = None
) -> str:
    if _is_sequence(value):
        if attribute_names is not None and len(attribute_names) == len(value):
            return "Grupo " + " × ".join(
                f"{name}={item}" for name, item in zip(attribute_names, value)
            )
        return "Grupo " + " × ".join(str(item) for item in value)
    return f"Grupo {value}"


def _sequence_item_label(item: Any, index: int) -> str:
    if isinstance(item, Mapping):
        for key in ("label", "name", "feature", "feature_name", "group", "proxy"):
            label = item.get(key)
            if isinstance(label, (str, int, float)) and not isinstance(label, bool):
                return str(label)
    return str(index + 1)


def _write_chart(
    pyplot: Any,
    observations: Sequence[tuple[str, float]],
    destination: Path,
    *,
    title: str,
    x_label: str = "Valor",
    unit_interval: bool = False,
    validation_tolerance: Optional[float] = None,
    intervals: Optional[Sequence[Optional[tuple[float, float]]]] = None,
) -> None:
    labels = [
        textwrap.fill(label, width=38, break_long_words=False)
        for label, _ in observations
    ]
    values = [number for _, number in observations]
    height = max(3.2, min(11.5, 1.25 + 0.42 * len(values)))
    figure, axis = pyplot.subplots(figsize=(10.5, height), constrained_layout=True)
    positions = list(range(len(values)))
    if validation_tolerance is not None:
        passed = _validation_statuses(observations, validation_tolerance)
        colors = ["#287a4b" if result else "#a63d40" for result in passed]
        bars = axis.barh(
            positions,
            [1.0] * len(values),
            color=colors,
            edgecolor="#17253b",
        )
        for bar, result in zip(bars, passed):
            if not result:
                bar.set_hatch("///")
        axis.set_xlim(0.0, 1.0)
        axis.set_xticks([])
    else:
        colors = ["#a63d40" if value < 0 else "#006b75" for value in values]
        axis.barh(positions, values, color=colors, edgecolor="#17253b")
        if intervals is not None:
            for position, number, interval in zip(positions, values, intervals):
                if interval is None:
                    continue
                lower, upper = interval
                axis.errorbar(
                    number,
                    position,
                    xerr=(
                        [max(0.0, number - lower)],
                        [max(0.0, upper - number)],
                    ),
                    fmt="none",
                    ecolor="#17253b",
                    elinewidth=1.6,
                    capsize=4,
                    capthick=1.6,
                )
    axis.set_yticks(positions, labels=labels)
    axis.invert_yaxis()
    if validation_tolerance is None:
        axis.axvline(0.0, color="#17253b", linewidth=0.8)
    axis.set_title(title, loc="left", fontweight="bold")
    axis.set_xlabel(x_label)
    if unit_interval:
        axis.set_xlim(0.0, 1.0)
    elif validation_tolerance is None:
        axis.margins(x=0.12)
    axis.grid(axis="x", color="#c8d4d8", linewidth=0.7)
    axis.set_axisbelow(True)
    for position, number in zip(positions, values):
        if validation_tolerance is not None:
            result = abs(number) <= validation_tolerance
            axis.annotate(
                f"{'PASS' if result else 'REVISAR'} — error {_format_number(number)}",
                xy=(0.5, position),
                va="center",
                ha="center",
                color="#ffffff",
                fontweight="bold",
                fontsize=9,
            )
            continue
        horizontal_alignment = "left" if number >= 0 else "right"
        axis.annotate(
            _format_number(number),
            xy=(number, position),
            xytext=(4 if number >= 0 else -4, 0),
            textcoords="offset points",
            va="center",
            ha=horizontal_alignment,
            fontsize=8,
        )

    temporary_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".png",
            prefix=f".{destination.stem}-",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
        figure.savefig(
            temporary_name,
            format="png",
            dpi=150,
            facecolor="white",
            metadata={"Title": title},
        )
        os.replace(temporary_name, destination)
        temporary_name = None
    finally:
        pyplot.close(figure)
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


def _validation_statuses(
    observations: Sequence[tuple[str, float]],
    tolerance: float,
) -> list[bool]:
    """Classify absolute errors without turning machine noise into magnitude."""

    return [abs(value) <= tolerance for _, value in observations]


def _atomic_write_text(destination: Path, content: str) -> None:
    temporary_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{destination.stem}-",
            suffix=destination.suffix,
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary.write(content)
            temporary_name = temporary.name
        os.replace(temporary_name, destination)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


def _render_section(
    section: str,
    value: Any,
    *,
    chart_filename: Optional[str],
    audit: Mapping[str, Any],
) -> str:
    label = _SECTION_LABELS[section]
    anchor = f"seccion-{section}"
    warning_class = " warning-section" if section == "warnings" else ""
    role = ' aria-label="Advertencias de la auditoría"' if section == "warnings" else ""
    presentation_value = _presentation_value(section, value)
    content = _render_value(presentation_value, context_label=label)
    overview = _render_executive_summary(audit) if section == "summary" else ""
    chart = ""
    if chart_filename:
        safe_filename = html.escape(chart_filename, quote=True)
        alt_text, caption = _figure_description(section, value, audit)
        chart = (
            "<figure>"
            f'<a class="chart-link" href="{safe_filename}" target="_blank" '
            'rel="noopener" aria-label="Abrir el gráfico a tamaño completo">'
            f'<img src="{safe_filename}" alt="{html.escape(alt_text, quote=True)}">'
            "</a>"
            '<p class="mobile-chart-hint">Deslice horizontalmente o abra el '
            "gráfico para verlo a tamaño completo.</p>"
            f"<figcaption>{html.escape(caption)}</figcaption>"
            "</figure>"
        )
    if section == "warnings":
        body = content
    elif (
        presentation_value is None
        or presentation_value == {}
        or presentation_value == []
    ):
        body = content
    else:
        body = (
            '<details class="audit-details">'
            f"<summary>Ver datos completos de {html.escape(label.lower())}</summary>"
            f"{content}</details>"
        )
    return (
        f'<section id="{anchor}" class="report-section{warning_class}"{role}>'
        f"<h2>{html.escape(label)}</h2>{overview}{chart}{body}</section>"
    )


def _presentation_value(section: str, value: Any) -> Any:
    """Remove presentation-only redundancy without mutating the evidence."""

    if section != "fairness" or not isinstance(value, Mapping):
        return value
    intersectional = value.get("intersectional")
    if not isinstance(intersectional, Mapping):
        return value
    names = intersectional.get("attribute_names")
    if not _is_sequence(names) or len(names) != 1:
        return value
    reduced = dict(value)
    reduced.pop("intersectional", None)
    reduced["intersectional_note"] = (
        "Se omite la tabla interseccional porque, con un único atributo "
        "protegido, coincide con el análisis marginal mostrado."
    )
    return reduced


def _render_executive_summary(audit: Mapping[str, Any]) -> str:
    summary = audit.get("summary")
    validation = audit.get("validation")
    fairness = audit.get("fairness")
    proxies = audit.get("proxies")
    summary_map = summary if isinstance(summary, Mapping) else {}
    validation_map = validation if isinstance(validation, Mapping) else {}
    fairness_map = fairness if isinstance(fairness, Mapping) else {}

    fidelity_schema = summary_map.get("explanation_fidelity_status")
    fidelity_labels = {
        "exacta_y_validada": "Exacta y validada",
        "exacta_bajo_convencion_de_frontera": ("Exacta bajo convención de frontera"),
        "equivalencia_exacta_con_validacion_pendiente": (
            "Equivalencia exacta con validación pendiente"
        ),
        "aproximada_por_integracion_numerica": ("Aproximada por integración numérica"),
    }
    if isinstance(fidelity_schema, str):
        fidelity_status = fidelity_labels.get(
            fidelity_schema, _humanize(fidelity_schema)
        ).upper()
        fidelity_pass = fidelity_schema == "exacta_y_validada"
        fidelity_class = "status-pass" if fidelity_pass else "status-review"
        fidelity_detail = (
            "La representación conserva la función y supera los controles declarados."
            if fidelity_pass
            else "Consulte los controles y las convenciones en la sección de validación."
        )
    else:
        algebraic = validation_map.get("algebraic_equivalence")
        if algebraic is None:
            exactness = str(summary_map.get("exactness", "")).lower()
            algebraic = True if "exact" in exactness else None
        round_trip = validation_map.get("round_trip_state_tensors_equal")
        fidelity_pass = algebraic is True and round_trip is not False
        fidelity_known = algebraic is not None
        if fidelity_pass:
            fidelity_status = "EXACTA"
            fidelity_class = "status-pass"
            fidelity_detail = (
                "La representación conserva la función matemática declarada."
            )
        elif fidelity_known:
            fidelity_status = "REVISAR"
            fidelity_class = "status-review"
            fidelity_detail = "Algún control de equivalencia no está superado."
        else:
            fidelity_status = "NO DETERMINADA"
            fidelity_class = "status-neutral"
            fidelity_detail = (
                "No hay evidencia suficiente para afirmar equivalencia exacta."
            )

    overall = fairness_map.get("overall")
    overall_map = overall if isinstance(overall, Mapping) else {}
    accuracy = overall_map.get("accuracy", summary_map.get("accuracy"))
    sample_count = overall_map.get("n", summary_map.get("sample_count"))
    predictive_schema = summary_map.get("predictive_evaluation_status")
    if predictive_schema == "no_disponible_sin_etiquetas":
        predictive_status = "NO DISPONIBLE SIN ETIQUETAS"
        predictive_detail = (
            "No se pueden calcular exactitud ni tasas condicionadas por la clase real."
        )
    else:
        if _is_number(accuracy):
            predictive_status = (
                f"Exactitud observada: {_format_percent(float(accuracy))}"
            )
        else:
            predictive_status = "Rendimiento no disponible"
        predictive_detail = (
            f"Evaluado sobre {_format_number(sample_count)} observaciones; "
            "no se aplica un umbral normativo de aprobación."
            if _is_number(sample_count)
            else "No se aplica un umbral normativo de aprobación."
        )

    gaps = _fairness_gaps(fairness_map)
    proxy_name, proxy_score = _top_proxy_candidate(proxies)
    signals = []
    for key, label in (
        ("selection_rate", "Brecha en tasa de selección"),
        ("tpr", "Brecha en TPR"),
        ("fpr", "Brecha en FPR"),
    ):
        if key in gaps:
            signals.append(f"{label}: {_format_number(gaps[key])}")
    if proxy_name is not None and proxy_score is not None:
        signals.append(
            f"Candidato a proxy: {proxy_name} (score {_format_number(proxy_score)})"
        )
    fairness_status = "DIFERENCIAS OBSERVADAS" if signals else "SIN DATOS SUFICIENTES"
    fairness_class = "status-review" if signals else "status-neutral"
    evidence_schema = summary_map.get("fairness_evidence_level")
    evidence_labels = {
        "observacional_con_etiquetas_y_subgrupos": (
            "observacional con etiquetas y subgrupos"
        ),
        "descriptiva_solo_diferencias_de_seleccion": (
            "descriptiva; solo diferencias de selección"
        ),
        "no_evaluada_sin_atributos_sensibles": (
            "no evaluada; faltan atributos sensibles"
        ),
    }
    evidence_text = (
        evidence_labels.get(evidence_schema, _humanize(evidence_schema))
        if isinstance(evidence_schema, str)
        else "no especificado"
    )
    signal_html = (
        '<ul class="signal-list">'
        + "".join(f"<li>{html.escape(signal)}</li>" for signal in signals)
        + "</ul>"
        if signals
        else "<p>No hay métricas comparables para resumir.</p>"
    )

    return (
        '<div class="executive-grid" aria-label="Dimensiones separadas de la auditoría">'
        '<article class="dimension-card">'
        "<h3>Fidelidad matemática</h3>"
        f'<p class="status-line {fidelity_class}">{fidelity_status}</p>'
        f"<p>{html.escape(fidelity_detail)}</p></article>"
        '<article class="dimension-card">'
        "<h3>Rendimiento predictivo</h3>"
        f'<p class="status-line status-neutral">{html.escape(predictive_status)}</p>'
        f"<p>{html.escape(predictive_detail)}</p></article>"
        '<article class="dimension-card">'
        "<h3>Señales de equidad</h3>"
        f'<p class="status-line {fairness_class}">{fairness_status}</p>'
        f"<p>Nivel de evidencia: {html.escape(evidence_text)}.</p>"
        f"{signal_html}</article></div>"
    )


def _fairness_gaps(fairness: Mapping[str, Any]) -> dict[str, float]:
    candidates = []
    intersectional = fairness.get("intersectional")
    if isinstance(intersectional, Mapping):
        candidates.append(intersectional)
    marginal = fairness.get("marginal")
    if isinstance(marginal, Mapping):
        candidates.extend(
            child for child in marginal.values() if isinstance(child, Mapping)
        )
    candidates.append(fairness)
    for candidate in candidates:
        disparities = candidate.get("disparities")
        if not _is_sequence(disparities):
            continue
        result: dict[str, float] = {}
        for record in disparities:
            if not isinstance(record, Mapping):
                continue
            metric = record.get("metric")
            gap = record.get("gap")
            if isinstance(metric, str) and _is_number(gap):
                result[metric] = abs(float(gap))
        if result:
            return result

    groups = fairness.get("groups")
    if _is_sequence(groups):
        result = {}
        aliases = {
            "selection_rate": ("selection_rate",),
            "tpr": ("tpr",),
            "fpr": ("fpr", "false_positive_rate"),
        }
        for output_key, input_keys in aliases.items():
            values = []
            for group in groups:
                if not isinstance(group, Mapping):
                    continue
                for input_key in input_keys:
                    value = group.get(input_key)
                    if _is_number(value):
                        values.append(float(value))
                        break
            if len(values) >= 2:
                result[output_key] = max(values) - min(values)
        return result
    return {}


def _top_proxy_candidate(value: Any) -> tuple[Optional[str], Optional[float]]:
    if not isinstance(value, Mapping):
        return None, None
    candidates: list[tuple[str, float]] = []
    attributes = value.get("attributes")
    if _is_sequence(attributes):
        for attribute in attributes:
            if not isinstance(attribute, Mapping):
                continue
            records = attribute.get("top_input_candidates")
            if not _is_sequence(records):
                continue
            for record in records:
                if not isinstance(record, Mapping):
                    continue
                name = record.get("feature_name", record.get("name"))
                score = record.get("proxy_candidate_score", record.get("score"))
                if isinstance(name, str) and _is_number(score):
                    candidates.append((name, float(score)))
    if not candidates:
        for key, score in value.items():
            if _is_number(score):
                candidates.append((str(key), float(score)))
    return max(candidates, key=lambda item: item[1]) if candidates else (None, None)


def _figure_description(
    section: str,
    value: Any,
    audit: Mapping[str, Any],
) -> tuple[str, str]:
    if section == "summary":
        return (
            "Comparación de las tasas globales de predicciones positivas y casos positivos reales.",
            "Tasas globales en escala completa de cero a uno; no sustituyen el análisis por grupos.",
        )
    if section == "local":
        sample = _first_local_case(value)
        sample_index = sample.get("sample_index") if sample else None
        case_label = (
            f"caso {sample_index}" if sample_index is not None else "primer caso"
        )
        return (
            f"Integrated Gradients por característica para el {case_label} mostrado.",
            f"Atribuciones IG del {case_label}; el signo indica la dirección respecto de la referencia.",
        )
    if section == "global":
        return (
            "Ranking de características por la media de su contribución local centrada absoluta.",
            "Importancia global observada: media de la contribución local centrada absoluta en la muestra.",
        )
    if section == "fairness":
        has_intervals = any(
            lower is not None and upper is not None
            for _, _, lower, upper in _fairness_chart_rows(value)
        )
        interval_note = (
            " Las barras de error son intervalos de Wilson para cada tasa; "
            "no son contrastes de paridad."
            if has_intervals
            else ""
        )
        return (
            "Tasas de selección, verdaderos positivos y falsos positivos para cada grupo.",
            "Comparación descriptiva por grupos en escala de cero a uno; "
            "no establece causalidad ni injusticia." + interval_note,
        )
    if section == "proxies":
        method = value.get("method") if isinstance(value, Mapping) else None
        if method == "association_times_direct_baseline_intervention":
            caption = (
                "El score combina asociación con el grupo e intervención "
                "directa al sustituir la entrada por la referencia; no es "
                "una probabilidad ni un contrafactual causal."
            )
        else:
            caption = (
                "El score combina asociación e influencia observada, se "
                "muestra de cero a uno y no es una probabilidad."
            )
        return (
            "Ranking de variables por score compuesto de candidato a proxy.",
            caption,
        )
    if section == "validation":
        tolerance = _validation_tolerance(value)
        return (
            "Estado PASS o REVISAR de cada control numérico de fidelidad.",
            f"PASS significa que el error absoluto es menor o igual que {_format_number(tolerance)}.",
        )
    label = _SECTION_LABELS[section]
    return (
        f"Resumen gráfico de {label}.",
        f"Valores numéricos principales de {label}; el detalle textual figura a continuación.",
    )


def _render_value(value: Any, *, context_label: str) -> str:
    if value is None or value == {} or value == []:
        return '<p class="empty">Sin datos disponibles.</p>'
    if isinstance(value, Mapping):
        if _mapping_is_tabular(value):
            rows = "".join(
                "<tr>"
                f'<th scope="row">{html.escape(_humanize(str(key)))}</th>'
                f"<td>{_render_scalar(child)}</td>"
                "</tr>"
                for key, child in value.items()
            )
            return (
                '<div class="table-scroll"><table>'
                f"<caption>{html.escape(context_label)}</caption>"
                '<thead><tr><th scope="col">Métrica</th>'
                '<th scope="col">Valor</th></tr></thead>'
                f"<tbody>{rows}</tbody></table></div>"
            )
        terms = []
        for key, child in value.items():
            child_label = _humanize(str(key))
            child_context = f"{context_label}: {child_label}"
            terms.append(
                f"<dt>{html.escape(child_label)}</dt>"
                f"<dd>{_render_value(child, context_label=child_context)}</dd>"
            )
        return f'<dl class="nested-data">{"".join(terms)}</dl>'
    if _is_sequence(value):
        if _sequence_is_tabular(value):
            return _render_records_table(value, caption=context_label)
        items = "".join(
            "<li>"
            + _render_value(
                item,
                context_label=_sequence_context_label(context_label, item, index),
            )
            + "</li>"
            for index, item in enumerate(value)
        )
        return f"<ol>{items}</ol>"
    return f"<p>{_render_scalar(value)}</p>"


def _mapping_is_tabular(value: Mapping[str, Any]) -> bool:
    return bool(value) and all(_is_scalar(child) for child in value.values())


def _sequence_is_tabular(value: Sequence[Any]) -> bool:
    if not value or not all(isinstance(item, Mapping) for item in value):
        return False
    keys = list(value[0].keys())
    return bool(keys) and all(
        list(item.keys()) == keys and all(_is_scalar(child) for child in item.values())
        for item in value
    )


def _render_records_table(records: Sequence[Mapping[str, Any]], *, caption: str) -> str:
    columns = list(records[0].keys())
    header = "".join(
        f'<th scope="col">{html.escape(_humanize(str(column)))}</th>'
        for column in columns
    )
    rows = []
    row_header_column = next(
        (
            column
            for column in columns
            if str(column).lower()
            in {"name", "feature", "feature_name", "group", "metric"}
        ),
        None,
    )
    for record in records:
        cells = "".join(
            (
                f'<th scope="row">{_render_scalar(record[column])}</th>'
                if column == row_header_column
                else f"<td>{_render_scalar(record[column])}</td>"
            )
            for column in columns
        )
        rows.append(f"<tr>{cells}</tr>")
    return (
        '<div class="table-scroll"><table>'
        f"<caption>{html.escape(caption)}</caption>"
        f"<thead><tr>{header}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _sequence_context_label(context: str, item: Any, index: int) -> str:
    if isinstance(item, Mapping):
        if item.get("sample_index") is not None:
            return f"{context} — caso {item['sample_index']}"
        metric = item.get("metric")
        if isinstance(metric, str):
            return f"{context} — {_humanize(metric)}"
        group = item.get("group")
        if group is not None:
            return f"{context} — {_compact_group_label(group)}"
        name = item.get("name", item.get("feature_name"))
        if isinstance(name, str):
            return f"{context} — {name}"
    return f"{context} — elemento {index + 1}"


def _render_scalar(value: Any) -> str:
    if value is None:
        return '<span class="empty">No disponible</span>'
    if isinstance(value, bool):
        return "Sí" if value else "No"
    if isinstance(value, (int, float)):
        return (
            f'<span class="scalar-number">{html.escape(_format_number(value))}</span>'
        )
    text = str(value)
    if text in _VALUE_LABELS:
        return html.escape(_VALUE_LABELS[text])
    if _is_safe_http_url(text):
        escaped = html.escape(text, quote=True)
        return f'<a href="{escaped}" rel="noreferrer">{html.escape(text)}</a>'
    return html.escape(text)


def _is_safe_http_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def _format_number(value: Union[int, float]) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}".replace(",", "\u202f")
    number = float(value)
    absolute = abs(number)
    if absolute != 0.0 and (absolute >= 1_000_000 or absolute < 0.0001):
        return f"{number:.4e}"
    return f"{number:.6g}"


def _format_percent(value: float) -> str:
    return f"{100.0 * value:.1f}\u00a0%"


def _humanize(key: str) -> str:
    translated = _FIELD_LABELS.get(key.lower())
    if translated is not None:
        return translated
    cleaned = key.replace("_", " ").replace("-", " ").strip()
    return cleaned[:1].upper() + cleaned[1:] if cleaned else "Valor"


__all__ = [
    "AuditReportArtifacts",
    "build_audit_html",
    "generate_audit_report",
]
