from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import exact_kan.audit_report as reports


def _audit_fixture() -> dict[str, object]:
    return {
        "summary": {
            "model": "red <exacta>",
            "accuracy": 0.94,
            "passed": True,
        },
        "local": [
            {"feature": "edad", "attribution": 0.32},
            {"feature": "ingresos", "attribution": -0.18},
        ],
        "global": {"coverage": 0.87, "regions": 12},
        "fairness": {
            "groups": [
                {"group": "A", "false_positive_rate": 0.10},
                {"group": "B", "false_positive_rate": 0.17},
            ]
        },
        "proxies": {"postal_code": 0.61},
        "validation": {"max_abs_error": 1e-12, "agreement": 1.0},
        "warnings": ["Muestra pequeña", "No implica causalidad"],
    }


def _rich_audit_fixture() -> dict[str, object]:
    group_records = [
        {
            "group": [0],
            "n": 60,
            "selection_rate": 0.35,
            "tpr": 0.70,
            "fpr": 0.05,
            "wilson_intervals": {
                "metrics": {
                    "selection_rate": {
                        "lower": 0.24,
                        "upper": 0.47,
                        "numerator": 21,
                        "denominator": 60,
                    },
                    "tpr": {"lower": 0.55, "upper": 0.82},
                    "fpr": {"lower": 0.01, "upper": 0.14},
                }
            },
        },
        {
            "group": [1],
            "n": 60,
            "selection_rate": 0.62,
            "tpr": 0.99,
            "fpr": 0.26,
            "wilson_intervals": {
                "metrics": {
                    "selection_rate": {"lower": 0.49, "upper": 0.73},
                    "tpr": {"lower": 0.91, "upper": 1.0},
                    "fpr": {"lower": 0.15, "upper": 0.40},
                }
            },
        },
    ]
    disparities = [
        {"metric": "selection_rate", "gap": 0.27},
        {"metric": "tpr", "gap": 0.29},
        {"metric": "fpr", "gap": 0.21},
    ]
    group_analysis = {
        "attribute_names": ["grupo_protegido"],
        "groups": group_records,
        "disparities": disparities,
    }
    return {
        "summary": {
            "technical_status": "exacto_y_validado",
            "explanation_fidelity_status": "exacta_y_validada",
            "predictive_evaluation_status": "disponible_con_etiquetas_binarias",
            "fairness_evidence_level": "observacional_con_etiquetas_y_subgrupos",
            "exactness": "algebraically_exact",
            "sample_count": 120,
            "prediction_positive_rate": 0.49,
            "target_positive_rate": 0.50,
            "explained_scalar": "output[0]",
        },
        "local": {
            "exact": True,
            "case_count": 1,
            "cases": [
                {
                    "sample_index": 7,
                    "top_features": [
                        {
                            "name": "mérito",
                            "integrated_gradient": 0.8,
                        },
                        {
                            "name": "proxy_grupo",
                            "integrated_gradient": -0.6,
                        },
                    ],
                }
            ],
        },
        "global": {
            "sample_count": 120,
            "top_by_contribution": [
                {
                    "name": "mérito",
                    "mean_abs_centered_contribution": 1.4,
                },
                {
                    "name": "proxy_grupo",
                    "mean_abs_centered_contribution": 0.9,
                },
            ],
        },
        "fairness": {
            "status": "observational_subgroup_audit",
            "overall": {"n": 120, "accuracy": 0.86},
            "marginal": {"grupo_protegido": group_analysis},
            "intersectional": group_analysis,
            "bootstrap": {"is_parity_test": False},
        },
        "proxies": {
            "method": "association_times_direct_baseline_intervention",
            "attributes": [
                {
                    "attribute": "grupo_protegido",
                    "top_input_candidates": [
                        {
                            "feature_name": "proxy_grupo",
                            "baseline_intervention_mean_abs_score_change": 0.31,
                            "baseline_intervention_decision_flip_rate": 0.12,
                            "normalized_direct_intervention": 0.81,
                            "proxy_candidate_score": 0.55,
                        }
                    ],
                }
            ],
        },
        "validation": {
            "algebraic_equivalence": True,
            "round_trip_state_tensors_equal": True,
            "output_max_abs_error": 3e-15,
            "input_vjp_max_abs_error": 0.0,
            "local_reconstruction_max_abs_error": 0.0,
            "path_completeness_max_abs_error": 2e-10,
            "tolerance": 1e-12,
        },
        "warnings": ["No implica causalidad"],
    }


def test_fallback_generates_complete_accessible_html_without_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reports, "_load_pyplot", lambda: None)

    artifacts = reports.generate_audit_report(_audit_fixture(), tmp_path)
    document = artifacts.html_path.read_text(encoding="utf-8")

    assert artifacts.html_path == tmp_path / "informe_auditoria.html"
    assert artifacts.chart_paths == ()
    assert not artifacts.matplotlib_available
    assert '<html lang="es">' in document
    assert 'href="#contenido">Saltar al contenido principal' in document
    assert '<nav aria-label="Secciones del informe">' in document
    assert "Resumen ejecutivo" in document
    assert "Explicación local" in document
    assert "Análisis global" in document
    assert "Equidad" in document
    assert "Variables proxy" in document
    assert "Validación y fidelidad" in document
    assert "Advertencias" in document
    assert "Matplotlib no está disponible" in document
    assert "red &lt;exacta&gt;" in document
    assert "<img " not in document


def test_missing_sections_and_additional_data_are_preserved(
    tmp_path: Path,
) -> None:
    artifacts = reports.generate_audit_report(
        {
            "summary": {"status": "válido"},
            "provenance": {"source": "https://example.org/model"},
        },
        tmp_path,
        generate_charts=False,
    )
    document = artifacts.html_path.read_text(encoding="utf-8")

    assert document.count("Sin datos disponibles.") == 6
    assert "Datos adicionales" in document
    assert 'href="https://example.org/model"' in document
    assert "La generación de gráficos estaba desactivada" in document


def test_executive_summary_separates_dimensions_and_highlights_signals() -> None:
    document = reports.build_audit_html(
        _rich_audit_fixture(),
        charts_requested=False,
    )

    assert "Fidelidad matemática" in document
    assert '<p class="status-line status-pass">EXACTA Y VALIDADA</p>' in document
    assert "Rendimiento predictivo" in document
    assert "Exactitud observada: 86.0\u00a0%" in document
    assert "Señales de equidad" in document
    assert "DIFERENCIAS OBSERVADAS" in document
    assert "Nivel de evidencia: observacional con etiquetas y subgrupos" in document
    assert "Brecha en tasa de selección: 0.27" in document
    assert "Brecha en TPR: 0.29" in document
    assert "Brecha en FPR: 0.21" in document
    assert "Candidato a proxy: proxy_grupo (score 0.55)" in document


def test_figures_precede_collapsed_contextual_details() -> None:
    charts = {
        section: f"grafico_{section}.png"
        for section in (
            "summary",
            "local",
            "global",
            "fairness",
            "proxies",
            "validation",
        )
    }
    document = reports.build_audit_html(
        _rich_audit_fixture(),
        chart_filenames=charts,
    )

    local = document[
        document.index('id="seccion-local"') : document.index('id="seccion-global"')
    ]
    assert local.index("<figure>") < local.index('<details class="audit-details">')
    assert "Integrated Gradients por característica para el caso 7" in local
    assert (
        "Explicación local: Casos locales — caso 7: Características principales"
        in local
    )
    assert "Ver datos completos de explicación local" in local
    assert '<details class="audit-details">' in document
    assert '<details class="audit-details" open>' not in document
    assert "Las barras de error son intervalos de Wilson" in document
    assert "no son contrastes de paridad" in document
    assert "no es una probabilidad ni un contrafactual causal" in document
    assert "Cambio absoluto medio al sustituir por la referencia" in document
    assert 'aria-label="Abrir el gráfico a tamaño completo"' in document
    assert "Deslice horizontalmente" in document


def test_single_attribute_intersectional_duplicate_is_omitted() -> None:
    document = reports.build_audit_html(_rich_audit_fixture(), charts_requested=False)

    assert "Se omite la tabla interseccional" in document
    assert "<dt>Análisis interseccional</dt>" not in document


def test_chart_presentation_uses_honest_scales_and_context() -> None:
    audit = _rich_audit_fixture()

    summary = reports._chart_presentation("summary", audit["summary"], audit)
    fairness = reports._chart_presentation("fairness", audit["fairness"], audit)
    proxies = reports._chart_presentation("proxies", audit["proxies"], audit)
    local = reports._chart_presentation("local", audit["local"], audit)
    global_chart = reports._chart_presentation("global", audit["global"], audit)
    validation = reports._chart_presentation("validation", audit["validation"], audit)

    assert summary["unit_interval"]
    assert fairness["unit_interval"]
    assert proxies["unit_interval"]
    assert "intervención directa normalizada" in proxies["x_label"]
    assert local["title"] == "Integrated Gradients — caso 7"
    assert "output[0]" in local["x_label"]
    assert global_chart["x_label"] == "Media de |contribución local centrada|"
    assert validation["validation_tolerance"] == 1e-12
    assert fairness["intervals"][0] == (0.24, 0.47)
    rows = reports._fairness_chart_rows(audit["fairness"])
    assert rows[0][0] == "Grupo grupo_protegido=0 (n=60) · selección"
    assert reports._validation_statuses(
        [("dentro", 3e-15), ("fuera", 2e-10)], 1e-12
    ) == [True, False]


def test_invalid_or_nonfinite_input_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="mapping"):
        reports.generate_audit_report([], tmp_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        reports.generate_audit_report({"summary": {"error": float("nan")}}, tmp_path)
    with pytest.raises(ValueError, match="basename"):
        reports.generate_audit_report(
            _audit_fixture(), tmp_path, html_filename="../report.html"
        )


@pytest.mark.skipif(
    importlib.util.find_spec("matplotlib") is None,
    reason="Matplotlib is an optional dependency",
)
def test_matplotlib_generates_valid_png_charts(tmp_path: Path) -> None:
    artifacts = reports.generate_audit_report(_rich_audit_fixture(), tmp_path)
    document = artifacts.html_path.read_text(encoding="utf-8")

    assert artifacts.matplotlib_available
    assert len(artifacts.chart_paths) == 6
    for chart_path in artifacts.chart_paths:
        assert chart_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert chart_path.name in document
    assert "Estado PASS o REVISAR de cada control numérico" in document
    assert "escala completa de cero a uno" in document
