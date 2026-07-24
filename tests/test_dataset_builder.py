from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import exact_kan.dataset_builder as builder


def _valid_spec() -> dict[str, object]:
    return {
        "source": {"license": "Apache-2.0"},
        "adapter": {"expected_feed_forward_proj": "relu"},
        "calibration": {},
        "explanation": {
            "baseline": "channel_mean",
            "target_selection": "largest_mean_absolute_output",
            "target_count": 1,
        },
        "redistribution": {
            "include_source_checkpoint": False,
            "include_equivalent_kan_parameters": False,
        },
    }


def test_builder_refuses_checkpoint_or_equivalent_weight_redistribution() -> None:
    for key in (
        "include_source_checkpoint",
        "include_equivalent_kan_parameters",
    ):
        spec = _valid_spec()
        redistribution = spec["redistribution"]
        assert isinstance(redistribution, dict)
        redistribution[key] = True

        with pytest.raises(ValueError, match="refuses"):
            builder._validate_spec(spec)  # type: ignore[arg-type]


def test_checksum_verification_detects_modified_file(
    tmp_path: Path,
) -> None:
    payload = tmp_path / "payload.json"
    payload.write_text(json.dumps({"value": 1}) + "\n", encoding="utf-8")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    (tmp_path / "SHA256SUMS").write_text(
        f"{digest}  payload.json\n", encoding="utf-8"
    )

    assert builder.verify_dataset_checksums(tmp_path) == {
        "payload.json": True
    }

    payload.write_text(json.dumps({"value": 2}) + "\n", encoding="utf-8")
    assert builder.verify_dataset_checksums(tmp_path) == {
        "payload.json": False
    }


def test_checksum_verification_detects_unlisted_file(
    tmp_path: Path,
) -> None:
    payload = tmp_path / "payload.json"
    payload.write_text(json.dumps({"value": 1}) + "\n", encoding="utf-8")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    (tmp_path / "SHA256SUMS").write_text(
        f"{digest}  payload.json\n", encoding="utf-8"
    )
    (tmp_path / "unlisted.txt").write_text("extra\n", encoding="utf-8")

    assert builder.verify_dataset_checksums(tmp_path) == {
        "payload.json": True,
        "unlisted:unlisted.txt": False,
    }


def test_corpus_rejects_duplicate_ids(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        "\n".join(
            [
                '{"id":"same","domain":"a","text":"one"}',
                '{"id":"same","domain":"b","text":"two"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate"):
        builder._read_corpus(corpus)


def test_publication_metadata_identifies_creator_and_cc0() -> None:
    project_root = Path(__file__).resolve().parents[1]
    metadata_path = (
        project_root / "benchmark/zenodo_metadata.template.json"
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    deposit = metadata["metadata"]

    assert metadata["access"] == {
        "record": "public",
        "files": "public",
    }
    assert metadata["files"] == {"enabled": True}
    assert deposit["publisher"] == "Zenodo"
    assert deposit["rights"] == [{"id": "cc0-1.0"}]
    assert metadata["_doi"] == "10.5281/zenodo.21533619"
    assert metadata["_publication_ready"] is True
    assert metadata["_required_before_publication"] == []
    assert {"id": "euroscivoc:933"} in deposit["subjects"]
    assert deposit["funding"] == [
        {
            "funder": {"id": "003x0zc53"},
            "award": {
                "title": {
                    "en": (
                        "BoND1: B6G Non-Cellular Technologies for "
                        "Enhanced IoT Connectivity"
                    )
                },
                "number": "PID2023-148214OB-C21",
                "identifiers": [
                    {
                        "scheme": "url",
                        "identifier": (
                            "https://portalinvestigacion.upct.es/"
                            "proyectos/921368/detalle"
                        ),
                    }
                ],
            },
        }
    ]
    assert deposit["related_identifiers"][0] == {
        "identifier": (
            "https://huggingface.co/google/t5-efficient-tiny/tree/"
            "3441d7e8bf3f89841f366d39452b95200416e4a9"
        ),
        "scheme": "url",
        "relation_type": {"id": "isderivedfrom"},
        "resource_type": {"id": "model"},
    }
    assert deposit["related_identifiers"][-2] == {
        "identifier": "https://github.com/rasorey/exactkan-explainbench",
        "scheme": "url",
        "relation_type": {"id": "issupplementedby"},
        "resource_type": {"id": "software"},
    }
    assert deposit["related_identifiers"][-1] == {
        "identifier": (
            "https://portalinvestigacion.upct.es/"
            "proyectos/921368/detalle"
        ),
        "scheme": "url",
        "relation_type": {"id": "ispartof"},
        "resource_type": {"id": "other"},
    }
    assert deposit["creators"] == [
        {
            "person_or_org": {
                "type": "personal",
                "given_name": "Rafael",
                "family_name": "Asorey Cacheda",
                "identifiers": [
                    {
                        "scheme": "orcid",
                        "identifier": "0000-0003-0722-4181",
                    }
                ],
            },
            "affiliations": [
                {
                    "name": (
                        "Universidad Politécnica de Cartagena member of "
                        "European University of Technology EUT+, "
                        "Departamento de Tecnologías de la Información y "
                        "las Comunicaciones, Escuela Técnica Superior de "
                        "Ingeniería de Telecomunicación. Campus Muralla "
                        "del Mar, C/ Doctor Fleming, s/n, 30202 "
                        "Cartagena, España"
                    )
                },
                {
                    "name": (
                        "People Oriented Smart Technologies Laboratory "
                        "(POSTLab), European University of Technology, "
                        "European Union"
                    )
                },
            ],
        }
    ]
    assert "rafael.asorey@upct.es" in deposit["description"]
    assert builder.FUNDING_ACKNOWLEDGEMENT in deposit["description"]

    legacy_metadata = json.loads(
        (
            project_root
            / "benchmark/zenodo_metadata.legacy.template.json"
        ).read_text(encoding="utf-8")
    )
    assert {
        "identifier": "https://github.com/rasorey/exactkan-explainbench",
        "relation": "isSupplementedBy",
        "resource_type": "software",
    } in legacy_metadata["metadata"]["related_identifiers"]

    license_text = (
        project_root / "benchmark/LICENSE"
    ).read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: CC0-1.0" in license_text
    assert "does not relicense third-party materials" in license_text

    project_license = (
        project_root / "LICENSE"
    ).read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: CC0-1.0" in project_license
    assert "original source code" in project_license


def test_bundled_software_snapshot_manifest_is_complete() -> None:
    project_root = Path(__file__).resolve().parents[1]

    assert len(builder.SOURCE_SNAPSHOT_PATHS) == len(
        set(builder.SOURCE_SNAPSHOT_PATHS)
    )
    missing = [
        relative
        for relative in builder.SOURCE_SNAPSHOT_PATHS
        if not (project_root / relative).is_file()
    ]
    assert missing == []
