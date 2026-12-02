"""The QA CLI writes a reproducible bundle without starting native gameplay."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.generate_qa_map import generate


def test_generator_writes_configured_vmf_resources_intent_and_manifest(tmp_path: Path) -> None:
    output = tmp_path / "dynamic-obstruction"

    report = generate(scenario_id="DYNAMIC_BUILDING_OBSTRUCTION", output=output)

    manifest_path = output / "tg_p10nav_dynamic_building_obstruction.scenario.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert report["qa_map_generator"] == "PARTIAL"  # no compile/native runtime inputs supplied
    assert report["vmf"]["status"] == "PASS"
    assert report["nav"]["status"] == "NOT_RUN"
    assert manifest["scenario_type"] == "DYNAMIC_BUILDING_OBSTRUCTION"
    assert manifest["static_validation"]["initial_required_building_count"] == 0
    assert manifest["candidate_building_region"]["native_legality"].startswith("not_checked")
    assert manifest["static_validation"]["intended_route_connectivity"]["status"] == "PASS"
    assert manifest["static_validation"]["exterior_bypass_geometry"]["status"] == "PASS"
    assert (output / manifest["generated_artifacts"]["vmf"]).is_file()
    assert (output / manifest["generated_artifacts"]["navigation_intent"]).is_file()
    assert all((output / item).is_file() for item in manifest["generated_artifacts"]["resource_files"])
    assert not (output / "tg_p10nav_dynamic_building_obstruction.nav").exists()


def test_generator_refuses_to_overwrite_an_existing_bundle(tmp_path: Path) -> None:
    output = tmp_path / "occupied"
    output.mkdir()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        generate(scenario_id="DYNAMIC_BUILDING_OBSTRUCTION", output=output)
