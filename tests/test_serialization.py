from __future__ import annotations

import json
from dataclasses import replace

import pytest

from core import (
    FORMAT_NAME,
    Point2D,
    Resource,
    Route,
    SerializationError,
    StateValidationError,
    deserialize_project,
    load_project,
    project_to_dict,
    save_project,
    serialize_project,
)
from core import serialization as serialization_module
from tests.fixtures.project import phase1_project


def test_state_003_project_roundtrip(tmp_path) -> None:
    state = phase1_project()
    path = tmp_path / "phase1.tgv2.json"

    save_project(state, path)
    loaded = load_project(path)

    assert loaded == state


def test_state_004_serialization_is_deterministic() -> None:
    state = phase1_project()

    assert serialize_project(state) == serialize_project(state)
    assert json.loads(serialize_project(state)) == project_to_dict(state)


def test_malformed_json_is_rejected() -> None:
    with pytest.raises(SerializationError) as error:
        deserialize_project("{not-json")

    assert error.value.code == "malformed_json"


def test_unsupported_schema_version_is_rejected() -> None:
    payload = project_to_dict(phase1_project())
    payload["schema_version"] = 999

    with pytest.raises(SerializationError) as error:
        deserialize_project(json.dumps(payload))

    assert error.value.code == "unsupported_schema_version"


def test_missing_required_field_is_rejected() -> None:
    payload = project_to_dict(phase1_project())
    del payload["terrain_settings"]

    with pytest.raises(SerializationError) as error:
        deserialize_project(json.dumps(payload))

    assert error.value.code == "missing_field"


def test_duplicate_ids_are_rejected_without_repair() -> None:
    state = phase1_project()
    duplicate = replace(state, resources=state.resources + (Resource("resource-1", 2500, 0),))

    with pytest.raises(StateValidationError) as error:
        serialize_project(duplicate)

    assert any(issue.code == "duplicate_id" for issue in error.value.issues)
    assert duplicate.resources[-1].resource_id == "resource-1"


def test_duplicate_ids_in_file_are_rejected() -> None:
    payload = project_to_dict(phase1_project())
    payload["resources"].append(dict(payload["resources"][0]))

    with pytest.raises(SerializationError) as error:
        deserialize_project(json.dumps(payload))

    assert error.value.code == "invalid_project_state"
    assert any(issue.code == "duplicate_id" for issue in error.value.issues)


@pytest.mark.parametrize("width", [0, -1])
def test_zero_or_negative_route_width_is_rejected(width: float) -> None:
    route = replace(phase1_project().routes[0], width_hu=width)
    invalid = replace(phase1_project(), routes=(route,))

    with pytest.raises(StateValidationError) as error:
        serialize_project(invalid)

    assert any(issue.code == "invalid_width" for issue in error.value.issues)


def test_degenerate_route_segment_is_rejected() -> None:
    route = Route("degenerate", phase1_project().routes[0].route_type, (Point2D(1, 1), Point2D(1, 1)), 10)
    invalid = replace(phase1_project(), routes=(route,))

    with pytest.raises(StateValidationError) as error:
        serialize_project(invalid)

    assert any(issue.code == "degenerate_segment" for issue in error.value.issues)


def test_atomic_save_preserves_existing_file_on_replace_failure(tmp_path, monkeypatch) -> None:
    path = tmp_path / "existing.tgv2.json"
    original = serialize_project(phase1_project())
    path.write_text(original, encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(serialization_module.os, "replace", fail_replace)

    with pytest.raises(SerializationError) as error:
        save_project(replace(phase1_project(), seed=99), path)

    assert error.value.code == "save_failed"
    assert path.read_text(encoding="utf-8") == original
    assert load_project(path) == phase1_project()


def test_backward_compatible_load_without_new_height_radius_variation_fields() -> None:
    payload = project_to_dict(phase1_project())
    for res in payload["resources"]:
        res.pop("base_height", None)
    for junc in payload["junctions"]:
        junc.pop("base_height", None)
        junc.pop("radius", None)
        junc.pop("height_variation", None)
    for route in payload["routes"]:
        route.pop("height_variation", None)

    loaded = deserialize_project(json.dumps(payload))
    assert all(r.base_height == 0.0 for r in loaded.resources)
    assert all(j.base_height == 0.0 and j.radius is None and j.height_variation == 0.0 for j in loaded.junctions)
    assert all(r.height_variation == 0.0 for r in loaded.routes)


def test_roundtrip_persists_base_height_radius_and_height_variation(tmp_path) -> None:
    from core import Junction

    base = phase1_project()
    custom = replace(
        base,
        resources=(
            replace(base.resources[0], base_height=-256.0),
            *base.resources[1:],
        ),
        junctions=(
            Junction("j-custom", 128.0, -256.0, base_height=320.0, radius=1024.0, height_variation=36.0),
            *base.junctions,
        ),
        routes=(
            replace(base.routes[0], height_variation=48.0),
            *base.routes[1:],
        ),
    )
    path = tmp_path / "custom_heights.tgv2.json"
    save_project(custom, path)
    loaded = load_project(path)
    assert loaded == custom
    assert serialize_project(loaded) == serialize_project(custom)
    assert loaded.resources[0].base_height == -256.0
    assert loaded.junctions[0].base_height == 320.0
    assert loaded.junctions[0].radius == 1024.0
    assert loaded.junctions[0].height_variation == 36.0
    assert loaded.routes[0].height_variation == 48.0
