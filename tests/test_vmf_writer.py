"""VMF-001 through VMF-007: canonical document text and file output."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from source import build_vmf_document, export_vmf_text, write_vmf_file
from source.errors import VMFFileExportError
from source.vmf import VMFDocument, VMFEntity, VMFWriter, VersionInfo, Visgroup, World, format_float

from .fixtures.source import field_from_function, phase7_settings, phase7_state


def _all_ids(document) -> list[int]:
    ids = [document.world.vmf_id]
    for solid in document.world.solids:
        ids.append(solid.vmf_id)
        ids.extend(side.vmf_id for side in solid.sides)
    return ids


def test_vmf_001_identical_input_has_identical_text() -> None:
    state = phase7_state()
    field = field_from_function()
    settings = phase7_settings(power=3, tiles_x=2, tiles_y=2)

    assert export_vmf_text(state, field, settings) == export_vmf_text(state, field, settings)


def test_vmf_002_and_003_ids_are_positive_unique_and_deterministic() -> None:
    state = phase7_state()
    field = field_from_function()
    settings = phase7_settings(tiles_x=2, tiles_y=2)

    first = build_vmf_document(state, field, settings)
    second = build_vmf_document(state, field, settings)
    first_ids = _all_ids(first)
    second_ids = _all_ids(second)

    assert first_ids == list(range(1, len(first_ids) + 1))
    assert first_ids == second_ids
    assert len(first_ids) == len(set(first_ids))


def test_vmf_004_block_and_property_order_is_canonical() -> None:
    document = VMFDocument(versioninfo=VersionInfo(), world=World(vmf_id=1, solids=()))

    assert VMFWriter().to_text(document) == (
        "versioninfo\n"
        "{\n"
        '    "editorversion" "400"\n'
        '    "editorbuild" "0"\n'
        '    "mapversion" "1"\n'
        '    "formatversion" "100"\n'
        '    "prefab" "0"\n'
        "}\n"
        "world\n"
        "{\n"
        '    "id" "1"\n'
        '    "classname" "worldspawn"\n'
        '    "mapversion" "1"\n'
        "}\n"
    )


def test_vmf_005_float_formatting_is_canonical_and_bounded() -> None:
    assert format_float(0.0) == "0"
    assert format_float(-0.0) == "0"
    assert format_float(12.5) == "12.5"
    assert format_float(-12.125) == "-12.125"
    assert format_float(1.23456789) == "1.234568"
    assert abs(float(format_float(1.23456789)) - 1.23456789) <= 0.0000005


def test_vmf_006_negative_world_coordinates_are_serialized_without_shift() -> None:
    text = export_vmf_text(phase7_state(), field_from_function(), phase7_settings())

    assert '"plane" "(-600 400 0) (600 400 0) (600 -400 0)"' in text
    assert '"startposition" "[-600 -400 0]"' in text


def test_vmf_007_rectangular_world_extent_is_preserved_per_axis() -> None:
    document = build_vmf_document(phase7_state(), field_from_function(), phase7_settings(tiles_x=2, tiles_y=1))
    first_top_plane = document.world.solids[0].sides[0].plane
    second_top_plane = document.world.solids[1].sides[0].plane

    assert [(point.x, point.y) for point in first_top_plane] == [(-600.0, 400.0), (0.0, 400.0), (0.0, -400.0)]
    assert [(point.x, point.y) for point in second_top_plane] == [(0.0, 400.0), (600.0, 400.0), (600.0, -400.0)]


def test_vmf_file_export_is_atomic_text_and_refuses_silent_overwrite(tmp_path) -> None:
    document = build_vmf_document(phase7_state(), field_from_function(), phase7_settings())
    target = tmp_path / "terrain.vmf"

    assert write_vmf_file(document, target) == target
    assert target.read_text(encoding="utf-8") == VMFWriter().to_text(document)
    assert not list(tmp_path.glob(".terrain.vmf.*.tmp"))
    with pytest.raises(VMFFileExportError, match="target_exists"):
        write_vmf_file(document, target)

    write_vmf_file(document, target, overwrite=True)
    assert target.read_text(encoding="utf-8") == VMFWriter().to_text(document)


def test_vmf_text_contains_only_expected_positive_ids() -> None:
    text = export_vmf_text(phase7_state(), field_from_function(), phase7_settings(tiles_x=2, tiles_y=2))
    ids = [int(value) for value in re.findall(r'^\s*"id" "(\d+)"$', text, re.MULTILINE)]

    assert ids == list(range(1, len(ids) + 1))


def test_visgroups_are_written_deterministically_before_world_with_editor_membership() -> None:
    group = Visgroup(21, "Gameplay", (12, 34, 56))
    document = VMFDocument(
        versioninfo=VersionInfo(),
        world=World(vmf_id=1, solids=()),
        entities=(VMFEntity(2, "info_player_start", (("origin", "0 0 0"),), visgroup_id=21),),
        visgroups=(group,),
    )

    text = VMFWriter().to_text(document)

    assert text.index("visgroups\n") < text.index("world\n") < text.index("entity\n")
    assert '"name" "Gameplay"' in text
    assert '"visgroupid" "21"' in text
    assert '"color" "12 34 56"' in text
    assert text.count('"visgroupid" "21"') == 2
    assert text == VMFWriter().to_text(document)


def test_visgroup_references_must_resolve_and_ids_must_be_unique() -> None:
    with pytest.raises(ValueError, match="references must match"):
        VMFDocument(
            versioninfo=VersionInfo(), world=World(vmf_id=1, solids=()),
            entities=(VMFEntity(2, "info_player_start", visgroup_id=3),),
        )
    with pytest.raises(ValueError, match="visgroup ids must be unique"):
        VMFDocument(
            versioninfo=VersionInfo(), world=World(vmf_id=1, solids=()),
            visgroups=(Visgroup(3, "A", (0, 0, 0)), Visgroup(3, "B", (0, 0, 0))),
        )
    with pytest.raises(ValueError, match="color channels"):
        Visgroup(1, "Bad", (256, 0, 0))


def test_visgroup_membership_on_world_solids_uses_editor_block() -> None:
    document = build_vmf_document(phase7_state(), field_from_function(), phase7_settings())
    group = Visgroup(5, "Terrain", (100, 120, 140))
    solid = replace(document.world.solids[0], visgroup_id=5)
    world = replace(document.world, solids=(solid, *document.world.solids[1:]))
    grouped = replace(document, world=world, visgroups=(group,))

    text = VMFWriter().to_text(grouped)

    solid_start = text.index(f'"id" "{solid.vmf_id}"')
    editor_start = text.index("editor\n", solid_start)
    assert '"visgroupid" "5"' in text[editor_start:editor_start + 180]


def test_vmf_008_terrain_brush_planes_use_inward_source_winding() -> None:
    document = build_vmf_document(phase7_state(), field_from_function(), phase7_settings())
    solid = document.world.solids[0]
    center = (0.0, 0.0, -32.0)

    for side in solid.sides:
        first, second, third = side.plane
        first_to_second = (second.x - first.x, second.y - first.y, second.z - first.z)
        first_to_third = (third.x - first.x, third.y - first.y, third.z - first.z)
        normal = (
            first_to_second[1] * first_to_third[2] - first_to_second[2] * first_to_third[1],
            first_to_second[2] * first_to_third[0] - first_to_second[0] * first_to_third[2],
            first_to_second[0] * first_to_third[1] - first_to_second[1] * first_to_third[0],
        )
        toward_center = (center[0] - first.x, center[1] - first.y, center[2] - first.z)
        assert sum(component * direction for component, direction in zip(normal, toward_center, strict=True)) > 0.0


@pytest.mark.parametrize("power", (2, 3, 4))
def test_vmf_009_displacement_serializes_hammer_canonical_source_blocks(power: int) -> None:
    text = export_vmf_text(phase7_state(), field_from_function(), phase7_settings(power=power))
    dimension = 2**power + 1
    cells = 2**power

    def block(name: str) -> list[str]:
        match = re.search(rf"\n\s*{name}\n\s*\{{(?P<body>.*?)\n\s*\}}", text, re.DOTALL)
        assert match is not None, name
        return re.findall(r'"row(\d+)" "([^"]+)"', match.group("body"))

    for name, vertex in (("offsets", "0 0 0"), ("offset_normals", "0 0 1"), ("alphas", "0")):
        rows = block(name)
        assert [int(index) for index, _ in rows] == list(range(dimension))
        assert all(value == " ".join([vertex] * dimension) for _, value in rows)
    tags = block("triangle_tags")
    assert [int(index) for index, _ in tags] == list(range(cells))
    assert all(value.split() == ["0"] * (2 * cells) for _, value in tags)
    allowed = re.search(r"allowed_verts\n\s*\{(?P<body>.*?)\}", text, re.DOTALL)
    assert allowed is not None
    assert allowed.group("body").strip() == '"10" "' + " ".join(["-1"] * 10) + '"'
