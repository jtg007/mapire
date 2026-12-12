"""Domain tests for Stufe 1: styled terrain VMF export, material file writing, compact brushes, and minimap modes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from core import (
    Base,
    Faction,
    ProjectState,
    Route,
    RouteEndpoint,
    RouteType,
    EndpointKind,
    Point2D,
    TerrainSettings,
    TerrainStyle,
    deserialize_project,
    generate_terrain,
    serialize_project,
)
from source import (
    build_empires_starter_document,
    build_styled_terrain_vmf_document,
    resolve_gui_export_settings,
)
from source.displacement.builder import DEFAULT_BASE_BRUSH_DEPTH_HU, NON_DISPLACEMENT_MATERIAL
from source.displacement.fidelity import compare_heightfield_to_export
from source.minimap_overview import export_minimap_image
from source.skybox_assets import gui_starter_profile
from source.terrain_materials import install_custom_terrain_materials
from source.vmf.writer import VMFWriter


def _sample_canyon_project() -> tuple[ProjectState, object]:
    be = Base(Faction.BE, -4096.0, 0.0)
    nf = Base(Faction.NF, 4096.0, 0.0)
    route = Route(
        route_id="r-main",
        route_type=RouteType.MAIN,
        points=(Point2D(-4096.0, 0.0), Point2D(4096.0, 0.0)),
        width_hu=1024.0,
        start_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.BE.value),
        end_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.NF.value),
    )
    state = ProjectState(
        map_name="stufe1_export_test",
        map_width_hu=12288.0,
        map_height_hu=8192.0,
        seed=42,
        be_base=be,
        nf_base=nf,
        routes=(route,),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            terrain_height_hu=1024.0,
            route_path_width_hu=512.0,
        ),
    )
    terrain = generate_terrain(state)
    state = replace(state, terrain_result=terrain)
    return state, terrain


def test_compact_base_brushes_and_nodraw_non_displacement_sides() -> None:
    state, terrain = _sample_canyon_project()
    settings = resolve_gui_export_settings(state, terrain)
    assert settings.base_brush_depth_hu == DEFAULT_BASE_BRUSH_DEPTH_HU == 16.0

    doc = build_styled_terrain_vmf_document(state, terrain, gui_starter_profile(state))
    assert doc.world.solids
    z_off = float(state.export_z_offset_hu)
    disp_solids = [s for s in doc.world.solids if any(side.displacement is not None for side in s.sides)]
    blocker_solids = [s for s in doc.world.solids if not any(side.displacement is not None for side in s.sides)]
    assert disp_solids
    for solid in disp_solids:
        disp_sides = [s for s in solid.sides if s.displacement is not None]
        other_sides = [s for s in solid.sides if s.displacement is None]
        assert len(disp_sides) == 1
        assert len(other_sides) == 5
        assert all(s.material == NON_DISPLACEMENT_MATERIAL for s in other_sides)
        z_vals = [pt.z for side in solid.sides for pt in side.plane]
        assert max(z_vals) == z_off
        assert min(z_vals) == z_off - 16.0
    # Default-on terrain VIS blockers must be pure nodraw world brushes.
    for solid in blocker_solids:
        assert len(solid.sides) == 6
        assert all(s.material == NON_DISPLACEMENT_MATERIAL for s in solid.sides)

    # Exact height fidelity is preserved (displacement distances match heightfield at top_z == export_z_offset_hu).
    assert compare_heightfield_to_export(terrain.heightfield, doc).core_points.max_abs_dev_hu < 1e-9


def test_styled_terrain_vmf_exports_biome_materials_and_blend_alphas() -> None:
    state, terrain = _sample_canyon_project()
    doc = build_styled_terrain_vmf_document(state, terrain, gui_starter_profile(state))
    disp_sides = [s for solid in doc.world.solids for s in solid.sides if s.displacement is not None]
    assert disp_sides
    assert all(s.displacement.alphas is not None for s in disp_sides)
    assert any(
        val > 0
        for s in disp_sides
        for row in s.displacement.alphas
        for val in row
    )


def test_export_geometry_settings_roundtrip_and_apply_to_profile() -> None:
    state, terrain = _sample_canyon_project()
    custom = replace(
        state,
        export_disp_power=3,
        export_tile_width_hu=1024.0,
        export_brush_depth_hu=1.0,
    )
    assert deserialize_project(serialize_project(custom)) == custom
    profile = gui_starter_profile(custom)
    assert profile.terrain_power == 3
    assert profile.terrain_power_candidates == (3,)
    assert profile.terrain_tile_target_width_hu == 1024.0
    assert profile.base_brush_depth_hu == 1.0

    doc = build_styled_terrain_vmf_document(custom, terrain, profile)
    z_vals = [pt.z for side in doc.world.solids[0].sides for pt in side.plane]
    assert min(z_vals) == float(custom.export_z_offset_hu) - 1.0
    assert all(
        s.displacement.power == 3
        for solid in doc.world.solids
        for s in solid.sides
        if s.displacement is not None
    )


def test_starter_vmf_install_custom_materials_writes_referenced_vmts(tmp_path: Path) -> None:
    state, terrain = _sample_canyon_project()
    result = build_empires_starter_document(state, terrain, gui_starter_profile(state))
    doc = result.require_document()
    vmf_text = VMFWriter().to_text(doc)
    written = install_custom_terrain_materials(tmp_path, vmf_text)
    assert written
    assert any(p.suffix == ".vmt" and p.is_file() for p in written)


def test_minimap_export_respects_include_overlays_flag(tmp_path: Path) -> None:
    state, terrain = _sample_canyon_project()
    with_markers = export_minimap_image(
        state,
        terrain.heightfield,
        tmp_path / "with_markers.png",
        terrain=terrain,
        size_px=256,
        include_overlays=True,
    )
    without_markers = export_minimap_image(
        state,
        terrain.heightfield,
        tmp_path / "without_markers.png",
        terrain=terrain,
        size_px=256,
        include_overlays=False,
    )
    with Image.open(with_markers) as img_a:
        a = np.asarray(img_a)
    with Image.open(without_markers) as img_b:
        b = np.asarray(img_b)
    assert a.shape == b.shape == (256, 256, 3)
    assert not np.array_equal(a, b)
