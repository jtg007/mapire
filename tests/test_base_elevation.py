"""Regression tests for NF/BE base elevation (model, serialization, symmetry, terrain, starter entities, UI)."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from core import (
    Base,
    BuildPlot,
    EndpointKind,
    Faction,
    Junction,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    SymmetryMode,
    SymmetryFixOptions,
    SymmetryStrategy,
    TerrainSettings,
    TerrainStyle,
    UpdateBase,
    deserialize_project,
    fix_symmetry,
    generate_terrain,
    project_to_dict,
    serialize_project,
    validate_project_state,
    validate_project_warnings,
    validate_ramp_feasibility,
    validate_water_clearance,
)
from core.terrain.heightfield import GridSampling
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, build_empires_starter_document
from source.preview_assets import resolve_gameplay_model_instances
from ui.map_editor import Selection
from ui.project_controller import ProjectController


def _make_base_elevation_state(
    *,
    be_height: float = 0.0,
    nf_height: float = 0.0,
    style: TerrainStyle = TerrainStyle.CANYON,
    base_pad_radius_hu: float = 1536.0,
    include_build_plot: bool = False,
) -> ProjectState:
    be = Base(Faction.BE, -4096.0, 0.0, base_height=be_height)
    nf = Base(Faction.NF, 4096.0, 0.0, base_height=nf_height)
    j_mid = Junction("j-mid", 0.0, 0.0, base_height=0.0, radius=768.0)
    routes = (
        Route(
            "route-be-mid",
            RouteType.MAIN,
            (Point2D(-4096.0, 0.0), Point2D(0.0, 0.0)),
            1024.0,
            RouteEndpoint.base(Faction.BE),
            RouteEndpoint.junction("j-mid"),
        ),
        Route(
            "route-mid-nf",
            RouteType.MAIN,
            (Point2D(0.0, 0.0), Point2D(4096.0, 0.0)),
            1024.0,
            RouteEndpoint.junction("j-mid"),
            RouteEndpoint.base(Faction.NF),
        ),
    )
    plots = (
        (BuildPlot("plot-be-1", -4096.0, 1024.0, radius_hu=1024.0, faction=Faction.BE),)
        if include_build_plot
        else ()
    )
    return ProjectState(
        map_name="base_elev_test",
        map_width_hu=12288.0,
        map_height_hu=8192.0,
        seed=42,
        be_base=be,
        nf_base=nf,
        resources=(
            Resource("res-be", -2048.0, 2048.0),
            Resource("res-nf", 2048.0, -2048.0),
        ),
        junctions=(j_mid,),
        routes=routes,
        build_plots=plots,
        terrain_settings=TerrainSettings(
            style=style,
            terrain_height_hu=1400.0,
            base_pad_radius_hu=base_pad_radius_hu,
            smoothing_sigma_hu=120.0,
            floor_relief_hu=0.0,
            floor_hills_hu=0.0,
            floor_detail_hu=0.0,
        ),
    )


def _entity_origin(entity) -> tuple[float, float, float]:
    raw = dict(entity.properties)["origin"]
    x, y, z = (float(part) for part in raw.split())
    return x, y, z


def test_serialization_legacy_default_and_roundtrip() -> None:
    zero_state = _make_base_elevation_state(be_height=0.0, nf_height=0.0)
    raw_zero = project_to_dict(zero_state)
    # Default 0.0 must be omitted to keep legacy project digests bit-for-bit identical.
    assert "base_height" not in raw_zero["bases"]["BE"]
    assert "base_height" not in raw_zero["bases"]["NF"]

    # Legacy JSON without base_height loads cleanly to 0.0.
    loaded_legacy = deserialize_project(json.dumps(raw_zero))
    assert loaded_legacy.be_base is not None and loaded_legacy.be_base.base_height == 0.0
    assert loaded_legacy.nf_base is not None and loaded_legacy.nf_base.base_height == 0.0

    # Non-zero base heights round-trip faithfully.
    elevated = _make_base_elevation_state(be_height=384.0, nf_height=-128.0)
    payload = serialize_project(elevated)
    loaded = deserialize_project(payload)
    assert loaded.be_base is not None and loaded.be_base.base_height == pytest.approx(384.0)
    assert loaded.nf_base is not None and loaded.nf_base.base_height == pytest.approx(-128.0)


def test_validation_non_finite_ramp_feasibility_and_water_clearance() -> None:
    bad = _make_base_elevation_state(be_height=float("nan"))
    issues = validate_project_state(bad)
    assert any(issue.code == "invalid_height" and issue.path == "be_base.base_height" for issue in issues)

    # Steep route out of a very high base should emit a ramp feasibility warning.
    steep = _make_base_elevation_state(be_height=3000.0, nf_height=0.0)
    ramp_warnings = validate_ramp_feasibility(steep, max_slope_degrees=25.0)
    assert any("route-be-mid" in w.message for w in ramp_warnings)

    # Water archetypes warn when base_height drops at or below water level.
    coast_low = _make_base_elevation_state(be_height=-128.0, nf_height=0.0, style=TerrainStyle.COAST)
    coast_warnings = validate_water_clearance(coast_low)
    assert any(w.code == "submerged_base_height" and w.path == "be_base.base_height" for w in coast_warnings)
    assert any(w.code == "submerged_base_height" for w in validate_project_warnings(coast_low))

    islands_low = _make_base_elevation_state(be_height=-192.0, nf_height=0.0, style=TerrainStyle.ISLANDS)
    assert any(w.code == "submerged_base_height" for w in validate_water_clearance(islands_low))

    # Safe positive height on Coast emits no water clearance warning.
    coast_high = _make_base_elevation_state(be_height=256.0, nf_height=256.0, style=TerrainStyle.COAST)
    assert validate_water_clearance(coast_high) == ()


def test_undo_redo_symmetry_mirroring_and_fix_symmetry() -> None:
    state = _make_base_elevation_state(be_height=0.0, nf_height=0.0)
    ctrl = ProjectController(state)

    # Asymmetric edit + Undo/Redo.
    ctrl.update_base(Faction.BE, base_height=256.0, symmetry_mode=SymmetryMode.OFF)
    assert ctrl.base(Faction.BE).base_height == pytest.approx(256.0)
    assert ctrl.base(Faction.NF).base_height == pytest.approx(0.0)

    ctrl.undo()
    assert ctrl.base(Faction.BE).base_height == pytest.approx(0.0)
    ctrl.redo()
    assert ctrl.base(Faction.BE).base_height == pytest.approx(256.0)

    # Moving a base preserves its base_height.
    ctrl.set_base(Faction.BE, -4000.0, 128.0)
    assert ctrl.base(Faction.BE).base_height == pytest.approx(256.0)

    # Active symmetry mirrors BE height change to NF atomically in one Undo/Redo step.
    ctrl.update_base(Faction.BE, base_height=384.0, symmetry_mode=SymmetryMode.POINT_180)
    assert ctrl.base(Faction.BE).base_height == pytest.approx(384.0)
    assert ctrl.base(Faction.NF).base_height == pytest.approx(384.0)

    ctrl.undo()
    assert ctrl.base(Faction.BE).base_height == pytest.approx(256.0)
    assert ctrl.base(Faction.NF).base_height == pytest.approx(0.0)

    ctrl.redo()
    assert ctrl.base(Faction.BE).base_height == pytest.approx(384.0)
    assert ctrl.base(Faction.NF).base_height == pytest.approx(384.0)

    # fix_symmetry balances asymmetric base heights in BALANCE_BOTH strategy and mirrors in MIRROR_BE_TO_NF.
    asym = _make_base_elevation_state(be_height=128.0, nf_height=384.0)
    repaired_avg = fix_symmetry(asym, SymmetryFixOptions(mode=SymmetryMode.POINT_180, strategy=SymmetryStrategy.BALANCE_BOTH)).state
    assert repaired_avg.be_base.base_height == pytest.approx(256.0)
    assert repaired_avg.nf_base.base_height == pytest.approx(256.0)

    repaired_mir = fix_symmetry(asym, SymmetryFixOptions(mode=SymmetryMode.POINT_180, strategy=SymmetryStrategy.MIRROR_BE_TO_NF)).state
    assert repaired_mir.be_base.base_height == pytest.approx(128.0)
    assert repaired_mir.nf_base.base_height == pytest.approx(128.0)

    # Direct UpdateBase command works standalone.
    direct = UpdateBase(Faction.NF, base_height=-64.0).apply(state)
    assert direct.nf_base.base_height == pytest.approx(-64.0)


def test_elevated_base_plateau_route_rim_and_starter_entities_preview_equals_export() -> None:
    state = _make_base_elevation_state(
        be_height=384.0,
        nf_height=384.0,
        style=TerrainStyle.CANYON,
        base_pad_radius_hu=1536.0,
        include_build_plot=True,
    )
    terrain = generate_terrain(state, sampling=GridSampling(97, 65))
    field = terrain.heightfield

    # 1. Entire base plateau (and overlapping build plot) sits flat at +384 HU.
    for cx, cy in ((-4096.0, 0.0), (4096.0, 0.0)):
        for dx, dy in ((0.0, 0.0), (640.0, 0.0), (-640.0, 0.0), (0.0, 640.0), (0.0, -640.0), (960.0, 0.0)):
            z = field.sample_world(cx + dx, cy + dy)
            assert z == pytest.approx(384.0, abs=18.0), f"Expected flat +384 HU plateau at ({cx+dx}, {cy+dy}), got {z:.1f}"

    # Overlapping BE build plot inherits +384 HU instead of cutting a Z=0 hole.
    z_plot = field.sample_world(-4096.0, 1024.0)
    assert z_plot == pytest.approx(384.0, abs=24.0)

    # 2. Route from BE (-4096, 0) to j-mid (0, 0) stays flat inside base radius (~1536 HU)
    #    and slopes down ONLY outside the base radius toward j-mid at 0 HU.
    z_inside_rim = field.sample_world(-4096.0 + 1152.0, 0.0)
    z_mid_ramp = field.sample_world(-2048.0, 0.0)
    z_junction = field.sample_world(0.0, 0.0)
    assert z_inside_rim == pytest.approx(384.0, abs=20.0)
    assert 60.0 < z_mid_ramp < 340.0
    assert z_junction == pytest.approx(0.0, abs=20.0)

    # 3. Starter VMF export places ALL base buildings, CVs, spawns, base resources, and dressing props on +384 HU!
    committed_state = replace(state, terrain_result=terrain)
    profile_with_spawns = replace(DEFAULT_EMPIRES_STARTER_PROFILE, spawn_count_per_faction=4)
    starter = build_empires_starter_document(committed_state, terrain, profile=profile_with_spawns)
    assert starter.document is not None, f"Starter build failed: {starter.diagnostics}"
    entities = starter.document.entities
    by_class: dict[str, list] = {}
    for ent in entities:
        by_class.setdefault(ent.classname, []).append(ent)

    # Check commanders, barracks, refineries, vehicle factories, infantry spawns, base resource points.
    checked_classes = (
        "emp_imp_commander",
        "emp_nf_commander",
        "emp_building_imp_barracks",
        "emp_building_nf_barracks",
        "emp_building_imp_refinery",
        "emp_building_nf_refinery",
        "emp_info_player_imp",
        "emp_info_player_nf",
    )
    z_off = float(state.export_z_offset_hu)
    for cls in checked_classes:
        ents = by_class.get(cls, [])
        assert ents, f"Missing expected starter entity class {cls}"
        for ent in ents:
            ex, ey, ez = _entity_origin(ent)
            ground_z = field.sample_world(ex, ey)
            assert ground_z == pytest.approx(384.0, abs=24.0), f"{cls} not on elevated plateau (ground={ground_z:.1f})"
            assert ez >= ground_z + z_off - 16.0, f"{cls} sunk below plateau: z={ez:.1f}, ground={ground_z + z_off:.1f}"
            assert ez <= ground_z + z_off + 160.0, f"{cls} floating too high: z={ez:.1f}, ground={ground_z + z_off:.1f}"

    for vf_cls in ("emp_building_imp_vehiclefactory", "emp_building_nf_vehiclefactory"):
        for ent in by_class.get(vf_cls, []):
            ex, ey, ez = _entity_origin(ent)
            ground_z = field.sample_world(ex, ey)
            assert ground_z == pytest.approx(384.0, abs=24.0)
            assert abs(ez - (ground_z + z_off)) <= 20.0

    # Base resource points (tg_be_resource_01 / tg_nf_resource_01) must sit on +384 HU (+ export_z_offset_hu).
    base_res_ents = [
        ent for ent in by_class.get("emp_resource_point", [])
        if dict(ent.properties).get("targetname") in ("tg_be_resource_01", "tg_nf_resource_01")
    ]
    assert len(base_res_ents) == 2
    for ent in base_res_ents:
        ex, ey, ez = _entity_origin(ent)
        assert ez == pytest.approx(384.0 + z_off, abs=24.0)

    # 4. Preview = Export: 3D preview gameplay instances match the elevated plateau Z!
    preview_instances = resolve_gameplay_model_instances(state, field, DEFAULT_EMPIRES_STARTER_PROFILE)
    base_instances = [inst for inst in preview_instances if inst.kind_id in ("commander", "building")]
    assert len(base_instances) >= 6
    for inst in base_instances:
        ground_z = field.sample_world(inst.x, inst.y)
        assert ground_z == pytest.approx(384.0, abs=24.0)
        assert inst.z >= ground_z - 16.0
        assert inst.z <= ground_z + 160.0


def test_elevated_base_on_coast_stays_dry_and_elevated() -> None:
    state = _make_base_elevation_state(be_height=256.0, nf_height=256.0, style=TerrainStyle.COAST)
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    assert terrain.water_level_hu is not None
    z_be = terrain.heightfield.sample_world(-4096.0, 0.0)
    z_nf = terrain.heightfield.sample_world(4096.0, 0.0)
    assert z_be > terrain.water_level_hu + 250.0
    assert z_nf > terrain.water_level_hu + 250.0


def test_base_inspector_visibility_and_editing() -> None:
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    state = _make_base_elevation_state(be_height=0.0, nf_height=0.0)
    ctrl = ProjectController(state)
    window = MainWindow(controller=ctrl)
    try:
        window.show()
        app.processEvents()

        # Initially nothing selected -> base_inspector hidden.
        assert not window.base_inspector.isVisible()

        # Select BE base -> base_inspector visible with correct label/suffix/step.
        window.map_editor._set_selection(Selection.base(Faction.BE.value))
        app.processEvents()
        assert window.base_inspector.isVisible()
        assert not window.junction_inspector.isVisible()
        assert not window.resource_inspector.isVisible()
        assert window.base_inspector.title_label.text() == "BE Base:"
        assert window.base_inspector.height_spin.suffix() == " HU"
        assert window.base_inspector.height_spin.singleStep() == pytest.approx(16.0)
        assert window.base_inspector.height_spin.value() == pytest.approx(0.0)

        # Commit +384 HU with symmetry active -> updates BOTH BE and NF bases.
        window.map_editor.set_symmetry_mode(SymmetryMode.POINT_180)
        window.base_inspector.height_spin.setValue(384.0)
        window.base_inspector.height_spin.editingFinished.emit()
        app.processEvents()

        assert ctrl.base(Faction.BE).base_height == pytest.approx(384.0)
        assert ctrl.base(Faction.NF).base_height == pytest.approx(384.0)

        # Select NF base -> displays 384 HU.
        window.map_editor._set_selection(Selection.base(Faction.NF.value))
        app.processEvents()
        assert window.base_inspector.isVisible()
        assert window.base_inspector.title_label.text() == "NF Base:"
        assert window.base_inspector.height_spin.value() == pytest.approx(384.0)

        # Undo restores both bases to 0.0 HU.
        ctrl.undo()
        app.processEvents()
        assert ctrl.base(Faction.BE).base_height == pytest.approx(0.0)
        assert ctrl.base(Faction.NF).base_height == pytest.approx(0.0)
    finally:
        window.close()
