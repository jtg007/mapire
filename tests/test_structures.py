"""Domain tests for symmetric Bridge, Bunker & Retaining Wall prefabs (Preview = Export)."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from core import (
    AddStructures,
    Base,
    ClearStructures,
    Faction,
    HeightField,
    MoveStructure,
    ProjectState,
    RemoveStructure,
    ReplaceTerrain,
    Resource,
    StateValidationError,
    StructureKind,
    StructurePrefab,
    SymmetryMode,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    UpdateStructure,
    build_structure_geometry,
    create_structure,
    deserialize_project,
    find_symmetric_structures,
    generation_inputs,
    mirror_structures,
    point_inside_structure_footprint,
    serialize_project,
)
from core.props import PropSettings, all_prop_placements
from source import EmpiresStarterProfile, build_empires_starter_document, build_structures_vmf
from source.vmf import VMFWriter
from source.vmf.ids import DeterministicIdAllocator
from source.vmf_import import parse_vmf_text
from ui.project_controller import ProjectController
from ui.structure_tool import build_structures_mesh
from ui.tools import Selection


def _sloped_ravine_state() -> tuple[ProjectState, TerrainResult]:
    xs = np.linspace(-4096.0, 4096.0, 65)
    ys = np.linspace(-4096.0, 4096.0, 65)
    xx, yy = np.meshgrid(xs, ys)
    # Ravine cutting north-south around x=0 (depth -160 HU) with gentle side slopes
    heights = 120.0 - 280.0 * np.exp(-((xx / 420.0) ** 2)) + 0.015 * yy
    field = HeightField(heights.astype(np.float64), 8192.0, 8192.0)
    terrain = TerrainResult(
        field,
        TerrainStyle.HILLS,
        TerrainMetadata(float(heights.min()), float(heights.max()), water_level_hu=-80.0),
    )
    state = ProjectState(
        map_name="structures_fixture",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=101,
        be_base=Base(Faction.BE, -2400.0, 0.0),
        nf_base=Base(Faction.NF, 2400.0, 0.0),
        resources=(Resource("res-a", -1200.0, 1200.0), Resource("res-b", 1200.0, -1200.0)),
        terrain_settings=TerrainSettings(style=TerrainStyle.HILLS),
    )
    return ReplaceTerrain(terrain).apply(state), terrain


def test_structures_001_all_kinds_grounding_and_convex_prisms() -> None:
    _state, terrain = _sloped_ravine_state()
    field = terrain.heightfield

    bridge = create_structure("s-bridge", StructureKind.BRIDGE, 0.0, 0.0, yaw_degrees=15.0)
    bunker = create_structure("s-bunker", StructureKind.BUNKER, -1400.0, 600.0, yaw_degrees=37.0, faction=Faction.BE)
    wall = create_structure("s-wall", StructureKind.RETAINING_WALL, 1200.0, -800.0, yaw_degrees=125.0)

    for item in (bridge, bunker, wall):
        geom = build_structure_geometry(item, field, water_level_hu=terrain.water_level_hu)
        assert len(geom.prisms) >= 5
        assert len(geom.prop_anchors) >= 2
        assert len(geom.footprint_xy) == 4
        # Every prism must have strictly positive vertical thickness at all 4 vertical edges
        for prism in geom.prisms:
            assert len(prism.corners) == 8
            for i in range(4):
                assert prism.corners[i + 4][2] >= prism.corners[i][2] + 4.0 - 1e-6
        # Grounding check: foundation / piers / footing must bury strictly below local terrain at center
        center_z = field.sample_world(item.x, item.y)
        assert geom.bounds_min[2] < center_z - 32.0

    # Bridge clears the ravine water level cleanly
    b_geom = build_structure_geometry(bridge, field, water_level_hu=terrain.water_level_hu)
    assert b_geom.anchor_z_hu >= float(terrain.water_level_hu) + 48.0 - 1e-6


def test_structures_002_symmetry_commands_serialization_and_validation() -> None:
    state, terrain = _sloped_ravine_state()
    before_gen = generation_inputs(state)

    bunker = create_structure("struct-1", StructureKind.BUNKER, -1500.0, 900.0, yaw_degrees=30.0, faction=Faction.BE)
    quad = mirror_structures(bunker, SymmetryMode.QUAD_XY)
    assert len(quad) == 4
    assert len({s.structure_id for s in quad}) == 4
    assert any(s.faction is Faction.NF for s in quad[1:])

    partners = find_symmetric_structures(quad, "struct-1", SymmetryMode.QUAD_XY)
    assert len(partners) == 3

    added = AddStructures(quad).apply(state)
    # Structures stay outside generation_inputs so terrain is never invalidated!
    assert generation_inputs(added) == before_gen
    assert added.terrain_result is terrain

    moved = MoveStructure("struct-1", -1600.0, 950.0, yaw_degrees=45.0, z_offset_hu=16.0).apply(added)
    s1 = next(s for s in moved.structures if s.structure_id == "struct-1")
    assert (s1.x, s1.y, s1.yaw_degrees, s1.z_offset_hu) == (-1600.0, 950.0, 45.0, 16.0)

    resized = UpdateStructure(replace(s1, length_hu=512.0)).apply(moved)
    assert next(s for s in resized.structures if s.structure_id == "struct-1").length_hu == 512.0

    # JSON serialization roundtrip preserves all fields
    raw_json = serialize_project(resized)
    restored = deserialize_project(raw_json)
    assert restored.structures == resized.structures

    removed = RemoveStructure("struct-1").apply(resized)
    assert len(removed.structures) == 3
    cleared = ClearStructures().apply(removed)
    assert cleared.structures == ()

    # Validation rejects duplicate IDs and invalid dimensions
    with pytest.raises(StateValidationError):
        AddStructures((bunker, bunker)).apply(state)
    with pytest.raises(StateValidationError):
        AddStructures((replace(bunker, width_hu=12.0),)).apply(state)


def test_structures_003_vmf_export_tangent_frames_and_preview_parity() -> None:
    state, terrain = _sloped_ravine_state()
    items = (
        create_structure("s-bridge", StructureKind.BRIDGE, 0.0, 0.0, yaw_degrees=23.0),
        create_structure("s-bunker", StructureKind.BUNKER, -1400.0, 600.0, yaw_degrees=137.0, faction=Faction.BE),
        create_structure("s-wall", StructureKind.RETAINING_WALL, 1400.0, -600.0, yaw_degrees=317.0, faction=Faction.NF),
    )
    state = AddStructures(items).apply(state)

    # Starter VMF export includes func_detail brush entities + verified prop_static + sunlit info_lighting
    built = build_empires_starter_document(state, terrain, EmpiresStarterProfile(prop_density=0.5))
    assert built.success and built.document is not None
    doc = built.document
    detail_ents = [e for e in doc.entities if e.classname == "func_detail"]
    assert len(detail_ents) == 3
    assert any(g.name == "Structures" for g in doc.visgroups)

    # Every emitted func_detail brush face must have strictly tangent, non-degenerate UV axes at arbitrary yaw!
    for ent in detail_ents:
        assert len(ent.solids) >= 5
        for solid in ent.solids:
            for side in solid.sides:
                p0, p1, p2 = (np.array([p.x, p.y, p.z], dtype=np.float64) for p in side.plane)
                normal = np.cross(p2 - p0, p1 - p0)
                normal /= np.linalg.norm(normal)
                u = np.array([float(v) for v in side.uaxis[1:].split()[:3]])
                v = np.array([float(v) for v in side.vaxis[1:].split()[:3]])
                assert abs(float(np.dot(normal, u))) < 1e-5
                assert abs(float(np.dot(normal, v))) < 1e-5
                assert abs(float(np.dot(normal, np.cross(u, v)))) > 0.99

    # VMF text writes and parses back cleanly with all func_detail solids intact
    vmf_text = VMFWriter().to_text(doc)
    parsed = parse_vmf_text(vmf_text)
    parsed_details = [
        block
        for block in parsed.blocks
        if block.name == "entity"
        and any(prop.key == "classname" and prop.value == "func_detail" for prop in block.properties)
    ]
    assert len(parsed_details) == 3
    assert sum(sum(1 for c in block.blocks if c.name == "solid") for block in parsed_details) == sum(
        len(e.solids) for e in detail_ents
    )

    # Auto-VIS func_visclusters overlapping a structure must stay strictly above that structure's roof
    if built.vis_optimization_plan and built.vis_optimization_plan.visclusters:
        s_bounds = [
            (
                float(g.bounds_min[0]),
                float(g.bounds_min[1]),
                float(g.bounds_max[0]),
                float(g.bounds_max[1]),
                float(g.bounds_max[2]),
            )
            for g in (
                build_structure_geometry(s, terrain.heightfield, water_level_hu=terrain.water_level_hu)
                for s in state.structures
            )
        ]
        for vc in built.vis_optimization_plan.visclusters:
            for smin_x, smin_y, smax_x, smax_y, smax_z in s_bounds:
                if not (vc.max_x_hu <= smin_x or vc.min_x_hu >= smax_x or vc.max_y_hu <= smin_y or vc.min_y_hu >= smax_y):
                    assert vc.min_z_hu >= smax_z + 128.0 - 1e-6

    # Preview = Export parity: 3D mesh bundle bounds match VMF geometry bounds & ray picking hits bridge!
    bundle = build_structures_mesh(state.structures, terrain.heightfield, water_level_hu=terrain.water_level_hu)
    assert bundle.mesh.vertex_count > 0
    assert bundle.structure_ids == ("s-bridge", "s-bunker", "s-wall")
    bridge_geom = build_structure_geometry(items[0], terrain.heightfield, water_level_hu=terrain.water_level_hu)
    np.testing.assert_allclose(bundle.bounds[0, 0], bridge_geom.bounds_min, atol=1e-2)
    np.testing.assert_allclose(bundle.bounds[0, 1], bridge_geom.bounds_max, atol=1e-2)

    hit = bundle.pick(
        np.array([0.0, 0.0, 1200.0], dtype=np.float64),
        np.array([0.0, 0.0, -1.0], dtype=np.float64),
        5000.0,
    )
    assert hit == "s-bridge"

    # Procedural props never spawn inside placed structure footprints
    placements = all_prop_placements(state, terrain.heightfield, PropSettings(density=1.0))
    for prop in placements:
        for item in items:
            assert not point_inside_structure_footprint(item, prop.x, prop.y, margin_hu=0.0)


def test_structures_004_controller_symmetric_place_rotate_delete_and_undo() -> None:
    state, _terrain = _sloped_ravine_state()
    controller = ProjectController(state)

    primary = controller.add_structure(
        StructureKind.BUNKER,
        -1200.0,
        800.0,
        yaw_degrees=30.0,
        symmetry_mode=SymmetryMode.POINT_180,
    )
    assert len(controller.state.structures) == 2
    partner = next(s for s in controller.state.structures if s.structure_id != primary.structure_id)
    assert math.isclose(partner.x, 1200.0, abs_tol=1e-3)
    assert math.isclose(partner.y, -800.0, abs_tol=1e-3)
    assert math.isclose(partner.yaw_degrees, 210.0, abs_tol=1e-3)

    # Rotate symmetrically in 1 atomic Undo step
    controller.rotate_structure_selections(
        (Selection.structure(primary.structure_id),), 15.0, symmetry_mode=SymmetryMode.POINT_180
    )
    assert math.isclose(controller.structure(primary.structure_id).yaw_degrees, 45.0, abs_tol=1e-3)
    assert math.isclose(controller.structure(partner.structure_id).yaw_degrees, 225.0, abs_tol=1e-3)

    # Delete symmetrically in 1 atomic Undo step
    controller.delete_selection(Selection.structure(primary.structure_id), symmetry_mode=SymmetryMode.POINT_180)
    assert controller.state.structures == ()

    # Undo restores both bunkers; second undo reverts rotation; third undo removes both!
    controller.undo()
    assert len(controller.state.structures) == 2
    controller.undo()
    assert math.isclose(controller.structure(primary.structure_id).yaw_degrees, 30.0, abs_tol=1e-3)
    controller.undo()
    assert controller.state.structures == ()


def test_structures_005_polish_regression_symmetry_collision_bounds_and_minimap() -> None:
    from core import (
        SetMapDimensions,
        mirror_structures,
        structure_symmetric_yaw,
    )
    from core.structure_collision import StructureCollisionIndex
    from source.minimap_overview import render_minimap_overview_image
    from source.structures_vmf import STRUCTURE_MATERIALS

    state, terrain = _sloped_ravine_state()
    controller = ProjectController(state)

    # 1) GUI delete crash regression: attached_routes_for_selection on STRUCTURE never raises UnboundLocalError
    bunker = controller.add_structure(StructureKind.BUNKER, -1000.0, 600.0, yaw_degrees=35.0)
    assert controller.attached_routes_for_selection(Selection.structure(bunker.structure_id)) == ()

    # 2) RETAINING_WALL mirror yaw under MIRROR_X, MIRROR_Y, QUAD_XY keeps front face (+Y) mirrored outward
    wall = StructurePrefab(
        "w1", StructureKind.RETAINING_WALL, -1200.0, 800.0, yaw_degrees=15.0, length_hu=1024.0, width_hu=192.0, height_hu=320.0
    )
    assert math.isclose(structure_symmetric_yaw(StructureKind.RETAINING_WALL, 15.0, SymmetryMode.MIRROR_X), 345.0, abs_tol=1e-3)
    assert math.isclose(structure_symmetric_yaw(StructureKind.RETAINING_WALL, 15.0, SymmetryMode.MIRROR_Y), 165.0, abs_tol=1e-3)
    quad_bunkers = mirror_structures(
        replace(bunker, faction=Faction.BE), SymmetryMode.QUAD_XY, be_base=state.be_base, nf_base=state.nf_base
    )
    assert len(quad_bunkers) == 4
    factions = [b.faction for b in quad_bunkers]
    assert factions.count(Faction.BE) == 2 and factions.count(Faction.NF) == 2

    # 3) Matte VPK concrete materials (never unbaked $envmap concretewall04 / ceiling01)
    for role, (mat_name, _scale) in STRUCTURE_MATERIALS.items():
        assert "concretewall04" not in mat_name.lower()
        assert "ceiling01" not in mat_name.lower()

    # 4) Bridge 5-point buried lip on tilted cross-slope bank + StructureCollisionIndex deck/bunker queries
    bridge = StructurePrefab(
        "br-tilt", StructureKind.BRIDGE, 0.0, 0.0, yaw_degrees=0.0, length_hu=1280.0, width_hu=384.0, height_hu=256.0
    )
    idx = StructureCollisionIndex.from_structures((bridge, bunker), terrain.heightfield, water_level_hu=terrain.water_level_hu)
    # Bridge deck at center sits well above ravine floor
    ravine_z = float(terrain.heightfield.sample_world(0.0, 0.0))
    deck_z, on_deck = idx.sample_surface_z(0.0, 0.0, ravine_z, ref_z=ravine_z + 400.0)
    assert on_deck and deck_z > ravine_z + 100.0
    # Bunker interior floor stays inside when ref_z is near ground (doesn't snap to roof)
    bunker_ground = float(terrain.heightfield.sample_world(bunker.x, bunker.y))
    inside_z, _ = idx.sample_surface_z(bunker.x, bunker.y, bunker_ground, ref_z=bunker_ground + 8.0)
    assert inside_z < bunker_ground + bunker.height_hu * 0.75

    # 5) SetMapDimensions scales structures when scale_layout=True
    with_b = replace(state, structures=(bridge, bunker))
    scaled = SetMapDimensions(16384.0, 16384.0, scale_layout=True).apply(with_b)
    sb = next(s for s in scaled.structures if s.structure_id == bunker.structure_id)
    assert abs(sb.x) > abs(bunker.x)

    # 6) Minimap overview renders bridges visibly over terrain
    img_no_s = render_minimap_overview_image(state, terrain.heightfield, size_px=128, terrain=terrain)
    img_with_s = render_minimap_overview_image(with_b, terrain.heightfield, size_px=128, terrain=terrain)
    assert not np.array_equal(np.asarray(img_no_s), np.asarray(img_with_s))


def test_structure_2d_placement_and_3d_rotation_and_selection_no_crash() -> None:
    from PySide6.QtWidgets import QApplication

    from core import Point2D
    from ui.map_editor import MapEditor
    from ui.map_layers import MapOverlayFlags
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool, Selection, SelectionKind
    from ui.viewport_3d import TerrainViewport3D

    _app = QApplication.instance() or QApplication([])
    state, terrain = _sloped_ravine_state()
    controller = ProjectController(state)

    editor = MapEditor(controller)
    messages: list[str] = []
    editor.message.connect(messages.append)
    try:
        editor.set_tool(EditorTool.STRUCTURE)
        editor._place_structure(Point2D(800.0, 400.0))
        assert len(controller.state.structures) == 1
        assert editor.selection is not None
        assert editor.selection.kind is SelectionKind.STRUCTURE
        assert messages and "Placed" in messages[-1]
    finally:
        editor.close()

    struct_id = controller.state.structures[0].structure_id
    vp = TerrainViewport3D(controller)
    try:
        vp.canvas.set_game_dir(None)
        vp.set_scene(controller.state, terrain, MapOverlayFlags())
        vp.set_selected_structures(frozenset({struct_id}))
        assert vp.canvas._selected_structure_ids == frozenset({struct_id})

        vp.set_tool(EditorTool.SELECT)
        vp._set_selection_3d(Selection.structure(struct_id))
        yaw_before = controller.structure(struct_id).yaw_degrees
        vp._nudge_brush(1)
        yaw_after = controller.structure(struct_id).yaw_degrees
        assert math.isclose((yaw_after - yaw_before) % 360.0, 15.0, abs_tol=1e-3)
    finally:
        vp.close()
