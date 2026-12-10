"""Comprehensive tests for all 13 Empires 2.39 & Bot Map Zones across core, VMF export, Build Check, and UI."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from srctools import VMF, Vec
from srctools.keyvalues import Keyvalues

from core import (
    AddMapZones,
    CLIP_MATERIAL_ALL,
    CLIP_MATERIAL_BLOCKBULLETS,
    CLIP_MATERIAL_PLAYER,
    ClearMapZones,
    GridSampling,
    MAP_ZONE_KIND_ORDER,
    MAP_ZONE_SPECS,
    MapZone,
    MapZoneKind,
    Point2D,
    RemoveMapZone,
    SymmetryMode,
    TOOL_MATERIAL_TRIGGER,
    TerrainStyle,
    UpdateMapZone,
    WalkabilityMode,
    build_map_zones_symmetric,
    build_zone_entity_keyvalues,
    decompose_polygon_to_convex_2d,
    deserialize_project,
    generate_terrain,
    load_project,
    map_zone_spec,
    rect_polygon,
    serialize_project,
    signed_area_2d,
)
from core.block_zones import procedural_playtest_clip_boxes
from core.empires_build_catalog import BuildingKind, Faction
from core.empires_build_rules import EmpiresBuildContext, evaluate_placement_point
from core.scene import (
    VMF_WAVE2_CAPABILITIES,
    VmfOverlaySceneBackend,
    default_sidecar_path,
    load_overlay_sidecar,
    save_overlay_sidecar,
)
from source.empires_starter import build_empires_starter_document
from source.vmf.writer import VMFWriter
from source.vmf_scene import VISGROUP_MAPIRE_BLOCK_ZONES, export_vmf_with_overlay, load_vmf_scene
from tests.test_canyon_shaping import EXAMPLE


def _write_minimal_vmf(path: Path) -> Path:
    vmf = VMF()
    floor = vmf.make_prism(Vec(-2048, -2048, -64), Vec(2048, 2048, 0), mat="CONCRETE/CONCRETEFLOOR001A")
    vmf.add_brush(floor.solid)
    vmf.create_ent(classname="info_player_start", origin="0 -1024 16", angles="0 90 0")
    path.write_text(vmf.export(inc_version=False), encoding="utf-8")
    return path


def test_all_13_empires_and_bot_zone_specs_and_fgd_keyvalues() -> None:
    assert len(MAP_ZONE_KIND_ORDER) == 13
    assert set(MAP_ZONE_KIND_ORDER) == set(MapZoneKind)
    assert set(MAP_ZONE_SPECS) == set(MapZoneKind)

    # World clips
    assert map_zone_spec(MapZoneKind.CLIP_ALL).brush_material == CLIP_MATERIAL_ALL
    assert map_zone_spec(MapZoneKind.PLAYER_CLIP).brush_material == CLIP_MATERIAL_PLAYER
    assert map_zone_spec(MapZoneKind.BLOCK_BULLETS).brush_material == CLIP_MATERIAL_BLOCKBULLETS
    for clip_k in (MapZoneKind.CLIP_ALL, MapZoneKind.PLAYER_CLIP, MapZoneKind.BLOCK_BULLETS):
        assert map_zone_spec(clip_k).is_world_clip
        assert build_zone_entity_keyvalues(clip_k) == {}

    # Verified Empires FGD keyvalues
    assert build_zone_entity_keyvalues(MapZoneKind.COMM_RESTRICT) == {}
    assert build_zone_entity_keyvalues(MapZoneKind.MINE_RESTRICT) == {}
    assert build_zone_entity_keyvalues(MapZoneKind.ENG_RESTRICT, team="BE") == {
        "restrictImp": "2",
        "restrictNF": "0",
        "turretRestrict": "3",
    }
    assert build_zone_entity_keyvalues(MapZoneKind.INFANTRY_RESTRICT, team="NF")["allowNF"] == "1"
    assert build_zone_entity_keyvalues(MapZoneKind.INFANTRY_RESTRICT, team="NF")["allowBE"] == "0"
    assert build_zone_entity_keyvalues(MapZoneKind.TRIGGER_HURT, team="ALL", damage=250)["spawnflags"] == "67"
    assert build_zone_entity_keyvalues(MapZoneKind.TRIGGER_HURT, team="BE", damage=250)["spawnflags"] == "16385"
    assert build_zone_entity_keyvalues(MapZoneKind.TRIGGER_HURT, team="NF", damage=250)["spawnflags"] == "8193"
    assert build_zone_entity_keyvalues(MapZoneKind.VEHICLE_REPAIR, team="BE")["BEEnabled"] == "1"
    assert build_zone_entity_keyvalues(MapZoneKind.VEHICLE_REPAIR, team="BE")["NFEnabled"] == "0"
    assert build_zone_entity_keyvalues(MapZoneKind.VEHICLE_SPAWN, team="NF")["NFEnabled"] == "1"
    assert build_zone_entity_keyvalues(MapZoneKind.VEHICLE_SPAWN, team="NF")["BEEnabled"] == "0"

    # Verified Bot Nav FGD keyvalues (-2/-1=Everyone, 2=NF, 3=IMP/BE)
    assert build_zone_entity_keyvalues(MapZoneKind.NAV_AVOID, team="ALL", nav_tags="engineer")["team"] == "-2"
    assert build_zone_entity_keyvalues(MapZoneKind.NAV_AVOID, team="BE", nav_tags="engineer")["team"] == "3"
    assert build_zone_entity_keyvalues(MapZoneKind.NAV_PREFER, team="NF")["team"] == "2"
    assert build_zone_entity_keyvalues(MapZoneKind.NAV_BLOCKER, team="ALL")["teamToBlock"] == "-1"
    assert build_zone_entity_keyvalues(MapZoneKind.NAV_BLOCKER, team="BE")["teamToBlock"] == "3"
    assert build_zone_entity_keyvalues(MapZoneKind.NAV_BLOCKER, team="NF")["teamToBlock"] == "2"


def test_convex_polygon_decomposition_and_symmetry_team_swap() -> None:
    # Convex rectangle stays 1 single CCW ring
    box = rect_polygon(-256.0, -128.0, 256.0, 128.0)
    parts_box = decompose_polygon_to_convex_2d(box)
    assert len(parts_box) == 1
    assert signed_area_2d(parts_box[0]) == pytest.approx(512.0 * 256.0)

    # Concave L-shape decomposes cleanly into 2 convex rectangles with identical total area
    l_shape = (
        Point2D(0.0, 0.0),
        Point2D(400.0, 0.0),
        Point2D(400.0, 100.0),
        Point2D(100.0, 100.0),
        Point2D(100.0, 400.0),
        Point2D(0.0, 400.0),
    )
    parts_l = decompose_polygon_to_convex_2d(l_shape)
    assert len(parts_l) == 2
    assert sum(signed_area_2d(p) for p in parts_l) == pytest.approx(70000.0)

    # 180° symmetry automatically swaps BE -> NF for team-scoped zones
    zones_180 = build_map_zones_symmetric(
        MapZoneKind.NAV_PREFER,
        rect_polygon(-1200.0, -1200.0, -800.0, -800.0),
        existing_ids=(),
        symmetry_mode=SymmetryMode.POINT_180,
        team="BE",
    )
    assert len(zones_180) == 2
    assert zones_180[0].team == "BE"
    assert zones_180[1].team == "NF"
    assert zones_180[0].zone_id != zones_180[1].zone_id

    # 4-Way symmetry produces 4 distinct zones
    zones_quad = build_map_zones_symmetric(
        MapZoneKind.COMM_RESTRICT,
        rect_polygon(-1200.0, -1200.0, -800.0, -800.0),
        existing_ids=(),
        symmetry_mode=SymmetryMode.QUAD_XY,
        team="ALL",
    )
    assert len(zones_quad) == 4
    assert len({z.zone_id for z in zones_quad}) == 4


def test_map_zones_commands_serialization_and_procedural_starter_export() -> None:
    base = load_project(EXAMPLE)
    state = replace(
        base,
        terrain_result=None,
        terrain_settings=replace(
            base.terrain_settings,
            style=TerrainStyle.CANYON,
            walkability_mode=WalkabilityMode.OFF,
            walkability_brush_strokes=(),
            walkability_overrides=(),
        ),
    )
    # Empty map_zones stays omitted from JSON (bit-identical legacy snapshots)
    assert "map_zones" not in json.loads(serialize_project(state))

    # Build one zone of EVERY single one of the 13 kinds (including a concave L-shape!)
    created: list[MapZone] = []
    for idx, kind in enumerate(MAP_ZONE_KIND_ORDER):
        ox = -3000.0 + (idx % 5) * 1400.0
        oy = -2000.0 + (idx // 5) * 1400.0
        if kind is MapZoneKind.NAV_AVOID:
            pts = (
                Point2D(ox, oy),
                Point2D(ox + 400.0, oy),
                Point2D(ox + 400.0, oy + 120.0),
                Point2D(ox + 120.0, oy + 120.0),
                Point2D(ox + 120.0, oy + 400.0),
                Point2D(ox, oy + 400.0),
            )
        else:
            pts = rect_polygon(ox, oy, ox + 384.0, oy + 384.0)
        created.append(
            MapZone(
                zone_id=f"mzone-{idx + 1}",
                kind=kind,
                points=pts,
                team="BE" if map_zone_spec(kind).supports_team and idx % 2 == 0 else "ALL",
                damage=500 if kind is MapZoneKind.TRIGGER_HURT else 200,
                nav_tags="engineer" if kind is MapZoneKind.NAV_AVOID else "",
            )
        )

    state_z = AddMapZones(tuple(created)).apply(state)
    assert len(state_z.map_zones) == 13

    # Update + Remove + Clear commands
    state_u = UpdateMapZone("mzone-1", label="Custom Rim Clip").apply(state_z)
    assert state_u.map_zones[0].label == "Custom Rim Clip"
    state_r = RemoveMapZone("mzone-1").apply(state_u)
    assert len(state_r.map_zones) == 12
    assert ClearMapZones().apply(state_r).map_zones == ()

    # Serialization roundtrip preserves all 13 zones verbatim
    rt = deserialize_project(serialize_project(state_z))
    assert rt.map_zones == state_z.map_zones

    # Generate terrain and export complete starter VMF — verify valid srctools parse & all 13 zone outputs!
    terrain = generate_terrain(rt, sampling=GridSampling(65, 49))
    starter = build_empires_starter_document(replace(rt, terrain_result=terrain), terrain, include_world_hull=True)
    assert starter.success and starter.document is not None
    vmf_text = VMFWriter().to_text(starter.document)
    parsed = VMF.parse(Keyvalues.parse(vmf_text))

    block_vg = next((vg for vg in parsed.vis_tree if vg.name == "Block-Zones"), None)
    assert block_vg is not None

    # 3 worldspawn clip kinds present in Block-Zones visgroup
    clip_brushes = [s for s in parsed.brushes if block_vg.id in s.visgroup_ids]
    clip_mats = {s.sides[0].mat.lower() for s in clip_brushes}
    assert {CLIP_MATERIAL_ALL, CLIP_MATERIAL_PLAYER, CLIP_MATERIAL_BLOCKBULLETS}.issubset(clip_mats)

    # All 10 Empires + Bot brush entities present with verified brush materials (emp_comm_restrict uses tools/toolsnodraw!)
    expected_by_class = {
        spec.classname: spec.brush_material
        for spec in MAP_ZONE_SPECS.values()
        if spec.classname is not None
    }
    found_ents = {e["classname"].lower(): e for e in parsed.entities if block_vg.id in e.visgroup_ids}
    assert set(expected_by_class.keys()).issubset(found_ents.keys())
    for cname, expected_mat in expected_by_class.items():
        ent = found_ents[cname]
        assert len(ent.solids) >= 1
        assert all(side.mat.lower() == expected_mat for sol in ent.solids for side in sol.sides)
    assert expected_by_class["emp_comm_restrict"] == "tools/toolsnodraw"
    # Concave L-shape func_nav_avoid decomposed into 2 strictly convex solids with tags="engineer"
    assert len(found_ents["func_nav_avoid"].solids) == 2
    assert found_ents["func_nav_avoid"]["tags"] == "engineer"
    assert found_ents["trigger_hurt"]["damage"] == "500"


def test_vmf_overlay_all_13_zone_types_sidecar_and_lossless_export(tmp_path: Path) -> None:
    """Loaded VMF supports box & polygon zones for all 13 Empires/Bot types, sidecar roundtrip & lossless export."""

    vmf_path = _write_minimal_vmf(tmp_path / "emp_bot_opt.vmf")
    orig_sha = hashlib.sha256(vmf_path.read_bytes()).hexdigest()

    loaded = load_vmf_scene(vmf_path)
    backend = VmfOverlaySceneBackend(loaded.base_data, capabilities=VMF_WAVE2_CAPABILITIES)

    # Add a mix of box and concave polygon zones including bot nav zones & Empires restrictions
    backend.add_block_volume_box(-1000, -1000, -600, -600, zone_kind=MapZoneKind.CLIP_ALL, full_height=True)
    backend.add_block_volume_box(-500, -1000, -100, -600, zone_kind=MapZoneKind.PLAYER_CLIP, full_height=False, ref_z=0.0)
    backend.add_block_volume_box(0, -1000, 400, -600, zone_kind=MapZoneKind.BLOCK_BULLETS, full_height=True)
    backend.add_block_volume_box(500, -1000, 900, -600, zone_kind=MapZoneKind.COMM_RESTRICT, full_height=False, ref_z=0.0)
    backend.add_block_volume_box(-1000, -400, -600, 0, zone_kind=MapZoneKind.ENG_RESTRICT, team="NF", ref_z=0.0)
    backend.add_block_volume_box(-500, -400, -100, 0, zone_kind=MapZoneKind.MINE_RESTRICT, ref_z=0.0)
    backend.add_block_volume_box(0, -400, 400, 0, zone_kind=MapZoneKind.INFANTRY_RESTRICT, team="BE", ref_z=0.0)
    backend.add_block_volume_box(500, -400, 900, 0, zone_kind=MapZoneKind.TRIGGER_HURT, team="NF", damage=300, ref_z=0.0)
    backend.add_block_volume_box(-1000, 200, -600, 600, zone_kind=MapZoneKind.VEHICLE_REPAIR, team="BE", ref_z=0.0)
    backend.add_block_volume_box(-500, 200, -100, 600, zone_kind=MapZoneKind.VEHICLE_SPAWN, team="ALL", ref_z=0.0)
    backend.add_block_volume_polygon(
        ((0, 200), (400, 200), (400, 320), (120, 320), (120, 600), (0, 600)),
        zone_kind=MapZoneKind.NAV_AVOID,
        team="BE",
        nav_tags="scout",
        ref_z=0.0,
    )
    backend.add_block_volume_polygon(
        ((500, 200), (900, 200), (800, 600), (500, 500)),
        zone_kind=MapZoneKind.NAV_PREFER,
        team="NF",
        ref_z=0.0,
    )
    backend.add_block_volume_box(-200, 800, 200, 1200, zone_kind=MapZoneKind.NAV_BLOCKER, team="ALL", ref_z=0.0)

    assert len(backend.overlay.block_volumes()) == 13

    # Sidecar roundtrip preserves all zone_kind, team, damage, nav_tags, and points_xy
    sidecar = default_sidecar_path(vmf_path)
    save_overlay_sidecar(backend.overlay, sidecar)
    reloaded = load_overlay_sidecar(sidecar)
    assert reloaded.block_volumes() == backend.overlay.block_volumes()

    # Export non-destructively and verify every brush & brush entity in output VMF
    out_vmf = tmp_path / "emp_bot_opt_mapire.vmf"
    report = export_vmf_with_overlay(vmf_path, reloaded, output_vmf_path=out_vmf)
    assert report.block_volumes_added_count == 13
    assert VISGROUP_MAPIRE_BLOCK_ZONES in report.visgroups_written
    assert hashlib.sha256(vmf_path.read_bytes()).hexdigest() == orig_sha

    parsed = VMF.parse(Keyvalues.parse(out_vmf.read_text(encoding="utf-8")))
    vg = next((g for g in parsed.vis_tree if g.name == VISGROUP_MAPIRE_BLOCK_ZONES), None)
    assert vg is not None
    clip_mats = {s.sides[0].mat.lower() for s in parsed.brushes if vg.id in s.visgroup_ids}
    assert clip_mats == {CLIP_MATERIAL_ALL, CLIP_MATERIAL_PLAYER, CLIP_MATERIAL_BLOCKBULLETS}

    ents_by_class = {e["classname"].lower(): e for e in parsed.entities if vg.id in e.visgroup_ids}
    expected_ents = {spec.classname for spec in MAP_ZONE_SPECS.values() if spec.classname is not None}
    assert set(ents_by_class.keys()) == expected_ents
    assert len(ents_by_class["func_nav_avoid"].solids) == 2  # concave L-shape -> 2 convex brushes
    assert ents_by_class["func_nav_avoid"]["team"] == "3"
    assert ents_by_class["func_nav_avoid"]["tags"] == "scout"
    assert ents_by_class["func_nav_prefer"]["team"] == "2"
    assert ents_by_class["func_nav_blocker"]["teamToBlock"] == "-1"
    assert ents_by_class["trigger_hurt"]["damage"] == "300"
    assert ents_by_class["trigger_hurt"]["spawnflags"] == "8193"


def test_build_check_and_playtest_respect_map_zone_collision_rules() -> None:
    """COMM_RESTRICT & CLIP_ALL block Commander buildings; PLAYER_CLIP & NAV_AVOID do not."""

    from core import ProjectState, TerrainSettings

    base = ProjectState(
        map_name="build_zone_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=1,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0, walkability_mode=WalkabilityMode.OFF),
        map_zones=(
            MapZone("mzone-1", MapZoneKind.COMM_RESTRICT, rect_polygon(-1600, -400, -800, 400)),
            MapZone("mzone-2", MapZoneKind.PLAYER_CLIP, rect_polygon(800, -400, 1600, 400)),
            MapZone("mzone-3", MapZoneKind.NAV_AVOID, rect_polygon(-400, 1000, 400, 1800)),
        ),
    )
    terrain = generate_terrain(base, sampling=GridSampling(33, 33))
    ctx = EmpiresBuildContext(state=base, field=terrain.heightfield, prop_obstacles=())

    res_comm = evaluate_placement_point(ctx, Faction.BE, BuildingKind.BARRACKS, -1200.0, 0.0, 0.0)
    res_pclip = evaluate_placement_point(ctx, Faction.BE, BuildingKind.BARRACKS, 1200.0, 0.0, 0.0)
    res_nav = evaluate_placement_point(ctx, Faction.BE, BuildingKind.BARRACKS, 0.0, 1400.0, 0.0)
    assert not res_comm.fits and any("COMM NO-BUILD" in i.label for i in res_comm.issues)
    assert res_pclip.fits
    assert res_nav.fits

    # Playtest collision includes PLAYER_CLIP for infantry but excludes COMM_RESTRICT and NAV_AVOID
    pboxes_inf = procedural_playtest_clip_boxes(terrain.heightfield, (), base.map_zones, include_player_clip=True)
    pboxes_veh = procedural_playtest_clip_boxes(terrain.heightfield, (), base.map_zones, include_player_clip=False)
    assert len(pboxes_inf) == 1
    assert len(pboxes_veh) == 0


def test_zones_options_bar_and_2d_3d_polygon_workflow() -> None:
    from PySide6.QtWidgets import QApplication

    from tests.fixtures.project import phase1_project
    from ui.map_editor import MapEditor
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool, SelectionKind
    from ui.viewport_3d import TerrainViewport3D

    app = QApplication.instance() or QApplication([])
    state = replace(
        phase1_project(),
        terrain_settings=replace(phase1_project().terrain_settings, style=TerrainStyle.CANYON, walkability_mode=WalkabilityMode.AUTO),
    )
    controller = ProjectController(state)
    controller.replace_terrain(generate_terrain(controller.generation_state))

    editor = MapEditor(controller)
    editor.resize(900, 700)
    editor.show()
    app.processEvents()
    editor.refresh()
    editor.set_tool(EditorTool.WALKABILITY_ZONE)
    bar = editor.tool_options_bar

    # All 13 verified types present in dropdown
    assert bar.walkability_zone_kind_combo.count() == 13
    assert bar.walkability_zone_kind is MapZoneKind.CLIP_ALL
    assert bar.walkability_draw_shape == "brush"
    assert not bar.walkability_cliff_button.isHidden()

    # Selecting Bot Avoid automatically switches to Box shape and reveals Team chip
    idx_avoid = bar.walkability_zone_kind_combo.findData(MapZoneKind.NAV_AVOID)
    assert idx_avoid >= 0
    bar.walkability_zone_kind_combo.setCurrentIndex(idx_avoid)
    assert bar.walkability_draw_shape == "box"
    assert not bar.walkability_team_button.isHidden()
    assert bar.walkability_cliff_button.isHidden()

    # Cycle team ALL -> BE and switch to Polygon shape
    bar.walkability_team_button.click()
    assert bar.walkability_zone_team == "BE"
    bar.walkability_shape_buttons["polygon"].click()
    assert bar.walkability_draw_shape == "polygon"

    # Draw a 4-point polygon in 2D and finish — terrain must NOT go stale!
    for pt in (Point2D(-400, -400), Point2D(400, -400), Point2D(400, 400), Point2D(-400, 400)):
        editor._add_map_zone_polygon_vertex(pt)
    assert len(editor._map_zone_points) == 4
    editor.finish_active_map_zone()
    assert len(controller.state.map_zones) == 1
    assert controller.state.map_zones[0].kind is MapZoneKind.NAV_AVOID
    assert controller.state.map_zones[0].team == "BE"
    assert not controller.terrain_generation_pending
    assert editor.selection is not None and editor.selection.kind is SelectionKind.MAP_ZONE

    # Syncing options to 3D preserves kind, shape, and team
    vp = TerrainViewport3D(controller)
    vp.set_scene(controller.state, controller.terrain_result, editor.overlay_flags)
    vp.tool_options_bar.sync_walkability_options_from(bar)
    assert vp.tool_options_bar.walkability_zone_kind is MapZoneKind.NAV_AVOID
    assert vp.tool_options_bar.walkability_draw_shape == "polygon"
    assert vp.tool_options_bar.walkability_zone_team == "BE"

    # Trigger Hurt exposes damage cycle chip
    idx_hurt = bar.walkability_zone_kind_combo.findData(MapZoneKind.TRIGGER_HURT)
    bar.walkability_zone_kind_combo.setCurrentIndex(idx_hurt)
    assert not bar.walkability_damage_button.isHidden()
    bar.walkability_damage_button.click()
    assert bar.walkability_zone_damage == 500

    # Delete selected zone + Undo restores it cleanly
    controller.delete_selection(editor.selection)
    assert controller.state.map_zones == ()
    controller.undo()
    assert len(controller.state.map_zones) == 1

    # 3D controller: Box drag, Polygon finish, Raise Cliff brush, and VMF 3D polygon emission
    vp.set_tool(EditorTool.WALKABILITY_ZONE)
    vp.tool_options_bar.walkability_shape_buttons["box"].click()
    vp._map_zone_3d.press_procedural(vp, Point2D(-1000.0, -1000.0))
    vp._map_zone_3d.drag_procedural(vp, Point2D(-600.0, -600.0))
    assert vp._map_zone_3d.release_procedural(vp)
    assert len(controller.state.map_zones) == 2

    vp.tool_options_bar.walkability_shape_buttons["polygon"].click()
    for p3 in (Point2D(200.0, 200.0), Point2D(600.0, 200.0), Point2D(600.0, 600.0)):
        vp._map_zone_3d.press_procedural(vp, p3)
    assert vp._map_zone_3d.finish_polygon(vp)
    assert len(controller.state.map_zones) == 3

    # Raise Cliff toggle on Block All brush sets raise_terrain=True
    idx_clip = vp.tool_options_bar.walkability_zone_kind_combo.findData(MapZoneKind.CLIP_ALL)
    vp.tool_options_bar.walkability_zone_kind_combo.setCurrentIndex(idx_clip)
    vp.tool_options_bar.walkability_shape_buttons["brush"].click()
    vp.tool_options_bar.walkability_cliff_button.setChecked(True)
    vp._map_zone_3d.press_procedural(vp, Point2D(-200.0, 0.0))
    vp._map_zone_3d.drag_procedural(vp, Point2D(200.0, 0.0))
    assert vp._map_zone_3d.release_procedural(vp)
    assert controller.draft_state.terrain_settings.walkability_brush_strokes[-1].raise_terrain is True

    # VMF 3D polygon emission emits exact polygon tuple + ref_z + full_height
    emitted_vmf_polys: list[tuple[tuple[tuple[float, float], ...], float, bool]] = []
    vp.vmf_block_zone_polygon_requested.connect(
        lambda pts, rz, fh: emitted_vmf_polys.append((tuple(pts), float(rz), bool(fh)))
    )
    vp._map_zone_3d.press_vmf_polygon(vp, (100.0, 100.0, 64.0))
    vp._map_zone_3d.press_vmf_polygon(vp, (400.0, 100.0, 64.0))
    vp._map_zone_3d.press_vmf_polygon(vp, (400.0, 400.0, 64.0))
    assert vp._map_zone_3d.finish_polygon(vp)
    assert len(emitted_vmf_polys) == 1
    assert len(emitted_vmf_polys[0][0]) == 3
    assert emitted_vmf_polys[0][1] == pytest.approx(64.0)

    vp.close()
    editor.close()
    app.processEvents()


def test_convex_prism_solid_winding_and_concave_cw_ccw_invariants() -> None:
    import math
    from source.vmf.brush import convex_prism_solid

    def _inward_normal(plane):
        a, b, c = plane
        ux, uy, uz = b.x - a.x, b.y - a.y, b.z - a.z
        vx, vy, vz = c.x - a.x, c.y - a.y, c.z - a.z
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        mag = math.sqrt(nx * nx + ny * ny + nz * nz)
        assert mag > 1e-6
        return (nx / mag, ny / mag, nz / mag)

    # Oblique convex quad passed both CCW and CW must always produce inward-pointing normals
    quad_ccw = ((0.0, 0.0), (200.0, 40.0), (160.0, 260.0), (-30.0, 180.0))
    quad_cw = tuple(reversed(quad_ccw))
    for ring in (quad_ccw, quad_cw):
        solid = convex_prism_solid(
            solid_id=10,
            side_ids=(11, 12, 13, 14, 15, 16),
            ring_ccw_xy=ring,
            min_z_hu=64.0,
            max_z_hu=320.0,
            material="tools/toolstrigger",
        )
        # Top cap points -Z, bottom cap points +Z
        assert _inward_normal(solid.sides[0].plane) == pytest.approx((0.0, 0.0, -1.0))
        assert _inward_normal(solid.sides[1].plane) == pytest.approx((0.0, 0.0, 1.0))
        # Every vertical side normal points strictly toward the interior centroid
        cx = sum(p[0] for p in quad_ccw) / 4.0
        cy = sum(p[1] for p in quad_ccw) / 4.0
        cz = 192.0
        for side in solid.sides[2:]:
            nx, ny, nz = _inward_normal(side.plane)
            assert abs(nz) < 1e-6
            a = side.plane[0]
            dot = (cx - a.x) * nx + (cy - a.y) * ny + (cz - a.z) * nz
            assert dot > 0.0

    # Concave L-shape and U-shape in BOTH CW and CCW directions decompose cleanly with exact area
    u_ccw = (
        Point2D(0.0, 0.0),
        Point2D(512.0, 0.0),
        Point2D(512.0, 384.0),
        Point2D(384.0, 384.0),
        Point2D(384.0, 128.0),
        Point2D(128.0, 128.0),
        Point2D(128.0, 384.0),
        Point2D(0.0, 384.0),
    )
    u_cw = tuple(reversed(u_ccw))
    expected_u_area = 512.0 * 384.0 - 256.0 * 256.0
    for pts in (u_ccw, u_cw):
        rings = decompose_polygon_to_convex_2d(pts)
        assert len(rings) >= 3
        assert sum(signed_area_2d(r) for r in rings) == pytest.approx(expected_u_area)
        for r in rings:
            assert signed_area_2d(r) > 0.0


def test_extreme_height_zone_clamping_prevents_vbsp_out_of_range_bounds(tmp_path: Path) -> None:
    import numpy as np
    from core.block_zones import (
        CLIP_MIN_Z_SPAN_HU,
        SOURCE_SAFE_COORD_LIMIT_HU,
        VmfBlockVolume,
        clamp_source_span,
    )
    from core.terrain.heightfield import HeightField
    from source.block_zones import build_procedural_map_zone_outputs
    from source.vmf.ids import DeterministicIdAllocator

    # Direct clamp helper invariants at +/- limit
    lo, hi = clamp_source_span(16300.0, 17500.0)
    assert hi == pytest.approx(SOURCE_SAFE_COORD_LIMIT_HU)
    assert lo == pytest.approx(SOURCE_SAFE_COORD_LIMIT_HU - CLIP_MIN_Z_SPAN_HU)
    lo2, hi2 = clamp_source_span(-18000.0, -17000.0)
    assert lo2 == pytest.approx(-SOURCE_SAFE_COORD_LIMIT_HU)
    assert hi2 == pytest.approx(-SOURCE_SAFE_COORD_LIMIT_HU + CLIP_MIN_Z_SPAN_HU)

    # Procedural zone near +16288 HU must stay clamped and never collapse to zero thickness
    hf = HeightField(np.full((5, 5), 16200.0, dtype=np.float64), 2048.0, 2048.0)
    zone = MapZone(
        zone_id="z-extreme",
        kind=MapZoneKind.COMM_RESTRICT,
        points=rect_polygon(-256.0, -256.0, 256.0, 256.0),
        z_min_hu=16280.0,
        z_max_hu=17500.0,
    )
    clips, ents = build_procedural_map_zone_outputs(hf, (zone,), ids=DeterministicIdAllocator(), visgroup_id=None)
    assert clips == ()
    assert len(ents) == 1
    zs = [p.z for sol in ents[0].solids for side in sol.sides for p in side.plane]
    assert max(zs) <= SOURCE_SAFE_COORD_LIMIT_HU
    assert min(zs) >= -SOURCE_SAFE_COORD_LIMIT_HU
    assert max(zs) - min(zs) >= CLIP_MIN_Z_SPAN_HU

    # VMF overlay Roof->Sky and Full Height near z=16000 must stay within safe VBSP bounds
    vmf = VMF()
    vmf.add_brush(vmf.make_prism(Vec(-2048, -2048, 14000), Vec(2048, 2048, 15900), mat="CONCRETE/CONCRETEFLOOR001A").solid)
    vmf.create_ent(classname="info_player_start", origin="0 0 15932", angles="0 0 0")
    src_vmf = tmp_path / "extreme_z.vmf"
    src_vmf.write_text(vmf.export(inc_version=False), encoding="utf-8")

    loaded = load_vmf_scene(src_vmf)
    backend = VmfOverlaySceneBackend(loaded.base_data, capabilities=VMF_WAVE2_CAPABILITIES)
    v_roof = backend.add_block_volume_box(-512, -512, 512, 512, full_height=False, zone_kind=MapZoneKind.COMM_RESTRICT)
    v_full = backend.add_block_volume_box(600, -512, 1200, 512, full_height=True, zone_kind=MapZoneKind.TRIGGER_HURT)
    assert v_roof.bounds_max[2] <= SOURCE_SAFE_COORD_LIMIT_HU
    assert v_full.bounds_max[2] <= SOURCE_SAFE_COORD_LIMIT_HU
    assert (v_roof.bounds_max[2] - v_roof.bounds_min[2]) >= CLIP_MIN_Z_SPAN_HU

    # Exporter also defensively clamps legacy/hand-edited sidecar volumes exceeding +-16288 HU
    oob_vol = VmfBlockVolume(
        volume_id="block_oob",
        bounds_min=(-17000.0, -500.0, 16280.0),
        bounds_max=(-16400.0, 500.0, 17900.0),
        zone_kind=MapZoneKind.NAV_BLOCKER.value,
    )
    overlay_with_oob = backend.overlay.with_block_volumes((oob_vol,))
    out_vmf = tmp_path / "extreme_z_out.vmf"
    export_vmf_with_overlay(src_vmf, overlay_with_oob, output_vmf_path=out_vmf)
    parsed = VMF.parse(Keyvalues.parse(out_vmf.read_text(encoding="utf-8")))
    for ent in parsed.entities:
        for sol in ent.solids:
            for side in sol.sides:
                for pt in side.planes:
                    assert abs(pt.x) <= SOURCE_SAFE_COORD_LIMIT_HU + 1e-3
                    assert abs(pt.y) <= SOURCE_SAFE_COORD_LIMIT_HU + 1e-3
                    assert abs(pt.z) <= SOURCE_SAFE_COORD_LIMIT_HU + 1e-3


def test_procedural_map_zone_inline_editor_nav_tags_team_damage_and_mirror() -> None:
    from PySide6.QtWidgets import QApplication
    from core import Base, Faction
    from ui.map_editor import MapEditor
    from ui.project_controller import ProjectController, new_project_state
    from ui.tools import EditorTool, Selection
    from ui.viewport_3d import TerrainViewport3D

    app = QApplication.instance() or QApplication([])
    state = new_project_state()
    state = replace(
        state,
        map_name="mz_inline_edit",
        be_base=Base(Faction.BE, -3000.0, 0.0),
        nf_base=Base(Faction.NF, 3000.0, 0.0),
    )
    nav_pair = build_map_zones_symmetric(
        MapZoneKind.NAV_AVOID,
        rect_polygon(-1800.0, -400.0, -1400.0, 0.0),
        existing_ids=(),
        symmetry_mode=SymmetryMode.POINT_180,
        team="BE",
        nav_tags="tank",
    )
    hurt = MapZone("mzone-hurt", MapZoneKind.TRIGGER_HURT, rect_polygon(-800.0, 600.0, -400.0, 900.0), team="ALL", damage=100)
    clip = MapZone("mzone-clip", MapZoneKind.CLIP_ALL, rect_polygon(400.0, 600.0, 800.0, 900.0))
    state = replace(state, map_zones=(*nav_pair, hurt, clip))

    controller = ProjectController(state)
    editor = MapEditor(controller)
    editor.set_symmetry_mode(SymmetryMode.POINT_180)
    editor.set_tool(EditorTool.SELECT)

    sel_bar = editor.tool_options_bar.selection_bar
    mz_ed = sel_bar.map_zone_editor

    # 1) CLIP_ALL has no team/damage/nav_tags -> inline editor stays hidden
    editor._set_selection(Selection.map_zone("mzone-clip"))
    app.processEvents()
    assert mz_ed.isHidden()

    # 2) NAV_AVOID shows team + nav_tags input + quick-tag menu
    editor._set_selection(Selection.map_zone(nav_pair[0].zone_id))
    app.processEvents()
    assert not mz_ed.isHidden()
    assert not mz_ed.team_seg.isHidden()
    assert mz_ed.damage_button.isHidden()
    assert not mz_ed.nav_tags_edit.isHidden()
    assert not mz_ed.nav_tags_menu_button.isHidden()
    assert mz_ed.nav_tags_edit.text() == "tank"
    assert mz_ed.nav_tag_actions["tank"].isChecked() is True

    # Edit nav_tags via typing + editingFinished -> propagates to symmetric partner in 1 Undo step!
    mz_ed.nav_tags_edit.setText("Tank, Flank")
    mz_ed.nav_tags_edit.editingFinished.emit()
    app.processEvents()
    assert controller.map_zone(nav_pair[0].zone_id).nav_tags == "tank flank"
    assert controller.map_zone(nav_pair[1].zone_id).nav_tags == "tank flank"

    # Toggle quick-chip action "artillery" -> updates both partners cleanly
    mz_ed.nav_tag_actions["artillery"].trigger()
    app.processEvents()
    assert controller.map_zone(nav_pair[0].zone_id).nav_tags == "tank flank artillery"
    assert controller.map_zone(nav_pair[1].zone_id).nav_tags == "tank flank artillery"

    # Switch team BE -> NF -> partner automatically swaps to BE in 1 Undo step!
    mz_ed.team_buttons["NF"].click()
    app.processEvents()
    assert controller.map_zone(nav_pair[0].zone_id).team == "NF"
    assert controller.map_zone(nav_pair[1].zone_id).team == "BE"

    # Single Ctrl+Z reverts both zones' team swap cleanly
    controller.undo()
    assert controller.map_zone(nav_pair[0].zone_id).team == "BE"
    assert controller.map_zone(nav_pair[1].zone_id).team == "NF"

    # 3) TRIGGER_HURT shows team + damage cycle chip (no nav_tags), works in 3D too
    vp = TerrainViewport3D(controller)
    vp.set_symmetry_mode(SymmetryMode.POINT_180)
    vp.set_tool(EditorTool.SELECT)
    vp._set_selection_3d(Selection.map_zone("mzone-hurt"))
    app.processEvents()
    mz_ed_3d = vp.tool_options_bar.selection_bar.map_zone_editor
    assert not mz_ed_3d.isHidden()
    assert not mz_ed_3d.damage_button.isHidden()
    assert mz_ed_3d.nav_tags_edit.isHidden()
    mz_ed_3d.damage_button.click()
    app.processEvents()
    assert controller.map_zone("mzone-hurt").damage == 200

    # 4) Inline Mirror quick-action mirrors solo hurt zone with team swap & damage preserved
    controller.update_map_zone("mzone-hurt", team="BE")
    m_res = controller.mirror_selections([Selection.map_zone("mzone-hurt")], symmetry_mode=SymmetryMode.POINT_180)
    assert m_res.created == 1
    hurts = [z for z in controller.state.map_zones if z.kind is MapZoneKind.TRIGGER_HURT]
    assert len(hurts) == 2
    assert sorted(z.team for z in hurts) == ["BE", "NF"]
    assert all(z.damage == 200 for z in hurts)

    vp.close()
    editor.close()
    app.processEvents()


