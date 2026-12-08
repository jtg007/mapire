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

    # All 10 Empires + Bot brush entities present with tools/toolstrigger solids and verified KVs
    expected_classes = {
        spec.classname
        for spec in MAP_ZONE_SPECS.values()
        if spec.classname is not None
    }
    found_ents = {e["classname"].lower(): e for e in parsed.entities if block_vg.id in e.visgroup_ids}
    assert expected_classes.issubset(found_ents.keys())
    for cname in expected_classes:
        ent = found_ents[cname]
        assert len(ent.solids) >= 1
        assert all(side.mat.lower() == TOOL_MATERIAL_TRIGGER for sol in ent.solids for side in sol.sides)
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
