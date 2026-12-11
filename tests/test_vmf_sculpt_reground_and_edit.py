"""VMF 3 tests: Auto-Re-Grounding, Sculpt Brush Parity, TEXTURE_PAINT (K), and Zone/Route Post-Editing."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from core import MapZoneKind, ProjectState, SculptFalloff, TexturePaintMode
from core.scene import (
    clear_displacement_alpha_deltas,
    commit_displacement_preview_with_reground,
    default_sidecar_path,
    delete_block_volume,
    delete_block_volume_vertex,
    delete_overlay_route,
    delete_overlay_route_waypoint,
    format_nav_tags,
    has_displacement_alpha_deltas,
    hit_test_block_volume_2d,
    hit_test_block_volume_edge_2d,
    hit_test_block_volume_vertex_2d,
    hit_test_overlay_route_2d,
    hit_test_overlay_route_segment_2d,
    hit_test_overlay_route_waypoint_2d,
    insert_block_volume_vertex,
    insert_overlay_route_waypoint,
    measure_vmf_ramp_metrics,
    move_block_volume_vertex,
    move_overlay_route_waypoint,
    parse_nav_tags,
    save_overlay_sidecar,
    toggle_nav_tag,
    update_block_volume,
    update_overlay_route,
    volume_polygon_xy,
)
from source.vmf_scene import compare_vmf_structure, export_vmf_with_overlay, load_vmf_scene, parse_vmf_file


def _disp_rows(power: int, *, normal: str = "0 0 1", dist: str = "0", alpha: str = "0") -> tuple[str, str, str]:
    size = (1 << power) + 1
    n_lines, d_lines, a_lines = [], [], []
    for r in range(size):
        n_lines.append(f'\t\t\t\t"row{r}" "{" ".join([normal] * size)}"')
        d_lines.append(f'\t\t\t\t"row{r}" "{" ".join([dist] * size)}"')
        a_lines.append(f'\t\t\t\t"row{r}" "{" ".join([alpha] * size)}"')
    return "\n".join(n_lines), "\n".join(d_lines), "\n".join(a_lines)


def _write_vmf3_fixture(path: Path, *, with_displacements: bool = True) -> Path:
    """Create a rich offline VMF with 2 shared-seam Power-3 displacements, props, logical entities, and a roof brush."""
    n_txt, d_txt, a_txt = _disp_rows(3)
    zero_off = n_txt.replace("0 0 1", "0 0 0")

    def _tile_solid(solid_id: int, side_base: int, x0: int, x1: int) -> str:
        disp_block = (
            f"""\t\t\tdispinfo
\t\t\t{{
\t\t\t\t"power" "3"
\t\t\t\t"startposition" "[{x0} -1024 0]"
\t\t\t\t"elevation" "0"
\t\t\t\t"subdiv" "0"
\t\t\t\tnormals
\t\t\t\t{{
{n_txt}
\t\t\t\t}}
\t\t\t\tdistances
\t\t\t\t{{
{d_txt}
\t\t\t\t}}
\t\t\t\toffsets
\t\t\t\t{{
{zero_off}
\t\t\t\t}}
\t\t\t\toffset_normals
\t\t\t\t{{
{n_txt}
\t\t\t\t}}
\t\t\t\talphas
\t\t\t\t{{
{a_txt}
\t\t\t\t}}
\t\t\t\ttriangle_tags
\t\t\t\t{{
\t\t\t\t}}
\t\t\t\tallowed_verts
\t\t\t\t{{
\t\t\t\t\t"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"
\t\t\t\t}}
\t\t\t}}"""
            if with_displacements
            else ""
        )
        return f"""\tsolid
\t{{
\t\t"id" "{solid_id}"
\t\tside
\t\t{{
\t\t\t"id" "{side_base}"
\t\t\t"plane" "({x0} 1024 0) ({x1} 1024 0) ({x1} -1024 0)"
\t\t\t"material" "NATURE/BLENDGRASSGRAVEL001A"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
{disp_block}
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 1}"
\t\t\t"plane" "({x0} -1024 -64) ({x1} -1024 -64) ({x1} 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 2}"
\t\t\t"plane" "({x0} 1024 0) ({x0} -1024 0) ({x0} -1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 3}"
\t\t\t"plane" "({x1} -1024 0) ({x1} 1024 0) ({x1} 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 4}"
\t\t\t"plane" "({x1} 1024 0) ({x0} 1024 0) ({x0} 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 5}"
\t\t\t"plane" "({x0} -1024 0) ({x1} -1024 0) ({x1} -1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t}}"""

    text = f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "8864"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}}
world
{{
\t"id" "1"
\t"classname" "worldspawn"
\t"skyname" "empsky_day3_"
{_tile_solid(10, 100, -2048, 0)}
{_tile_solid(11, 200, 0, 2048)}
}}
entity
{{
\t"id" "301"
\t"classname" "prop_static"
\t"model" "models/common/props_foliage/lake/rocklarge_a.mdl"
\t"origin" "0 0 -16"
\t"angles" "0 45 0"
\t"solid" "6"
}}
entity
{{
\t"id" "302"
\t"classname" "prop_static"
\t"model" "models/common/props_foliage/lake/rocklarge_b.mdl"
\t"origin" "128 0 24"
\t"angles" "0 90 0"
\t"solid" "6"
}}
entity
{{
\t"id" "303"
\t"classname" "prop_static"
\t"model" "models/common/props_foliage/lake/rocklarge_c.mdl"
\t"origin" "1536 768 0"
\t"angles" "0 0 0"
\t"solid" "6"
}}
entity
{{
\t"id" "304"
\t"classname" "prop_static"
\t"model" "models/common/props_foliage/lake/rocklarge_a.mdl"
\t"origin" "0 0 512"
\t"angles" "0 0 0"
\t"solid" "6"
}}
entity
{{
\t"id" "305"
\t"classname" "light_environment"
\t"origin" "0 0 32"
\t"angles" "0 0 0"
\t"pitch" "-45"
\t"_light" "255 245 230 600"
}}
entity
{{
\t"id" "306"
\t"classname" "emp_imp_commander"
\t"origin" "-128 0 0"
\t"angles" "0 0 0"
}}
entity
{{
\t"id" "307"
\t"classname" "emp_nf_commander"
\t"origin" "1536 0 0"
\t"angles" "0 180 0"
}}
"""
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 3a: Auto Re-Grounding on Sculpt Commit
# ---------------------------------------------------------------------------


def test_vmf_sculpt_auto_reground_preserves_offsets_ignores_logical_and_undoes_atomically(tmp_path: Path) -> None:
    src = _write_vmf3_fixture(tmp_path / "reground.vmf")
    orig_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    be = load_vmf_scene(src, load_sidecar=False)

    # Also add an overlay prop sitting at (64, 0, +12) -> local offset +12 HU
    added_prop = be.add_entity(
        "prop_static",
        (64.0, 0.0, 12.0),
        model="models/common/props_foliage/lake/rocklarge_b.mdl",
        kind="prop",
        ground_snap=False,
    )
    assert math.isclose(added_prop.origin[2], 12.0, abs_tol=1e-3)

    # Sculpt raise at (0, 0) radius 512 with auto-reground ON (default)
    assert be.displacement_engine.apply_brush("raise", 0.0, 0.0, radius_hu=512.0, strength=160.0)
    committed, rg = commit_displacement_preview_with_reground(be, reground_objects=True)
    assert committed is True
    assert rg.regrounded_count == 4  # #301 (-16), #302 (+24), #306 (0), added_prop (+12)
    assert rg.changed_xy_aabb is not None

    # Verify exact Z-offset preservation for embedded (-16), lifted (+24), commander (0), and added (+12)
    p301 = be.objects.get("vmf:301")
    p302 = be.objects.get("vmf:302")
    p306 = be.objects.get("vmf:306")
    p_add = be.objects.get(added_prop.object_id)
    assert p301 is not None and p302 is not None and p306 is not None and p_add is not None

    z_at_0 = be.surface.sample_ground(0.0, 0.0).z
    z_at_128 = be.surface.sample_ground(128.0, 0.0).z
    z_at_m128 = be.surface.sample_ground(-128.0, 0.0).z
    z_at_64 = be.surface.sample_ground(64.0, 0.0).z

    assert z_at_0 > 120.0
    assert math.isclose(p301.origin[2], z_at_0 - 16.0, abs_tol=0.1)
    assert math.isclose(p302.origin[2], z_at_128 + 24.0, abs_tol=0.1)
    assert math.isclose(p306.origin[2], z_at_m128, abs_tol=0.1)
    assert math.isclose(p_add.origin[2], z_at_64 + 12.0, abs_tol=0.1)

    # Verify outside prop (#303), floating sky prop (#304, +512 HU), and logical light_environment (#305) were untouched!
    assert be.objects.get("vmf:303").origin == (1536.0, 768.0, 0.0)
    assert be.objects.get("vmf:304").origin == (0.0, 0.0, 512.0)
    assert be.objects.get("vmf:305").origin == (0.0, 0.0, 32.0)
    assert not any(ov.hammer_id in (303, 304, 305) for ov in be.overlay.entity_overrides)

    # Second consecutive sculpt preserves exact local offsets again!
    assert be.apply_displacement_stroke("raise", ((0.0, 0.0),), radius_hu=512.0, strength=100.0, reground_objects=True)
    z_at_0_second = be.surface.sample_ground(0.0, 0.0).z
    assert z_at_0_second > z_at_0 + 20.0
    assert math.isclose(be.objects.get("vmf:301").origin[2], z_at_0_second - 16.0, abs_tol=0.1)
    assert math.isclose(be.objects.get(added_prop.object_id).origin[2], be.surface.sample_ground(64.0, 0.0).z + 12.0, abs_tol=0.1)

    # 1 Undo reverts BOTH the 2nd sculpt AND the 2nd reground atomically; 2nd Undo reverts 1st sculpt + 1st reground!
    assert be.undo()
    assert math.isclose(be.objects.get("vmf:301").origin[2], z_at_0 - 16.0, abs_tol=0.1)
    assert be.undo()
    assert math.isclose(be.surface.sample_ground(0.0, 0.0).z, 0.0, abs_tol=1e-2)
    assert math.isclose(be.objects.get("vmf:301").origin[2], -16.0, abs_tol=1e-2)
    assert math.isclose(be.objects.get(added_prop.object_id).origin[2], 12.0, abs_tol=1e-2)
    assert not any(ov.hammer_id == 301 for ov in be.overlay.entity_overrides)

    # Redo restores both terrain and regrounding atomically!
    assert be.redo()
    assert math.isclose(be.objects.get("vmf:301").origin[2], z_at_0 - 16.0, abs_tol=0.1)

    # Pure alpha paint never generates spurious entity move overrides
    ov_before_alpha = be.overlay.entity_overrides
    assert be.apply_displacement_stroke("alpha_raise", ((0.0, 0.0),), radius_hu=512.0, strength=100.0)
    assert be.overlay.entity_overrides == ov_before_alpha

    # Toggle OFF: reground_objects=False leaves props at pre-sculpt Z
    z_301_before = be.objects.get("vmf:301").origin[2]
    assert be.apply_displacement_stroke("raise", ((0.0, 0.0),), radius_hu=512.0, strength=120.0, reground_objects=False)
    assert math.isclose(be.objects.get("vmf:301").origin[2], z_301_before, abs_tol=1e-3)

    # Deterministic non-destructive export preserves original VMF untouched
    out1 = tmp_path / "reground_mapire_1.vmf"
    out2 = tmp_path / "reground_mapire_2.vmf"
    export_vmf_with_overlay(src, be.overlay, output_vmf_path=out1)
    export_vmf_with_overlay(src, be.overlay, output_vmf_path=out2)
    assert out1.read_bytes() == out2.read_bytes()
    assert hashlib.sha256(src.read_bytes()).hexdigest() == orig_sha
    assert compare_vmf_structure(src, out1).is_lossless


# ---------------------------------------------------------------------------
# 3b: Full Sculpt Brush Parity (Ramp, Cliff, Roughen, Falloff) & TEXTURE_PAINT
# ---------------------------------------------------------------------------


def test_vmf_displacement_ramp_cliff_roughen_falloff_and_alpha_reset(tmp_path: Path) -> None:
    src = _write_vmf3_fixture(tmp_path / "brushes.vmf")

    # 1) Selectable SculptFalloff profiles (SOFT vs LINEAR vs SHARP) produce distinct mid-ring heights
    mid_z: dict[SculptFalloff, float] = {}
    for fo in (SculptFalloff.SOFT, SculptFalloff.LINEAR, SculptFalloff.SHARP):
        be_fo = load_vmf_scene(src, load_sidecar=False)
        assert be_fo.apply_displacement_stroke(
            "raise", ((0.0, 0.0),), radius_hu=1024.0, strength=200.0, falloff=fo.value, reground_objects=False
        )
        # Check at r = 512 HU (norm = 0.5): SHARP=1.0 > SOFT=0.5625 > LINEAR=0.5
        mid_z[fo] = float(be_fo.surface.sample_ground(512.0, 0.0).z)
        # Zero seam crack along X=0
        verts, _, _ = be_fo.displacement_engine.current_channels_readonly()
        for members, _ in be_fo.displacement_engine._seam_groups:
            assert float(verts[members, 2].max() - verts[members, 2].min()) < 1e-4
    assert mid_z[SculptFalloff.SHARP] > mid_z[SculptFalloff.SOFT] > mid_z[SculptFalloff.LINEAR] > 20.0

    # 2) Grade Ramp A -> B across shared seam (X = -768 -> +768) with explicit target_z = 256
    be_ramp = load_vmf_scene(src, load_sidecar=False)
    assert be_ramp.apply_displacement_stroke(
        "ramp",
        ((-768.0, 0.0), (768.0, 0.0)),
        radius_hu=512.0,
        strength=100.0,
        target_z=256.0,
        falloff="soft",
        reground_objects=False,
    )
    z_a = float(be_ramp.surface.sample_ground(-768.0, 0.0).z)
    z_mid = float(be_ramp.surface.sample_ground(0.0, 0.0).z)
    z_b = float(be_ramp.surface.sample_ground(768.0, 0.0).z)
    assert math.isclose(z_a, 0.0, abs_tol=2.0)
    assert math.isclose(z_mid, 128.0, abs_tol=8.0)
    assert math.isclose(z_b, 256.0, abs_tol=2.0)
    metrics = measure_vmf_ramp_metrics(be_ramp.surface, (-768.0, 0.0), (768.0, 0.0))
    assert metrics.is_drivable
    assert 8.0 < metrics.slope_degrees < 12.0
    # Seam stitched cleanly across X = 0
    verts_r, _, _ = be_ramp.displacement_engine.current_channels_readonly()
    for members, _ in be_ramp.displacement_engine._seam_groups:
        assert float(verts_r[members, 2].max() - verts_r[members, 2].min()) < 1e-4

    # 3) Cliff escarpment along directed line (left side elevated, right side low)
    be_cliff = load_vmf_scene(src, load_sidecar=False)
    assert be_cliff.apply_displacement_stroke(
        "cliff",
        ((-1024.0, 0.0), (1024.0, 0.0)),
        radius_hu=768.0,
        strength=180.0,
        falloff="sharp",
        reground_objects=False,
    )
    z_left = float(be_cliff.surface.sample_ground(0.0, 256.0).z)
    z_right = float(be_cliff.surface.sample_ground(0.0, -256.0).z)
    assert z_left > 120.0
    assert z_right < 15.0
    assert z_left - z_right > 100.0
    verts_c, _, _ = be_cliff.displacement_engine.current_channels_readonly()
    for members, _ in be_cliff.displacement_engine._seam_groups:
        assert float(verts_c[members, 2].max() - verts_c[members, 2].min()) < 1e-4

    # 4) Roughen / Noise micro-relief is deterministic & seam-stitched
    be_r1 = load_vmf_scene(src, load_sidecar=False)
    be_r2 = load_vmf_scene(src, load_sidecar=False)
    assert be_r1.apply_displacement_stroke("roughen", ((-256.0, 0.0), (256.0, 0.0)), radius_hu=640.0, strength=96.0, reground_objects=False)
    assert be_r2.apply_displacement_stroke("roughen", ((-256.0, 0.0), (256.0, 0.0)), radius_hu=640.0, strength=96.0, reground_objects=False)
    v1, _, _ = be_r1.displacement_engine.current_channels_readonly()
    v2, _, _ = be_r2.displacement_engine.current_channels_readonly()
    assert np.array_equal(v1, v2)
    assert float(np.ptp(v1[:, 2])) > 20.0
    for members, _ in be_r1.displacement_engine._seam_groups:
        assert float(v1[members, 2].max() - v1[members, 2].min()) < 1e-4

    # 5) alpha_reset & clear_displacement_alpha_deltas preserve height deltas
    assert be_ramp.apply_displacement_stroke("alpha_raise", ((0.0, 0.0),), radius_hu=640.0, strength=100.0)
    assert has_displacement_alpha_deltas(be_ramp.overlay) is True
    assert float(be_ramp.displacement_engine.current_channels_readonly()[2].max()) > 0.2
    assert be_ramp.apply_displacement_stroke("alpha_reset", ((0.0, 0.0),), radius_hu=640.0, strength=100.0)
    assert float(be_ramp.displacement_engine.current_channels_readonly()[2].max()) < 0.25

    assert be_ramp.apply_displacement_stroke("alpha_raise", ((0.0, 0.0),), radius_hu=640.0, strength=100.0)
    assert clear_displacement_alpha_deltas(be_ramp, record_history=True) is True
    assert has_displacement_alpha_deltas(be_ramp.overlay) is False
    # Sculpted ramp height is still intact!
    assert math.isclose(float(be_ramp.surface.sample_ground(0.0, 0.0).z), z_mid, abs_tol=1.0)
    assert be_ramp.undo()
    assert has_displacement_alpha_deltas(be_ramp.overlay) is True


def test_texture_paint_tool_gating_displacement_vs_brush_only_vmf(tmp_path: Path) -> None:
    from ui.editor_session import EditorSession
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool

    disp_vmf = _write_vmf3_fixture(tmp_path / "with_disp.vmf", with_displacements=True)
    brush_vmf = _write_vmf3_fixture(tmp_path / "brush_only.vmf", with_displacements=False)

    session = EditorSession(ProjectController(ProjectState(map_name="gate_vmf3", map_width_hu=8192.0, map_height_hu=8192.0)))
    session.scene_controller.open_vmf_scene(disp_vmf, use_disk_cache=False, load_sidecar=False)
    allowed_disp = session.allowed_editor_tools()
    assert allowed_disp is not None
    assert EditorTool.TEXTURE_PAINT in allowed_disp
    assert EditorTool.SCULPT in allowed_disp

    session.scene_controller.open_vmf_scene(brush_vmf, use_disk_cache=False, load_sidecar=False)
    allowed_brush = session.allowed_editor_tools()
    assert allowed_brush is not None
    assert EditorTool.TEXTURE_PAINT not in allowed_brush


# ---------------------------------------------------------------------------
# 3c: Map-Zone (VmfBlockVolume) & Overlay-Route (VmfOverlayRoute) Post-Editing
# ---------------------------------------------------------------------------


def test_vmf_zone_edit_z_bounds_vertices_nav_tags_undo_sidecar_and_export(tmp_path: Path) -> None:
    src = _write_vmf3_fixture(tmp_path / "zone_edit.vmf")
    be = load_vmf_scene(src, load_sidecar=False)

    assert parse_nav_tags("Tank, FLANK; tank  artillery") == ("tank", "flank", "artillery")
    assert format_nav_tags(("Tank", "flank", "tank")) == "tank flank"
    assert toggle_nav_tag("tank flank", "flank") == "tank"
    assert toggle_nav_tag("tank", "artillery") == "tank artillery"

    vol = be.add_block_volume_box(-512.0, -512.0, 512.0, 512.0, zone_kind=MapZoneKind.CLIP_ALL)
    assert hit_test_block_volume_2d(be.overlay.block_volumes(), 0.0, 0.0) == vol
    assert len(volume_polygon_xy(vol)) == 4

    # Edit Z-min/Z-max (with VBSP clamping test), zone_kind -> NAV_AVOID, team -> BE, nav_tags -> "tank flank"
    updated = update_block_volume(
        be,
        vol.volume_id,
        z_min=-20000.0,  # clamped to -16288
        z_max=480.0,
        zone_kind=MapZoneKind.NAV_AVOID,
        team="BE",
        nav_tags="Tank, flank",
    )
    assert updated is not None
    assert updated.bounds_min[2] == -16288.0
    assert updated.bounds_max[2] == 480.0
    assert updated.resolved_zone_kind is MapZoneKind.NAV_AVOID
    assert updated.material == "tools/toolstrigger"
    assert updated.team == "BE"
    assert updated.nav_tags == "tank flank"

    # Insert 5th vertex along edge 0, move corner #1, verify hit-testing & delete vertex back to 4
    v_idx = hit_test_block_volume_vertex_2d(updated, -512.0, -512.0, radius_hu=64.0)
    assert v_idx == 0
    e_hit = hit_test_block_volume_edge_2d(updated, 0.0, -512.0, radius_hu=64.0)
    assert e_hit is not None and e_hit[0] == 0

    inserted = insert_block_volume_vertex(be, vol.volume_id, 0, 0.0, -640.0)
    assert inserted is not None and len(inserted.points_xy) == 5
    moved = move_block_volume_vertex(be, vol.volume_id, 1, 64.0, -700.0)
    assert moved is not None and moved.points_xy[1] == (64.0, -700.0)
    assert moved.bounds_min[1] == -700.0

    trimmed = delete_block_volume_vertex(be, vol.volume_id, 1)
    assert trimmed is not None and len(trimmed.points_xy) == 4
    trimmed3 = delete_block_volume_vertex(be, vol.volume_id, 0)
    assert trimmed3 is not None and len(trimmed3.points_xy) == 3
    # Guarded: cannot drop below 3 corners
    assert delete_block_volume_vertex(be, vol.volume_id, 0) is None

    # Save sidecar -> reload -> verify Z-bounds, polygon corners & nav_tags roundtrip
    save_overlay_sidecar(be.overlay, default_sidecar_path(src))
    reloaded = load_vmf_scene(src, load_sidecar=True)
    r_vol = reloaded.overlay.block_volumes()[0]
    assert r_vol.nav_tags == "tank flank"
    assert r_vol.bounds_min[2] == -16288.0
    assert len(r_vol.points_xy) == 3

    # Export VMF -> verify func_nav_avoid entity carries "tags" "tank flank"
    out_vmf = tmp_path / "zone_edit_mapire.vmf"
    export_vmf_with_overlay(src, be.overlay, output_vmf_path=out_vmf)
    parsed = parse_vmf_file(out_vmf)
    nav_ents = [e for e in parsed.entities if e["classname"] == "func_nav_avoid"]
    assert len(nav_ents) == 1
    assert nav_ents[0]["tags"] == "tank flank"

    # Also test switching to TRIGGER_HURT with custom damage + delete single zone + 1-Undo restore
    hurt = update_block_volume(be, vol.volume_id, zone_kind=MapZoneKind.TRIGGER_HURT, damage=750)
    assert hurt is not None and hurt.damage == 750
    assert delete_block_volume(be, vol.volume_id) is True
    assert len(be.overlay.block_volumes()) == 0
    assert be.undo() is True
    assert len(be.overlay.block_volumes()) == 1


def test_vmf_overlay_route_edit_waypoints_material_flags_delete_and_export(tmp_path: Path) -> None:
    src = _write_vmf3_fixture(tmp_path / "route_edit.vmf")
    be = load_vmf_scene(src, load_sidecar=False)

    rt = be.add_overlay_route(((-768.0, 0.0), (768.0, 0.0)), width_hu=512.0, add_decal=True, paint_blend_alpha=False)
    assert hit_test_overlay_route_2d(be.overlay.routes, 0.0, 32.0) == rt
    assert hit_test_overlay_route_waypoint_2d(rt, -768.0, 0.0, radius_hu=64.0) == 0
    seg_hit = hit_test_overlay_route_segment_2d(rt, 0.0, 10.0, radius_hu=64.0)
    assert seg_hit is not None and seg_hit[0] == 0

    # Insert waypoint, move it, edit width, custom overlay_material, and repaint alpha in 1 Undo step
    rt_ins = insert_overlay_route_waypoint(be, rt.route_id, 0, 0.0, 256.0)
    assert rt_ins is not None and len(rt_ins.points) == 3
    rt_mov = move_overlay_route_waypoint(be, rt.route_id, 1, 64.0, 320.0)
    assert rt_mov is not None and rt_mov.points[1] == (64.0, 320.0)

    rt_upd = update_overlay_route(
        be,
        rt.route_id,
        width_hu=768.0,
        overlay_material="emp_asphalt/road01_overlay",
        add_decal=True,
        paint_blend_alpha=True,
        repaint_alpha=True,
    )
    assert rt_upd is not None
    assert rt_upd.width_hu == 768.0
    assert rt_upd.overlay_material == "emp_asphalt/road01_overlay"
    assert has_displacement_alpha_deltas(be.overlay) is True

    # Sidecar roundtrip preserves custom overlay_material & waypoints
    save_overlay_sidecar(be.overlay, default_sidecar_path(src))
    reloaded = load_vmf_scene(src, load_sidecar=True)
    assert reloaded.overlay.routes[0].overlay_material == "emp_asphalt/road01_overlay"
    assert reloaded.overlay.routes[0].width_hu == 768.0

    # Export emits info_overlay with the route's custom material!
    out_with = tmp_path / "route_with_decal.vmf"
    export_vmf_with_overlay(src, be.overlay, output_vmf_path=out_with)
    parsed_with = parse_vmf_file(out_with)
    overlays = [e for e in parsed_with.entities if e["classname"] == "info_overlay"]
    assert len(overlays) >= 1
    assert all(e["material"] == "emp_asphalt/road01_overlay" for e in overlays)

    # Disabling add_decal suppresses info_overlay emission
    update_overlay_route(be, rt.route_id, add_decal=False)
    out_no_decal = tmp_path / "route_no_decal.vmf"
    export_vmf_with_overlay(src, be.overlay, output_vmf_path=out_no_decal)
    parsed_no = parse_vmf_file(out_no_decal)
    assert not any(e["classname"] == "info_overlay" for e in parsed_no.entities)

    # Delete waypoint (guarded at >= 2) & delete route + Undo restore
    rt_del_wp = delete_overlay_route_waypoint(be, rt.route_id, 1)
    assert rt_del_wp is not None and len(rt_del_wp.points) == 2
    assert delete_overlay_route_waypoint(be, rt.route_id, 0) is None

    assert delete_overlay_route(be, rt.route_id) is True
    assert not be.overlay.routes
    assert be.undo() is True
    assert len(be.overlay.routes) == 1


# ---------------------------------------------------------------------------
# Headless Qt GUI End-to-End Integration (MainWindow + Inspector + 3D Helpers)
# ---------------------------------------------------------------------------


def test_gui_vmf3_reground_paint_tex_ramp_and_zone_route_inspector(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool
    from ui.vmf_sculpt_tools_3d import VmfSculpt3DSessionController, build_vmf_3d_overlay_with_parity

    app = QApplication.instance() or QApplication([])
    assert app is not None
    src = _write_vmf3_fixture(tmp_path / "gui_vmf3.vmf")

    win = MainWindow(ProjectController(ProjectState(map_name="gui_vmf3", map_width_hu=8192.0, map_height_hu=8192.0)))
    try:
        win.open_vmf_scene(src, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        be = win.scene_controller.vmf_backend
        assert be is not None
        bar = win.map_editor.tool_options_bar
        insp = win.vmf_inspector_panel

        # 1) Sculpt bar unlocks Ramp, Roughen, Cliff, Falloff, and Re-ground toggle (default checked)
        win.map_editor.set_tool(EditorTool.SCULPT)
        app.processEvents()
        assert not bar.sculpt_buttons[bar.sculpt_kind].isHidden()
        assert bar.reground_props_button.isChecked() is True
        assert insp.scene_tab.auto_reground_cb.isChecked() is True
        assert not bar.reground_props_button.isHidden()

        # Sync toggle between inspector checkbox and toolbar button
        insp.scene_tab.auto_reground_cb.setChecked(False)
        app.processEvents()
        assert win.workspace.vmf_editing.auto_reground_on_sculpt is False
        assert bar.reground_props_button.isChecked() is False
        bar.reground_props_button.setChecked(True)
        app.processEvents()
        assert win.workspace.vmf_editing.auto_reground_on_sculpt is True
        assert insp.scene_tab.auto_reground_cb.isChecked() is True

        # 2) 2D Ramp stroke through VmfOverlayPresenter auto-regrounds prop #301 and preserves -16 offset
        win._vmf_presenter.on_sculpt_stroke_2d("ramp", ((-768.0, 0.0), (768.0, 0.0)), 512.0, 100.0, 256.0, "soft")
        app.processEvents()
        p301 = be.objects.get("vmf:301")
        assert p301 is not None
        assert math.isclose(p301.origin[2], be.surface.sample_ground(0.0, 0.0).z - 16.0, abs_tol=0.5)

        # 3) Paint Tex (K) unlocked in VMF mode with Blend +/- / Reset Alpha / Auto-Slope & alpha-only clear
        win.map_editor.set_tool(EditorTool.TEXTURE_PAINT)
        app.processEvents()
        assert not bar.texture_paint_container.isHidden()
        assert not bar.auto_slope_blend_button.isHidden()
        assert bar.texture_paint_buttons[TexturePaintMode.CLIFF_ROCK].text() == "Blend + (L2)"
        win._vmf_presenter.on_sculpt_stroke_2d("alpha_raise", ((0.0, 0.0),), 512.0, 100.0, None, "soft")
        app.processEvents()
        assert has_displacement_alpha_deltas(be.overlay) is True
        assert bar.clear_paint_button.isEnabled() is True
        bar.clear_paint_button.click()
        app.processEvents()
        assert has_displacement_alpha_deltas(be.overlay) is False
        assert len(be.overlay.displacement_deltas) >= 1  # Ramp heights preserved!

        # 4) 3D VMF Sculpt session controller & overlay builder for Ramp, Cliff & TEXTURE_PAINT
        sess3d = VmfSculpt3DSessionController()
        assert sess3d.begin((-512.0, 0.0, 0.0), mode="ramp", radius=512.0, strength=100.0, falloff="linear") is None
        drag_act = sess3d.drag((512.0, 0.0, 128.0))
        assert drag_act is not None and drag_act[0] == "stroke"
        mesh_ramp, hint_ramp = build_vmf_3d_overlay_with_parity(
            be,
            edit_tool=EditorTool.SCULPT,
            hover_xyz=(512.0, 0.0, 128.0),
            block_box_start_xyz=None,
            block_box_curr_xyz=None,
            brush_params=("ramp", 512.0, 100.0, 1536.0),
            walkability_params=("block", 512.0, False),
            append_aabb_box=lambda *a: None,
            sculpt_session=sess3d,
        )
        assert mesh_ramp is not None and mesh_ramp.vertex_count > 0
        assert hint_ramp is not None and "Ramp" in hint_ramp
        mesh_paint, _ = build_vmf_3d_overlay_with_parity(
            be,
            edit_tool=EditorTool.TEXTURE_PAINT,
            hover_xyz=(0.0, 0.0, 0.0),
            block_box_start_xyz=None,
            block_box_curr_xyz=None,
            brush_params=("raise", 512.0, 96.0, 1536.0),
            walkability_params=("block", 512.0, False),
            append_aabb_box=lambda *a: None,
            paint_mode="alpha_raise",
            paint_radius_hu=512.0,
        )
        assert mesh_paint is not None and mesh_paint.vertex_count > 0

        # 5) Zone & Route Inspector roundtrip via VmfToolsPresenter
        win._vmf_presenter.on_block_zone_box(-256.0, -256.0, 256.0, 256.0, 0.0, False)
        win._vmf_presenter.on_route_finished(((-512.0, 0.0), (512.0, 0.0)))
        app.processEvents()

        zri = insp.zone_route_inspector
        assert zri.zones_list.count() == 1
        assert zri.routes_list.count() == 1
        zri.zones_list.setCurrentRow(0)
        app.processEvents()

        nav_idx = zri.zone_kind_combo.findData(MapZoneKind.NAV_PREFER)
        assert nav_idx >= 0
        zri.zone_kind_combo.setCurrentIndex(nav_idx)
        zri.nav_tag_chips["tank"].click()
        zri.zone_z_min_spin.setValue(-64.0)
        zri.zone_z_max_spin.setValue(640.0)
        zri.zone_z_max_spin.editingFinished.emit()
        app.processEvents()

        vol = be.overlay.block_volumes()[0]
        assert vol.resolved_zone_kind is MapZoneKind.NAV_PREFER
        assert vol.nav_tags == "tank"
        assert vol.bounds_min[2] == -64.0 and vol.bounds_max[2] == 640.0

        zri.add_corner_btn.click()
        app.processEvents()
        assert len(be.overlay.block_volumes()[0].points_xy) == 5

        zri.routes_list.setCurrentRow(0)
        app.processEvents()
        zri.route_width_spin.setValue(896.0)
        zri.route_width_spin.editingFinished.emit()
        zri.route_material_combo.setCurrentText("nature/dirtroad001a")
        zri.route_material_combo.lineEdit().editingFinished.emit()
        app.processEvents()
        assert be.overlay.routes[0].width_hu == 896.0
        assert be.overlay.routes[0].overlay_material == "nature/dirtroad001a"

        zri.delete_route_btn.click()
        app.processEvents()
        assert len(be.overlay.routes) == 0
    finally:
        win.close()
