"""Tactical overlay and active tool overlay builders for ``TerrainViewport3D``.

Behavior-neutral structural extraction from ``ui/viewport_3d.py`` keeping all
viewport modules cleanly under their line-count ratchets. Zero ``source.*`` imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtGui import QPainter

from core import HeightField, symmetric_point, symmetric_points

from .artillery_range_tool import build_artillery_range_mesh_3d, draw_artillery_range_hud_3d
from .building_visualizer_tool import build_building_visualizer_mesh_3d, draw_building_visualizer_hud_3d
from .clearance_gauge_3d import draw_clearance_gauge_hud_3d
from .gl_collaboration_overlay import draw_collaboration_hud_3d
from .map_zone_visuals import build_map_zones_mesh_3d
from .mesh_3d import (
    ColoredMesh,
    build_brush_ring_mesh,
    build_polyline_ribbon_mesh,
    build_sightline_beam_mesh,
)
from .pad_gizmo_3d import PAD_GIZMO_KINDS, tool_pad_preview_spec
from .prop_brush_tool import PropToolMode, texture_paint_rgb
from .sculpt_controller_3d import build_sculpt_overlay_mesh_3d, build_vmf_route_draft_mesh
from .tools import EditorTool, SelectionKind

if TYPE_CHECKING:
    from .viewport_3d import TerrainViewport3D


def refresh_tactical_overlay_3d(vp: TerrainViewport3D, field: HeightField | None) -> None:
    bstate = vp.building_visualizer_state
    astate = vp.artillery_range_state
    b_active = vp.current_tool is EditorTool.BUILDING_VISUALIZER
    a_active = vp.current_tool is EditorTool.ARTILLERY_RANGE
    show_b_pins = bool(bstate.pinned_ghosts) and (b_active or bstate.keep_pins_visible)
    show_a_pins = bool(astate.pinned_origins) and (a_active or astate.keep_pins_visible)
    prev_hud = vp._tactical_hud_cache
    if not (b_active or show_b_pins or a_active or show_a_pins):
        vp._tactical_hud_cache = (None, (), (), ())
        vp.canvas.set_tactical_overlay_mesh(None)
        if prev_hud != vp._tactical_hud_cache:
            vp.canvas.update()
        return

    is_vmf = vp._is_vmf_mode()
    terrain = None if is_vmf else vp._terrain
    water_z = float(terrain.water_level_hu) if (terrain is not None and terrain.water_level_hu is not None) else None
    live_b_ev, pin_b_evals = None, ()
    if b_active or show_b_pins:
        hover_xy = (snapped.x, snapped.y) if (b_active and vp._hover_world is not None and (snapped := vp._snap_world(vp._hover_world))) else None
        live_b_ev, pin_b_evals = bstate.evaluate_all(
            vp.controller.draft_state, terrain, hover_xy,
            revision=vp.controller.document_revision, include_live=b_active,
            scene_backend=vp.canvas._scene_backend if is_vmf else None,
        )
        if b_active:
            vp.tool_options_bar.building_visualizer_widget.update_live_status(live_b_ev)

    live_a_rings = ()
    pin_a_sets = ()
    if a_active or show_a_pins:
        hover_xy = (vp._hover_world.x, vp._hover_world.y) if (a_active and vp._hover_world is not None) else None
        live_a_rings, pin_a_sets = astate.compute_all(
            field,
            hover_xy,
            include_live=a_active,
        )

    vp._tactical_hud_cache = (
        live_b_ev if b_active else None,
        pin_b_evals if show_b_pins else (),
        live_a_rings if a_active else (),
        pin_a_sets if show_a_pins else (),
    )

    if field is None:
        vp.canvas.set_tactical_overlay_mesh(None)
        if prev_hud != vp._tactical_hud_cache:
            vp.canvas.update()
        return

    chunks: list[np.ndarray] = []
    if (b_active and live_b_ev is not None) or show_b_pins:
        b_mesh = build_building_visualizer_mesh_3d(
            field,
            live_b_ev if b_active else None,
            pin_b_evals if show_b_pins else (),
            show_trace_ring=bstate.show_trace_ring,
            show_clearance=bstate.show_clearance,
            water_level_hu=water_z,
        )
        if b_mesh.vertex_count > 0:
            chunks.append(b_mesh.vertices)
    if (a_active and live_a_rings) or show_a_pins:
        a_mesh = build_artillery_range_mesh_3d(
            field,
            live_a_rings if a_active else (),
            pin_a_sets if show_a_pins else (),
            show_min_range=astate.show_min_range,
            water_level_hu=water_z,
        )
        if a_mesh.vertex_count > 0:
            chunks.append(a_mesh.vertices)

    if chunks:
        stacked = np.ascontiguousarray(np.vstack(chunks).astype(np.float32))
        vp.canvas.set_tactical_overlay_mesh(ColoredMesh(stacked, int(stacked.shape[0])))
    else:
        vp.canvas.set_tactical_overlay_mesh(None)


def draw_tactical_hud_3d(vp: TerrainViewport3D, painter: QPainter, width: int, height: int) -> None:
    draw_clearance_gauge_hud_3d(vp, painter, width, height)
    draw_collaboration_hud_3d(vp, painter, width, height)
    live_b_ev, pin_b_evals, live_a_rings, pin_a_sets = vp._tactical_hud_cache
    if live_b_ev is None and not pin_b_evals and not live_a_rings and not pin_a_sets:
        return
    w = max(float(width), 1.0)
    h = max(float(height), 1.0)
    mvp = vp.canvas.camera.mvp_matrix(w / h).astype(np.float64)
    if vp.canvas.z_scale != 1.0:
        mvp[:, 2] *= float(vp.canvas.z_scale)
    field = vp._terrain.heightfield if vp._terrain is not None else None
    water_z = (
        float(vp._terrain.water_level_hu)
        if (vp._terrain is not None and vp._terrain.water_level_hu is not None)
        else None
    )
    draw_building_visualizer_hud_3d(painter, w, h, mvp, live_b_ev, pin_b_evals)
    draw_artillery_range_hud_3d(
        painter,
        w,
        h,
        mvp,
        field,
        live_a_rings,
        pin_a_sets,
        water_level_hu=water_z,
    )


def refresh_tool_overlay_3d(vp: TerrainViewport3D, *, field_override: HeightField | None = None) -> None:
    vp._ghost_gizmo_3d.clear_ghosts()
    vp._mprefab_3d.clear_ghosts()
    be = vp.canvas._scene_backend
    if be is not None and not be.capabilities.supports_procedural_generation:
        vp._refresh_tactical_overlay_3d(be.surface.primary_heightfield)
        if vp.current_tool in (EditorTool.BUILDING_VISUALIZER, EditorTool.ARTILLERY_RANGE):
            vp.canvas.set_tool_overlay_mesh(None)
            return
        if vp._route_points and vp.current_tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE):
            mesh = build_vmf_route_draft_mesh(
                be, vp._route_points, vp._hover_world,
                is_main_route=(vp.current_tool is EditorTool.MAIN_ROUTE),
                width_hu=vp.tool_options_bar.vmf_options_strip.route_width_hu,
            )
            vp.canvas.set_tool_overlay_mesh(mesh)
            return
        vp.canvas._update_vmf_brush_overlay()
        return
    field = field_override or vp._sculpt_3d.preview_heightfield or (vp._terrain.heightfield if vp._terrain is not None else None)
    vp._refresh_tactical_overlay_3d(field)
    if field is None:
        vp.canvas.set_tool_overlay_mesh(None)
        return
    if vp.current_tool in (EditorTool.BUILDING_VISUALIZER, EditorTool.ARTILLERY_RANGE):
        vp.canvas.set_tool_overlay_mesh(None)
        return

    # 1) Active sightline beam
    if vp._measure_result is not None and vp.current_tool is EditorTool.MEASURE:
        m = vp._measure_result
        obs = (m.obstruction.x, m.obstruction.y) if m.obstruction is not None else None
        mesh = build_sightline_beam_mesh(
            field,
            (m.start.x, m.start.y),
            (m.end.x, m.end.y),
            clear=m.clear_sightline is not False,
            obstruction_xy=obs,
        )
        vp.canvas.set_tool_overlay_mesh(mesh)
        return

    # 2) Active 3D bend preview ribbon
    if vp._bend_3d is not None:
        pts = tuple((p.x, p.y) for p in vp._bend_3d.points)
        vp.canvas.set_tool_overlay_mesh(build_polyline_ribbon_mesh(field, pts, (0.42, 0.92, 0.84), half_width_hu=64.0))
        return

    # 3) Active 3D route draft ribbon
    if vp._route_points and vp.current_tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE):
        pts = [(p.x, p.y) for p in vp._route_points]
        if vp._hover_world is not None:
            pts.append((vp._hover_world.x, vp._hover_world.y))
        rgb = (0.98, 0.68, 0.30) if vp.current_tool is EditorTool.MAIN_ROUTE else (0.90, 0.82, 0.38)
        vp.canvas.set_tool_overlay_mesh(build_polyline_ribbon_mesh(field, tuple(pts), rgb, half_width_hu=60.0))
        return

    # 4) Dragging an object
    mp_handled, mp_mesh = vp._prop_snap_3d.build_mprefab_overlay_3d(vp, field)
    if mp_handled:
        vp.canvas.set_tool_overlay_mesh(mp_mesh)
        return
    if vp._drag_selection is not None and vp._drag_current_world is not None:
        p = vp._drag_current_world
        sel = vp._drag_selection
        if sel.kind in PAD_GIZMO_KINDS:
            verts = vp._pad_gizmo_3d.build_pad_move_or_place_vertices(
                field, vp.controller.draft_state, center=p, kind=sel.kind, object_id=sel.object_id,
                z_scale=vp.canvas.z_scale, min_z_hu=vp._terrain.water_level_hu if vp._terrain else None,
            )
            vp.canvas.set_tool_overlay_mesh(ColoredMesh(verts, int(verts.shape[0])) if len(verts) else None)
            return
        if sel.kind is SelectionKind.PROP:
            vp.canvas.set_tool_overlay_mesh(vp._prop_snap_3d.build_manual_prop_drag_overlay_3d(vp, field, sel, p))
            return
        vp.canvas.set_tool_overlay_mesh(vp._ghost_gizmo_3d.build_drag_overlay(vp, field, sel, p))
        return

    if vp.current_tool is EditorTool.SELECT:
        if (
            vp._pad_gizmo_3d.is_dragging
            or vp._pad_gizmo_3d.preview_selection is not None
            or (vp.selection is not None and vp.selection.kind in PAD_GIZMO_KINDS)
        ):
            verts, pad_hint = vp._pad_gizmo_3d.build_selection_or_resize_vertices(
                field, vp.controller.draft_state, vp.selection, vp.controller,
                symmetry_mode=vp.symmetry_mode, z_scale=vp.canvas.z_scale,
                min_z_hu=vp._terrain.water_level_hu if vp._terrain else None,
            )
            if pad_hint is not None:
                vp._show_hint_text(pad_hint)
            if len(verts):
                vp.canvas.set_tool_overlay_mesh(ColoredMesh(verts, int(verts.shape[0])))
                return
        sel_mesh = vp._ghost_gizmo_3d.build_selection_overlay(vp, field)
        if sel_mesh is not None:
            vp.canvas.set_tool_overlay_mesh(sel_mesh)
            return

    # 5) Hover rings for Sculpt / Build Plot / Prop / Resource / Base tools
    hover = vp._hover_world
    if hover is None:
        show_mz = vp.current_tool is EditorTool.WALKABILITY_ZONE or vp._overlay_flags.walkability
        if show_mz and (vp.controller.draft_state.map_zones or vp._map_zone_3d.poly_points):
            sel_id = vp.selection.object_id if (vp.selection is not None and vp.selection.kind is SelectionKind.MAP_ZONE) else None
            vp.canvas.set_tool_overlay_mesh(
                build_map_zones_mesh_3d(
                    field, vp.controller.draft_state.map_zones, selected_zone_id=sel_id,
                    draft_points=vp._map_zone_3d.poly_points, active_kind=vp.tool_options_bar.walkability_zone_kind,
                    symmetry_mode=vp.symmetry_mode,
                )
            )
        else:
            vp.canvas.set_tool_overlay_mesh(None)
        return
    snapped = vp._snap_world(hover)
    mirror = symmetric_point(snapped, vp.symmetry_mode)
    if mirror is not None:
        mirror = vp._snap_world(mirror)
    if vp.current_tool is EditorTool.PROP and vp.tool_options_bar.prop_tool_mode is PropToolMode.PLACE:
        vp.canvas.set_tool_overlay_mesh(vp._prop_snap_3d.build_manual_prop_hover_overlay_3d(vp, field, hover))
        return
    if vp.current_tool in (EditorTool.PROP, EditorTool.STRUCTURE):
        handled, hover_mesh = vp._ghost_gizmo_3d.build_hover_overlay(vp, field, hover, snapped)
        if handled:
            vp.canvas.set_tool_overlay_mesh(hover_mesh)
            return
    if vp.current_tool is EditorTool.TEXTURE_PAINT:
        r = vp.tool_options_bar.texture_paint_radius_hu
        rgb = texture_paint_rgb(vp.tool_options_bar.texture_paint_mode)
        dim = (rgb[0] * 0.7, rgb[1] * 0.7, rgb[2] * 0.7)
        rings = [(hover.x, hover.y, r, rgb)]
        for mp in symmetric_points(hover, vp.symmetry_mode):
            rings.append((mp.x, mp.y, r, dim))
        vp.canvas.set_tool_overlay_mesh(
            build_brush_ring_mesh(field, tuple(rings), min_z_hu=vp._terrain.water_level_hu, z_scale=vp.canvas.z_scale)
        )
        return
    if vp.current_tool is EditorTool.SCULPT:
        mesh, hint_text = build_sculpt_overlay_mesh_3d(
            field,
            hover=hover,
            radius_hu=vp.tool_options_bar.sculpt_radius_hu,
            kind=vp.tool_options_bar.sculpt_kind,
            symmetry_mode=vp.symmetry_mode,
            water_level_hu=vp._terrain.water_level_hu if vp._terrain is not None else None,
            points=vp._sculpt_3d.points,
            terrain=vp._terrain,
            falloff=vp.tool_options_bar.sculpt_falloff,
            z_scale=vp.canvas.z_scale,
        )
        if hint_text is not None:
            vp._show_hint_text(hint_text)
        vp.canvas.set_tool_overlay_mesh(mesh)
        return
    if vp.current_tool is EditorTool.WALKABILITY_ZONE and not vp._is_vmf_mode():
        vp.canvas.set_tool_overlay_mesh(vp._map_zone_3d.build_overlay_mesh(vp, field, hover))
        return
    pad_spec = tool_pad_preview_spec(
        vp.controller.draft_state, vp.current_tool, vp.tool_options_bar.plot_radius_hu
    )
    if pad_spec is not None:
        p_kind, p_rad, p_rgb = pad_spec
        verts = vp._pad_gizmo_3d.build_pad_move_or_place_vertices(
            field, vp.controller.draft_state, center=snapped, kind=p_kind,
            flat_radius_hu=p_rad, rgb=p_rgb, symmetry_mode=vp.symmetry_mode,
            z_scale=vp.canvas.z_scale, min_z_hu=vp._terrain.water_level_hu if vp._terrain else None,
        )
        vp.canvas.set_tool_overlay_mesh(ColoredMesh(verts, int(verts.shape[0])) if len(verts) else None)
        return
    handled, hover_mesh = vp._ghost_gizmo_3d.build_hover_overlay(vp, field, hover, snapped)
    vp.canvas.set_tool_overlay_mesh(hover_mesh if handled else None)


_IN_GAME_OVERLAY_KEYS: tuple[str, ...] = (
    "props",
    "fog",
    "routes",
    "markers",
    "trigger_volumes",
    "slope",
    "walkability",
    "contours",
    "skybox",
    "vis_blockers",
)


def apply_in_game_mode_3d(vp: TerrainViewport3D, enabled: bool) -> None:
    """Toggle authentic Empires In-Game preview (hides trigger/clip/tool volumes & editor helpers, restores state)."""
    want = bool(enabled)
    if vp.in_game_button.isChecked() != want:
        vp.in_game_button.blockSignals(True)
        vp.in_game_button.setChecked(want)
        vp.in_game_button.blockSignals(False)
    if want == vp.canvas.in_game_mode:
        return
    if want:
        vp._saved_editor_state = {k: vp.toggle_buttons[k].isChecked() for k in _IN_GAME_OVERLAY_KEYS if k in vp.toggle_buttons}
        vp._saved_editor_state.update({"z_scale": float(vp.canvas.z_scale), "fov_deg": float(vp.canvas.camera.fov_deg)})
        vp.canvas.in_game_mode = True
        vp._set_canvas_z_scale(1.0)
        vp.canvas.camera.fov_deg = 62.0
        for key in _IN_GAME_OVERLAY_KEYS:
            if key in vp.toggle_buttons:
                btn = vp.toggle_buttons[key]
                btn.blockSignals(True)
                btn.setChecked(key in ("props", "fog"))
                btn.blockSignals(False)
    else:
        vp.canvas.in_game_mode = False
        saved = vp._saved_editor_state or {}
        vp._saved_editor_state = None
        vp._set_canvas_z_scale(1.0 if vp._playtest.active else float(saved.get("z_scale", 1.0)))
        vp.canvas.camera.fov_deg = float(saved.get("fov_deg", 55.0))
        for key in _IN_GAME_OVERLAY_KEYS:
            if key in saved and key in vp.toggle_buttons:
                btn = vp.toggle_buttons[key]
                btn.blockSignals(True)
                btn.setChecked(bool(saved[key]))
                btn.blockSignals(False)
    vp._on_toggle_changed()
    vp.canvas.set_overlay_flags(vp._overlay_flags, walkability_brush_mode=vp.tool_options_bar.walkability_brush_mode)
    vp._sync_z_scale_controls()
    vp._position_floating()


__all__ = [
    "apply_in_game_mode_3d",
    "draw_tactical_hud_3d",
    "refresh_tactical_overlay_3d",
    "refresh_tool_overlay_3d",
]
