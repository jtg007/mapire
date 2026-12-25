"""3D viewport ConvexBrush blockout, Ortho-Snap, Hammer Grid, and Face-Material Eyedropper ops (Etappe 3A.3).

Keeps ``ui/viewport_3d.py`` cleanly under its line-count ratchet while providing identical
100 % ``Preview = Export`` ConvexBrush workflows in BOTH Procedural and VMF modes:
- 2-click 3D Smart Workplane blockout (``Box`` & ``Ramp``) with live ``L × B × H HU`` HUD,
  1 atomic Undo on commit, and ``Esc`` spurlos cancel (0 history entries).
- QWERTZ-AltGr-safe Hammer Grid stepping (``[``/``]`` and ``,``/``.``; ``1..512 HU``;
  ``Alt`` temporary ``1 HU`` fine snap + nearby brush edge snap).
- 1-Key Ortho-Snap (``F6``/``Numpad 7`` Top, ``F7``/``Numpad 1`` Front, ``F8``/``Numpad 3`` Side,
  ``Numpad 5`` toggle) composable with ``Z-Cutaway`` and smooth RMB/Orbit perspective exit.
- Exact 3D ``ConvexBrush`` face picking & 3D Face-Material Eyedropper/Paint (single face or
  whole brush with ``Shift``) in both VMF and Procedural scenes.

Zero ``source.*``, ``srctools``, or ``tools.*`` imports. Zero main-thread disk I/O.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen

from core.convex_brush import (
    ConvexBrush,
    next_convex_brush_id,
    upsert_convex_brush,
)
from core.convex_brush_commands import (
    AddConvexBrushes,
    SetConvexBrushMaterial,
)
from core.convex_brush_uv import is_clip_tool_material, is_tool_material, normalize_brush_material
from core.layout import SymmetryMode
from core.scene.vmf_selection import VmfSelectionRef
from core.scene.vmf_symmetry import append_mirrored_convex_brush_to_doc

from .brush_clip_tool_3d import (
    BrushClipTool3D,
    apply_quick_bevel_selected_edge_3d,
    prompt_and_hollow_selected_brush_3d,
    prompt_and_punch_opening_3d,
)
from .brush_subobject_gizmo_3d import BrushSubObjectGizmo3D
from .brush_workplane_3d import (
    BrushBlockoutSession,
    RampDirection,
    resolve_hammer_grid_key_delta,
)
from .ortho_snap_camera_3d import ORTHO_VIEW_LABELS, OrthoViewMode
from .tools import EditorTool, Selection, SelectionKind
from .vmf_picking_3d import pick_vmf_surface_hit_3d, ray_world_from_canvas

_RAMP_DIRS: tuple[RampDirection, ...] = ("+u", "+v", "-u", "-v")
_COMMAND_MODS = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier


def is_vmf_canvas(canvas: Any) -> bool:
    be = getattr(canvas, "_scene_backend", None)
    return be is not None and not bool(be.capabilities.supports_procedural_generation)


def active_convex_brushes_for_canvas(canvas: Any) -> tuple[ConvexBrush, ...]:
    """Return active ``ConvexBrush`` tuple for either VMF overlay or Procedural state (with live preview swap)."""
    if is_vmf_canvas(canvas):
        be = canvas._scene_backend
        brushes = tuple(getattr(be.overlay, "convex_brushes", ()))
    else:
        parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
        if parent is not None and hasattr(parent, "controller"):
            brushes = tuple(getattr(parent.controller.draft_state, "convex_brushes", ()))
        else:
            st = getattr(canvas, "_scene_state", None)
            brushes = tuple(getattr(st, "convex_brushes", ())) if st is not None else ()
    subobj = getattr(canvas, "_brush_subobj", None)
    if subobj is not None and subobj.is_dragging and subobj.preview_brush is not None and not is_vmf_canvas(canvas):
        pb = subobj.preview_brush
        brushes = tuple(pb if b.brush_id == pb.brush_id else b for b in brushes)
    return brushes


def hidden_brush_ids_for_canvas(canvas: Any) -> frozenset[str]:
    if is_vmf_canvas(canvas):
        be = canvas._scene_backend
        qhs = getattr(be, "quick_hide_state", None)
        if qhs is not None and getattr(qhs, "is_active", False):
            return frozenset(
                br.brush_id
                for br in getattr(be.overlay, "convex_brushes", ())
                if qhs.is_ref_hidden(VmfSelectionRef("convex_brush", br.brush_id))
            )
    return frozenset()


def selected_brush_ids_for_canvas(canvas: Any) -> frozenset[str]:
    if is_vmf_canvas(canvas):
        refs = getattr(canvas, "_selected_vmf_refs", ())
        return frozenset(ref.item_id for ref in refs if getattr(ref, "kind", "") == "convex_brush")
    parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
    if parent is not None and hasattr(parent, "_active_selections_3d"):
        return frozenset(
            s.object_id for s in parent._active_selections_3d() if s.kind is SelectionKind.CONVEX_BRUSH
        )
    return frozenset()


def draw_convex_brushes_pass_3d(
    canvas: Any,
    gl: Any,
    *,
    q_mvp: Any,
    sun_vec: Any,
    eye_vec: Any,
    fog_vec: Any,
    fog2_vec: Any,
    fog_dir_vec: Any,
    fog_max_d: float,
    dyn_fog_start: float,
    dyn_fog_end: float,
    frustum_planes: tuple = (),
) -> None:
    """Render dynamic textured/tool ConvexBrush pass + local 3D Smart Workplane & draft preview."""
    renderer = getattr(canvas, "_brush_renderer", None)
    if renderer is None:
        return
    brushes = active_convex_brushes_for_canvas(canvas)
    blockout: BrushBlockoutSession | None = getattr(canvas, "_brush_blockout", None)
    show_wp = (
        not bool(getattr(canvas, "in_game_mode", False))
        and not bool(getattr(canvas, "_playtest_active", False))
        and getattr(canvas, "_edit_tool", None) is EditorTool.BRUSH_BLOCKOUT
    )
    if not brushes and not show_wp:
        return
    renderer.draw(
        canvas,
        gl,
        brushes=brushes,
        blockout=blockout,
        show_workplane=show_wp,
        hidden_brush_ids=hidden_brush_ids_for_canvas(canvas),
        selected_brush_ids=selected_brush_ids_for_canvas(canvas),
        q_mvp=q_mvp,
        sun_vec=sun_vec,
        eye_vec=eye_vec,
        fog_vec=fog_vec,
        fog2_vec=fog2_vec,
        fog_dir_vec=fog_dir_vec,
        fog_max_d=fog_max_d,
        dyn_fog_start=dyn_fog_start,
        dyn_fog_end=dyn_fog_end,
        frustum_planes=frustum_planes,
    )
    subobj = getattr(canvas, "_brush_subobj", None)
    if subobj is not None:
        subobj.draw_gl(canvas, gl, q_mvp, sun_vec)
    clip_tool = getattr(canvas, "_brush_clip", None)
    if clip_tool is not None:
        clip_tool.draw_gl(canvas, gl, q_mvp, sun_vec)


def draw_brush_blockout_hud_3d(canvas: Any, painter: QPainter) -> None:
    """Draw compact dark-glass HUD pills for live Brush blockout dimensions and Ortho-Snap mode."""
    blockout: BrushBlockoutSession | None = getattr(canvas, "_brush_blockout", None)
    ortho = getattr(canvas, "_ortho_snap", None)
    in_brush_tool = getattr(canvas, "_edit_tool", None) is EditorTool.BRUSH_BLOCKOUT
    pills: list[tuple[str, QColor]] = []

    if ortho is not None and ortho.is_ortho:
        lbl = ORTHO_VIEW_LABELS.get(ortho.mode, ortho.mode.upper()).upper()
        cut_z = canvas.effective_cutaway_z() if hasattr(canvas, "effective_cutaway_z") else None
        extra = f" · Z-Cut {cut_z:.0f} HU" if cut_z is not None else ""
        pills.append((f"ORTHO {lbl}{extra} · RMB drag -> 3D", QColor("#5ec4ff")))

    if blockout is not None and in_brush_tool:
        pills.append((blockout.live_readout_text(), QColor("#67e3b7") if blockout.is_drafting else QColor("#dbe4f0")))

    clip_tool = getattr(canvas, "_brush_clip", None)
    if clip_tool is not None and (cp := clip_tool.hud_pill_text()) is not None:
        pills.append(cp)
    else:
        subobj = getattr(canvas, "_brush_subobj", None)
        if subobj is not None and (sp := subobj.hud_pill_text()) is not None:
            pills.append(sp)

    hov_sid = getattr(canvas, "_hovered_base_solid_id", None)
    if hov_sid is not None and in_brush_tool and is_vmf_canvas(canvas):
        sealer = getattr(canvas, "_hovered_base_solid_sealer", None)
        if sealer == "AREAPORTAL_SEALER_PROTECTED":
            pills.append((f"⚠ Base Solid #{hov_sid} borders Areaportal — Sealer Protected", QColor("#ff9d47")))
        elif sealer == "SKYBOX_HULL_PROTECTED":
            pills.append((f"⚠ Base Solid #{hov_sid} is Skybox Hull — Sealer Protected", QColor("#ff9d47")))
        else:
            pills.append((f"Base VMF Solid #{hov_sid} · Thaw or Ctrl+T -> func_detail", QColor("#6ee7ff")))

    if not pills:
        return

    painter.save()
    font = QFont("Sans Serif", 9)
    font.setBold(True)
    painter.setFont(font)
    fm = painter.fontMetrics()
    y = 12.0
    for text, fg in pills:
        tw = float(fm.horizontalAdvance(text))
        th = float(fm.height())
        w = tw + 22.0
        h = th + 10.0
        x = max(12.0, (float(canvas.width()) - w) * 0.5)
        rect = QRectF(x, y, w, h)
        painter.setPen(QPen(QColor(fg.red(), fg.green(), fg.blue(), 150), 1.0))
        painter.setBrush(QColor(15, 19, 25, 210))
        painter.drawRoundedRect(rect, 6.0, 6.0)
        painter.setPen(fg)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        y += h + 6.0
    painter.restore()


def pick_convex_brush_face_3d(
    canvas: Any,
    pos: QPointF,
) -> tuple[ConvexBrush, int, float, tuple[float, float, float], tuple[float, float, float]] | None:
    """Exact 3D ray-vs-ConvexBrush face hit test; returns ``(brush, face_idx, t, hit_xyz, normal)``."""
    brushes = active_convex_brushes_for_canvas(canvas)
    if not brushes:
        return None
    ray = ray_world_from_canvas(canvas, pos, unscale_z=True)
    if ray is None:
        return None
    ro, rd = ray
    hidden = hidden_brush_ids_for_canvas(canvas)
    blockout = getattr(canvas, "_brush_blockout", None)
    in_game_clean = bool(getattr(canvas, "in_game_mode", False) or getattr(canvas, "_playtest_active", False))
    hide_clips = in_game_clean or (bool(blockout.hide_clip_volumes) if blockout is not None else False)
    cutaway_z = canvas.effective_cutaway_z() if hasattr(canvas, "effective_cutaway_z") else None

    best: tuple[ConvexBrush, int, float, tuple[float, float, float], tuple[float, float, float]] | None = None
    best_t = float("inf")
    for br in brushes:
        if br.brush_id in hidden:
            continue
        if in_game_clean and all(is_tool_material(f.material) for f in br.faces):
            continue
        if hide_clips and all(is_clip_tool_material(f.material) for f in br.faces):
            continue
        hit = br.raycast_face(ro, rd)
        if hit is None:
            continue
        t, face_idx, normal = hit
        hit_xyz = (
            float(ro[0]) + float(rd[0]) * float(t),
            float(ro[1]) + float(rd[1]) * float(t),
            float(ro[2]) + float(rd[2]) * float(t),
        )
        if cutaway_z is not None and float(hit_xyz[2]) > float(cutaway_z):
            continue
        if t < best_t:
            best_t = t
            best = (br, face_idx, t, hit_xyz, normal)
    return best


def _sample_procedural_terrain_hit_and_normal(
    canvas: Any,
    pos: QPointF,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    hit = canvas.pick_terrain(pos)
    if hit is None:
        return None
    pt, z = hit
    tr = getattr(canvas, "_terrain_result", None)
    nx, ny, nz = 0.0, 0.0, 1.0
    if tr is not None and tr.heightfield is not None:
        hf = tr.heightfield
        eps = max(16.0, float(getattr(hf, "step_hu", 64.0)))
        hx = hf.world_width_hu * 0.5
        hy = hf.world_height_hu * 0.5
        zx0 = float(hf.sample_world(max(-hx, min(hx, pt.x - eps)), max(-hy, min(hy, pt.y))))
        zx1 = float(hf.sample_world(max(-hx, min(hx, pt.x + eps)), max(-hy, min(hy, pt.y))))
        zy0 = float(hf.sample_world(max(-hx, min(hx, pt.x)), max(-hy, min(hy, pt.y - eps))))
        zy1 = float(hf.sample_world(max(-hx, min(hx, pt.x)), max(-hy, min(hy, pt.y + eps))))
        dzdx = (zx1 - zx0) / (2.0 * eps)
        dzdy = (zy1 - zy0) / (2.0 * eps)
        nlen = math.sqrt(dzdx * dzdx + dzdy * dzdy + 1.0)
        nx, ny, nz = -dzdx / nlen, -dzdy / nlen, 1.0 / nlen
    return ((float(pt.x), float(pt.y), float(z)), (nx, ny, nz))


def sample_workplane_surface_hit_3d(
    canvas: Any,
    pos: QPointF,
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    """Find closest 3D surface ``(hit_xyz, hit_normal)`` across brushes, VMF BVH, or terrain."""
    ray = ray_world_from_canvas(canvas, pos, unscale_z=True)
    brush_hit = pick_convex_brush_face_3d(canvas, pos)
    b_t = brush_hit[2] if brush_hit is not None else float("inf")

    if is_vmf_canvas(canvas):
        vmf_hit = pick_vmf_surface_hit_3d(canvas, pos, ray=ray)
        if vmf_hit is not None:
            v_t = float(vmf_hit.distance) if hasattr(vmf_hit, "distance") else float("inf")
            if brush_hit is not None and b_t <= v_t:
                return brush_hit[3], brush_hit[4]
            nrm = (
                float(getattr(vmf_hit, "nx", 0.0)),
                float(getattr(vmf_hit, "ny", 0.0)),
                float(getattr(vmf_hit, "nz", 1.0)),
            )
            return (float(vmf_hit.x), float(vmf_hit.y), float(vmf_hit.z)), nrm
        if brush_hit is not None:
            return brush_hit[3], brush_hit[4]
        return None, None

    terr = _sample_procedural_terrain_hit_and_normal(canvas, pos)
    if brush_hit is not None and terr is not None and ray is not None:
        t_xyz = np.array(terr[0], dtype=np.float64)
        t_dist = float(np.linalg.norm(t_xyz - np.array(ray[0], dtype=np.float64)))
        if b_t <= t_dist:
            return brush_hit[3], brush_hit[4]
        return terr
    if brush_hit is not None:
        return brush_hit[3], brush_hit[4]
    if terr is not None:
        return terr
    return None, None


def commit_new_convex_brush_3d(canvas: Any, brush: ConvexBrush) -> bool:
    """Commit a newly created ``ConvexBrush`` as 1 atomic Undo step (VMF or Procedural)."""
    parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
    if is_vmf_canvas(canvas):
        be = canvas._scene_backend
        mirror_axis = getattr(canvas, "_vmf_mirror_axis", None)
        if mirror_axis:
            new_doc, _mirrored = append_mirrored_convex_brush_to_doc(be.overlay, brush, axis=mirror_axis)
        else:
            new_doc = replace(be.overlay, convex_brushes=upsert_convex_brush(be.overlay.convex_brushes, brush))
        be.apply_overlay(new_doc, record_history=True)
        canvas._brush_renderer.invalidate()
        canvas._selection_3d.vmf_ref_selected.emit("convex_brush", brush.brush_id)
        if parent is not None and hasattr(parent, "_emit_status"):
            parent._emit_status(
                f"Created {brush.brush_id} ({brush.target_class}, {brush.volume_hu3:.0f} HU³). Ctrl+Z undoes."
            )
        canvas.update()
        return True

    if parent is not None and hasattr(parent, "controller"):
        mirror = parent.symmetry_mode is not SymmetryMode.OFF
        ok = bool(parent._try(lambda: parent.controller.execute(AddConvexBrushes((brush,), mirror=mirror))))
        if ok:
            canvas._brush_renderer.invalidate()
            parent._set_selection_3d(Selection.convex_brush(brush.brush_id))
            parent._emit_status(
                f"Created {brush.brush_id} ({brush.target_class}, {brush.volume_hu3:.0f} HU³). Ctrl+Z undoes."
            )
            canvas.update()
        return ok
    return False


def handle_brush_blockout_press_3d(canvas: Any, pos: QPointF, mods: Any) -> bool:
    """Handle Left-Press while ``EditorTool.BRUSH_BLOCKOUT`` is active. Returns True if consumed."""
    if getattr(canvas, "_edit_tool", None) is not EditorTool.BRUSH_BLOCKOUT:
        return False
    blockout: BrushBlockoutSession = canvas._brush_blockout
    alt_fine = bool(mods & Qt.KeyboardModifier.AltModifier)
    shift_held = bool(mods & Qt.KeyboardModifier.ShiftModifier)
    ctrl_held = bool(mods & Qt.KeyboardModifier.ControlModifier)

    # Quick paint existing brush face (Shift+Click) or whole brush (Ctrl+Shift+Click) while idle.
    if blockout.phase == "idle" and shift_held:
        picked = pick_convex_brush_face_3d(canvas, pos)
        if picked is not None:
            br, face_idx, _t, _xyz, _nrm = picked
            apply_material_to_convex_brush_3d(
                canvas,
                br.brush_id,
                blockout.material,
                face_index=None if ctrl_held else face_idx,
            )
            return True

    ray = ray_world_from_canvas(canvas, pos, unscale_z=True)
    if ray is None:
        return True
    ro, rd = ray

    if blockout.phase == "extrude":
        existing = active_convex_brushes_for_canvas(canvas)
        new_id = next_convex_brush_id(existing)
        brush = blockout.commit(new_id)
        if brush is not None:
            commit_new_convex_brush_3d(canvas, brush)
        else:
            canvas.update()
        return True

    hit_xyz, hit_nrm = sample_workplane_surface_hit_3d(canvas, pos)
    fallback_z = float(canvas.camera.target_z) / max(float(canvas.z_scale), 1e-4)
    blockout.begin_footprint(
        ro,
        rd,
        hit_xyz=hit_xyz,
        hit_normal=hit_nrm,
        alt_fine=alt_fine,
        fallback_z_hu=fallback_z,
        existing_brushes=active_convex_brushes_for_canvas(canvas),
    )
    canvas.setCursor(Qt.CursorShape.CrossCursor)
    canvas.update()
    return True


def handle_brush_blockout_move_3d(canvas: Any, pos: QPointF, mods: Any) -> bool:
    """Handle pointer hover/drag/extrude while ``EditorTool.BRUSH_BLOCKOUT`` is active."""
    if getattr(canvas, "_edit_tool", None) is not EditorTool.BRUSH_BLOCKOUT:
        return False
    blockout: BrushBlockoutSession = canvas._brush_blockout
    alt_fine = bool(mods & Qt.KeyboardModifier.AltModifier)
    ray = ray_world_from_canvas(canvas, pos, unscale_z=True)
    if ray is None:
        return True
    ro, rd = ray
    canvas.setCursor(Qt.CursorShape.CrossCursor)

    if blockout.phase == "footprint":
        blockout.update_footprint(
            ro, rd, alt_fine=alt_fine, existing_brushes=active_convex_brushes_for_canvas(canvas)
        )
        canvas.update()
        return True
    if blockout.phase == "extrude":
        blockout.update_extrude(ro, rd, alt_fine=alt_fine)
        canvas.update()
        return True

    hit_xyz, hit_nrm = sample_workplane_surface_hit_3d(canvas, pos)
    fallback_z = float(canvas.camera.target_z) / max(float(canvas.z_scale), 1e-4)
    blockout.update_hover(hit_xyz, hit_nrm, alt_fine=alt_fine, fallback_z_hu=fallback_z)
    if is_vmf_canvas(canvas):
        from .brush_entity_studio_ops import update_hovered_base_solid_3d

        update_hovered_base_solid_3d(canvas, pos)
    canvas.update()
    return True


def handle_brush_blockout_release_3d(canvas: Any, event: Any) -> bool:
    """Transition finished footprint drag into live normal-axis extrusion."""
    if getattr(canvas, "_edit_tool", None) is not EditorTool.BRUSH_BLOCKOUT:
        return False
    if event.button() != Qt.MouseButton.LeftButton:
        return False
    blockout: BrushBlockoutSession = canvas._brush_blockout
    if blockout.phase == "footprint":
        blockout.finish_footprint_start_extrude()
        canvas.update()
        return True
    return False


def cancel_brush_blockout_draft_3d(canvas: Any) -> bool:
    """Discard any active 2-click draft, sub-object drag (``cancel_preview``), or 3D Laser Clip with 0 history entries."""
    subobj = getattr(canvas, "_brush_subobj", None)
    if subobj is not None and subobj.cancel_drag(canvas):
        return True
    clip_tool = getattr(canvas, "_brush_clip", None)
    if clip_tool is not None and clip_tool.cancel(canvas):
        parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
        if parent is not None:
            sync_brush_options_widgets_3d(parent)
        return True
    blockout = getattr(canvas, "_brush_blockout", None)
    if blockout is not None and blockout.cancel():
        canvas.update()
        return True
    return False


def try_handle_brush_alt_rmb_wrap_3d(canvas: Any, pos: QPointF, mods: Any) -> bool:
    """Intercept ``Alt+RMB`` (or ``Shift+Alt+RMB``) for seamless Valve-220 UV wrapping on ConvexBrush faces."""
    subobj = getattr(canvas, "_brush_subobj", None)
    if subobj is None:
        return False
    return bool(subobj.handle_alt_rmb_wrap(canvas, pos, mods))


def try_handle_brush_3b_press_3d(canvas: Any, pos: QPointF, mods: Any) -> bool:
    """Route Left-Press to active 3D Laser Clip or selected ConvexBrush sub-object handles before world picking."""
    clip_tool = getattr(canvas, "_brush_clip", None)
    if clip_tool is not None and clip_tool.is_active:
        return bool(clip_tool.handle_press(canvas, pos, mods))
    if bool(mods & Qt.KeyboardModifier.AltModifier):
        return False
    subobj = getattr(canvas, "_brush_subobj", None)
    if subobj is not None and getattr(canvas, "_edit_tool", None) is EditorTool.SELECT:
        if subobj.try_begin_drag(canvas, pos, mods):
            return True
    return False


def try_handle_brush_3b_move_3d(canvas: Any, pos: QPointF, mods: Any) -> bool:
    """Route pointer move to active 3D Laser Clip, active sub-object drag, or selected brush sub-object hover."""
    clip_tool = getattr(canvas, "_brush_clip", None)
    if clip_tool is not None and clip_tool.is_active:
        return bool(clip_tool.handle_move(canvas, pos, mods))
    subobj = getattr(canvas, "_brush_subobj", None)
    if subobj is not None:
        if subobj.is_dragging:
            return bool(subobj.update_drag(canvas, pos, mods))
        if getattr(canvas, "_drag_mode", None) is None and getattr(canvas, "_edit_tool", None) is EditorTool.SELECT:
            subobj.update_hover(canvas, pos)
    return False


def try_handle_brush_3b_release_3d(canvas: Any, event: Any) -> bool:
    """Commit active sub-object drag on Left-Button release as 1 atomic Undo step."""
    if event.button() != Qt.MouseButton.LeftButton:
        return False
    subobj = getattr(canvas, "_brush_subobj", None)
    if subobj is not None and subobj.is_dragging:
        return bool(subobj.finish_drag(canvas))
    return False


def apply_material_to_convex_brush_3d(
    canvas: Any,
    brush_id: str,
    material: str,
    *,
    face_index: int | None = None,
) -> bool:
    """Apply Source material to one face or entire ``ConvexBrush`` in 1 atomic Undo step."""
    norm = normalize_brush_material(material)
    parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
    if is_vmf_canvas(canvas):
        be = canvas._scene_backend
        target = next((b for b in be.overlay.convex_brushes if b.brush_id == brush_id), None)
        if target is None:
            return False
        updated = target.with_face_material(face_index, norm) if face_index is not None else target.with_all_materials(norm)
        new_doc = replace(be.overlay, convex_brushes=upsert_convex_brush(be.overlay.convex_brushes, updated))
        be.apply_overlay(new_doc, record_history=True)
        canvas._brush_renderer.invalidate()
        canvas.update()
        if parent is not None and hasattr(parent, "_emit_status"):
            scope = f"face #{face_index}" if face_index is not None else "all faces"
            parent._emit_status(f"Applied {norm} to {brush_id} ({scope}). Ctrl+Z undoes.")
        return True

    if parent is not None and hasattr(parent, "controller"):
        ok = bool(
            parent._try(
                lambda: parent.controller.execute(
                    SetConvexBrushMaterial(brush_id, norm, face_index=face_index)
                )
            )
        )
        if ok:
            canvas._brush_renderer.invalidate()
            canvas.update()
            scope = f"face #{face_index}" if face_index is not None else "all faces"
            parent._emit_status(f"Applied {norm} to {brush_id} ({scope}). Ctrl+Z undoes.")
        return ok
    return False


def try_handle_brush_face_pick_3d(canvas: Any, pos: QPointF, mods: Any) -> bool:
    """Intercept 3D Face Eyedropper / Paint click when hitting a ``ConvexBrush`` closer than world."""
    if not getattr(canvas, "_vmf_face_pick_active", False):
        return False
    picked = pick_convex_brush_face_3d(canvas, pos)
    if picked is None:
        return False
    br, face_idx, b_t, _xyz, _nrm = picked
    if is_vmf_canvas(canvas):
        vmf_hit = pick_vmf_surface_hit_3d(canvas, pos)
        if vmf_hit is not None and hasattr(vmf_hit, "distance") and float(vmf_hit.distance) < b_t:
            return False

    parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
    paint_mat = getattr(canvas, "_brush_face_paint_material", None)
    if paint_mat:
        whole = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        apply_material_to_convex_brush_3d(canvas, br.brush_id, paint_mat, face_index=None if whole else face_idx)
        return True

    sampled = br.faces[face_idx].material
    set_brush_material_3d(parent, sampled)
    if parent is not None and hasattr(parent, "_emit_status"):
        parent._emit_status(f"Sampled {br.brush_id} face #{face_idx}: {sampled}")
    return True


def set_ortho_view_mode_3d(vp: Any, mode: OrthoViewMode) -> OrthoViewMode:
    """Switch 3D viewport losslessly to ``perspective``, ``top``, ``front``, or ``side``."""
    actual = vp.canvas._ortho_snap.snap_to(vp.canvas.camera, mode)
    sync_brush_options_widgets_3d(vp)
    vp.canvas.camera_changed.emit()
    vp.canvas.update()
    return actual


def toggle_ortho_view_mode_3d(vp: Any, mode: OrthoViewMode) -> OrthoViewMode:
    actual = vp.canvas._ortho_snap.toggle_mode(vp.canvas.camera, mode)
    sync_brush_options_widgets_3d(vp)
    vp.canvas.camera_changed.emit()
    vp.canvas.update()
    return actual


def exit_ortho_on_camera_drag_3d(canvas: Any) -> bool:
    """Smoothly return from Ortho-Snap to 3D perspective when user starts RMB free-look or orbit."""
    ortho = getattr(canvas, "_ortho_snap", None)
    if ortho is None or not ortho.is_ortho:
        return False
    ortho.exit_to_perspective(canvas.camera, restore_angles=False)
    parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
    if parent is not None:
        sync_brush_options_widgets_3d(parent)
    canvas.camera_changed.emit()
    canvas.update()
    return True


def set_hammer_grid_hu_3d(vp: Any, grid_hu: int) -> int:
    val = vp.canvas._brush_blockout.set_grid_hu(grid_hu)
    sync_brush_options_widgets_3d(vp)
    vp.canvas.update()
    return val


def step_hammer_grid_hu_3d(vp: Any, delta_steps: int) -> int:
    val = vp.canvas._brush_blockout.step_grid(delta_steps)
    sync_brush_options_widgets_3d(vp)
    if hasattr(vp, "_emit_status"):
        vp._emit_status(f"Hammer Grid: {val} HU")
    vp.canvas.update()
    return val


def set_brush_material_3d(vp: Any | None, material: str) -> str:
    if vp is None:
        return normalize_brush_material(material)
    norm = vp.canvas._brush_blockout.set_material(material)
    sync_brush_options_widgets_3d(vp)
    vp.canvas.update()
    return norm


def sync_brush_options_widgets_3d(vp: Any) -> None:
    """Keep header Ortho/Grid strip and bottom ``BrushToolOptionsStrip`` in sync with canvas state."""
    canvas = getattr(vp, "canvas", None)
    if canvas is None:
        return
    blockout: BrushBlockoutSession | None = getattr(canvas, "_brush_blockout", None)
    ortho = getattr(canvas, "_ortho_snap", None)
    hdr_strip = getattr(vp, "ortho_grid_strip", None)
    if hdr_strip is not None:
        if ortho is not None:
            hdr_strip.set_ortho_mode(ortho.mode)
        if blockout is not None:
            hdr_strip.set_grid_hu(blockout.grid_hu)
    bar = getattr(vp, "tool_options_bar", None)
    bstrip = getattr(bar, "brush_options_strip", None) if bar is not None else None
    if bstrip is not None and blockout is not None:
        subobj = getattr(canvas, "_brush_subobj", None)
        clip_tool = getattr(canvas, "_brush_clip", None)
        bstrip.sync_state(
            shape=blockout.shape,
            target_class=blockout.target_class,
            grid_hu=blockout.grid_hu,
            material=blockout.material,
            auto_nodraw=blockout.auto_nodraw_hidden,
            hide_clips=blockout.hide_clip_volumes,
            texture_lock=bool(subobj.texture_lock) if subobj is not None else True,
            clip_active=bool(clip_tool.is_active) if clip_tool is not None else False,
        )


def set_hide_clip_volumes_3d(vp: Any, hide: bool, *, emit_overlays: bool = False) -> None:
    """Single source of truth syncing ``blockout.hide_clip_volumes``, Overlays toggle & Brush Hide Clips."""
    blockout = getattr(vp.canvas, "_brush_blockout", None)
    want_hide = bool(hide)
    if blockout is not None:
        blockout.hide_clip_volumes = want_hide
    trig_btn = vp.toggle_buttons.get("trigger_volumes") if hasattr(vp, "toggle_buttons") else None
    if trig_btn is not None and trig_btn.isChecked() != (not want_hide):
        trig_btn.blockSignals(True)
        trig_btn.setChecked(not want_hide)
        trig_btn.blockSignals(False)
    bar = getattr(vp, "tool_options_bar", None)
    bstrip = getattr(bar, "brush_options_strip", None) if bar is not None else None
    if bstrip is not None and bstrip.hide_clips_btn.isChecked() != want_hide:
        bstrip.hide_clips_btn.blockSignals(True)
        bstrip.hide_clips_btn.setChecked(want_hide)
        bstrip.hide_clips_btn.blockSignals(False)
    if hasattr(vp, "_update_overlays_badge"):
        vp._update_overlays_badge()
    vp.canvas._brush_renderer.invalidate()
    vp.canvas.update()
    if emit_overlays and hasattr(vp, "_overlay_flags") and bool(vp._overlay_flags.hide_clip_volumes) != want_hide:
        vp._overlay_flags = replace(vp._overlay_flags, hide_clip_volumes=want_hide)
        vp.canvas.set_overlay_flags(vp._overlay_flags)
        vp.overlays_changed.emit(vp._overlay_flags)


def connect_brush_option_widgets_3d(vp: Any) -> None:
    """Connect ``BrushToolOptionsStrip`` and ``ViewportHeaderOrthoGridStrip`` signals."""
    blockout: BrushBlockoutSession = vp.canvas._brush_blockout
    bstrip = vp.tool_options_bar.brush_options_strip

    def _set_shape(shape: str) -> None:
        if shape in ("box", "ramp"):
            blockout.shape = shape  # type: ignore[assignment]
            vp.canvas.update()

    def _set_role(role: str) -> None:
        if role in ("func_detail", "worldspawn"):
            blockout.target_class = role  # type: ignore[assignment]
            vp.canvas.update()

    def _set_auto_nodraw(checked: bool) -> None:
        blockout.auto_nodraw_hidden = bool(checked)
        vp.canvas.update()

    def _set_hide_clips(checked: bool) -> None:
        set_hide_clip_volumes_3d(vp, bool(checked), emit_overlays=True)

    def _set_tex_lock(checked: bool) -> None:
        subobj = getattr(vp.canvas, "_brush_subobj", None)
        if subobj is not None:
            subobj.texture_lock = bool(checked)
        vp.canvas.update()

    def _on_clip_clicked() -> None:
        clip_tool = getattr(vp.canvas, "_brush_clip", None)
        if clip_tool is not None:
            clip_tool.activate_or_cycle(vp.canvas)
            sync_brush_options_widgets_3d(vp)

    bstrip.shape_changed.connect(_set_shape)
    bstrip.target_class_changed.connect(_set_role)
    bstrip.grid_hu_changed.connect(lambda g: set_hammer_grid_hu_3d(vp, g))
    bstrip.material_changed.connect(lambda m: set_brush_material_3d(vp, m))
    bstrip.auto_nodraw_toggled.connect(_set_auto_nodraw)
    bstrip.hide_clips_toggled.connect(_set_hide_clips)
    bstrip.texture_lock_toggled.connect(_set_tex_lock)
    bstrip.clip_requested.connect(_on_clip_clicked)
    bstrip.hollow_requested.connect(lambda: prompt_and_hollow_selected_brush_3d(vp))
    bstrip.opening_requested.connect(lambda: prompt_and_punch_opening_3d(vp))

    def _studio_win() -> Any:
        return vp.window() if hasattr(vp, "window") else None

    def _on_tie_clicked() -> None:
        from .brush_entity_studio_ops import tie_selected_brushes_to_entity_studio

        win = _studio_win()
        if win is not None:
            tie_selected_brushes_to_entity_studio(win)

    def _on_to_world_clicked() -> None:
        from .brush_entity_studio_ops import move_selected_brushes_to_world_studio

        win = _studio_win()
        if win is not None:
            move_selected_brushes_to_world_studio(win)

    def _on_thaw_clicked() -> None:
        from .brush_entity_studio_ops import thaw_targeted_base_vmf_solid_studio

        win = _studio_win()
        if win is not None:
            thaw_targeted_base_vmf_solid_studio(win)

    bstrip.tie_requested.connect(_on_tie_clicked)
    bstrip.move_to_world_requested.connect(_on_to_world_clicked)
    bstrip.thaw_base_requested.connect(_on_thaw_clicked)

    def _on_foundation_clicked() -> None:
        from .studio_exclusive_ops import snap_terrain_foundation_studio

        win = _studio_win()
        if win is not None:
            snap_terrain_foundation_studio(win)

    def _on_export_blockout_clicked() -> None:
        from .studio_exclusive_ops import export_selected_blockout_glb_studio

        win = _studio_win()
        if win is not None:
            export_selected_blockout_glb_studio(win)

    def _on_replace_blockout_clicked() -> None:
        from .studio_exclusive_ops import replace_selected_blockout_with_model_studio

        win = _studio_win()
        if win is not None:
            replace_selected_blockout_with_model_studio(win)

    def _on_clearance_gauge_toggled(checked: bool) -> None:
        from .studio_guardians_ops import toggle_clearance_gauge_ui

        win = _studio_win()
        if win is not None:
            toggle_clearance_gauge_ui(win, enabled=bool(checked))

    bstrip.foundation_requested.connect(_on_foundation_clicked)
    bstrip.export_blockout_glb_requested.connect(_on_export_blockout_clicked)
    bstrip.replace_blockout_model_requested.connect(_on_replace_blockout_clicked)
    bstrip.clearance_gauge_toggled.connect(_on_clearance_gauge_toggled)

    hdr = getattr(vp, "ortho_grid_strip", None)
    if hdr is not None:
        hdr.ortho_mode_requested.connect(lambda m: set_ortho_view_mode_3d(vp, m))
        hdr.grid_step_requested.connect(lambda d: step_hammer_grid_hu_3d(vp, d))
    sync_brush_options_widgets_3d(vp)


def handle_brush_and_ortho_keypress_3d(canvas: Any, event: Any) -> bool:
    """Handle 1-Key Ortho-Snap, QWERTZ-safe Hammer Grid keys, and Ramp orientation key."""
    if getattr(canvas, "_playtest_active", False):
        return False
    mods = event.modifiers()
    if mods & _COMMAND_MODS:
        return False
    parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
    if parent is None:
        return False

    key = int(event.key())
    alt_held = bool(mods & Qt.KeyboardModifier.AltModifier)
    keypad = bool(mods & Qt.KeyboardModifier.KeypadModifier)

    # 1) 1-Key Ortho-Snap (F6/Num7=Top, F7/Num1=Front, F8/Num3=Side, Num5=Toggle)
    if not alt_held:
        if key == int(Qt.Key.Key_F6) or (keypad and key == int(Qt.Key.Key_7)):
            toggle_ortho_view_mode_3d(parent, "top")
            return True
        if key == int(Qt.Key.Key_F7) or (keypad and key == int(Qt.Key.Key_1)):
            toggle_ortho_view_mode_3d(parent, "front")
            return True
        if key == int(Qt.Key.Key_F8) or (keypad and key == int(Qt.Key.Key_3)):
            toggle_ortho_view_mode_3d(parent, "side")
            return True
        if keypad and key == int(Qt.Key.Key_5):
            canvas._ortho_snap.toggle_last_ortho(canvas.camera)
            sync_brush_options_widgets_3d(parent)
            canvas.camera_changed.emit()
            canvas.update()
            return True

    # 2) QWERTZ-safe direct , / . Hammer Grid stepping (never triggers with Ctrl/Alt/Meta!)
    text = str(event.text() or "")
    delta = resolve_hammer_grid_key_delta(
        key=key,
        text=text,
        ctrl_held=bool(mods & Qt.KeyboardModifier.ControlModifier),
        alt_held=alt_held,
        meta_held=bool(mods & Qt.KeyboardModifier.MetaModifier),
        key_bracket_left=int(Qt.Key.Key_BracketLeft),
        key_bracket_right=int(Qt.Key.Key_BracketRight),
        key_comma=int(Qt.Key.Key_Comma),
        key_period=int(Qt.Key.Key_Period),
        playtest_active=False,
    )
    if delta is not None and (key in (int(Qt.Key.Key_Comma), int(Qt.Key.Key_Period)) or text in (",", ".")):
        step_hammer_grid_hu_3d(parent, delta)
        return True

    # 3) Shift+X 3D Laser Clip toggle/cycle & Enter commit
    shift_held = bool(mods & Qt.KeyboardModifier.ShiftModifier)
    if key == int(Qt.Key.Key_X) and shift_held and not alt_held:
        clip_tool = getattr(canvas, "_brush_clip", None)
        if clip_tool is not None and clip_tool.activate_or_cycle(canvas):
            sync_brush_options_widgets_3d(parent)
            return True
    if key in (int(Qt.Key.Key_Return), int(Qt.Key.Key_Enter)) and not alt_held:
        clip_tool = getattr(canvas, "_brush_clip", None)
        if clip_tool is not None and clip_tool.is_active:
            clip_tool.commit(canvas)
            sync_brush_options_widgets_3d(parent)
            return True

    # 4) Brush Blockout quick keys: R rotates Ramp direction; Enter commits extrude
    if getattr(canvas, "_edit_tool", None) is EditorTool.BRUSH_BLOCKOUT and not alt_held:
        if key == int(Qt.Key.Key_R):
            bo: BrushBlockoutSession = canvas._brush_blockout
            if bo.shape == "ramp":
                idx = _RAMP_DIRS.index(bo.ramp_dir)
                bo.ramp_dir = _RAMP_DIRS[(idx + 1) % len(_RAMP_DIRS)]
                if hasattr(parent, "_emit_status"):
                    parent._emit_status(f"Ramp direction: {bo.ramp_dir}")
                canvas.update()
                return True
        if key == int(Qt.Key.Key_Return) or key == int(Qt.Key.Key_Enter):
            bo = canvas._brush_blockout
            if bo.phase == "extrude":
                new_id = next_convex_brush_id(active_convex_brushes_for_canvas(canvas))
                brush = bo.commit(new_id)
                if brush is not None:
                    commit_new_convex_brush_3d(canvas, brush)
                return True
    return False


__all__ = [
    "active_convex_brushes_for_canvas",
    "apply_material_to_convex_brush_3d",
    "cancel_brush_blockout_draft_3d",
    "commit_new_convex_brush_3d",
    "connect_brush_option_widgets_3d",
    "draw_brush_blockout_hud_3d",
    "draw_convex_brushes_pass_3d",
    "exit_ortho_on_camera_drag_3d",
    "handle_brush_and_ortho_keypress_3d",
    "handle_brush_blockout_move_3d",
    "handle_brush_blockout_press_3d",
    "handle_brush_blockout_release_3d",
    "hidden_brush_ids_for_canvas",
    "pick_convex_brush_face_3d",
    "sample_workplane_surface_hit_3d",
    "selected_brush_ids_for_canvas",
    "set_brush_material_3d",
    "set_hammer_grid_hu_3d",
    "set_hide_clip_volumes_3d",
    "set_ortho_view_mode_3d",
    "step_hammer_grid_hu_3d",
    "sync_brush_options_widgets_3d",
    "toggle_ortho_view_mode_3d",
    "try_handle_brush_3b_move_3d",
    "try_handle_brush_3b_press_3d",
    "try_handle_brush_3b_release_3d",
    "try_handle_brush_alt_rmb_wrap_3d",
    "try_handle_brush_face_pick_3d",
]
